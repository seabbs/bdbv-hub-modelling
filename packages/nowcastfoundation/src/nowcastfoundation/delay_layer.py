# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A layer that tells the model each lag row's delay.

Chronos-3 reads a block's rows as a set, so a lag row does not say which
delay it holds. The layer sits between the input embedding and the first
encoder layer. It adds a learned label for its delay to each lag row,
then reads each place's lag rows through a small feed-forward layer and
adds their mean to the place's count rows:

.. math::

    x_l &\leftarrow x_l + f(d_l) A \\
    x_c &\leftarrow x_c + \operatorname{mean}_{l}
        \operatorname{gelu}(\operatorname{norm}(x_l) R + f(d_l) D) W

for lag rows :math:`l` with delay :math:`d_l` in days, count rows
:math:`c` of the same place and features :math:`f` of the delay
(`features`). Only tokens the model attends to are read. :math:`A` and :math:`W`
start at zero, so a model with a new layer starts as one without it.

A lag's delay is read from its own series (`lag_days`), so it does not
depend on the order of the rows, and grouped lags take the delay of their
first.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import numpy as np

__all__ = [
    "FEATURES",
    "HIDDEN",
    "MODULE",
    "adapter_has",
    "attach",
    "features",
    "installed",
    "lag_days",
    "layer",
    "row_days",
    "settings",
]

MODULE: Final = "delay_layer"
"""Name of the layer in a model, PEFT's `modules_to_save` entry."""

HIDDEN: Final = 64
"""Width of the feed-forward layer that reads the lag rows."""

FEATURES: Final = 6
"""Number of features of a delay (`features`)."""


def lag_days(cells: np.ndarray, step: int) -> np.ndarray:
    """Return each lag series' delay in days, NaN for one with no value.

    The cut-off's release is always kept, so lag `d` is known up to `d`
    steps before the last one any lag is known at. `cells` is a block's
    lag series, `[lags, steps]`, and `step` the days per step.
    """
    known = ~np.isnan(np.asarray(cells, dtype=float))
    if not known.any():
        return np.full(len(known), np.nan)
    back = known[:, ::-1].argmax(axis=1).astype(float)
    back[~known.any(axis=1)] = np.nan
    return (back - np.nanmin(back)) * step


def features(days: Any) -> Any:
    """Return the features of delays in days, `[rows, FEATURES]`."""
    import torch

    return torch.stack(
        [
            torch.ones_like(days),
            days / 40,
            torch.log1p(days) / 4,
            torch.exp(-days / 2),
            torch.exp(-days / 7),
            torch.exp(-days / 14),
        ],
        dim=-1,
    )


def layer(width: int, hidden: int = HIDDEN) -> Any:
    """Return a new layer for a model of `width`, in fp32."""
    import torch
    from torch import nn
    from torch.nn import functional

    rng = torch.Generator().manual_seed(0)

    def drawn(rows: int) -> Any:
        return nn.Parameter(
            torch.randn(rows, hidden, generator=rng) / rows**0.5
        )

    class DelayLayer(nn.Module):
        """Labels lag rows by delay and reads them into count rows."""

        def __init__(self) -> None:
            super().__init__()
            self.label = nn.Parameter(torch.zeros(FEATURES, width))
            self.read = drawn(width)
            self.delay = drawn(FEATURES)
            self.write = nn.Parameter(torch.zeros(hidden, width))

        def forward(self, x: Any, seen: Any, place: Any, days: Any) -> Any:
            """Return tokens `x`, `[rows, tokens, width]`, with delays read.

            `seen` marks the tokens attended to, `place` numbers each
            row's place and `days` is each lag row's delay, NaN for a
            count row or a lag with no value.
            """
            place = place.to(x.device)
            days = days.to(x.device, torch.float32)
            lag = ~torch.isnan(days)
            with torch.autocast(x.device.type, enabled=False):
                f = features(days.nan_to_num()) * lag[:, None]
                w = (seen.to(x.device) & lag[:, None])[..., None].float()
                z = functional.layer_norm(x.float(), x.shape[-1:]) @ self.read
                z = functional.gelu(z + (f @ self.delay)[:, None]) * w
                n = int(place.max()) + 1
                total = z.new_zeros(n, *z.shape[1:]).index_add(0, place, z)
                count = w.new_zeros(n, *w.shape[1:]).index_add(0, place, w)
                mean = (total / count.clamp(min=1))[place] @ self.write
                label = (f @ self.label)[:, None] * w
                added = label + mean * ~lag[:, None, None]
            return x + added.to(x.dtype)

    return DelayLayer()


def row_days(cells: np.ndarray, counts: int, step: int) -> np.ndarray:
    """Return a block's rows' delays: NaN for its count rows, then its lags'."""
    return np.concatenate([np.full(counts, np.nan), lag_days(cells, step)])


def installed(model: Any) -> bool:
    """Whether a model (or a PEFT model around it) has the layer."""
    from nowcastfoundation import place_scale

    return hasattr(place_scale._model(model), MODULE)


def read(model: Any, embedding: Any) -> Any:
    """Return a batch's `embedding` with its delays read by the layer.

    The embedding as given for a model without the layer. Rows repeated in
    turn are read as the group attention reads them.

    Raises
    ------
    ValueError
        If the batch's rows have no places or delays
        (`series_bias.assigned`).
    """
    from nowcastfoundation import series_bias

    if not hasattr(model, MODULE):
        return embedding
    state = getattr(model, series_bias.STATE)
    rows, days = state["rows"], state.get("days")
    if rows is None or days is None:
        raise ValueError(
            "the delay layer needs each row's place and delay: assign them "
            "(series_bias.assigned)"
        )
    x = embedding.inputs_embeds
    times = x.shape[0] // len(days)
    added = getattr(model, MODULE)(
        x,
        embedding.attention_mask > 0,
        rows[0].repeat_interleave(times),
        days.repeat_interleave(times),
    )
    return embedding._replace(inputs_embeds=added)


def _embed_and_read(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Chronos-3's `_embed`, then the delays read (`read`)."""
    return read(self, type(self)._embed(self, *args, **kwargs))


def attach(model: Any) -> None:
    """Add a new layer to a model that has the series bias's rows.

    Raises
    ------
    ValueError
        If the model has the layer already.
    """
    import types

    from nowcastfoundation import place_scale

    base = place_scale._model(model)
    if hasattr(base, MODULE):
        raise ValueError("the model already has the delay layer")
    weight = next(base.input_patch_embedding.parameters())
    setattr(base, MODULE, layer(base.config.d_model).to(weight.device))
    # Place scaling embeds the inputs itself, then calls `read`.
    if not place_scale.installed(base):
        base._embed = types.MethodType(_embed_and_read, base)


def adapter_has(adapter: Path | str) -> bool:
    """Whether an adapter directory holds the layer."""
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    return MODULE in (config.get("modules_to_save") or [])


def settings(lr: float | None) -> dict[str, Any]:
    """Return the layer's entry of a checkpoint's settings, none without it."""
    if lr is None:
        return {}
    return {
        MODULE: {
            "hidden": HIDDEN,
            "features": FEATURES,
            "init": "zero",
            "learning_rate": lr,
            "module": MODULE,
        }
    }
