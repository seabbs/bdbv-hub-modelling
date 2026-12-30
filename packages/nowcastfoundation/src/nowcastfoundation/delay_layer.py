# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A layer that tells the model each lag row's delay.

Chronos-3 reads a block's rows as a set, so a lag row does not say which
delay it holds. The layer sits between the input embedding and the first
encoder layer, and adds a learned label for its delay to each lag row:

.. math:: x_l \leftarrow x_l + f(d_l) A

for lag row :math:`l` with delay :math:`d_l` in days and features
:math:`f` of the delay (`features`), at the tokens the model attends to.
:math:`A` starts at zero, so a model with a new layer starts as one
without it. Count rows get nothing added.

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

FEATURES: Final = 6
"""Number of features of a delay (`features`)."""


def lag_days(cells: np.ndarray, step: int) -> np.ndarray:
    """Return each lag series' delay in days, NaN for one with no value.

    The cut-off's release is always kept and gives a count for every step
    it covers, 0 for none, so lag 0 is known at the cut-off and lag `d` up
    to `d` steps before it. `cells` is a block's
    lag series, `[lags, steps]`, and `step` the days per step.
    """
    known = ~np.isnan(np.asarray(cells, dtype=float))
    if not known.any():
        return np.full(len(known), np.nan)
    back = known[:, ::-1].argmax(axis=1).astype(float)
    back[~known.any(axis=1)] = np.nan
    return np.asarray((back - np.nanmin(back)) * step)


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


def layer(width: int) -> Any:
    """Return a new layer for a model of `width`, in fp32."""
    import torch
    from torch import nn

    class DelayLayer(nn.Module):
        """Labels each lag row by its delay."""

        def __init__(self) -> None:
            super().__init__()
            self.label = nn.Parameter(torch.zeros(FEATURES, width))

        def forward(self, x: Any, seen: Any, days: Any) -> Any:
            """Return tokens `x`, `[rows, tokens, width]`, labelled.

            `seen` marks the tokens attended to and `days` is each lag
            row's delay, NaN for a count row or a lag with no value.
            """
            days = days.to(x.device, torch.float32)
            lag = ~torch.isnan(days)
            with torch.autocast(x.device.type, enabled=False):
                label = features(days.nan_to_num()) @ self.label.float()
                at = seen.to(x.device) & lag[:, None]
                added = label[:, None] * at[..., None]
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
    """Return a batch's `embedding` with its lag rows labelled.

    The embedding as given for a model without the layer. Rows repeated in
    turn are labelled as the group attention reads them.

    Raises
    ------
    ValueError
        If the batch's rows have no delays (`series_bias.assigned`).
    """
    from nowcastfoundation import series_bias

    if not hasattr(model, MODULE):
        return embedding
    days = getattr(model, series_bias.STATE).get("days")
    if days is None:
        raise ValueError(
            "the delay layer needs each row's delay: assign them "
            "(series_bias.assigned)"
        )
    x = embedding.inputs_embeds
    times = x.shape[0] // len(days)
    added = getattr(model, MODULE)(
        x,
        embedding.attention_mask > 0,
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
            "features": FEATURES,
            "init": "zero",
            "learning_rate": lr,
            "module": MODULE,
        }
    }
