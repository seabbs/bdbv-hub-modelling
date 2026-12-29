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
(`features`). Only tokens with a value are read. :math:`A` and :math:`W`
start at zero, so a model with a new layer starts as one without it.

A lag's delay is read from its own series (`lag_days`), so it does not
depend on the order of the rows, and grouped lags take the delay of their
first.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

__all__ = ["FEATURES", "HIDDEN", "MODULE", "features", "lag_days", "layer"]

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

            `seen` marks the tokens with a value, `place` numbers each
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
