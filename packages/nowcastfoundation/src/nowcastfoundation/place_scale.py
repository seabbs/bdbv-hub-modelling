# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""One loc and scale per place for the model's inputs.

Chronos-3 standardises each row of a forward pass by its own context
(`InstanceNorm`): $\tilde x = \operatorname{arcsinh}((x - m) / s)$, with
$m$ and $s$ the mean and standard deviation of the row's observed context
values, and $s$ set to $10^{-5}$ where they are all equal. The same $m$
and $s$ scale the row's known future values, its loss targets and, by
$\sinh$, its quantiles. In the ragged layout a place has a count row and
one row per lag. Scaled on their own, the same count reads differently
in each, and a place whose cases fall only in the lag window has an
all-zero count context and $s = 10^{-5}$.

The `place` mode (`MODES`) gives every row of a place one $m$ and $s$:
the mean and standard deviation of the place's observed values up to its
cut-off, pooled over its count row's context and its lag rows' context
and known future values. A target row's future values never enter it.
An empty pool gives $m = 0$ and $s = 1$, and $s = 0$ gives $s = 10^{-5}$.
Nothing is floored or clipped.

`install` wraps the model's `_embed` to pass upstream's
`adjust_loc_scale` hook a function that returns the shared loc and scale,
from the pass's context and known future values, masked and cut to the
model's context length as upstream cuts them, and each row's place and
role from `series_bias.assigned`. Instance norm, arcsinh and inverse stay
upstream's. The `row` mode installs nothing.

A checkpoint trained in `place` mode states it in its settings
(`settings`), so its settings hash is its own, and the forecaster and
evaluator apply the mode its settings state (`adapter_mode`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

__all__ = [
    "MODES",
    "SETTING",
    "adapter_mode",
    "apply",
    "install",
    "installed",
    "mode_of",
    "settings",
    "shared_loc_scale",
]

MODES: Final = ("row", "place")
"""Scaling modes: each row on its own context, or one scale per place."""

SETTING: Final = "scale"
"""The settings key of the mode, present only in `place` mode."""

EPS: Final = 1e-5
"""The scale of a row whose values are all equal, as upstream's."""

_INSTALLED: Final = "_place_scale"
"""Attribute marking a model whose `_embed` scales by place."""


def shared_loc_scale(
    context: Any, future: Any, rows: Any, eps: float = EPS
) -> tuple[Any, Any]:
    """Return each row's loc and scale, shared by the rows of its place.

    `context` is `[B, C]`, `future` the known future values `[B, H]` or
    None, and `rows` each row's place, parent and role, `[3, n]`
    (`series_bias.block_rows`), with `B` a multiple of `n` (rows repeated
    in turn, as the group attention reads them). Each place's pool is its
    count rows' context and its lag rows' context and future values,
    NaN left out. Returns `(loc, scale)`, each `[B, 1]` in fp32.
    """
    import torch

    from nowcastfoundation import series_bias

    x = context.to(torch.float32)
    n_rows = x.shape[0]
    rows = torch.as_tensor(rows, device=x.device)
    if n_rows % rows.shape[-1]:
        raise ValueError(f"{n_rows} rows but places for {rows.shape[-1]}")
    rows = rows.repeat_interleave(n_rows // rows.shape[-1], dim=-1)
    _, place = torch.unique(rows[0], return_inverse=True)
    role = rows[2]
    n_places = int(place.max()) + 1 if n_rows else 0
    parts = [(x, torch.ones_like(role, dtype=torch.bool))]
    if future is not None:
        parts.append(
            (
                future.to(device=x.device, dtype=torch.float32),
                role == series_bias.LAG,
            )
        )

    def per_place(values: list[Any]) -> Any:
        out = torch.zeros(n_places, dtype=torch.float32, device=x.device)
        for v in values:
            out.index_add_(0, place, v)
        return out

    seen = [(~torch.isnan(v)) & keep[:, None] for v, keep in parts]
    count = per_place([s.sum(-1).to(torch.float32) for s in seen])
    total = per_place(
        [
            torch.where(s, v, 0.0).sum(-1)
            for (v, _), s in zip(parts, seen, strict=True)
        ]
    )
    mean = torch.where(count > 0, total / count.clamp(min=1), 0.0)
    loc = mean[place]
    square = per_place(
        [
            torch.where(s, (v - loc[:, None]).square(), 0.0).sum(-1)
            for (v, _), s in zip(parts, seen, strict=True)
        ]
    )
    sd = torch.where(count > 0, (square / count.clamp(min=1)).sqrt(), 1.0)
    sd = torch.where(sd == 0, eps, sd)
    return loc[:, None], sd[place][:, None]


def alone_rows(rows: Any, n_rows: int) -> Any:
    """Return which of a pass's `n_rows` rows are their place's only row.

    `rows` as `shared_loc_scale` takes them. Such a place (univariate)
    keeps upstream's scaling.
    """
    import torch

    rows = torch.as_tensor(rows)
    _, place, counts = torch.unique(
        rows[0], return_inverse=True, return_counts=True
    )
    alone = counts[place] == 1
    return alone.repeat_interleave(n_rows // rows.shape[-1])


def _model(model: Any) -> Any:
    """Return the Chronos-3 model in `model` (a PEFT model or itself)."""
    from chronos.chronos3.model import Chronos3Model

    for module in model.modules():
        if isinstance(module, Chronos3Model):
            return module
    raise ValueError("no Chronos-3 model found")


def installed(model: Any) -> bool:
    """Whether a model scales its inputs by place."""
    return bool(getattr(_model(model), _INSTALLED, False))


def _embed_by_place(
    self: Any,
    context: Any,
    context_mask: Any = None,
    group_ids: Any = None,
    future_covariates: Any = None,
    future_covariates_mask: Any = None,
    num_output_patches: int = 1,
    future_target: Any = None,
    future_target_mask: Any = None,
    adjust_loc_scale: Any = None,
    norm_skip: Any = None,
) -> Any:
    """Chronos-3's `_embed`, its instance norm given each place's scale.

    A method of the model (`install`). The hook (`adjust_loc_scale`)
    replaces the loc and scale upstream computed by `shared_loc_scale`
    of the same context, masked and cut as upstream cuts it, and the
    known future values. Rows upstream keeps raw (`norm_skip`) stay raw.
    A model with the delay layer then reads its delays
    (`delay_layer.read`).

    Raises
    ------
    ValueError
        If no rows are assigned (`series_bias.assigned`), or another
        hook is given.
    """
    import torch
    from chronos.chronos3.layers import LocScale

    from nowcastfoundation import delay_layer, series_bias

    state = getattr(self, series_bias.STATE, None)
    rows = None if state is None else state["rows"]
    if rows is None:
        raise ValueError(
            "scale = place needs each row's place: assign the rows "
            "(series_bias.assigned)"
        )
    if adjust_loc_scale is not None:
        raise ValueError("scale = place takes the loc and scale hook")
    pool = context if context.is_floating_point() else context.float()
    if context_mask is not None:
        pool = torch.where(context_mask > 0, pool, torch.nan)
    pool = pool[..., -self.chronos_config.context_length :]
    future = future_covariates
    if future is not None and future_covariates_mask is not None:
        future = torch.where(future_covariates_mask > 0, future, torch.nan)
    eps = self.instance_norm.eps

    alone = alone_rows(rows, context.shape[0]).to(context.device)[:, None]

    def shared(found: Any) -> Any:
        loc, scale = shared_loc_scale(pool, future, rows, eps)
        # A place of one row keeps upstream's own loc and scale.
        loc = torch.where(alone, found.loc, loc.to(found.loc.dtype))
        scale = torch.where(alone, found.scale, scale.to(found.scale.dtype))
        return LocScale(loc, scale, found.skip)

    embedding = type(self)._embed(
        self,
        context,
        context_mask,
        group_ids,
        future_covariates,
        future_covariates_mask,
        num_output_patches,
        future_target,
        future_target_mask,
        adjust_loc_scale=shared,
        norm_skip=norm_skip,
    )
    return delay_layer.read(self, embedding)


def install(model: Any) -> None:
    """Scale a model's inputs by place (module docstring).

    With the slot for each row's place (`series_bias.STATE`) that
    `series_bias.assigned` fills, so a model without the series bias,
    such as the base model beside a checkpoint, takes its rows too.
    """
    import types

    from nowcastfoundation import series_bias

    base = _model(model)
    if not getattr(base, _INSTALLED, False):
        base._embed = types.MethodType(_embed_by_place, base)
        setattr(base, _INSTALLED, True)
    if not hasattr(base, series_bias.STATE):
        setattr(base, series_bias.STATE, {"rows": None})


def apply(model: Any, mode: str) -> None:
    """Give a model the scaling `mode` (`MODES`); `row` changes nothing.

    Raises
    ------
    ValueError
        If `mode` is not one of `MODES`.
    """
    if mode not in MODES:
        raise ValueError(f"scale {mode!r} is not one of {MODES}")
    if mode == "place":
        install(model)


def settings(mode: str) -> dict[str, Any]:
    """Return the mode's entry of a checkpoint's settings, none for `row`.

    So checkpoints scaled by row keep the settings hash they had.
    """
    if mode not in MODES:
        raise ValueError(f"scale {mode!r} is not one of {MODES}")
    if mode == "row":
        return {}
    return {
        SETTING: "place",
        "scale_rule": (
            "one loc and scale per place: mean and standard deviation of "
            "its daily count context and its lag rows' context and known "
            "future values"
        ),
    }


def mode_of(found: Mapping[str, Any]) -> str:
    """Return the scaling mode a checkpoint's settings state."""
    return str(found.get(SETTING, "row"))


def adapter_mode(adapter: Path | str) -> str:
    """Return the mode of the checkpoint whose adapter is in `adapter`.

    Its settings.json is beside the adapter (a release) or in the folder
    above (a training segment's `finetuned-ckpt`); `row` if neither reads.
    """
    adapter = Path(adapter)
    for where in (adapter, adapter.parent):
        try:
            found = json.loads((where / "settings.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(found, dict):
            return mode_of(found)
    return "row"
