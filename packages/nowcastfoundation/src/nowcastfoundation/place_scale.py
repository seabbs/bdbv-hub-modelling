# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""One loc and scale per place for Chronos-2's inputs.

Chronos-2 standardises each row of a forward pass by its own context
(`InstanceNorm`): $\tilde x = \operatorname{arcsinh}((x - m) / s)$, with
$m$ and $s$ the mean and standard deviation of the row's observed context
values, and $s$ set to $10^{-5}$ where they are all equal. The same $m$
and $s$ scale the row's known future values, its loss targets and, by
$\sinh$, its quantiles. In the ragged layout a place has a daily count
row, maybe an aggregate row, and one row per lag. Scaled on their own,
the same count reads differently in each, and a place whose cases fall
only in the lag window has an all-zero count context and $s = 10^{-5}$.

The `place` mode (`MODES`) gives every row of a place one $m$ and $s$:
the mean and standard deviation of the place's observed values up to its
cut-off, pooled over its daily count row's context and its lag rows'
context and known future values. Aggregate rows take their place's $m$
and $s$ but do not enter the pool, as they are sums of the daily counts.
A target row's future values never enter it. An empty pool gives
$m = 0$ and $s = 1$, and $s = 0$ gives $s = 10^{-5}$, as in Chronos-2.
Nothing is floored or clipped.

`install` replaces a model's `instance_norm` by `PlaceNorm`, which has no
weights, so checkpoints load and save as before. Chronos-2 computes a
row's loc and scale once per forward pass, from its context in
`_prepare_patched_context`, and passes them on for the known future
values, the loss and the inverse. `PlaceNorm` returns the shared ones at
that call. The model's `encode` is wrapped to hand it the pass's known
future values, and each row's place and role are those the series bias
is given (`series_bias.assigned`). The `row` mode installs nothing and is
Chronos-2's own scaling.

Chronos-3 (`chronos.chronos3`) takes the same loc and scale through
upstream's own hook: its instance norm calls `adjust_loc_scale` on the
loc and scale it computed, before its arcsinh. `install` wraps the
model's `_embed` to pass a hook that returns the shared ones, from the
pass's context and known future values, masked and cut to the model's
context length as upstream cuts them. The known future values, the loss
targets and the quantiles then take them as they take upstream's.
Instance norm, arcsinh and inverse stay upstream's.

A checkpoint trained in `place` mode states it in its settings
(`settings`), so its settings hash is its own, and the forecaster and
evaluator apply the mode its settings state (`adapter_mode`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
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
"""Chronos-2's scale for a row whose values are all equal."""

_PENDING: Final = "_place_scale_pending"
"""Attribute of a `PlaceNorm` holding the pass's future values and rows."""


def shared_loc_scale(
    context: Any, future: Any, rows: Any, eps: float = EPS
) -> tuple[Any, Any]:
    """Return each row's loc and scale, shared by the rows of its place.

    `context` is `[B, C]`, `future` the known future values `[B, H]` or
    None, and `rows` each row's place, parent and role, `[3, n]`
    (`series_bias.block_rows`), with `B` a multiple of `n` (rows repeated
    in turn, as the group attention reads them). Each place's pool is its
    daily count rows' context and its lag rows' context and future values,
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
    pooled = role != series_bias.AGGREGATE
    parts = [(x, pooled)]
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


@cache
def _norm_class() -> Any:
    from chronos.chronos_bolt import InstanceNorm

    class PlaceNorm(InstanceNorm):  # type: ignore[misc]
        """`InstanceNorm` whose computed loc and scale are a place's."""

        def forward(self, x: Any, loc_scale: Any = None) -> Any:
            if loc_scale is None:
                pending = getattr(self, _PENDING, None)
                if pending is None or pending[1] is None:
                    raise ValueError(
                        "scale = place needs each row's place: assign the "
                        "rows (series_bias.assigned) on a model with the "
                        "series bias"
                    )
                future, rows = pending
                loc_scale = shared_loc_scale(x, future, rows, self.eps)
            return super().forward(x, loc_scale)

    return PlaceNorm


_CHRONOS3: Final = "_place_scale_chronos3"
"""Attribute marking a Chronos-3 model whose `_embed` scales by place."""


def _chronos3(model: Any) -> Any | None:
    """Return the Chronos-3 model in `model`, or None if it has none."""
    try:
        from chronos.chronos3.model import Chronos3Model
    except ImportError:
        return None
    for module in model.modules():
        if isinstance(module, Chronos3Model):
            return module
    return None


def _chronos(model: Any) -> Any:
    """Return the Chronos-2 model in `model` (a PEFT model or itself)."""
    for module in model.modules():
        if hasattr(module, "instance_norm") and hasattr(module, "encode"):
            return module
    raise ValueError("no Chronos-2 model found")


def installed(model: Any) -> bool:
    """Whether a model scales its inputs by place."""
    base3 = _chronos3(model)
    if base3 is not None:
        return bool(getattr(base3, _CHRONOS3, False))
    return hasattr(_chronos(model).instance_norm, _PENDING)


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

    Raises
    ------
    ValueError
        If no rows are assigned (`series_bias.assigned`), or another
        hook is given.
    """
    import torch
    from chronos.chronos3.layers import LocScale

    from nowcastfoundation import series_bias

    state = getattr(self, series_bias.STATE, None)
    rows = None if state is None else state["rows"]
    if rows is None:
        raise ValueError(
            "scale = place needs each row's place: assign the rows "
            "(series_bias.assigned) on a model with the series bias"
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

    def shared(found: Any) -> Any:
        loc, scale = shared_loc_scale(pool, future, rows, eps)
        return LocScale(loc, scale, found.skip)

    return type(self)._embed(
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


def _encode_by_place(self: Any, *args: Any, **kwargs: Any) -> Any:
    """Chronos-2's `encode`, handing `PlaceNorm` the pass's rows.

    A method of the model (`install`), so a copy of the model calls its
    own.
    """
    from nowcastfoundation import series_bias

    state = getattr(self, series_bias.STATE, None)
    rows = None if state is None else state["rows"]
    future = kwargs.get("future_covariates")
    if future is None and len(args) > 3:
        future = args[3]
    norm = self.instance_norm
    setattr(norm, _PENDING, (future, rows))
    try:
        return type(self).encode(self, *args, **kwargs)
    finally:
        setattr(norm, _PENDING, None)


def install(model: Any) -> None:
    """Scale a model's inputs by place (module docstring)."""
    import types

    base3 = _chronos3(model)
    if base3 is not None:
        if not getattr(base3, _CHRONOS3, False):
            base3._embed = types.MethodType(_embed_by_place, base3)
            setattr(base3, _CHRONOS3, True)
        return
    base = _chronos(model)
    if hasattr(base.instance_norm, _PENDING):
        return
    old = base.instance_norm
    norm = _norm_class()(eps=old.eps, use_arcsinh=old.use_arcsinh)
    setattr(norm, _PENDING, None)
    base.instance_norm = norm
    base.encode = types.MethodType(_encode_by_place, base)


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
            "future values; aggregate rows take their place's"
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
