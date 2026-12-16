# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Chronos-3's group attention over places, with the hierarchy in its mask.

Chronos-3's encoder builds one additive group mask, `(time, 1, q, k)`:
0 where a query and key row are of one group and the key is observed at
the position, else the dtype's lowest value (`Chronos3Encoder.forward`).
`install` replaces the encoder's forward, on one model only, so that a
group is a place: its count row and its lag rows, which the pipeline
passes as covariates of the same item. The places come from the rows
given by `series_bias.assigned` (`series_bias.block_rows`).

A parent and child place's rows, either way round, are kept apart by
upstream's mask. With the hierarchy bias (`chronos3.series_bias`), such
a pair instead gets a learned value per layer, `up` from a child to its
parent and `down` from a parent to its child, so a zone and its
province read each other. Every other pair across places is blocked.
The mask is upstream's dense tensor and the attention upstream's own;
only its values change. With no hierarchy pairs it is upstream's mask
with one group per place, exactly.

The group attention's length scale (`chronos.chronos3.layers.query_logn`)
counts, at each query row and position, the observed keys it can read:
its place's rows, and with the hierarchy its parent's and children's.
Upstream's `MHA` takes `n` as the keys a query reads, which for
upstream's groups is the observed rows of the query's group.

Without assigned rows the encoder runs as upstream's. Above
`Settings.recompute_above` series, or while `RECOMPUTING` asks, a
training step recomputes each encoder block in backward rather than
holding its activations.
"""

from __future__ import annotations

import math
from types import MethodType
from typing import Any

from nowcastfoundation import group_attention as ga
from nowcastfoundation import series_bias

__all__ = [
    "HIERARCHY",
    "RECOMPUTING",
    "group_mask",
    "install",
    "installed",
    "reach",
]

HIERARCHY = ("up", "down")
"""The pairs across places the mask can open, each a learned value per
layer (`chronos3.series_bias`)."""

RECOMPUTING: dict[str, Any] = {"all": False, "above": None}
"""Steps whose encoder blocks recompute in backward, beside
`Settings.recompute_above`: every step while `all`, and steps of more
series than `above` (the trainer's `stream.recompute_every_block` and
threshold)."""

_ORIGINAL = "_chronos3_original_forward"
"""Attribute of the patched encoder holding its class's forward."""


def reach(rows: Any, pairs: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return the row pairs a query may read, `[rows, rows]` bool, by kind.

    `own`, two rows of one place (a row and itself included), and each
    of `pairs` in `HIERARCHY` (`series_bias.pair_masks`): `up`, a
    child's row (query) and its parent's (key); `down`, the other way.

    Raises
    ------
    ValueError
        If a pair is not in `HIERARCHY`.
    """
    import torch

    unknown = set(pairs) - set(HIERARCHY)
    if unknown:
        raise ValueError(f"pairs across places are {HIERARCHY}: {unknown}")
    place, parent, role = (torch.as_tensor(r) for r in rows)
    out = {"own": place[:, None] == place[None, :]}
    if pairs:
        out.update(series_bias.pair_masks(place, parent, role, pairs))
    return out


def group_mask(
    pairs: dict[str, Any],
    attention_mask: Any,
    dtype: Any,
    bias: Any = None,
    names: tuple[str, ...] = (),
) -> Any:
    """Return the additive group mask, `(time, 1, rows, rows)`.

    0 for an observed key of the query's place, `bias[i]` (one layer's
    value of `names[i]`) for an observed key of a pair `names[i]`, and
    the lowest value of `dtype` otherwise. `pairs` is `reach`'s.
    """
    import torch

    low = torch.finfo(dtype).min
    observed = (attention_mask != 0).T[:, None, None, :]  # (time, 1, 1, k)
    value = torch.zeros((), dtype=dtype, device=attention_mask.device)
    allowed = pairs["own"]
    if names:
        assert bias is not None
        extra = sum(
            bias[i].to(dtype) * pairs[name].to(dtype)
            for i, name in enumerate(names)
        )
        value = value + extra
        for name in names:
            allowed = allowed | pairs[name]
    keep = observed & allowed[None, None]
    return torch.where(keep, value, torch.full((), low, dtype=dtype))


def _query_logn(
    pairs: dict[str, Any],
    names: tuple[str, ...],
    attention_mask: Any,
    uncounted: int,
    time_ref: float,
    group_ref: float,
) -> tuple[Any, Any]:
    """`query_logn`, the group's `n` counting every key a query reads."""
    import torch

    keep = (attention_mask > 0).float()

    def logn(n: Any, ref: float) -> Any:
        return 1 + torch.log(n.clamp(min=1) / ref) / math.log(ref)

    kind = keep.device.type if keep.device.type != "mps" else "cpu"
    with torch.autocast(device_type=kind, enabled=False):
        width = keep.shape[-1] - uncounted
        time = logn(keep[:, :width].sum(-1, keepdim=True), time_ref)
        time = time.expand_as(keep)
        allowed = pairs["own"]
        for name in names:
            allowed = allowed | pairs[name]
        group = logn(allowed.float() @ keep, group_ref)
    return time, group


def _encoder_forward(
    self: Any,
    inputs_embeds: Any,
    *,
    attention_mask: Any,
    group_ids: Any,
    position_ids: Any,
    context_mask: Any,
    num_output_patches: int,
    offset: int = 0,
    num_output_positions: int | None = None,
    singleton_groups: bool = False,
) -> Any:
    """`Chronos3Encoder.forward` with a group per place (`group_mask`)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    state = getattr(self, ga._STATE)
    owner = state["owner"]
    base = series_bias._base(owner)
    rows = None if base is None else getattr(base, series_bias.STATE)["rows"]
    if rows is None:
        return getattr(self, _ORIGINAL)(
            inputs_embeds,
            attention_mask=attention_mask,
            group_ids=group_ids,
            position_ids=position_ids,
            context_mask=context_mask,
            num_output_patches=num_output_patches,
            offset=offset,
            num_output_positions=num_output_positions,
            singleton_groups=singleton_groups,
        )
    n = int(inputs_embeds.shape[0])
    if rows.shape[1] != n:
        raise ValueError(f"{rows.shape[1]} rows assigned for {n} series")
    module = getattr(base, series_bias.BIAS_MODULE, None)
    names = tuple(module.pairs) if module is not None else ()
    pairs = {
        k: v.to(inputs_embeds.device)
        for k, v in reach(rows.cpu(), names).items()
    }
    settings: ga.Settings = state["settings"]
    dtype = inputs_embeds.dtype
    low = torch.finfo(dtype).min
    time_mask = ((1.0 - attention_mask.to(dtype)) * low)[:, None, None, :]
    mask_dtype = (
        attention_mask.dtype
        if torch.is_floating_point(attention_mask)
        else dtype
    )
    shared = None if names else group_mask(pairs, attention_mask, mask_dtype)
    config = self.config
    time_logn, group_logn = _query_logn(
        pairs,
        names,
        attention_mask,
        num_output_patches,
        config.logn_ref_time,
        config.logn_ref_group,
    )
    above = settings.recompute_above
    recompute = (
        self.training
        and torch.is_grad_enabled()
        and (
            RECOMPUTING["all"]
            or (above is not None and n > above)
            or (RECOMPUTING["above"] is not None and n > RECOMPUTING["above"])
        )
    )

    def run(hidden: Any, layer: int, block: Any, last: bool) -> Any:
        mask = shared
        if mask is None:
            assert module is not None
            mask = group_mask(
                pairs, attention_mask, mask_dtype, module(layer)[:, 0], names
            )
        return block(
            hidden,
            position_ids=position_ids,
            attention_mask=time_mask,
            group_time_mask=mask,
            time_query_logn=time_logn,
            group_query_logn=group_logn,
            context_mask=context_mask,
            offset=offset,
            num_output_positions=num_output_positions if last else None,
            angles_from_input=last,
        )

    hidden = self.dropout(inputs_embeds)
    for i, block in enumerate(self.block):
        last = i == len(self.block) - 1
        if recompute:
            hidden = checkpoint(
                run, hidden, i, block, last, use_reentrant=False
            )
        else:
            hidden = run(hidden, i, block, last)
    return self.dropout(self.final_layer_norm(hidden))


def install(model: Any, settings: ga.Settings | None = None) -> None:
    """Run a Chronos-3 model's group attention over places.

    On this model's encoder only, so another Chronos-3 model in the
    process runs as Chronos-3 does. `settings` (by default
    `Settings.from_env`) give the recompute threshold. The model takes
    each batch's rows from `series_bias.assigned`, so it gets an empty
    series bias (no pairs) if it has none (`chronos3.series_bias`).
    """
    from nowcastfoundation.chronos3 import series_bias as bias3

    settings = settings or ga.Settings.from_env()
    encoder = model.encoder
    # A dict, so the model is not registered as its own submodule.
    setattr(encoder, ga._STATE, {"owner": model, "settings": settings})
    if not hasattr(encoder, _ORIGINAL):
        setattr(encoder, _ORIGINAL, type(encoder).forward.__get__(encoder))
    encoder.forward = MethodType(_encoder_forward, encoder)
    if not series_bias.has_bias(model):
        bias3.attach(model, ())


def installed(model: Any) -> ga.Settings | None:
    """Return a model's group attention settings, None if not installed."""
    return ga.installed(model)
