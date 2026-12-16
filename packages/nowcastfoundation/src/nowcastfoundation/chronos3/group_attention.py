# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Chronos-3's group attention with its mask computed as it is used.

Chronos-3's encoder builds one additive group mask, `(time, 1, q, k)`
over the series of a forward pass (`Chronos3Encoder.forward`), and the
group length scale from a `[series, series]` matrix of the rows' groups
(`chronos.chronos3.layers.query_logn`). Both grow with the square of the
series. `install` replaces, on one model's modules, the encoder's
forward, each block's and each group attention's: the encoder keeps
each series' group and each position's observed series (a
`nowcastfoundation.group_attention.GroupMask`), counts each group's
observed series per position by group (`group_logn`), and each group
attention computes its queries, keys and values as Chronos-3's `MHA`
does (QK-norm, the length scale and the series phase's rotation), then
attends through Chronos-2's chunked or FlexAttention kernels
(`nowcastfoundation.group_attention`), which add the series bias where
the model has it (`nowcastfoundation.chronos3.series_bias`). The maths
is Chronos-3's, so the outputs match the dense mask's to floating point
rounding; the fused GPU kernel Chronos-3 uses for its queries and keys
at inference is not used.

Above `Settings.recompute_above` series, a training step recomputes
each encoder block in backward rather than holding its activations.
"""

from __future__ import annotations

import dataclasses
import math
from types import MethodType
from typing import Any

from nowcastfoundation import group_attention as ga

__all__ = ["RECOMPUTING", "group_logn", "install", "installed"]

RECOMPUTING: dict[str, Any] = {"all": False, "above": None}
"""Steps whose encoder blocks recompute in backward, beside
`Settings.recompute_above`: every step while `all`, and steps of more
series than `above` (the trainer's `stream.recompute_every_block` and
threshold)."""

_ORIGINAL = "_chronos3_original_forward"
"""Attribute of each patched module holding its class's forward."""


def group_logn(group_ids: Any, keep: Any, ref: float) -> Any:
    """Return the group attention's length scale at each row and position.

    `log(n) / log(ref)` as Chronos-3 gives it, `n` the series of the
    row's group observed at the position (at least 1), from each group's
    count (`index_add_`) rather than a `[series, series]` product. The
    counts are sums of ones, so they are exact either way.
    """
    import torch

    _, inverse = torch.unique(group_ids, return_inverse=True)
    counts = torch.zeros(
        int(inverse.max()) + 1 if inverse.numel() else 0,
        keep.shape[-1],
        dtype=keep.dtype,
        device=keep.device,
    )
    counts.index_add_(0, inverse, keep)
    n = counts[inverse]
    return 1 + torch.log(n.clamp(min=1) / ref) / math.log(ref)


def _query_logn(
    group_ids: Any,
    attention_mask: Any,
    uncounted: int,
    time_ref: float,
    group_ref: float,
) -> tuple[Any, Any]:
    """Chronos-3's `query_logn`, with the group part from `group_logn`."""
    import torch

    keep = (attention_mask > 0).float()

    def logn(n: Any, ref: float) -> Any:
        return 1 + torch.log(n.clamp(min=1) / ref) / math.log(ref)

    kind = keep.device.type if keep.device.type != "mps" else "cpu"
    with torch.autocast(device_type=kind, enabled=False):
        width = keep.shape[-1] - uncounted
        time = logn(keep[:, :width].sum(-1, keepdim=True), time_ref)
        time = time.expand_as(keep)
        group = group_logn(group_ids, keep, group_ref)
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
    """`Chronos3Encoder.forward` with a `GroupMask` for the dense mask."""
    import torch
    from torch.utils.checkpoint import checkpoint

    if singleton_groups:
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
    state = getattr(self, ga._STATE)
    settings: ga.Settings = state["settings"]
    dtype = inputs_embeds.dtype
    low = torch.finfo(dtype).min
    time_mask = ((1.0 - attention_mask.to(dtype)) * low)[:, None, None, :]
    grad = torch.is_grad_enabled()
    rows = int(inputs_embeds.shape[0])
    above = settings.recompute_above
    recompute = (
        self.training
        and grad
        and (
            RECOMPUTING["all"]
            or (above is not None and rows > above)
            or (
                RECOMPUTING["above"] is not None and rows > RECOMPUTING["above"]
            )
        )
    )
    # The dense mask's dtype: the attention mask's, as Chronos-3 builds it.
    mask_dtype = (
        attention_mask.dtype
        if torch.is_floating_point(attention_mask)
        else dtype
    )
    mask = ga.GroupMask(
        groups=group_ids,
        valid=(attention_mask != 0).T.contiguous(),
        dtype=mask_dtype,
        owner=state["owner"],
        settings=settings,
        elements=ga.chunk_elements(group_ids.device, settings, grad),
        blocks_recomputed=recompute,
    )
    config = self.config
    time_logn, group_logn_ = _query_logn(
        group_ids,
        attention_mask,
        num_output_patches,
        config.logn_ref_time,
        config.logn_ref_group,
    )
    hidden = self.dropout(inputs_embeds)
    for i, block in enumerate(self.block):
        last = i == len(self.block) - 1
        kwargs = {
            "position_ids": position_ids,
            "attention_mask": time_mask,
            "group_time_mask": mask,
            "time_query_logn": time_logn,
            "group_query_logn": group_logn_,
            "context_mask": context_mask,
            "offset": offset,
            "num_output_positions": num_output_positions if last else None,
            "angles_from_input": last,
        }
        if recompute:
            hidden = checkpoint(
                lambda h, b=block, k=kwargs: b(h, **k),
                hidden,
                use_reentrant=False,
            )
        else:
            hidden = block(hidden, **kwargs)
    return self.dropout(self.final_layer_norm(hidden))


def _block_forward(self: Any, hidden_states: Any, **kwargs: Any) -> Any:
    """`Chronos3EncoderBlock.forward`, its last positions cut from a mask."""
    mask = kwargs.get("group_time_mask")
    n = kwargs.get("num_output_positions")
    if isinstance(mask, ga.GroupMask) and n is not None:
        # The block slices a dense mask's positions itself; a GroupMask's
        # are its observed series by position.
        kwargs["group_time_mask"] = _LastPositions(
            dataclasses.replace(mask, valid=mask.valid[-n:])
        )
    return getattr(self, _ORIGINAL)(hidden_states, **kwargs)


class _LastPositions:
    """A `GroupMask` already cut to the last positions.

    `Chronos3EncoderBlock.forward` slices its group mask's leading axis
    to the last positions; this gives the mask back unchanged, as it is
    cut already.
    """

    def __init__(self, mask: ga.GroupMask) -> None:
        self.mask = mask

    def __getitem__(self, _: Any) -> ga.GroupMask:
        return self.mask


def _turned(
    query: Any, key: Any, rotation: tuple[Any, Any, int]
) -> tuple[Any, Any]:
    """Return queries and keys turned by the series phase, as `MHA` does."""
    import torch
    from chronos.chronos3.layers import turn

    cos, sin, unturned = rotation
    cos, sin = cos.to(query.dtype), sin.to(query.dtype)
    turned_query, turned_key = turn(query, cos, sin), turn(key, cos, sin)
    if unturned:
        positions = torch.arange(key.shape[0], device=key.device) >= unturned
        positions = positions[:, None, None, None]
        turned_query = torch.where(positions, turned_query, query)
        turned_key = torch.where(positions, turned_key, key)
    return turned_query, turned_key


def _sdpa_run(
    attention: Any, query: Any, key: Any, value: Any, mask: Any
) -> tuple[Any]:
    """Return Chronos-3's attention call on one chunk, with its mask.

    As `MHA.forward` calls it: the mask cast to the queries' dtype,
    dropout while training and no `1 / sqrt(d_kv)` scale.
    """
    import torch

    if mask.dtype != query.dtype:
        low = torch.finfo(query.dtype).min
        mask = mask.float().clamp_min(low).to(query.dtype)
    out = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        dropout_p=attention.dropout if attention.training else 0.0,
        scale=1.0,
    )
    return (out,)


def _group_forward(
    self: Any,
    hidden_states: Any,
    attention_mask: Any,
    query_logn: Any,
    series_angles: Any,
    unturned_positions: int = 0,
) -> Any:
    """`GroupSelfAttention.forward` from a `GroupMask`."""
    if isinstance(attention_mask, _LastPositions):
        attention_mask = attention_mask.mask
    if not isinstance(attention_mask, ga.GroupMask):
        return getattr(self, _ORIGINAL)(
            hidden_states,
            attention_mask,
            query_logn,
            series_angles,
            unturned_positions,
        )
    from einops import rearrange

    attention = self.self_attention
    hidden = rearrange(hidden_states, "batch time d -> time batch d")
    x = self.layer_norm(hidden)

    def heads(t: Any) -> Any:
        return t.unflatten(-1, (attention.n_heads, attention.kv_proj_dim))

    query = heads(attention.q(x))
    key = heads(attention.k(x))
    value = heads(attention.v(x))
    query = attention.q_norm(query)
    key = attention.k_norm(key)
    factor = query_logn.transpose(0, 1)[..., None] * attention.logn_gain
    query = query * factor[..., None].to(query.dtype)
    query, key = _turned(query, key, (*series_angles, unturned_positions))
    # (time, heads, series, d_kv), as Chronos-2's group attention.
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))
    out = ga._attend(attention, _sdpa_run, query, key, value, attention_mask)
    out = attention.o(out.transpose(1, 2).flatten(-2))
    hidden = hidden + self.dropout(out)
    return rearrange(hidden, "time batch d -> batch time d")


def _replace_forward(module: Any, forward: Any) -> None:
    if not hasattr(module, _ORIGINAL):
        setattr(module, _ORIGINAL, type(module).forward.__get__(module))
    module.forward = MethodType(forward, module)


def install(model: Any, settings: ga.Settings | None = None) -> None:
    """Run a Chronos-3 model's group attention from a `GroupMask`.

    On this model's modules only, so another Chronos-3 model in the
    process runs as Chronos-3 does. `settings` (by default
    `Settings.from_env`) replace any installed before. The outputs are
    the dense mask's to floating point rounding.
    """
    from chronos.chronos3.layers import GroupSelfAttention

    settings = settings or ga.Settings.from_env()
    encoder = model.encoder
    # A dict, so the model is not registered as its own submodule.
    setattr(encoder, ga._STATE, {"owner": model, "settings": settings})
    _replace_forward(encoder, _encoder_forward)
    for layer, block in enumerate(encoder.block):
        _replace_forward(block, _block_forward)
        group = block.layer[1]
        if not isinstance(group, GroupSelfAttention):
            raise TypeError(f"block {layer}'s second layer is {type(group)}")
        _replace_forward(group, _group_forward)
        setattr(group.self_attention, ga._LAYER, layer)


def installed(model: Any) -> ga.Settings | None:
    """Return a model's group attention settings, None if not installed."""
    return ga.installed(model)
