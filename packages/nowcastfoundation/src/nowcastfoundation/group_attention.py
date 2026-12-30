# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Chronos-3's group attention over a block, with learned pair biases.

Chronos-3's encoder builds one additive group mask, `(time, 1, q, k)`:
0 where a query and key row are of one group and the key is observed at
the position, else the dtype's lowest value (`Chronos3Encoder.forward`).
`install` replaces the encoder's forward, on one model only. A group is
`same_group`'s: every row of one block (upstream's `group_ids`, one per
block of a pass), so a place's count row, its lag rows and every other
place of its block read each other, and blocks packed into one pass or
step never do.

With the biases (`series_bias`), each kind of row pair gets a learned
value per layer and head added to the mask: `delays`, two
rows of one place; `up`, a child's row reading its parent's; `down`,
the other way. The mask then has a slice per head, which a large block
could not hold, so each head's biases ride in its queries and keys, as
columns for a row's place and its parent, and every head reads one mask
(`HeadMask`). The result is the full mask's, to rounding.
The biases move attention and never block a pair. The places
and parents come from the rows given by `series_bias.assigned`
(`series_bias.block_rows`). With no biases the mask is upstream's,
exactly.

The group attention's length scale (`chronos.chronos3.layers.query_logn`)
counts, at each query row and position, the observed rows of its group,
as upstream's.

Without assigned rows the encoder runs as upstream's. Above the model's
`recompute_above` series (`install`), or while `RECOMPUTING` asks, a
training step recomputes each encoder block in backward rather than
holding its activations, each block's group mask with it.
"""

from __future__ import annotations

import math
from types import MethodType
from typing import Any

from nowcastfoundation import series_bias

__all__ = [
    "HIERARCHY",
    "RECOMPUTING",
    "HeadMask",
    "group_mask",
    "hierarchy_pairs",
    "install",
    "installed",
    "recompute_above",
    "same_group",
]

HIERARCHY = series_bias.PAIRS
"""The kinds of row pair with a learned bias (`series_bias`)."""

RECOMPUTING: dict[str, Any] = {"all": False}
"""Whether every training step recomputes its encoder blocks in backward,
whatever its series (the trainer's `stream.recompute_every_block`)."""

ALIGN = 8
"""What PyTorch's memory-efficient attention needs its widths to divide by."""

_ORIGINAL = "_original_forward"
"""Attribute of the patched encoder holding its class's forward."""

_STATE = "_group_attention"
"""Attribute of an encoder with the group attention installed."""


def same_group(group_ids: Any, rows: Any = None) -> Any:
    """Return which rows are of one group, `[rows, rows]` bool.

    Two rows of one block (`group_ids`). `rows` (`series_bias.block_rows`)
    is not read: a group is the block.
    """
    del rows
    return group_ids[:, None] == group_ids[None, :]


def hierarchy_pairs(
    rows: Any, group: Any, names: tuple[str, ...]
) -> dict[str, Any]:
    """Return each pair of `names` within a group, `[rows, rows]` bool.

    As `series_bias.pair_masks`, each kept to rows of one group.

    Raises
    ------
    ValueError
        If a pair is not in `HIERARCHY`.
    """
    import torch

    unknown = set(names) - set(HIERARCHY)
    if unknown:
        raise ValueError(f"biased pairs are {HIERARCHY}: {unknown}")
    place, parent = (torch.as_tensor(r) for r in rows[:2])
    found = series_bias.pair_masks(place, parent, names)
    return {k: v.to(group.device) & group for k, v in found.items()}


def group_mask(
    group: Any,
    attention_mask: Any,
    dtype: Any,
    pairs: dict[str, Any] | None = None,
    bias: Any = None,
) -> Any:
    """Return the additive group mask, `(time, 1, rows, rows)`.

    0 for an observed key of the query's group (`same_group`), plus
    `bias[i]` (one layer's value of the `i`th of `pairs`) where the pair
    is that one, and the lowest value of `dtype` otherwise. With a bias
    per head (`bias` of `[pairs, heads]`), `(time, heads, rows, rows)`.
    """
    import torch

    low = torch.finfo(dtype).min
    observed = (attention_mask != 0).T[:, None, None, :]  # (time, 1, 1, k)
    value = torch.zeros((), dtype=dtype, device=attention_mask.device)
    for i, pair in enumerate((pairs or {}).values()):
        assert bias is not None
        b = bias[i].to(dtype)
        if b.ndim:  # one value per head: (heads, rows, rows)
            b = b[:, None, None]
        value = value + b * pair.to(dtype)
    keep = observed & group[None, None]
    # Contiguous keys, as upstream's own mask: SDPA's memory-efficient
    # kernel needs them, and otherwise runs the math kernel's full scores.
    # `low` is a number, not a host tensor, whose copy to the GPU would
    # wait for its queued work.
    out = torch.where(keep, value, low)
    return out.contiguous()


class _PlaceColumns:
    """What every layer's biased attention shares, built once a pass."""

    def __init__(self, rows: Any, group: Any) -> None:
        self.rows, self.group = rows, group
        self._columns: dict[Any, tuple[Any, Any, Any, Any]] = {}
        self._masks: dict[Any, Any] = {}

    def _one_hot(self, kept: Any, block: Any, of: Any, dtype: Any) -> Any:
        """Return each row's column of place `of`, for the places `kept`.

        `block` is each place's. Columns are numbered within a block, so
        there are as many as the most `kept` of one block. A row whose
        place is not kept, or is -1, has none.
        """
        import torch
        from torch.nn.functional import one_hot

        at = kept.cumsum(0) - 1
        first = torch.full((len(self.group),), len(kept), device=kept.device)
        first = first.scatter_reduce(0, block[kept], at[kept], "amin")
        at = torch.where(kept, at - first[block], 0)
        width = int(at.max()) + 1
        has = (of >= 0) & kept[of.clamp(min=0)]
        found = one_hot(torch.where(has, at[of.clamp(min=0)], 0), width)
        return (found * has[:, None]).to(dtype)

    def columns(self, dtype: Any) -> tuple[Any, Any, Any, Any]:
        """Return each row's place and its place's parent, one-hot, twice.

        First over the places with more than one row or with children,
        which a row can be biased towards, then over those with children
        alone, whose own rows read their children's.
        """
        import torch

        if dtype not in self._columns:
            device = self.group.device
            place, parent = (r.to(device) for r in self.rows[:2])
            n = int(place.max()) + 1
            count = torch.bincount(place, minlength=n)
            parents = torch.bincount(parent[parent >= 0], minlength=n)[:n] > 0
            parents &= count > 0
            block = self.group.to(torch.uint8).argmax(1)  # its first row
            block = torch.zeros_like(count).scatter(0, place, block)
            read = (count > 1) | parents
            self._columns[dtype] = (
                self._one_hot(read, block, place, dtype),
                self._one_hot(read, block, parent, dtype),
                self._one_hot(parents, block, place, dtype),
                self._one_hot(parents, block, parent, dtype),
            )
        return self._columns[dtype]

    def mask(self, attention_mask: Any) -> Any:
        """Return which keys a row reads, `(time, 1, rows, rows + 1)`.

        The observed keys of its group but its own, then its own, as the
        last key. A row that reads none reads its own.
        """
        import torch

        tokens = attention_mask.shape[1]
        if tokens not in self._masks:
            seen = (attention_mask != 0).T
            n = self.group.shape[0]
            me = torch.eye(n, dtype=torch.bool, device=self.group.device)
            others = (self.group & ~me)[None] & seen[:, None, :]
            own = seen[:, :, None] | ~others.any(-1, keepdim=True)
            self._masks[tokens] = torch.cat([others, own], -1)[:, None]
        return self._masks[tokens]


class HeadMask:
    """The group mask with a bias per head, carried in the queries and keys.

    It stands for the `(time, heads, rows, rows)` tensor `dense` returns
    in upstream's attention, which passes it on to PyTorch's scaled dot
    product attention. There each key gains columns set at the row's place
    and columns set at its parent, for the places of its block a bias can
    reach (`_PlaceColumns.columns`). Each query holds the head's biases in
    the same columns, so their product adds each pair's bias to its score
    and every head reads one mask of the keys it may see
    (`_PlaceColumns.mask`).

    A row takes no bias from itself, which the columns would give it.
    Its own key is masked and stands instead as a last key, whose score
    is the row's own without a bias.
    """

    def __init__(
        self,
        shared: _PlaceColumns,
        attention_mask: Any,
        dtype: Any,
        pairs: dict[str, Any],
        bias: Any,
    ) -> None:
        self.shared, self.attention_mask = shared, attention_mask
        self.dtype, self.pairs, self.bias = dtype, pairs, bias
        rows, tokens = attention_mask.shape
        self.shape = (tokens, bias.shape[1], rows, rows)

    def __getitem__(self, positions: slice) -> HeadMask:
        """Return the mask at `positions` alone, as upstream's last layer."""
        seen = self.attention_mask[:, positions]
        shared = _PlaceColumns(self.shared.rows, self.shared.group)
        return HeadMask(shared, seen, self.dtype, self.pairs, self.bias)

    def dense(self) -> Any:
        """Return the whole mask, `(time, heads, rows, rows)`."""
        return group_mask(
            self.shared.group,
            self.attention_mask,
            self.dtype,
            self.pairs,
            self.bias,
        )

    # Upstream converts a mask not at its queries' precision. This one
    # holds no values to convert (`_attend`).
    def float(self) -> HeadMask:
        """Return the mask itself."""
        return self

    def clamp_min(self, _low: Any) -> HeadMask:
        """Return the mask itself."""
        return self

    def to(self, _dtype: Any) -> HeadMask:
        """Return the mask itself."""
        return self

    @classmethod
    def __torch_function__(  # noqa: D105
        cls, func: Any, types: Any, args: Any = (), kwargs: Any = None
    ) -> Any:
        import torch

        kwargs = dict(kwargs or {})
        mask = kwargs.pop("attn_mask", None)
        attention = torch.nn.functional.scaled_dot_product_attention
        if func is not attention or not isinstance(mask, cls):
            return NotImplemented
        return mask._attend(func, *args, **kwargs)

    def _attend(
        self, attention: Any, query: Any, key: Any, value: Any, **kwargs: Any
    ) -> Any:
        """Return `attention` with each head's biases in its queries."""
        import torch

        tokens, heads, rows, width = query.shape
        place, parent, of, under = self.shared.columns(query.dtype)
        scale = kwargs.pop("scale", None)
        scale = width**-0.5 if scale is None else scale
        bias = {
            name: self.bias[i].to(query.dtype)[:, None, None] / scale
            for i, name in enumerate(self.pairs)
        }
        none = query.new_zeros(heads, 1, 1)
        at_place = bias.get("delays", none) * place
        at_place = at_place + bias.get("up", none) * parent
        ask = torch.cat([at_place, bias.get("down", none) * of], -1)
        # A last column, 0 in every key but the last, holds the row's own
        # score. The kernels need widths that divide by `ALIGN`.
        fill = -(width + ask.shape[-1] + 1) % ALIGN
        own = (query.float() * key.float()).sum(-1, keepdim=True)
        each = (tokens, heads, rows)
        query = torch.cat(
            [
                query,
                ask.expand(tokens, -1, -1, -1),
                query.new_zeros(*each, fill),
                own.to(query.dtype),
            ],
            -1,
        )
        key = torch.cat(
            [
                key,
                torch.cat([place, under], -1).expand(*each, -1),
                key.new_zeros(*each, fill + 1),
            ],
            -1,
        )
        last = key.new_zeros(tokens, heads, 1, key.shape[-1])
        last[..., -1] = 1
        # The values' last column reads the last key's share, which takes
        # the row's own values.
        wide = value.shape[-1]
        more = -(wide + 1) % ALIGN + 1
        read = value.new_zeros(tokens, heads, 1, wide + more)
        read[..., -1] = 1
        value_of = torch.cat([value, value.new_zeros(*each, more)], -1)
        out = attention(
            query,
            torch.cat([key, last], 2),
            torch.cat([value_of, read], 2),
            attn_mask=self.shared.mask(self.attention_mask),
            scale=scale,
            **kwargs,
        )
        return out[..., :wide] + out[..., -1:] * value


def _query_logn(
    group: Any,
    attention_mask: Any,
    uncounted: int,
    time_ref: float,
    group_ref: float,
) -> tuple[Any, Any]:
    """`query_logn`, the group's `n` the observed rows of `group`."""
    import torch

    keep = (attention_mask > 0).float()

    def logn(n: Any, ref: float) -> Any:
        return 1 + torch.log(n.clamp(min=1) / ref) / math.log(ref)

    kind = keep.device.type if keep.device.type != "mps" else "cpu"
    with torch.autocast(device_type=kind, enabled=False):
        width = keep.shape[-1] - uncounted
        time = logn(keep[:, :width].sum(-1, keepdim=True), time_ref)
        time = time.expand_as(keep)
        group_n = logn(group.float() @ keep, group_ref)
    return time, group_n


def _attention_dtype(encoder: Any, hidden: Any) -> Any:
    """Return the dtype the group attention's queries take.

    Autocast's, else the attention weights'. A mask built in it is the one
    SDPA reads, where upstream would cast a full copy of it in every layer.
    """
    import torch
    from chronos.chronos3.layers import GroupSelfAttention

    kind = hidden.device.type
    if torch.is_autocast_enabled(kind):
        return torch.get_autocast_dtype(kind)
    for module in encoder.modules():
        if isinstance(module, GroupSelfAttention):
            return module.self_attention.q.weight.dtype
    return hidden.dtype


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
    """`Chronos3Encoder.forward` with the hierarchy bias (`group_mask`)."""
    import torch
    from torch.utils.checkpoint import checkpoint

    state = getattr(self, _STATE)
    owner = state["owner"]
    base = series_bias._base(owner)
    rows = None if base is None else getattr(base, series_bias.STATE)["rows"]
    if rows is None or singleton_groups:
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
    group = same_group(group_ids, rows)
    pairs = hierarchy_pairs(rows.cpu(), group, names) if names else {}
    dtype = inputs_embeds.dtype
    low = torch.finfo(dtype).min
    time_mask = ((1.0 - attention_mask.to(dtype)) * low)[:, None, None, :]
    mask_dtype = _attention_dtype(self, inputs_embeds)
    shared = None if names else group_mask(group, attention_mask, mask_dtype)
    columns = _PlaceColumns(rows, group)
    config = self.config
    time_logn, group_logn = _query_logn(
        group,
        attention_mask,
        num_output_patches,
        config.logn_ref_time,
        config.logn_ref_group,
    )
    above = state["recompute_above"]
    recompute = (
        self.training
        and torch.is_grad_enabled()
        and (RECOMPUTING["all"] or (above is not None and n > above))
    )

    def run(hidden: Any, layer: int, block: Any, last: bool) -> Any:
        mask = shared
        if mask is None:
            assert module is not None
            bias = module(layer)
            build = HeadMask if bias.ndim == 2 else group_mask
            of = columns if bias.ndim == 2 else group
            mask = build(of, attention_mask, mask_dtype, pairs, bias)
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


def install(model: Any, recompute_above: int | None = None) -> None:
    """Run a model's group attention with the pair biases.

    On this model's encoder only, so another Chronos-3 model in the
    process runs as upstream's. Above `recompute_above` series a
    training step recomputes each encoder block in backward (None:
    never). The model takes each batch's rows from
    `series_bias.assigned`, so it gets an empty series bias (no pairs)
    if it has none.
    """
    encoder = model.encoder
    # A dict, so the model is not registered as its own submodule.
    setattr(
        encoder, _STATE, {"owner": model, "recompute_above": recompute_above}
    )
    if not hasattr(encoder, _ORIGINAL):
        setattr(encoder, _ORIGINAL, type(encoder).forward.__get__(encoder))
    encoder.forward = MethodType(_encoder_forward, encoder)
    if not series_bias.has_bias(model):
        series_bias.attach(model, ())


def installed(model: Any) -> bool:
    """Return whether a model's group attention is installed."""
    return any(hasattr(m, _STATE) for m in model.modules())


def recompute_above(model: Any, above: int | None) -> None:
    """Set the series above which a training step recomputes its blocks."""
    for module in model.modules():
        state = getattr(module, _STATE, None)
        if isinstance(state, dict):
            state["recompute_above"] = above
            return
    raise ValueError("the model has no group attention installed")
