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
could not hold, so each layer attends a few heads at a time
(`HeadMask`, `memory.heads_at_once`), building their slices just before
and, in training, again in backward. The result is the full mask's. A
checkpoint whose biases are shared by the heads keeps one slice for them
all. The biases move attention and never block a pair. The places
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

from nowcastfoundation import memory, series_bias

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
"""The kinds of row pair with a learned bias per layer (`series_bias`)."""

RECOMPUTING: dict[str, Any] = {"all": False}
"""Whether every training step recomputes its encoder blocks in backward,
whatever its series (the trainer's `stream.recompute_every_block`)."""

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


class HeadMask:
    """The group mask with a bias per head, built a few heads at a time.

    It stands for the `(time, heads, rows, rows)` tensor `dense` returns
    in upstream's attention, which passes it on to PyTorch's scaled dot
    product attention. That call then runs over groups of heads
    (`memory.heads_at_once`), each with its own slices of the mask, and
    their outputs are joined. The heads are independent, so the result is
    the full mask's to rounding. Where they take more than one group, a
    training step recomputes each in backward, so no layer holds a large
    block's masks or scores.
    """

    def __init__(
        self,
        group: Any,
        attention_mask: Any,
        dtype: Any,
        pairs: dict[str, Any],
        bias: Any,
    ) -> None:
        self.group, self.attention_mask = group, attention_mask
        self.dtype, self.pairs, self.bias = dtype, pairs, bias
        rows, tokens = attention_mask.shape
        self.shape = (tokens, bias.shape[1], rows, rows)

    def __getitem__(self, positions: slice) -> HeadMask:
        """Return the mask at `positions` alone, as upstream's last layer."""
        seen = self.attention_mask[:, positions]
        return HeadMask(self.group, seen, self.dtype, self.pairs, self.bias)

    def dense(self) -> Any:
        """Return the whole mask, `(time, heads, rows, rows)`."""
        return self._mask(self.bias, self.dtype)

    def _mask(self, bias: Any, dtype: Any) -> Any:
        return group_mask(
            self.group, self.attention_mask, dtype, self.pairs, bias
        )

    # Upstream converts a mask not at its queries' precision. This one is
    # built at the kernel's, whatever is asked (`_attend`).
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
        """Return `attention` over the heads, a group of them at a time."""
        import torch
        from torch.utils.checkpoint import checkpoint

        tokens, heads, rows, _ = self.shape
        kind = query.device.type
        auto = torch.is_autocast_enabled(kind)
        dtype = torch.get_autocast_dtype(kind) if auto else query.dtype

        def run(q: Any, k: Any, v: Any, bias: Any) -> Any:
            mask = self._mask(bias, dtype)
            return attention(q, k, v, attn_mask=mask, **kwargs)

        step = memory.heads_at_once(rows, tokens, heads)
        out = []
        for first in range(0, heads, step):
            at = slice(first, first + step)
            part = (query[:, at], key[:, at], value[:, at], self.bias[:, at])
            if step < heads and torch.is_grad_enabled():
                # Without dropout there is no random state to keep.
                part_out = checkpoint(
                    run,
                    *part,
                    use_reentrant=False,
                    preserve_rng_state=kwargs.get("dropout_p", 0.0) > 0,
                )
            else:
                part_out = run(*part)
            out.append(part_out)
        return out[0] if len(out) == 1 else torch.cat(out, dim=1)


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
            build = HeadMask if module.per_head else group_mask
            mask = build(
                group, attention_mask, mask_dtype, pairs, module(layer)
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
