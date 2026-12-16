# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Chronos-2's group attention with its mask computed as it is used.

Chronos-2's encoder builds one additive group mask, `(time, 1, q, k)`
over the series of a forward pass
(`Chronos2Encoder._construct_and_invert_group_time_mask`): zero where
key series `k` is in query series `q`'s group and observed at that time
step, the dtype's most negative value elsewhere. Its size grows with the
square of the series. `install` keeps instead each series' group and
each time step's observed series (`GroupMask`), and each layer's group
attention computes the mask, plus the series bias of the rows' roles
where the model has it (`nowcastfoundation.series_bias`), from those
tables as it needs them. The maths is Chronos-2's: the same scores,
mask values and bias, so the outputs match the dense mask's to floating
point rounding.

Two kernels compute it (`KERNELS`):

- `flex`: PyTorch's FlexAttention, compiled with Triton. The mask and
  bias are evaluated inside the kernel for each score (`score_mod`),
  blocks of series in different groups are skipped (`block_mask`), and
  the bias's gradient is accumulated there too, so memory grows only
  linearly with the series. FlexAttention has no attention dropout, so
  it runs where dropout is off and no gradients are needed: forecasting
  and validation-loss scoring.
- `sdpa`: PyTorch's scaled dot-product attention over chunks of query
  series and time steps, each chunk's mask built just before its call.
  A chunk is at most `chunk_elements` mask elements, sized to the
  device's free memory, so peak memory grows linearly with the series.
  Each chunk of query series builds its bias once for all its time
  steps, and while training it is recomputed in backward rather than
  held. Without gradients, steps that observe the same series share
  one mask and one call (`step_runs`).

`auto` (the default) takes `flex` where the device can run it (a CUDA
GPU with Triton, of compute capability `FLEX_CAPABILITY` or above) and
the call needs neither attention dropout nor gradients, and `sdpa`
elsewhere, found at run time, never from the device's name. A device
whose FlexAttention fails to compile falls back to `sdpa` for the rest
of the process. The `GROUP_ATTENTION`,
`GROUP_ATTENTION_CHUNK` and `GROUP_ATTENTION_MARGIN` environment
variables, or the trainer's settings, override the kernel, the chunk
size and the memory margin (`Settings`).

Above `Settings.recompute_above` series, a training step recomputes
each group attention layer in backward rather than holding its
activations, the rest of the encoder block kept.

A forecast pass too large to run whole runs each encoder layer's
per-series steps (time attention, feed-forward and their layer norms) a
chunk of series at a time (`series_chunk`), as transformers'
`apply_chunking_to_forward` does for its feed-forward: each series'
steps see only that series, so the outputs are the same. The chunk
comes from the memory model (`memory.series_chunk`) or
`Settings.series_chunk`; a pass that fits runs whole.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import Any, Final

__all__ = [
    "KERNELS",
    "GroupMask",
    "Settings",
    "chunk_elements",
    "chunk_mask",
    "flex_available",
    "flex_preferred",
    "install",
    "installed",
    "kernel_for",
    "kernel_mask",
    "query_bias",
    "series_chunk",
    "step_runs",
]

log = logging.getLogger(__name__)

KERNELS: Final = ("auto", "flex", "sdpa")
"""Group attention kernels: `auto` picks one at run time."""

KERNEL_ENV: Final = "GROUP_ATTENTION"
"""The environment variable of `Settings.kernel`."""

CHUNK_ENV: Final = "GROUP_ATTENTION_CHUNK"
"""The environment variable of `Settings.chunk`."""

MARGIN_ENV: Final = "GROUP_ATTENTION_MARGIN"
"""The environment variable of `Settings.margin`."""

SERIES_CHUNK_ENV: Final = "GROUP_ATTENTION_SERIES_CHUNK"
"""The environment variable of `Settings.series_chunk`."""

MEMORY_MARGIN: Final = 0.1
"""Share of the device's total memory a chunk leaves unused."""

CHUNK_SHARE: Final = 0.25
"""Share of the free memory, after the margin, one `sdpa` chunk takes
without gradients (`memory.CHUNK_SHARE`)."""

GRAD_SHARE: Final = 0.05
"""Share of the free memory, after the margin, one `sdpa` chunk takes
when the pass needs gradients: the free memory is read before the pass's
activations and its backward take theirs."""

ELEMENT_BYTES: Final = 24
"""Bytes one `sdpa` chunk element is taken to cost: its mask value, its
bias and its masked bias in the mask's dtype, their copies at the
kernel's precision and the kernel's scores."""

CPU_ELEMENTS: Final = 2**24
"""Mask elements of an `sdpa` chunk off CUDA (64 MB in fp32)."""

FEWEST_ELEMENTS: Final = 2**20
"""Fewest mask elements of an `sdpa` chunk sized from free memory."""

FLEX_BLOCK: Final = 128
"""Series in one of FlexAttention's blocks."""

FLEX_HEAD: Final = 16
"""Smallest head dimension FlexAttention compiles for."""

MASK_ALIGN: Final = 16
"""Elements each row of an `sdpa` chunk's mask is aligned to
(`kernel_mask`), so PyTorch's memory-efficient attention takes it as it
is rather than copying it into an aligned one."""

FLEX_CAPABILITY: Final = (8, 0)
"""Lowest CUDA compute capability `auto` takes FlexAttention on."""

_STATE: Final = "_group_attention"
"""Attribute of an encoder with the group attention installed."""

_LAYER: Final = "_group_layer"
"""Attribute of each group attention's `MHA`: its layer."""

_FLEX: dict[str, Any] = {"failed": None, "compiled": None}
"""FlexAttention's compiled kernel, and why it failed if it did."""


@dataclass(frozen=True)
class Settings:
    """How the group attention runs; none of it changes the outputs.

    `kernel` is one of `KERNELS`. `chunk` is an `sdpa` chunk's mask
    elements, or None to size it from the device (`chunk_elements`).
    `margin` is the share of the device's memory a chunk leaves unused.
    Above `recompute_above` series a training step recomputes the group
    attention layers in backward (None: never). `series_chunk` is the
    series a forecast's per-series layers take at a time, or None to
    size it from the device (`series_chunk`).
    """

    kernel: str = "auto"
    chunk: int | None = None
    margin: float = MEMORY_MARGIN
    recompute_above: int | None = None
    series_chunk: int | None = None

    def __post_init__(self) -> None:  # noqa: D105
        if self.kernel not in KERNELS:
            raise ValueError(
                f"group attention kernel {self.kernel!r} is not one of "
                f"{KERNELS}"
            )

    @classmethod
    def from_env(cls, **overrides: Any) -> Settings:
        """Return the settings the environment variables give.

        `GROUP_ATTENTION`, `GROUP_ATTENTION_CHUNK` and
        `GROUP_ATTENTION_MARGIN`; each unset one keeps its default, and
        `overrides` (not None) win over both.
        """
        env: dict[str, Any] = {}
        if os.environ.get(KERNEL_ENV):
            env["kernel"] = os.environ[KERNEL_ENV]
        if os.environ.get(CHUNK_ENV):
            env["chunk"] = int(os.environ[CHUNK_ENV])
        if os.environ.get(MARGIN_ENV):
            env["margin"] = float(os.environ[MARGIN_ENV])
        if os.environ.get(SERIES_CHUNK_ENV):
            env["series_chunk"] = int(os.environ[SERIES_CHUNK_ENV])
        env.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**env)


@dataclass
class GroupMask:
    """What the dense group mask is computed from, for one forward pass.

    `groups` is each series' group, `[series]`; `valid` whether each
    series is observed at each time step, `[time, series]`; `dtype` the
    dense mask's dtype, whose most negative value masks a pair. `owner`
    is the Chronos-2 model, which holds the series bias if it has one,
    and `elements` the most mask elements of an `sdpa` chunk.
    `series_chunk` is the series a forecast's per-series layers take at a
    time, None for all at once. `blocks_recomputed` is whether the pass's
    encoder blocks are recomputed whole in backward, when its group
    attention is not recomputed again on its own.
    """

    groups: Any
    valid: Any
    dtype: Any
    owner: Any
    settings: Settings
    elements: int
    series_chunk: int | None = None
    blocks_recomputed: bool = False


def chunk_elements(device: Any, settings: Settings, grad: bool = False) -> int:
    """Return an `sdpa` chunk's most mask elements on `device`.

    `settings.chunk` if set; off CUDA `CPU_ELEMENTS`; on CUDA a share of
    the free memory (with what PyTorch caches but does not use) less
    `settings.margin` of the total, over `ELEMENT_BYTES`, and at least
    `FEWEST_ELEMENTS`. The share is `CHUNK_SHARE`, or `GRAD_SHARE` for a
    pass that needs gradients (`grad`). Within the job's share of a card
    it shares with a trainer (`memory.cuda_room`).
    """
    from nowcastfoundation import memory

    if settings.chunk:
        return int(settings.chunk)
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return CPU_ELEMENTS
    free, total = memory.cuda_room(device)
    spare = free - int(settings.margin * total)
    share = GRAD_SHARE if grad else CHUNK_SHARE
    return max(FEWEST_ELEMENTS, int(share * spare) // ELEMENT_BYTES)


def series_chunk(
    device: Any, settings: Settings, series: int, tokens: int
) -> int | None:
    """Return the series a forecast's per-series layers take at a time.

    `settings.series_chunk` if set; on CUDA from the free memory
    (`memory.series_chunk`), None when the pass fits whole; off CUDA
    None.
    """
    from nowcastfoundation import memory

    if settings.series_chunk:
        return int(settings.series_chunk)
    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return None
    free, total = memory.cuda_room(device)
    return memory.series_chunk(free, total, series, tokens, settings.margin)


def _chunked_block(block: Any, hidden: Any, chunk: int, **kwargs: Any) -> Any:
    """Run an encoder block with its per-series layers in series chunks.

    Its time attention and feed-forward act on each series alone, so
    they run `chunk` series at a time; its group attention runs whole.
    """
    import torch
    from chronos.chronos2.model import Chronos2EncoderBlockOutput

    time, group, feed = block.layer
    mask = kwargs["attention_mask"]
    position_ids = kwargs["position_ids"]
    parts = []
    for s0 in range(0, hidden.shape[0], chunk):
        rows = slice(s0, s0 + chunk)
        parts.append(
            time(
                hidden[rows],
                position_ids=position_ids,
                attention_mask=mask[rows] if mask.shape[0] > 1 else mask,
            )[0]
        )
    hidden = torch.cat(parts)
    hidden = group(hidden, attention_mask=kwargs["group_time_mask"])[0]
    hidden = torch.cat(
        [feed(hidden[s0 : s0 + chunk]) for s0 in range(0, len(hidden), chunk)]
    )
    return Chronos2EncoderBlockOutput(hidden_states=hidden)


def flex_available(device: Any) -> bool:
    """Return whether FlexAttention can run on `device`.

    A CUDA device with Triton for its compute capability, and torch's
    FlexAttention, unless it has failed on this process before.
    """
    import torch

    if getattr(device, "type", str(device).split(":")[0]) != "cuda":
        return False
    if _FLEX["failed"] is not None:
        return False
    try:
        from torch.nn.attention import flex_attention  # noqa: F401
        from torch.utils._triton import has_triton
    except ImportError:
        return False
    return bool(torch.cuda.is_available() and has_triton())


def flex_preferred(device: Any) -> bool:
    """Return whether `auto` takes FlexAttention on `device`.

    Where it runs (`flex_available`) on a GPU of compute capability
    `FLEX_CAPABILITY` or above. Below it FlexAttention's compiled kernel
    ran slower than the `sdpa` chunks.
    """
    import torch

    if not flex_available(device):
        return False
    return bool(torch.cuda.get_device_capability(device) >= FLEX_CAPABILITY)


def kernel_for(
    settings: Settings, device: Any, dropout: bool, grad: bool = False
) -> str:
    """Return the kernel a group attention call runs, `flex` or `sdpa`.

    `dropout` is whether attention dropout is on (a module training with
    a dropout rate), which only `sdpa` has. `grad` is whether the call
    needs gradients: `auto` then takes `sdpa`, as FlexAttention's
    compiled backward does not build on every device that runs its
    forward.

    Raises
    ------
    ValueError
        If `flex` is asked for with dropout on.
    """
    if settings.kernel == "sdpa":
        return "sdpa"
    if settings.kernel == "flex":
        if dropout:
            raise ValueError(
                "FlexAttention has no attention dropout: train with "
                "dropout off, or the sdpa or auto group attention"
            )
        return "flex"
    if dropout or grad:
        return "sdpa"
    return "flex" if flex_preferred(device) else "sdpa"


def _owner_rows(mask: GroupMask, layer: int | None, n_rows: int) -> Any:
    """Return the rows' places and the layer's bias weights, or None.

    `(rows, weights, pairs)`: each row's place, parent, role and index,
    `[4, n_rows]`; the bias of each kind of pair in `pairs` by head,
    `[pairs, heads]`, fp32.
    """
    import torch

    from nowcastfoundation import series_bias

    state = getattr(mask.owner, series_bias.STATE, None)
    rows = None if state is None else state["rows"]
    if rows is None or layer is None:
        return None
    n = rows.shape[-1]
    if n_rows % n:
        raise ValueError(f"{n_rows} rows but places for {n}")
    device = mask.groups.device
    rows = rows.to(device).repeat_interleave(n_rows // n, dim=-1)
    index = torch.arange(n_rows, device=device)
    module = getattr(mask.owner, series_bias.BIAS_MODULE)
    weights = module(layer)
    return torch.cat([rows, index[None]]), weights, tuple(module.pairs)


def query_bias(mask: GroupMask, queries: slice, bias: Any = None) -> Any:
    """Return the mask values of query rows `queries`, allowed or not.

    `(on, off)`: on a pair in the query's group whose key is observed,
    the layer's bias of the pair's kind (`bias` as `_owner_rows` gives
    it), summed in fp32 and cast to the mask's dtype; elsewhere the
    dtype's most negative value plus that bias. Each is
    `(heads, queries, series)`, or a scalar without the bias.
    """
    import torch

    from nowcastfoundation import series_bias

    device = mask.groups.device
    low = torch.finfo(mask.dtype).min
    if bias is None:
        on = torch.zeros((), dtype=mask.dtype, device=device)
        return on, torch.full((), low, dtype=mask.dtype, device=device)
    rows, weights, pairs = bias
    pair = series_bias.pair_block(rows[:, queries], rows, pairs)
    extra: Any = 0
    for i, name in enumerate(pairs):
        extra = extra + weights[i][:, None, None] * pair[name]
    on = extra.to(mask.dtype)
    return on, low + on


def chunk_mask(
    mask: GroupMask,
    steps: slice,
    queries: slice,
    bias: Any = None,
    values: Any = None,
    dtype: Any = None,
) -> Any:
    """Return the dense mask plus bias at `steps` and query rows `queries`.

    `(steps, 1 or heads, queries, series)` in the mask's dtype, the values
    the dense mask plus the series bias has there: zero, or the dtype's
    most negative value for a key series outside the query's group or
    unobserved at the step, plus the layer's bias of the pair's kind.
    `values` are the rows' `query_bias`, built from `bias` if not given.
    With `dtype`, the attention kernel's precision, it is those values
    cast to it, built there in an aligned buffer (`kernel_mask`).
    """
    import torch

    groups = mask.groups
    on, off = values if values is not None else query_bias(mask, queries, bias)
    same = groups[queries, None] == groups[None, :]
    allowed = (same[None] & mask.valid[steps, None, :])[:, None]
    if dtype is not None:
        return kernel_mask(allowed, on, off, dtype)
    return torch.where(allowed, on, off)


def _kernel_mask_function() -> Any:
    """Return `kernel_mask`'s autograd function, made once."""
    import numpy as np
    import torch

    if "kernel_mask" in _FUNCTIONS:
        return _FUNCTIONS["kernel_mask"]

    def forward(ctx: Any, allowed: Any, on: Any, off: Any, dtype: Any) -> Any:
        shape = np.broadcast_shapes(allowed.shape, on.shape, off.shape)
        width = -(-shape[-1] // MASK_ALIGN) * MASK_ALIGN
        out = torch.empty(
            (*shape[:-1], width), dtype=dtype, device=allowed.device
        )[..., : shape[-1]]
        torch.where(allowed, on.to(dtype), off.to(dtype), out=out)
        ctx.save_for_backward(allowed)
        ctx.inputs = (on.shape, on.dtype, off.shape)
        return out

    def backward(ctx: Any, grad: Any) -> Any:
        (allowed,) = ctx.saved_tensors
        on_shape, precision, off_shape = ctx.inputs
        grad = grad.to(precision)
        zero = torch.zeros((), dtype=precision, device=grad.device)
        grad_on = grad_off = None
        if ctx.needs_input_grad[1]:
            grad_on = torch.where(allowed, grad, zero).sum_to_size(on_shape)
        if ctx.needs_input_grad[2]:
            grad_off = torch.where(allowed, zero, grad).sum_to_size(off_shape)
        return None, grad_on, grad_off, None

    # Made with `type` so mypy need not know torch's `Function`.
    function = type(
        "KernelMask",
        (torch.autograd.Function,),
        {
            "__doc__": (
                "`torch.where(allowed, on, off).to(dtype)`, built at "
                "`dtype`. Backward passes back what the cast and "
                "`torch.where` pass back: the gradient cast to `on`'s "
                "precision, split by `allowed` and summed to each input's "
                "shape, by the same operations, so the gradients are the "
                "same to the bit."
            ),
            "forward": staticmethod(forward),
            "backward": staticmethod(backward),
        },
    )
    _FUNCTIONS["kernel_mask"] = function
    return function


_FUNCTIONS: dict[str, Any] = {}
"""Autograd functions, made on first use so torch loads only then."""


def kernel_mask(allowed: Any, on: Any, off: Any, dtype: Any) -> Any:
    """Return `torch.where(allowed, on, off)` cast to `dtype`, aligned.

    What autocast gives the attention kernel from the full-precision
    mask, to the bit, and the same gradients to `on` and `off`, without
    the full-precision mask: it is built at `dtype` in a buffer whose rows
    are padded to `MASK_ALIGN` elements, so PyTorch's memory-efficient
    attention reads it as it is rather than copying it into an aligned
    one.
    """
    return _kernel_mask_function().apply(allowed, on, off, dtype)


def _kernel_dtype(query: Any, run: Any, mask: GroupMask) -> Any:
    """Return the precision Chronos-2's attention call takes the mask at.

    On CUDA through PyTorch's scaled dot-product attention, the autocast
    precision a full-precision mask is cast to, else the mask's own;
    elsewhere None, the mask built as it is.
    """
    import torch

    if query.device.type != "cuda" or run is not _ORIGINAL.get("sdpa"):
        return None
    if torch.is_autocast_enabled("cuda") and mask.dtype == torch.float32:
        return torch.get_autocast_dtype("cuda")
    return mask.dtype


def step_runs(valid: Any) -> list[tuple[int, int]]:
    """Return the runs `[a, b)` of steps that observe the same series.

    `valid` is whether each series is observed at each time step,
    `[time, series]` (`GroupMask.valid`); consecutive steps alike in
    every series are one run, so they share one mask.
    """
    steps = int(valid.shape[0])
    if steps == 0:
        return []
    alike = (valid[1:] == valid[:-1]).all(dim=1).tolist()
    runs, start = [], 0
    for t, same in enumerate(alike, start=1):
        if not same:
            runs.append((start, t))
            start = t
    runs.append((start, steps))
    return runs


def _sdpa(
    attention: Any,
    run: Any,
    query: Any,
    key: Any,
    value: Any,
    mask: GroupMask,
    bias: Any,
) -> Any:
    """Return group attention over chunks of query series and time steps.

    `run` is Chronos-2's own attention call (`MHA._sdpa_attention` or
    `_eager_attention`), given each chunk's mask (`chunk_mask`). A chunk
    of query series builds its bias once (`query_bias`) for all its
    time steps; while training it is recomputed in backward rather than
    held, unless the bias's rows are assigned to be kept
    (`series_bias.assigned`). Without gradients each run of steps that
    observe the same series (`step_runs`) is one call, its one step's
    mask broadcast over the run: each step's attention is computed on
    its own in the kernel, so the outputs are those of a call a step, to
    the bit, without building a mask a step.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    from nowcastfoundation import series_bias

    steps, heads, rows = query.shape[0], query.shape[1], query.shape[2]
    per_row = (heads if bias is not None else 1) * rows
    n_queries = max(1, min(rows, mask.elements // per_row))
    n_steps = max(1, min(steps, mask.elements // (per_row * n_queries)))
    chunks = -(-steps // n_steps) * -(-rows // n_queries)
    if bias is not None:
        state = getattr(mask.owner, series_bias.STATE)
        recompute = bool(state["checkpoint"])
    else:
        recompute = chunks > 1
    recompute = recompute and torch.is_grad_enabled()
    # Without gradients, steps that observe the same series share one
    # mask, broadcast over them.
    runs = None if torch.is_grad_enabled() else step_runs(mask.valid)
    dtype = _kernel_dtype(query, run, mask)

    def unit(q: slice, qc: Any, kc: Any, vc: Any) -> Any:
        values = query_bias(mask, q, bias)
        parts = []
        if runs is not None:
            for a, b in runs:
                chunk = chunk_mask(
                    mask, slice(a, a + 1), q, values=values, dtype=dtype
                )
                parts.append(
                    run(attention, qc[a:b], kc[a:b], vc[a:b], chunk)[0]
                )
            return parts[0] if len(parts) == 1 else torch.cat(parts)
        for t0 in range(0, steps, n_steps):
            t = slice(t0, t0 + n_steps)
            chunk = chunk_mask(mask, t, q, values=values, dtype=dtype)
            parts.append(run(attention, qc[t], kc[t], vc[t], chunk)[0])
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    out = []
    for q0 in range(0, rows, n_queries):
        q = slice(q0, q0 + n_queries)
        args = (query[:, :, q], key, value)
        if recompute:
            # Backward rebuilds the chunk's mask rather than keeping it.
            out.append(
                checkpoint(
                    lambda *a, q=q: unit(q, *a), *args, use_reentrant=False
                )
            )
        else:
            out.append(unit(q, *args))
    return out[0] if len(out) == 1 else torch.cat(out, dim=2)


def _block_mask(groups: Any) -> Any:
    """Return FlexAttention's blocks of series that share a group.

    None when every series is in one group. A pair of blocks is computed
    when any of their series share a group, and pairs in other groups
    are masked within it (`mask_mod`).
    """
    import torch
    from torch.nn.attention.flex_attention import BlockMask

    _, group = torch.unique(groups, return_inverse=True)
    if int(group.max()) == 0:
        return None
    n = groups.shape[0]
    n_blocks = -(-n // FLEX_BLOCK)
    block = torch.arange(n, device=groups.device) // FLEX_BLOCK
    present = torch.zeros(n_blocks, int(group.max()) + 1, device=groups.device)
    present[block, group] = 1.0
    hit = (present @ present.T) > 0
    counts = hit.sum(-1).to(torch.int32)
    order = torch.argsort((~hit).to(torch.int8), dim=-1, stable=True)

    def mask_mod(b: Any, h: Any, q: Any, k: Any) -> Any:  # noqa: ARG001
        return groups[q] == groups[k]

    return BlockMask.from_kv_blocks(
        counts[None, None],
        order.to(torch.int32)[None, None],
        BLOCK_SIZE=FLEX_BLOCK,
        mask_mod=mask_mod,
        seq_lengths=(n, n),
    )


def _flex_kernel(device: Any) -> Any:
    """Return FlexAttention, compiled on CUDA, as is on the CPU."""
    import torch
    from torch.nn.attention.flex_attention import flex_attention

    if getattr(device, "type", "cpu") != "cuda":
        return flex_attention
    if _FLEX["compiled"] is None:
        # Shapes become dynamic after the first recompile.
        _FLEX["compiled"] = torch.compile(flex_attention)
    return _FLEX["compiled"]


def _flex(query: Any, key: Any, value: Any, mask: GroupMask, bias: Any) -> Any:
    """Return group attention with the mask and bias inside FlexAttention."""
    import torch

    from nowcastfoundation import series_bias

    low = torch.finfo(mask.dtype).min
    valid = mask.valid

    if bias is None:

        def score_mod(score: Any, b: Any, h: Any, q: Any, k: Any) -> Any:  # noqa: ARG001
            return score + torch.where(valid[b, k], 0.0, low)

    else:
        rows, weights, pairs = bias
        place, parent, role, _ = rows
        kinds = [series_bias.READ_AS.get(p, p) for p in pairs]

        def score_mod(score: Any, b: Any, h: Any, q: Any, k: Any) -> Any:
            out = score + torch.where(valid[b, k], 0.0, low)
            own = (place[q] == place[k]) & (q != k)
            daily_q = role[q] != series_bias.AGGREGATE
            daily_k = role[k] != series_bias.AGGREGATE
            for i, kind in enumerate(kinds):
                if kind == "delays":
                    hit = own & daily_q & daily_k
                elif kind == "agg_of":
                    hit = own & ~daily_q & daily_k
                elif kind == "up":
                    hit = (parent[q] == place[k]) & (parent[q] >= 0)
                elif kind == "down":
                    hit = (parent[k] == place[q]) & (parent[k] >= 0)
                else:
                    hit = q == k
                out = out + torch.where(hit, weights[i, h], 0.0)
            return out

    kernel = _flex_kernel(query.device)
    return kernel(
        query,
        key,
        value,
        score_mod=score_mod,
        block_mask=_block_mask(mask.groups),
        scale=1.0,
    )


def _attend(
    attention: Any, run: Any, query: Any, key: Any, value: Any, mask: Any
) -> Any:
    """Return a group attention layer's output from its `GroupMask`."""
    rows = query.shape[2]
    bias = _owner_rows(mask, getattr(attention, _LAYER, None), rows)
    import torch

    dropout = attention.training and attention.dropout > 0
    grad = torch.is_grad_enabled() and (
        query.requires_grad or (bias is not None and bias[1].requires_grad)
    )
    kernel = kernel_for(mask.settings, query.device, dropout, grad)
    if mask.settings.kernel == "auto" and query.shape[-1] < FLEX_HEAD:
        kernel = "sdpa"
    if kernel == "flex":
        try:
            return _flex(query, key, value, mask, bias)
        except Exception as error:
            if mask.settings.kernel == "flex":
                raise
            # Found at run time: the device cannot compile it.
            _FLEX["failed"] = repr(error)
            log.warning(
                "FlexAttention failed, group attention runs sdpa: %s", error
            )
    return _sdpa(attention, run, query, key, value, mask, bias)


_ORIGINAL: dict[str, Any] = {}
"""Chronos-2's own methods that `_patch` replaces."""


def _patch() -> None:
    """Route Chronos-2's group attention through the `GroupMask` path.

    Once per process, on the classes; a model without `install` runs as
    Chronos-2 does, its encoder building the dense mask.
    """
    if _ORIGINAL:
        return
    from chronos.chronos2.layers import MHA, GroupSelfAttention
    from chronos.chronos2.model import Chronos2Encoder, Chronos2EncoderBlock

    construct = Chronos2Encoder._construct_and_invert_group_time_mask
    sdpa, eager = MHA._sdpa_attention, MHA._eager_attention
    group_forward = GroupSelfAttention.forward
    _ORIGINAL.update(
        construct=construct, sdpa=sdpa, eager=eager, group=group_forward
    )

    def construct_mask(
        self: Any, group_ids: Any, attention_mask: Any, floating_type: Any
    ) -> Any:
        import torch

        state = getattr(self, _STATE, None)
        if state is None:
            return construct(group_ids, attention_mask, floating_type)
        dtype = (
            attention_mask.dtype
            if torch.is_floating_point(attention_mask)
            else floating_type
        )
        return GroupMask(
            groups=group_ids,
            valid=(attention_mask != 0).T.contiguous(),
            dtype=dtype,
            owner=state["owner"],
            settings=state["settings"],
            elements=chunk_elements(
                group_ids.device, state["settings"], torch.is_grad_enabled()
            ),
            series_chunk=None
            if torch.is_grad_enabled()
            else series_chunk(
                group_ids.device,
                state["settings"],
                attention_mask.shape[0],
                attention_mask.shape[1],
            ),
        )

    def with_mask(run: Any) -> Any:
        def method(
            self: Any, query: Any, key: Any, value: Any, mask: Any
        ) -> Any:
            if isinstance(mask, GroupMask):
                return _attend(self, run, query, key, value, mask), None
            return run(self, query, key, value, mask)

        return method

    def group(
        self: Any,
        hidden_states: Any,
        attention_mask: Any,
        output_attentions: bool = False,
    ) -> Any:
        import functools

        import torch
        from torch.utils.checkpoint import checkpoint

        if isinstance(attention_mask, GroupMask):
            above = attention_mask.settings.recompute_above
            if (
                above is not None
                and hidden_states.shape[0] > above
                and not attention_mask.blocks_recomputed
                and self.training
                and torch.is_grad_enabled()
            ):
                return checkpoint(
                    functools.partial(
                        _ORIGINAL["group"],
                        self,
                        attention_mask=attention_mask,
                        output_attentions=output_attentions,
                    ),
                    hidden_states,
                    use_reentrant=False,
                )
        return _ORIGINAL["group"](
            self, hidden_states, attention_mask, output_attentions
        )

    block_forward = Chronos2EncoderBlock.forward
    _ORIGINAL["block"] = block_forward

    def block(self: Any, hidden_states: Any, **kwargs: Any) -> Any:
        import torch

        mask = kwargs.get("group_time_mask")
        chunk = mask.series_chunk if isinstance(mask, GroupMask) else None
        if (
            chunk
            and chunk < hidden_states.shape[0]
            and not torch.is_grad_enabled()
            and not kwargs.get("output_attentions")
        ):
            return _chunked_block(self, hidden_states, chunk, **kwargs)
        return block_forward(self, hidden_states, **kwargs)

    Chronos2EncoderBlock.forward = block
    Chronos2Encoder._construct_and_invert_group_time_mask = construct_mask
    MHA._sdpa_attention = with_mask(sdpa)
    MHA._eager_attention = with_mask(eager)
    GroupSelfAttention.forward = group


def install(model: Any, settings: Settings | None = None) -> None:
    """Run a Chronos-2 model's group attention from a `GroupMask`.

    Its encoder then keeps each series' group and observed time steps
    rather than the dense mask, and each layer computes the mask, and
    the series bias if the model has it, as it needs them. `settings`
    (by default `Settings.from_env`) replace any installed before. The
    outputs are the dense mask's to floating point rounding.
    """
    from chronos.chronos2.layers import GroupSelfAttention

    _patch()
    settings = settings or Settings.from_env()
    encoder = model.encoder
    # A dict, so the model is not registered as its own submodule; a
    # deep copy of the model copies it with the model.
    setattr(encoder, _STATE, {"owner": model, "settings": settings})
    groups = [m for m in model.modules() if isinstance(m, GroupSelfAttention)]
    for layer, group in enumerate(groups):
        setattr(group.self_attention, _LAYER, layer)


def installed(model: Any) -> Settings | None:
    """Return a model's group attention settings, None if not installed."""
    for module in model.modules():
        state = getattr(module, _STATE, None)
        settings = state.get("settings") if isinstance(state, dict) else None
        if isinstance(settings, Settings):
            return settings
    return None


def configure(model: Any, **changes: Any) -> None:
    """Change an installed model's group attention settings."""
    for module in model.modules():
        state = getattr(module, _STATE, None)
        if isinstance(state, dict) and "settings" in state:
            state["settings"] = replace(state["settings"], **changes)
            return
    raise ValueError("the model has no group attention installed")
