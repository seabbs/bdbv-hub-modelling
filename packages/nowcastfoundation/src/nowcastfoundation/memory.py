# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""GPU memory a forecast pass or training step needs.

One model for everything that sizes GPU work: a fixed cost plus a cost
per series and token (`Cost`), above the model's weights, for a forecast
pass (`FORECAST`), a training step with every encoder block recomputed in
backward (`TRAIN_RECOMPUTED`) and one with nothing recomputed
(`TRAIN_HELD`), and the group attention's dense mask, which grows with
the square of a pass's rows (`mask_bytes`), and in a training step
`HEAD_COPIES` tensors of its shape for each of the model's heads
(`HEADS`). The costs are at half
precision (fp16 or bf16); fp32 doubles the per-token cost (`Cost.at`).

The per-token costs were fitted on an RTX 2070 (8 GB, fp16 autocast) on
a model 768 wide with 12 encoder blocks, at 27 tokens (a 364-step
context and three output patches), 500 to 6,000 series a forecast and
500 to 2,500 a recomputed training step. Each size of Chronos-3 takes
them scaled by its width times depth (`SCALES`; estimated, not fitted),
its own weights (`WEIGHTS`), and a zero-shot forecast four times the
tokens, as upstream upsamples a short history (`UPSAMPLING`). The
trainer's memory rule then fits each run's own cost on CUDA
(`finetune.stream.MemoryRule`).

Used by the forecast passes' mask guard (`backends.runtime.check_mask`),
the trainer's `checkpoint_above: auto` (`held_capacity`), the training
block limit (`training_capacity`, for `finetune.block_limit: auto`),
the trainer's check of its costliest step at start (`train_bytes`,
`finetune.worstblock`), a forecasting job's share of a card
(`scorer_bytes`) and the passes a pool's workers run on one card at once
(`pass_need`, `pass_budget`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "CONTEXT_BYTES",
    "FORECAST",
    "GROUP_COPIES",
    "HEADS",
    "HEAD_COPIES",
    "HEAD_ELEMENTS",
    "LAYERS",
    "MARGIN",
    "SCALES",
    "SHARE_ENV",
    "TRAIN_HELD",
    "TRAIN_RECOMPUTED",
    "TRAIN_TOKENS",
    "UPSAMPLING",
    "WEIGHTS",
    "Cost",
    "cuda_room",
    "group_bytes",
    "heads_at_once",
    "held_capacity",
    "mask_bytes",
    "pass_budget",
    "pass_cost",
    "pass_need",
    "room",
    "scorer_bytes",
    "share_bytes",
    "train_bytes",
    "training_capacity",
    "within_share",
]


@dataclass(frozen=True)
class Cost:
    """GPU bytes above the weights: `fixed`, and `per_token` a series-token."""

    fixed: int
    per_token: int

    def need(self, series: int, tokens: int) -> int:
        """Return the bytes `series` series over `tokens` tokens need."""
        return self.fixed + self.per_token * series * tokens

    def most(self, room: float, tokens: int) -> int:
        """Return the most series over `tokens` tokens that fit in `room`."""
        spare = room - self.fixed
        return max(0, int(spare // (self.per_token * tokens)))

    def at(self, precision: str) -> Cost:
        """Return the cost at `precision`: fp32 doubles the per-token cost."""
        if precision == "fp32":
            return Cost(self.fixed, 2 * self.per_token)
        return self


FORECAST: Final = Cost(fixed=100_000_000, per_token=27_500)
"""A forecast pass, without gradients (about 0.74 MB a series at 27
tokens), besides its group mask (`mask_bytes`)."""

MASKS_ALIVE: Final = 2
"""Group masks a pass is counted as holding at once (`group_attention`)."""


HEADS: Final = {"tiny": 8, "mini": 8, "small": 12, "base": 16, "large": 24}
"""Each size's attention heads (its Hugging Face config's `num_heads`)."""

HEAD_COPIES: Final = 3
"""Tensors of the mask's shape counted for each head of a training
step's group attention layer in backward. PyTorch's memory-efficient
kernel holds none of them, so they are an upper bound, which covers the
columns the queries and keys gain (`group_attention.HeadMask`). It was
fitted to a mask, attention weights and gradient per head: tiny's block of 7,137
series over 21 tokens on an A40 held two (34.6 GB) and asked 17.15 GB
for a third; the A40 runs' highest measured peaks are 2.5 to 4 of them
with the series' own cost."""


HEAD_ELEMENTS: Final = 2**27
"""Most elements of the group mask the heads counted together hold (268
MB at half precision), where more than one head fits (`heads_at_once`).
All of base's heads fit in a step of 512 series over 27 tokens."""

GROUP_COPIES: Final = 7
"""Tensors of a mask's shape counted for each head in a training step's
backward (`group_bytes`): a mask, scores, attention weights and their
gradients, as PyTorch's math kernel holds. Counted on the CPU at 600
series: 3 to 4 at fp32, and 6 to 7 at bf16, which that kernel takes at
fp32. The memory-efficient kernel holds none."""

LAYERS: Final = {"tiny": 4, "mini": 6, "small": 12, "base": 24, "large": 36}
"""Each size's encoder blocks (its Hugging Face config's `num_layers`)."""


def heads_at_once(rows: int, tokens: int, heads: int) -> int:
    """Return how many of `heads` a step's masks are counted for together.

    As many as keep their masks, `(tokens, heads, rows, rows)`, within
    `HEAD_ELEMENTS`, at least one (`group_bytes`). The group attention
    itself holds one mask for every head (`group_attention.HeadMask`).
    """
    slices = HEAD_ELEMENTS // max(1, tokens * rows * rows)
    return max(1, min(heads, slices))


def group_bytes(rows: int, tokens: int, precision: str, size: str) -> int:
    """Return the bytes a step with nothing recomputed gives its pairs.

    `GROUP_COPIES` of the mask of the heads counted together
    (`heads_at_once`), and where that is all of `size`'s, its attention
    weights in each of its `LAYERS`. The columns the queries and keys gain
    (`group_attention.HeadMask`) grow with the series, not their square,
    so they are in the cost per series and token the trainer measures
    (`finetune.stream.MemoryRule`).
    """
    heads = HEADS[size]
    together = heads_at_once(rows, tokens, heads)
    held = LAYERS[size] if together == heads else 0
    each = tokens * rows * rows * (4 if precision == "fp32" else 2)
    return (GROUP_COPIES + held) * together * each


def mask_bytes(
    rows: int, tokens: int, precision: str = "fp16", heads: int = 0
) -> int:
    """Return the bytes of a pass's group masks over its rows.

    Upstream's mask is `(tokens, 1, rows, rows)` over every row of the
    pass, at the model's dtype (4 bytes in fp32, else 2), and a pass holds
    `MASKS_ALIVE` of them. A training step's layer also holds
    `HEAD_COPIES` tensors of that shape for each of its `heads` (`HEADS`),
    as the mask's learned pair biases take gradients: base's 5,658 series
    over 32 tokens asked 32.8 GB for one on an 80 GB A100.
    """
    size = 4 if precision == "fp32" else 2
    copies = MASKS_ALIVE + HEAD_COPIES * heads
    return copies * tokens * rows * rows * size


TRAIN_RECOMPUTED: Final = Cost(fixed=260_000_000, per_token=89_500)
"""A training step with every encoder block recomputed in backward (about
2.4 MB a series at 27 tokens)."""

TRAIN_HELD: Final = Cost(fixed=0, per_token=585_000)
"""A training step with nothing recomputed (about 16 MB a series at 27
tokens); its fixed cost is folded into the per-token cost."""

MARGIN: Final = 0.15
"""Share of the card's memory left unused: the CUDA context, the display
and the allocator's fragmentation."""

TRAIN_TOKENS: Final = 36
"""Tokens a training step is taken to run over when sizing it: above the
27 of a 364-step context with three output patches, for longer
horizons."""


_WIDTH_DEPTH: Final = {
    "tiny": 384 * 4,
    "mini": 512 * 6,
    "small": 768 * 12,
    "base": 1024 * 24,
    "large": 1536 * 36,
}

SCALES: Final = {name: v / (768 * 12) for name, v in _WIDTH_DEPTH.items()}
"""Each size's cost a series and token against the costs' fit: its width
times its encoder blocks over 768 x 12."""

UPSAMPLING: Final = 4
"""Tokens a forecast with context upsampling runs over against its
context's: upstream upsamples a history of up to 1,024 steps four times."""

WEIGHTS: Final = {
    "tiny": 100_000_000,
    "mini": 190_000_000,
    "small": 630_000_000,
    "base": 1_900_000_000,
    "large": 6_000_000_000,
}
"""Each size's weights in fp32, its LoRA adapter and their optimiser
state, from its parameter counts."""


def scaled(cost: Cost, size: str, upsampling: bool = False) -> Cost:
    """Return `cost` for `size` (`SCALES`), times `UPSAMPLING` with it."""
    factor = SCALES[size] * (UPSAMPLING if upsampling else 1)
    return Cost(cost.fixed, int(cost.per_token * factor))


def room(total: int, margin: float = MARGIN, size: str = "base") -> float:
    """Return the bytes above the weights a card of `total` bytes offers."""
    return total * (1 - margin) - WEIGHTS[size]


def training_capacity(
    total: int,
    tokens: int = TRAIN_TOKENS,
    precision: str = "fp16",
    size: str = "base",
) -> int:
    """Return the most series a fully recomputed training step fits.

    On a card of `total` bytes, with every encoder block recomputed in
    backward: the training block limit's fit (`finetune.block_limit:
    auto`), for `size` (`scaled`), with one layer's group masks and their
    `HEAD_COPIES` per head (`HEADS`) beside it.
    """
    cost = scaled(TRAIN_RECOMPUTED, size).at(precision)
    return _with_masks(
        cost, room(total, size=size), tokens, precision, HEADS[size]
    )


def held_capacity(
    total: int,
    tokens: int = TRAIN_TOKENS,
    precision: str = "fp16",
    size: str = "base",
    layers: int = 24,
    heads: int | None = None,
) -> int:
    """Return the most series a training step with nothing recomputed fits.

    Above it a step recomputes its encoder blocks in backward
    (`finetune.checkpoint_above: auto`), for `size` (`scaled`), each of
    its `layers` holding its group mask for backward, and the layer in
    backward its `HEAD_COPIES` per head (`heads`, by default
    `HEADS[size]`).
    """
    cost = scaled(TRAIN_HELD, size).at(precision)
    spare = room(total, size=size)
    most = cost.most(spare, tokens)
    while most > 1 and (
        train_bytes(most, tokens, precision, size, False, layers, heads) > spare
    ):
        most = int(most * 0.95)
    return most


def train_bytes(
    rows: int,
    tokens: int,
    precision: str = "fp16",
    size: str = "base",
    recomputed: bool = True,
    layers: int = 24,
    heads: int | None = None,
) -> int:
    """Return the bytes above the weights a training step takes.

    A step of `rows` series over `tokens` tokens, for `size` (`scaled`).
    Recomputed, its rows' cost (`TRAIN_RECOMPUTED`) and one layer's group
    masks with their `HEAD_COPIES` per head (`training_capacity`). Held,
    its rows' cost (`TRAIN_HELD`), each of its `layers` holding its group
    mask for backward, and the layer in backward its `HEAD_COPIES` per
    head (`held_capacity`). `heads` is by default `HEADS[size]`.
    """
    heads = HEADS[size] if heads is None else heads
    if recomputed:
        cost = scaled(TRAIN_RECOMPUTED, size).at(precision)
        return cost.need(rows, tokens) + mask_bytes(
            rows, tokens, precision, heads
        )
    cost = scaled(TRAIN_HELD, size).at(precision)
    return (
        cost.need(rows, tokens)
        + layers * mask_bytes(rows, tokens, precision) // MASKS_ALIVE
        + mask_bytes(rows, tokens, precision, heads)
        - mask_bytes(rows, tokens, precision)
    )


def _with_masks(
    cost: Cost, spare: float, tokens: int, precision: str, heads: int = 0
) -> int:
    """Return the most series whose `cost` and group masks fit `spare`."""
    most = cost.most(spare, tokens)
    while most > 1 and (
        cost.need(most, tokens) + mask_bytes(most, tokens, precision, heads)
        > spare
    ):
        most = int(most * 0.95)
    return most


def pass_cost(
    rows: int,
    tokens: int,
    size: str = "base",
    upsampling: bool = False,
    precision: str = "fp16",
) -> int:
    """Return the bytes a forecast pass of `rows` over `tokens` takes.

    Its rows' cost at `size` (`scaled`, with `upsampling`) and its group
    masks over every row of the pass (`mask_bytes`).
    """
    cost = scaled(FORECAST, size, upsampling).at(precision)
    steps = tokens * (UPSAMPLING if upsampling else 1)
    return cost.per_token * rows * tokens + mask_bytes(rows, steps, precision)


def pass_need(
    rows: int,
    tokens: int,
    size: str = "base",
    upsampling: bool = False,
    precision: str = "fp16",
) -> int:
    """Return the card bytes a forecast pass takes above its weights.

    Its fixed cost (`FORECAST`) and its rows' and masks' (`pass_cost`).
    """
    return FORECAST.fixed + pass_cost(rows, tokens, size, upsampling, precision)


def pass_budget(
    total: int, held: int, workers: int, margin: float = MARGIN
) -> int:
    """Return the card bytes a pool's workers' passes share.

    A card of `total` bytes less its `margin`, and each of `workers`
    processes' CUDA context and the `held` bytes (its weights) it keeps
    between passes; at least none.
    """
    spare = total * (1 - margin) - workers * (CONTEXT_BYTES + held)
    return max(0, int(spare))


CONTEXT_BYTES: Final = 500_000_000
"""What a process's CUDA context holds on the card beside its tensors,
which PyTorch's allocator does not count."""

SHARE_ENV: Final = "GPU_MEM_MB"
"""The environment variable with the GPU memory (MB) a forecasting job
sharing a card with a trainer may hold, its CUDA context included
(`share_bytes`); unset, the job has the card to itself."""


def scorer_bytes(
    series: int, tokens: int, precision: str = "fp16", size: str = "base"
) -> int:
    """Return the card memory a forecasting job of `series` a pass needs.

    Its CUDA context, the weights and a forecast pass of `series` rows
    over `tokens` tokens (`FORECAST`, `pass_cost`).
    """
    pass_bytes = FORECAST.fixed + pass_cost(
        series, tokens, size, False, precision
    )
    return int(CONTEXT_BYTES + WEIGHTS[size] + pass_bytes)


def share_bytes() -> int | None:
    """Return the bytes this process's tensors may hold, or None.

    The job's share (`SHARE_ENV`) less its CUDA context; None without a
    share.
    """
    given = os.environ.get(SHARE_ENV)
    if not given:
        return None
    return max(0, int(float(given) * 2**20) - CONTEXT_BYTES)


def within_share(
    free: int, total: int, allocated: int, share: int | None
) -> tuple[int, int]:
    """Return the free and total bytes a forecast sizes itself to.

    The card's `free` and `total` without a `share`; with one, the share
    is the total and what of it this process has not `allocated` the
    free, at most what the card has free. A pass then never reaches into
    the memory a trainer beside it is kept.
    """
    if share is None:
        return free, total
    return min(free, max(0, share - allocated)), share


def cuda_room(device: Any) -> tuple[int, int]:
    """Return the free and total CUDA bytes a forecast on `device` may use.

    Free counts what PyTorch caches but does not use. Within the job's
    share where it has one (`within_share`), and torch's allocator is
    then held to it, so a pass sized wrongly fails in this job rather
    than in the trainer.
    """
    import torch

    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    cached = torch.cuda.memory_reserved(device) - allocated
    share = share_bytes()
    if share is not None and share < total:
        torch.cuda.set_per_process_memory_fraction(share / total, device)
    return within_share(free + cached, total, allocated, share)
