# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""GPU memory a Chronos-2 forecast pass or training step needs.

One model for everything that sizes GPU work: a fixed cost plus a cost
per series and token (`Cost`), above the model's weights, for a forecast
pass (`FORECAST`), a training step with every encoder block recomputed in
backward (`TRAIN_RECOMPUTED`) and one with nothing recomputed
(`TRAIN_HELD`). Group attention builds its mask and the series bias as it
uses them (`nowcastfoundation.group_attention`), so no cost grows with
the square of the series. The costs are at half precision (fp16 or
bf16); fp32 doubles the per-token cost (`Cost.at`).

Fitted on an RTX 2070 (8 GB, fp16 autocast) with the series bias, at
27 tokens (a 364-step context and three output patches), 500 to 6,000
series a forecast and 500 to 2,500 a recomputed training step. A
forecast's group attention chunks take a share of the spare memory
(`CHUNK_SHARE`), the rest scales with its series and tokens. They depend on the
model and the code, not the card, so other cards use them with their own
memory (`room`, `capacity`).

Chronos-3 (`BACKENDS`) takes Chronos-2's costs scaled by its width times
depth against Chronos-2's (`SCALES`; estimated, not fitted), its own
weights (`WEIGHTS`), and a forecast four times the tokens, as upstream
upsamples a short history (`UPSAMPLING`). The trainer's memory rule then
fits each run's own cost on CUDA (`finetune.stream.MemoryRule`).

Used by the forecast passes' packing (`backends.chronos2.pass_budget`),
the trainer's `checkpoint_above: auto` (`held_capacity`) and the
training block limit (`training_capacity`, for `finetune.block_limit:
auto`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "CHUNK_SHARE",
    "CONTEXT_BYTES",
    "FORECAST",
    "FORECAST_HELD",
    "MARGIN",
    "SCALES",
    "SHARE_ENV",
    "TRAIN_HELD",
    "TRAIN_RECOMPUTED",
    "TRAIN_TOKENS",
    "UPSAMPLING",
    "WEIGHTS",
    "WEIGHTS_BYTES",
    "Cost",
    "cuda_room",
    "forecast_budget",
    "held_capacity",
    "room",
    "scorer_bytes",
    "series_chunk",
    "share_bytes",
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
tokens), besides its group attention chunks (`CHUNK_SHARE`)."""

FORECAST_HELD: Final = 13_000
"""Of `FORECAST`'s cost a series and token, what every encoder layer holds
for all a pass's series at once: the hidden states and the group
attention's queries, keys, values and output. The rest (time attention,
feed-forward, layer norms) runs a chunk of series at a time when the
pass would not fit whole (`series_chunk`)."""

CHUNK_SHARE: Final = 0.25
"""Share of the spare memory a forecast's group attention chunks take
(`group_attention.CHUNK_SHARE`)."""

TRAIN_RECOMPUTED: Final = Cost(fixed=260_000_000, per_token=89_500)
"""A training step with every encoder block recomputed in backward (about
2.4 MB a series at 27 tokens)."""

TRAIN_HELD: Final = Cost(fixed=0, per_token=585_000)
"""A training step with nothing recomputed (about 16 MB a series at 27
tokens); its fixed cost is folded into the per-token cost."""

WEIGHTS_BYTES: Final = 500_000_000
"""The model's weights, its LoRA adapter and their optimiser state."""

MARGIN: Final = 0.15
"""Share of the card's memory left unused: the CUDA context, the display
and the allocator's fragmentation."""

TRAIN_TOKENS: Final = 36
"""Tokens a training step is taken to run over when sizing it: above the
27 of a 364-step context with three output patches, for longer
horizons."""


_WIDTH_DEPTH: Final = {
    "chronos2": 768 * 12,
    "chronos3-tiny": 384 * 4,
    "chronos3-mini": 512 * 6,
    "chronos3-small": 768 * 12,
    "chronos3-base": 1024 * 24,
    "chronos3-large": 1536 * 36,
}

SCALES: Final = {
    name: v / _WIDTH_DEPTH["chronos2"] for name, v in _WIDTH_DEPTH.items()
}
"""Each backend's cost a series and token against Chronos-2's: its model
width times its encoder blocks over Chronos-2's (768 x 12)."""

UPSAMPLING: Final = {name: 1 if name == "chronos2" else 4 for name in SCALES}
"""Tokens a forecast runs over against its context's: Chronos-3
upsamples a history of up to 1,024 steps four times, as upstream does."""

WEIGHTS: Final = {
    "chronos2": WEIGHTS_BYTES,
    "chronos3-tiny": 100_000_000,
    "chronos3-mini": 190_000_000,
    "chronos3-small": 630_000_000,
    "chronos3-base": 1_900_000_000,
    "chronos3-large": 6_000_000_000,
}
"""Each backend's weights in fp32, its LoRA adapter and their optimiser
state (Chronos-3's from its parameter counts)."""


def scaled(cost: Cost, backend: str, forecast: bool = False) -> Cost:
    """Return `cost` for `backend`: Chronos-2's own, else scaled.

    By `SCALES`, and for a `forecast` by `UPSAMPLING` too.
    """
    if backend == "chronos2":
        return cost
    factor = SCALES[backend] * (UPSAMPLING[backend] if forecast else 1)
    return Cost(cost.fixed, int(cost.per_token * factor))


def room(
    total: int, margin: float = MARGIN, backend: str = "chronos2"
) -> float:
    """Return the bytes above the weights a card of `total` bytes offers."""
    return total * (1 - margin) - WEIGHTS[backend]


def training_capacity(
    total: int,
    tokens: int = TRAIN_TOKENS,
    precision: str = "fp16",
    backend: str = "chronos2",
) -> int:
    """Return the most series a fully recomputed training step fits.

    On a card of `total` bytes, with every encoder block recomputed in
    backward: the training block limit's fit (`finetune.block_limit:
    auto`), for `backend` (`scaled`).
    """
    cost = scaled(TRAIN_RECOMPUTED, backend).at(precision)
    return cost.most(room(total, backend=backend), tokens)


def held_capacity(
    total: int,
    tokens: int = TRAIN_TOKENS,
    precision: str = "fp16",
    backend: str = "chronos2",
) -> int:
    """Return the most series a training step with nothing recomputed fits.

    Above it a step recomputes its group attention layers in backward
    (`finetune.checkpoint_above: auto`), for `backend` (`scaled`).
    """
    cost = scaled(TRAIN_HELD, backend).at(precision)
    return cost.most(room(total, backend=backend), tokens)


def series_chunk(
    free: int, total: int, series: int, tokens: int, margin: float = 0.1
) -> int | None:
    """Return the series a forecast's per-series layers take at a time.

    None when the pass fits whole (`forecast_budget`), so it runs as one;
    else the most series whose per-series layers fit beside what every
    layer holds for the whole pass (`FORECAST_HELD`), at least one.
    """
    spare = (free - margin * total) * (1 - CHUNK_SHARE) - FORECAST.fixed
    if FORECAST.per_token * series * tokens <= spare:
        return None
    room = spare - FORECAST_HELD * series * tokens
    per = (FORECAST.per_token - FORECAST_HELD) * tokens
    return max(1, int(room // per))


def forecast_budget(
    free: int, total: int, margin: float = 0.1, backend: str = "chronos2"
) -> int:
    """Return the series x tokens a forecast pass may hold.

    From the card's `free` bytes (what PyTorch caches but does not use
    included) less `margin` of its `total`: what the group attention
    chunks leave (`CHUNK_SHARE`), after `FORECAST`'s fixed cost, at
    `backend`'s cost (`scaled`).
    """
    cost = scaled(FORECAST, backend, forecast=True)
    spare = (free - margin * total) * (1 - CHUNK_SHARE) - cost.fixed
    return max(1, int(spare // cost.per_token))


CONTEXT_BYTES: Final = 500_000_000
"""What a process's CUDA context holds on the card beside its tensors,
which PyTorch's allocator does not count."""

SHARE_ENV: Final = "GPU_MEM_MB"
"""The environment variable with the GPU memory (MB) a forecasting job
sharing a card with a trainer may hold, its CUDA context included
(`share_bytes`); unset, the job has the card to itself."""


def scorer_bytes(series: int, tokens: int, precision: str = "fp16") -> int:
    """Return the card memory a forecasting job of `series` a pass needs.

    Its CUDA context, the weights and a forecast pass of `series` series
    over `tokens` tokens (`FORECAST`), with the group attention chunks'
    share on top (`CHUNK_SHARE`). A block of more series still fits:
    its per-series layers run in chunks (`series_chunk`).
    """
    pass_bytes = FORECAST.at(precision).need(series, tokens)
    return int(CONTEXT_BYTES + WEIGHTS_BYTES + pass_bytes / (1 - CHUNK_SHARE))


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
