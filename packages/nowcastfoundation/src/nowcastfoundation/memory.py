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

Used by the forecast passes' packing (`backends.chronos2.pass_budget`),
the trainer's `checkpoint_above: auto` (`held_capacity`) and the
training block limit (`training_capacity`, for `finetune.block_limit:
auto`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "CHUNK_SHARE",
    "FORECAST",
    "FORECAST_HELD",
    "MARGIN",
    "TRAIN_HELD",
    "TRAIN_RECOMPUTED",
    "TRAIN_TOKENS",
    "WEIGHTS_BYTES",
    "Cost",
    "forecast_budget",
    "held_capacity",
    "room",
    "series_chunk",
    "training_capacity",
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


def room(total: int, margin: float = MARGIN) -> float:
    """Return the bytes above the weights a card of `total` bytes offers."""
    return total * (1 - margin) - WEIGHTS_BYTES


def training_capacity(
    total: int, tokens: int = TRAIN_TOKENS, precision: str = "fp16"
) -> int:
    """Return the most series a fully recomputed training step fits.

    On a card of `total` bytes, with every encoder block recomputed in
    backward: the training block limit's fit (`finetune.block_limit:
    auto`).
    """
    return TRAIN_RECOMPUTED.at(precision).most(room(total), tokens)


def held_capacity(
    total: int, tokens: int = TRAIN_TOKENS, precision: str = "fp16"
) -> int:
    """Return the most series a training step with nothing recomputed fits.

    Above it a step recomputes its group attention layers in backward
    (`finetune.checkpoint_above: auto`).
    """
    return TRAIN_HELD.at(precision).most(room(total), tokens)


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


def forecast_budget(free: int, total: int, margin: float = 0.1) -> int:
    """Return the series x tokens a forecast pass may hold.

    From the card's `free` bytes (what PyTorch caches but does not use
    included) less `margin` of its `total`: what the group attention
    chunks leave (`CHUNK_SHARE`), after `FORECAST`'s fixed cost.
    """
    spare = (free - margin * total) * (1 - CHUNK_SHARE) - FORECAST.fixed
    return max(1, int(spare // FORECAST.per_token))
