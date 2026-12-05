"""Scoring beside a trainer on the GPU it trains on.

While every GPU of a machine has a run to train, the checkpoint scoring
(`compute.scoring_forecast`) would wait for the CPU. Instead up to
`GPU_SCORERS` scoring jobs a card (1 by default) share the trainer's GPU
when the card has room for both:

- each scoring job claims `scorer_mb` of the card: its CUDA context, the
  weights and a forecast pass of `GPU_SCORER_SERIES` series
  (`nowcastfoundation.memory.scorer_bytes`), or `GPU_SCORER_MB` if set.
  Its passes are packed into that share (`GPU_MEM_MB`,
  `memory.cuda_room`), and a block of any size still fits, its
  per-series layers run in chunks of series;
- the trainer plans its steps in the rest of the card, `trainer_mb`
  (`TRAINER_GPU_MB`, `finetune.stream.memory_rule`), and recomputes the
  steps that would not fit: the same gradients, more slowly. Its
  checkpoints and their hashes do not change.

The Snakemake resource `gpu_mem_mb` holds each card's memory
(`machine.args`); the trainer claims `trainer_mb` of it and each scoring
job its `scorer_mb`, and `gpu_scorers` caps the scoring jobs at once.

A card is shared only when the trainer fits in `trainer_mb` by what it
has measured (`memory.csv` in each run's training folder, under ROOT):
its largest step's peak, with `memory.MARGIN` of the card kept free,
and an estimated slowdown (`slowdown`), the steps it would now recompute
at `RECOMPUTE_COST` each, of at most `GPU_SHARE_SLOWDOWN` (0.05). Before
a trainer has measured a step on this ROOT nothing is shared. The time
the two processes take from each other on the card's cores is not
estimated: one scoring job at a time keeps it small, and
`GPU_SHARE=off` in config/local.env turns sharing off.

Only on one machine (`COMPUTE=single`), where one Snakemake run starts
every job; on Slurm a run's GPUs are whole (`compute.slurm_gpus`).
"""

from __future__ import annotations

import csv
import glob
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

MB = 2**20

MARGIN = 0.15
"""Share of the card kept unused by the trainer's own plan
(`finetune.stream.MEMORY_MARGIN`): CUDA contexts, the display, the
allocator's fragmentation."""

FOOTPRINT_MB = 500
"""The trainer's weights, adapter and optimiser state
(`nowcastfoundation.memory.WEIGHTS_BYTES`), held whatever the step."""

RECOMPUTE_COST = 0.33
"""A recomputed step's extra time: a second forward pass, about a third
of a step."""

TOKENS = 27
"""Tokens a scoring pass is sized for: a 364-step context and three
output patches (`nowcastfoundation.memory`)."""

STEP_MB = 256
"""A scoring job's claim is rounded up to this."""

MEMORY_FILES = "runs/*/train/memory.csv"
"""Each run's trainer steps under ROOT (`finetune.stream.MEMORY_FILE`)."""


@dataclass(frozen=True)
class Settings:
    """A machine's sharing settings (`settings`)."""

    enabled: bool = True
    scorers: int = 1
    scorer_mb: int | None = None
    series: int = 1000
    max_slowdown: float = 0.05


@dataclass(frozen=True)
class Share:
    """How one card is shared: the trainer's part and each scorer's."""

    card_mb: int
    trainer_mb: int
    scorer_mb: int
    scorers: int
    slowdown: float

    @property
    def pool_mb(self) -> int:
        """Return what the scorers on one card hold at most."""
        return self.scorers * self.scorer_mb


def settings(cfg: Mapping[str, str]) -> Settings:
    """Return the sharing settings of a machine's local config.

    `GPU_SHARE` (on, or off), `GPU_SCORERS` (scoring jobs a card at
    once), `GPU_SCORER_MB` (each one's claim; empty: from the memory
    model and `GPU_SCORER_SERIES`), `GPU_SHARE_SLOWDOWN` (the most
    estimated trainer slowdown).
    """
    flag = str(cfg.get("GPU_SHARE") or "on").lower()
    if flag not in ("on", "off", "1", "0", "true", "false"):
        raise ValueError(f"GPU_SHARE={flag}: on or off")
    return Settings(
        enabled=flag in ("on", "1", "true"),
        scorers=int(cfg.get("GPU_SCORERS") or 1),
        scorer_mb=int(cfg["GPU_SCORER_MB"])
        if cfg.get("GPU_SCORER_MB")
        else None,
        series=int(cfg.get("GPU_SCORER_SERIES") or 1000),
        max_slowdown=float(cfg.get("GPU_SHARE_SLOWDOWN") or 0.05),
    )


def scorer_mb(given: Settings, precision: str = "fp16") -> int:
    """Return a scoring job's claim (MB): `given`'s, or the memory model's.

    `nowcastfoundation.memory.scorer_bytes` for a pass of `series`
    series, rounded up to `STEP_MB`.
    """
    if given.scorer_mb:
        return given.scorer_mb
    from nowcastfoundation import memory

    need = memory.scorer_bytes(given.series, TOKENS, precision) / MB
    return int(math.ceil(need / STEP_MB) * STEP_MB)


def trainer_rows(root: str | Path | None) -> list[dict[str, float]]:
    """Return every trainer step recorded under `root` (`MEMORY_FILES`).

    Each step's predicted and measured peak (bytes above the trainer's
    footprint) and whether it was recomputed.
    """
    if not root:
        return []
    rows = []
    for path in sorted(glob.glob(str(Path(root) / MEMORY_FILES))):  # noqa: PTH207
        try:
            with Path(path).open() as f:
                for r in csv.DictReader(f):
                    rows.append(
                        {
                            "predicted": float(r["predicted"]),
                            "measured": float(r["measured"]),
                            "recomputed": str(r["recomputed"]) == "True",
                        }
                    )
        except (OSError, KeyError, ValueError):
            continue
    return rows


def budget_mb(trainer_mb: float) -> float:
    """Return what a trainer planning in `trainer_mb` gives its steps.

    As `finetune.stream.MemoryRule` does: less `MARGIN` and its
    footprint.
    """
    return trainer_mb * (1 - MARGIN) - FOOTPRINT_MB


def slowdown(rows: Iterable[Mapping[str, float]], trainer_mb: float) -> float:
    """Return the estimated slowdown of a trainer kept to `trainer_mb`.

    The share of its steps that ran without recomputing and would now
    recompute (their predicted peak above `budget_mb`), at
    `RECOMPUTE_COST` each.
    """
    rows = list(rows)
    if not rows:
        return 0.0
    budget = budget_mb(trainer_mb) * MB
    moved = sum(
        1 for r in rows if not r["recomputed"] and r["predicted"] > budget
    )
    return RECOMPUTE_COST * moved / len(rows)


def plan(
    given: Settings,
    card_mb: int | None,
    rows: list[dict[str, float]],
    claim_mb: int,
) -> Share | None:
    """Return how a card is shared, or None to keep it the trainer's.

    None when sharing is off, the card is unknown, the trainer has
    measured no step, its largest step's peak does not fit in what the
    scorers leave it, or the estimated slowdown is above
    `given.max_slowdown`. `claim_mb` is each scoring job's (`scorer_mb`).
    """
    if not given.enabled or not card_mb or not rows or given.scorers < 1:
        return None
    trainer_mb = card_mb - given.scorers * claim_mb
    if trainer_mb <= 0:
        return None
    peak = max(r["measured"] for r in rows) / MB
    if peak > budget_mb(trainer_mb):
        return None
    slow = slowdown(rows, trainer_mb)
    if slow > given.max_slowdown:
        return None
    return Share(card_mb, trainer_mb, claim_mb, given.scorers, slow)


def explain(share: Share | None, given: Settings, card_mb: int | None) -> str:
    """Return one line saying how the card is shared, for the run's log."""
    if share is None:
        if not given.enabled:
            return "gpu share: off (GPU_SHARE=off)"
        return (
            f"gpu share: none (card {card_mb} MB; the trainer has measured"
            " no step here, or does not fit beside a scorer)"
        )
    return (
        f"gpu share: trainer plans in {share.trainer_mb} of {share.card_mb}"
        f" MB, {share.scorers} scorer(s) of {share.scorer_mb} MB beside it;"
        f" estimated trainer slowdown {share.slowdown:.1%} from"
        " recomputed steps"
    )
