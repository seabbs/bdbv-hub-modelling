# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The trainer's costliest steps, run once before it trains.

A run can train for hours before it meets the one view too large for
its card. Before the first step, the trainer takes the steps of its first
chunk that the memory model (`nowcastfoundation.memory.train_bytes`)
ranks costliest (`costliest`) and runs one forward and backward pass of
each as training would (`check`, through
`finetune.stream.worst_block_check`). Each logs its peak against the
card and the model's prediction. A step that runs out of memory even
with its activations recomputed stops the run at once
(`WorstBlockError`), and a peak above the prediction warns that the
model is optimistic. The gradients are then discarded and the random
state restored (`kept_rng`), so training is as it would have been.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol

import numpy as np

__all__ = [
    "TOLERANCE",
    "View",
    "WorstBlockError",
    "check",
    "costliest",
    "kept_rng",
]

TOLERANCE: Final = 0.10
"""Share by which a measured peak may exceed the model's prediction
before the check warns that the memory model is optimistic."""

GB: Final = 1e9


@dataclass(frozen=True)
class View:
    """A training step of the first chunk, as the memory model sees it.

    `step` is its place in the chunk's plan, `rows` its series and
    `tokens` its tokens; `predicted` is the memory model's bytes for it
    recomputed, which ranks the steps (`costliest`).
    """

    step: int
    rows: int
    tokens: int
    predicted: int


class Meter(Protocol):
    """A step's peak memory: `base` at its `start`, `peak` above it."""

    base: int

    def start(self) -> None:
        """Note the memory in use and reset the peak."""

    def peak(self) -> int:
        """Return the peak above `base` since `start`."""
        ...


class WorstBlockError(RuntimeError):
    """The costliest step ran out of memory even with recomputation."""


def costliest(views: Sequence[View]) -> list[View]:
    """Return the views to check: the costliest, then any at more tokens.

    The view the memory model ranks costliest, and the costliest of those
    at the most tokens where that is another view.
    """
    if not views:
        return []

    def rank(v: View) -> tuple[int, int]:
        return v.predicted, v.rows * v.tokens

    top = max(views, key=rank)
    most = max(v.tokens for v in views)
    longest = max((v for v in views if v.tokens == most), key=rank)
    return [top] if longest == top else [top, longest]


@contextmanager
def kept_rng() -> Iterator[None]:
    """Restore Python's, NumPy's and torch's random state on leaving.

    Building a training batch draws from NumPy's global state, and a
    forward pass in training may draw from torch's (dropout).
    """
    import torch

    py = random.getstate()
    npy = np.random.get_state()  # noqa: NPY002
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npy)  # noqa: NPY002
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def _shape(view: View) -> str:
    return f"{view.rows:,} series × {view.tokens} tokens"  # noqa: RUF001


def _out_of_memory(error: BaseException) -> bool:
    return "out of memory" in str(error)


def check(
    views: Sequence[View],
    run: Callable[[View, bool], Any],
    *,
    needs_recompute: Callable[[View], bool],
    predict: Callable[[View, bool], int],
    meter: Meter,
    total: int,
    clear: Callable[[], None],
    log: Callable[[str], None],
) -> None:
    """Run the costliest views' steps once each and log their peaks.

    Each of `costliest(views)` is `run` (one forward and backward pass,
    recomputed or not) as training would run it, recomputed where
    `needs_recompute`, and run again recomputed if it runs out of memory
    held. Its peak (`meter`, above what was in use at its start) is
    logged against the card's `total` and the memory model's prediction
    (`predict`, for the step as run), with a warning if it is more than
    `TOLERANCE` above it. `clear` discards the gradients and frees the
    memory after each run.

    Raises
    ------
    WorstBlockError
        If a step runs out of memory even recomputed.
    """
    for view in costliest(views):
        recomputed = needs_recompute(view)
        while True:
            meter.start()
            try:
                run(view, recomputed)
            except RuntimeError as error:
                if not _out_of_memory(error):
                    raise
                failed = str(error)
            else:
                failed = ""
            peak = meter.base + meter.peak()
            predicted = meter.base + predict(view, recomputed)
            clear()
            if not failed:
                break
            if recomputed:
                raise WorstBlockError(
                    f"worst-block check: the step of {_shape(view)} ran out "
                    "of memory even with its activations recomputed: peak "
                    f"{peak / GB:.2f} GB of {total / GB:.2f} GB before it "
                    f"failed (model predicted {predicted / GB:.2f} GB). The "
                    "memory model (nowcastfoundation.memory) is optimistic "
                    "for this step, so training would stop when it met it. "
                    "Fix the memory model, or lower the block limit "
                    "(BLOCK_LIMIT in config/local.env, or "
                    f"finetune.block_limit in workflow/config.yaml). {failed}"
                )
            recomputed = True
        log(
            f"worst-block check: {_shape(view)}, peak {peak / GB:.2f} GB "
            f"of {total / GB:.2f} GB (model predicted "
            f"{predicted / GB:.2f} GB)"
        )
        if peak > predicted * (1 + TOLERANCE):
            log(
                f"WARNING: worst-block check: the memory model is optimistic "
                f"for {_shape(view)}: peak {peak / GB:.2f} GB, "
                f"{peak / predicted - 1:.0%} above its {predicted / GB:.2f} "
                "GB; the step fits, and training goes on"
            )
