"""The training batch `auto` takes: timed on the card once, then cached.

With `finetune.batch_size: auto` on a CUDA card, the first run of a size
on a kind of card times `TIMED_STEPS` steps, after `WARMUP_STEPS`, at
each of `CANDIDATES` on the same blocks, and takes the batch that trains
the most series a second, a larger one only when it is `FASTER` than the
best so far. The choice is cached by card, memory, size, block limit and
precision (`cache_key`), so later runs and resumes read it, and a resumed
run keeps the batch its state was saved with. A number fixes the batch,
and without CUDA it is `chronos.REFERENCE_BATCH`. The learning rates
follow the realised batch (`realise`, `chronos.scaled_rate`). The batch
only packs whole blocks into a step: it never changes the block limit or
splits a block.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from nowcastfoundation.finetune import chronos as ft

CANDIDATES: Final = (256, 512, 1024, 2048)
"""The batches timed, from the reference batch up."""

TIMED_STEPS: Final = 30
"""Steps timed at each candidate."""

WARMUP_STEPS: Final = 3
"""Steps run at each candidate before the timing starts."""

FASTER: Final = 1.10
"""How much faster a larger batch must train to be taken."""


def planned_batch(value: int | str, device: str) -> int | None:
    """Return the batch `value` fixes on `device`, None if it is timed.

    A number is kept; `auto` is `chronos.REFERENCE_BATCH` without CUDA
    and timed (None) on a CUDA card.
    """
    if value != "auto":
        return int(value)
    if not str(device).startswith("cuda"):
        return ft.REFERENCE_BATCH
    return None


def cache_key(
    card: str | None, total: int | None, size: str, limit: Any, precision: str
) -> str:
    """Return the cache's key for a card, its memory, size, limit, precision."""
    gib = round((total or 0) / 2**30)
    return f"{card}|{gib}GiB|{size}|{limit}|{precision}"


def pick_batch(rates: Mapping[int, float | None]) -> int:
    """Return the batch to train at from each candidate's series a second.

    The smallest that ran, then each larger one that is `FASTER` than the
    best so far. A batch with no rate (it failed) is never taken.
    """
    ran = sorted((b, r) for b, r in rates.items() if r)
    if not ran:
        return ft.REFERENCE_BATCH
    best, rate = ran[0]
    for batch, got in ran[1:]:
        if got >= FASTER * rate:
            best, rate = batch, got
    return best


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        found = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return found if isinstance(found, dict) else {}


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def tuned_batch(
    cache: Path | str,
    key: str,
    measure: Callable[[int], float | None],
    saved: int | None = None,
) -> dict[str, Any]:
    """Return the batch `auto` takes, with where it came from.

    A resumed run's `saved` batch, else the cache's entry for `key`, else
    each of `CANDIDATES` timed by `measure` (series a second, None if it
    could not run) and the pick (`pick_batch`) written to the cache.
    """
    if saved is not None:
        return {"batch": int(saved), "source": "saved state", "key": key}
    path = Path(cache)
    with _locked(path):
        found = _read(path).get(key)
        if found:
            return {**found, "source": "cache", "key": key}
        rates = {b: measure(b) for b in CANDIDATES}
        entry = {
            "batch": pick_batch(rates),
            "series_per_second": {str(b): r for b, r in rates.items()},
            "timed_steps": TIMED_STEPS,
            "warmup_steps": WARMUP_STEPS,
            "measured": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        }
        every = _read(path) | {key: entry}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(every, indent=1))
        tmp.replace(path)
    return {**entry, "source": "measured", "key": key}


def realise(args: Any, batch: int) -> None:
    """Set the run's batch to `batch` and scale its rates to it."""
    args.batch_size = int(batch)
    args.learning_rate = ft.scaled_rate(args.learning_rate, args.batch_size)
    args.bias_lr = ft.scaled_rate(args.bias_lr, args.batch_size)
    if getattr(args, "delay_lr", None) is not None:
        args.delay_lr = ft.scaled_rate(args.delay_lr, args.batch_size)


def time_batch(
    sizes: np.ndarray,
    lengths: np.ndarray,
    batch: int,
    step: Callable[[list[int]], Any],
    steps: int = TIMED_STEPS,
    warmup: int = WARMUP_STEPS,
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
    sync: Callable[[], None] | None = None,
) -> float | None:
    """Return the series a second `step` trains at `batch`, None if it fails.

    The blocks of `sizes` and `lengths` are planned into steps as training
    plans them (`chronos.plan_by_length`), cycled if they run out; the
    first `warmup` run untimed, then `steps` are timed, waiting on the GPU
    (`sync`) at each end.
    """
    if sync is None:
        sync = _cuda_sync
    rng = np.random.default_rng(seed)
    plan = [
        list(map(int, p))
        for _, p in ft.plan_by_length(lengths, sizes, batch, rng)
    ]
    if not plan:
        return None
    order = [plan[i % len(plan)] for i in range(warmup + steps)]
    try:
        for indices in order[:warmup]:
            step(indices)
        sync()
        start = clock()
        series = 0
        for indices in order[warmup:]:
            step(indices)
            series += int(sizes[indices].sum())
        sync()
        took = clock() - start
    except RuntimeError:
        return None
    return series / took if took > 0 else None


def _cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextlib.contextmanager
def kept_rng() -> Iterator[None]:
    """Leave torch's and numpy's random states as they were found."""
    import torch

    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    legacy = np.random.get_state()  # noqa: NPY002
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        np.random.set_state(legacy)  # noqa: NPY002
