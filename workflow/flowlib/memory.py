"""Each job's memory, from what it used last time.

A rule's `mem_mb` is `from_benchmark(<its benchmark path>, <minimum>)`:
the peak RSS (`max_rss`) of the job's own last Snakemake benchmark, with
`MARGIN` on top, or, before it has one, the most any job of the rule
alike in all but the `like` wildcards used, or else the rule's minimum.
Each retry after a job runs out of memory doubles it (the profiles'
`retries`). So the scheduler, on one machine or a cluster, holds each job
to what it needs, and no machine's figures are written in the config.
"""

from __future__ import annotations

import csv
import functools
import glob
import math
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

MARGIN = 1.25
"""The share over a job's last peak its memory takes."""

STEP = 256
"""The MB a job's memory is rounded up to."""


TRAINER_MIN_MB = 4096
"""The least a segment's trainer takes (MB), before any has a benchmark."""

TRAINER_BENCHMARK = "train/benchmarks/train_segment/n{n}.tsv"
"""A segment's benchmark, in its run's folder (<ROOT>/runs/<run>/)."""


def peak_mb(path: Path | str) -> float | None:
    """Return a benchmark's last `max_rss` (MB), or None."""
    try:
        with Path(path).open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    except OSError:
        return None
    if not rows:
        return None
    try:
        return float(rows[-1]["max_rss"])
    except (KeyError, TypeError, ValueError):
        return None


def padded(peak: float) -> int:
    """Return `peak` (MB) with `MARGIN`, rounded up to `STEP`."""
    return int(math.ceil(peak * MARGIN / STEP) * STEP)


def _fields(wildcards: Any) -> dict[str, str]:
    """Return a job's wildcards by name."""
    if hasattr(wildcards, "items"):
        return {k: str(v) for k, v in wildcards.items()}
    return {k: str(v) for k, v in vars(wildcards).items()}


def from_benchmark(
    pattern: str,
    minimum: int,
    like: Iterable[str] | Iterable[Iterable[str]] = (),
) -> Callable[..., int]:
    """Return a rule's `mem_mb`: its job's last peak, or the rule's.

    Parameters
    ----------
    pattern : str
        The rule's benchmark path, with its wildcards.
    minimum : int
        The least the rule's jobs take (MB).
    like : iterable of str, or of iterables of str
        The wildcards a job's peak may be taken across before it has its
        own (another checkpoint, another code key); several sets are
        tried in order, the first with a peak taken.

    Returns
    -------
    callable
        `mem_mb(wildcards, attempt)`, doubling at each attempt.
    """
    given = list(like)
    sets = (
        [tuple(given)]
        if all(isinstance(x, str) for x in given)
        else [tuple(x) for x in given]
    )

    def mem_mb(wildcards: Any, attempt: int = 1) -> int:
        fields = _fields(wildcards)
        own = peak_mb(pattern.format(**fields))
        peaks = [own] if own is not None else []
        for names in sets:
            if peaks or not names:
                break
            starred = {k: ("*" if k in names else v) for k, v in fields.items()}
            found = (
                peak_mb(p)
                for p in glob.glob(pattern.format(**starred))  # noqa: PTH207
            )
            peaks = [p for p in found if p is not None]
        base = max([minimum, *(padded(p) for p in peaks)])
        return base * 2 ** (max(1, attempt) - 1)

    return mem_mb


def trainer_mb(root: Path | str | None) -> int:
    """Return the memory (MB) a trainer is kept on this machine.

    The most any run's segment under `root` peaked at, with `MARGIN`,
    else `TRAINER_MIN_MB`: at least what the next segment asks for, as
    its rule takes the peaks of the run's other segments before it has
    its own.
    """
    found = (
        glob.glob(  # noqa: PTH207
            str(Path(root, "runs", "*", TRAINER_BENCHMARK.format(n="*")))
        )
        if root
        else []
    )
    peaks = [p for p in map(peak_mb, found) if p is not None]
    return max([TRAINER_MIN_MB, *(padded(p) for p in peaks)])


SIDE_MEM = "side_mem_mb"
"""The pool the jobs beside the trainers share (`flowlib.machine.SIDE_MEM`)."""


def _value(x: Any) -> Any:
    """Return a pool entry's value: Snakemake's parsed resource, or as given."""
    return getattr(x, "value", x)


def reserve_mb(pool: Mapping[str, Any]) -> int | None:
    """Return the memory (MB) kept for each trainer in Snakemake's pool.

    The pool's `mem_mb` less the `side_mem_mb` the jobs beside the
    trainers share, for each `gpu` slot: what `trainer_mb` kept at
    launch, as the scheduler holds it for the whole run. None without a
    side share (a cluster, or nothing kept), where no claim is capped.
    """
    side = _value(pool.get(SIDE_MEM))
    total = _value(pool.get("mem_mb"))
    if not isinstance(side, int) or not isinstance(total, int):
        return None
    slots = _value(pool.get("gpu"))
    return (total - side) // max(1, slots if isinstance(slots, int) else 1)


def within(
    mem_mb: Callable[..., int], reserve: int | None
) -> Callable[..., int]:
    """Return a trainer's `mem_mb` capped at the `reserve` made at launch.

    The jobs beside the trainers may hold all but `reserve` of the pool,
    and take what frees as soon as it does, so a trainer claiming more
    would never be scheduled. One that needs more claims `reserve`, its
    launcher waits for the whole need (`flowlib.launch`), and the
    scheduler's log says so, once a job: restarting the workflow keeps
    the larger figure (`trainer_mb`). With no reserve, `mem_mb` itself.
    """
    if reserve is None:
        return mem_mb
    said: set[tuple[tuple[str, str], ...]] = set()

    @functools.wraps(mem_mb)
    def capped(wildcards: Any, *args: Any, **kwargs: Any) -> int:
        need = mem_mb(wildcards, *args, **kwargs)
        if need <= reserve:
            return need
        key = tuple(sorted(_fields(wildcards).items()))
        if key not in said:
            said.add(key)
            job = " ".join(f"{k}={v}" for k, v in key)
            print(
                f"memory: trainer {job} needs {need} MB, above the {reserve}"
                " MB kept for it at launch: it claims those, and its"
                f" launcher waits for {need} MB to be free; restart the"
                " workflow to keep more",
                file=sys.stderr,
                flush=True,
            )
        return reserve

    return capped
