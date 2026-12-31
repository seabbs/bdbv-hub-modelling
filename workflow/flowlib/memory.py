"""Each job's memory, from what it used last time.

A rule's `mem_mb` is `from_benchmark(<its benchmark path>, <minimum>)`:
the peak RSS (`max_rss`) of the job's own last Snakemake benchmark, with
`MARGIN` on top, or, before it has one, the most any job of the rule
alike in all but the `like` wildcards used, or else the rule's minimum.
Each retry after a job runs out of memory doubles it (the profiles'
`retries`). So the scheduler, on one machine or a cluster, holds each job
to what it needs, and no machine's figures are written in the config.

A cluster holds a job to its request, so there a rule's measured peak
(`CLUSTER_PEAK_MB`, with `MARGIN`), or its estimated floor
(`CLUSTER_FLOOR_MB`), is the least it asks for (`cluster_mb`): the Slurm
requests and the doctor's checks of the partitions both read it. There a
rule with no benchmark doubles its memory at each attempt too
(`per_attempt`), and no attempt asks for more than the largest node
(`NODE_MB`).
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

RUN_TRAINER_BENCHMARK = "train/benchmarks/train_run/part-{part}.tsv"
"""A trainer part's benchmark (rule train_run), in its run's folder."""


CLUSTER_PEAK_MB = {
    "train_segment": 14_800,
    "train_run": 14_800,
    "train_real": 14_800,
    "simulate_batch": 9_300,
    "score_germany_shard": 10_100,
    "score_run_germany_shard": 10_100,
    "ebola_run_forecast_shard": 6_000,
    "ft_check_forecast_shard": 6_000,
    "evaluate_base_shard": 6_000,
    "evaluate_checkpoint_shard": 6_000,
    "seven_day_check": 6_000,
    "validation_forecasts": 6_000,
    "validation_forecasts_base": 6_000,
    "validation_synthetic_shard": 6_000,
    "validation_synthetic_base_shard": 6_000,
    "validation_synthetic_reference_shard": 6_000,
    "validation_synthetic_baseline_shard": 6_000,
    "validation_scores": 13_100,
    "ebola_reference_skill": 13_100,
    "realdata_blocks_germany": 2_030,
    "realdata_blocks_sierra_leone": 5_410,
}
"""Each rule's peak RSS (MB) on archie (the v4 run, 48 cuts), or the
least it ran in on the LSHTM cluster. A segment's trainer peaked at
14.8 GB with `PEAK_CUT_WORKERS` cutting workers (n100, 73 minutes); the
real-data trainer is taken as one. A simulation batch peaked at 2.5 to
9.2 GB on the LSHTM cluster (20 batches, one core each, about 2 minutes
apiece). The scoring, validation-loss and synthetic
validation shards (`workflow/scripts/evaluate_offloaded.py` among them)
peaked near 6 GB each, but a German shard at 10.1 GB on the LSHTM
cluster (a smoke run). The Ebola reference skill table was killed in
8 GB, so it asks for twice that, as a retry would. The validation score
table was killed in 2 GB on Unicorn; its 16 GB request is an estimate,
not a measured peak. The German real-data blocks were killed at 2 GB on
Unicorn and peaked at 2,030 MB in 4 GB. The Sierra Leone ones peaked at 5.4 GB
over the whole step on a laptop (macOS, the RSS of the job and its two
cutting workers, 23 minutes); a cluster's figure may differ."""

CLUSTER_FLOOR_MB = {
    "ft_check_forecast_shard": 32_768,
    "ft_check_forecast": 8_192,
    "ft_check_scores": 8_192,
    "ebola_reference": 16_384,
    "ebola_run_skill": 4_096,
    "ebola_run_forecast_shard": 32_768,
    "score_germany_shard": 16_384,
    "score_run_germany_shard": 16_384,
    "score_germany": 4_096,
    "score_run_germany": 4_096,
    "german_report": 4_096,
    "ebola_backtest": 16_384,
}
"""The least (MB) a rule asks for on a cluster, where its peak is not
measured: estimates, twice the largest request each ran out of memory at
on the LSHTM cluster (a smoke run), where each peaked at its request. A
BDBV check shard ran out at 7.5 GB (a zero-shot model) and at 15 GB (a
baseline's peaked under 1 GB and takes no floor, `cluster_floor`), its
join at 4 GB, the Ebola reference unit at 8 GB and a run's Ebola
forecast shard at 16 GB. A run's Ebola skill scores only its
checkpoint's forecasts and peaked at 2.1 GB on a laptop: it takes about
twice that. A BDBV check model's scores peaked at 3.5 GB there over 8
releases, and take the same. A German shard ended
near its 7.7 GB request where another peaked at 10.1 GB: 16 GB gives
that peak headroom. A run's German gather ran out at 2 GB and finished
at 4 GB; the reference's gather runs the same code. A run's German
report was killed at 2 GB on Unicorn and reached 2.2 GB in 16 GB before
another error stopped it, so its 4 GB is an estimate. The paper's Ebola
backtest was killed on Unicorn at 2, 4 and 8 GB (the default, doubled at
each retry), so it takes twice the last. A measured peak, with `MARGIN`,
replaces an estimate once it is larger."""

NODE_MB: int | None = None
"""The memory (MB) of the cluster's largest node, which no attempt asks
past (`compute.node_mem_mb`, set by the workflow on a cluster); None
elsewhere, or where the site's partitions are not known."""

PEAK_CUT_WORKERS = 3
"""The cutting workers beside the trainer when it was measured."""

CUT_WORKER_MB = 1536
"""The memory (MB) each further cutting worker adds: one process with the
simulations it cuts (an estimate; its import alone is about 0.2 GB)."""

TRAINERS = ("train_segment", "train_run")
"""The rules whose threads are the trainer and its cutting workers."""


def cluster_mb(rule: str, threads: int = 1) -> int:
    """Return the least memory (MB) `rule` asks for on a cluster.

    Its measured peak (`CLUSTER_PEAK_MB`) with `MARGIN`; a trainer's
    with `CUT_WORKER_MB` for each cutting worker (its `threads` less
    one) past `PEAK_CUT_WORKERS`; at least its `CLUSTER_FLOOR_MB`. 0 for
    a rule in neither.
    """
    floor = CLUSTER_FLOOR_MB.get(rule, 0)
    peak = CLUSTER_PEAK_MB.get(rule)
    if peak is None:
        return floor
    if rule in TRAINERS:
        peak += max(0, threads - 1 - PEAK_CUT_WORKERS) * CUT_WORKER_MB
    return max(floor, padded(peak))


def cluster_rules() -> list[str]:
    """Return the rules with a least request on a cluster (`cluster_mb`)."""
    return list(dict.fromkeys([*CLUSTER_PEAK_MB, *CLUSTER_FLOOR_MB]))


Cluster = str | None | Callable[[Any], str | None]
"""A rule's cluster floor (`from_benchmark`): the rule whose `cluster_mb`
its jobs ask for at least, None for none, or a job's own (`cluster_floor`)."""


def cluster_floor(
    rule: str | None, applies: Callable[[Any], bool]
) -> Callable[[Any], str | None]:
    """Return a cluster floor that holds only for the jobs `applies` takes.

    `rule` (None off a cluster) for a job whose wildcards `applies`
    accepts, else None: so a rule whose jobs differ (a baseline beside a
    Chronos-3 model) asks for its measured floor only where it was
    measured, and the rest ask for their own peak.
    """

    def floor(wildcards: Any) -> str | None:
        return rule if rule and applies(wildcards) else None

    return floor


def grown(base: int, attempt: int) -> int:
    """Return `base` (MB) doubled at each attempt after the first.

    At most `NODE_MB` where it is known, though never below `base`, so a
    request past the node's memory is the doctor's to flag.
    """
    need = base * 2 ** (max(1, attempt) - 1)
    if NODE_MB is not None:
        need = min(need, max(base, NODE_MB))
    return need


def per_attempt(minimum: int, cluster: str | None = None) -> Callable[..., int]:
    """Return the `mem_mb` of a rule with no benchmark.

    `minimum`, on a cluster at least the `cluster` rule's `cluster_mb`,
    doubled at each attempt (`grown`).
    """

    # Snakemake passes the job's wildcards first, unused here.
    def mem_mb(wildcards: Any, attempt: int = 1, threads: int = 1) -> int:  # noqa: ARG001
        floor = cluster_mb(cluster, threads) if cluster else 0
        return grown(max(minimum, floor), attempt)

    return mem_mb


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
    cluster: Cluster = None,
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
    cluster : str or callable, optional
        On a cluster, the rule whose measured peak (`cluster_mb`, at the
        job's threads) is the least it asks for; or a function of the
        job's wildcards giving it, or None (`cluster_floor`).

    Returns
    -------
    callable
        `mem_mb(wildcards, attempt, threads)`, doubling at each attempt
        (`grown`).
    """
    given = list(like)
    sets = (
        [tuple(given)]
        if all(isinstance(x, str) for x in given)
        else [tuple(x) for x in given]
    )

    def mem_mb(wildcards: Any, attempt: int = 1, threads: int = 1) -> int:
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
        rule = cluster(wildcards) if callable(cluster) else cluster
        floor = cluster_mb(rule, threads) if rule else 0
        base = max([minimum, floor, *(padded(p) for p in peaks)])
        return grown(base, attempt)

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
