"""Training segments: one per checkpoint prefix, resumed in turn.

The continuous run (`finetune-stream`) checkpoints after the
first N outbreaks of its seed list, for each prefix N. The workflow runs
it once per prefix: segment N resumes from the trainer's state after the
prefix before and stops (`--until N`) once prefix N is saved. The
learning-rate schedule, step and batch position are in that state, so
the segments in turn are the one continuous run.

A batch (`simulate_batch`: `<n>` simulations from `<seed>`) holds the outbreaks
`<seed>-<index>` its settings file lists, so how many batches a prefix
needs is known only once they are simulated.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path


def segments(prefixes: Iterable[int]) -> list[tuple[int | None, int]]:
    """Return each prefix with the prefix it resumes from (None: base)."""
    ordered = sorted(set(prefixes))
    return list(zip([None, *ordered[:-1]], ordered, strict=True))


def check_chunks(
    prefixes: Iterable[int], chunk: int, outbreaks: int | None = None
) -> None:
    """Raise if a prefix does not end a training chunk.

    The trainer takes outbreaks in chunks of `chunk`, the last ending at
    the run's `outbreaks`, so it can stop cleanly only at a chunk's end.
    """
    bad = [p for p in prefixes if p % chunk and p != outbreaks]
    if bad:
        raise ValueError(
            f"prefixes {bad} do not end a chunk of {chunk} outbreaks"
        )


BATCH_SPAN = 10_000
"""Seeds after `seed_base` that `batch_priority` orders: rounds 0 to 99."""


def batch_priority(seed: int, base: float, seed_base: int) -> float:
    """Return a batch's job priority, earlier seeds higher, within `base`.

    Training reads batches in seed order, so a run over several rounds
    simulates them in that order. The fraction below one keeps batches
    between the trainer and scoring; seeds past `BATCH_SPAN` take `base`.
    """
    rank = min(max(seed - seed_base, 0), BATCH_SPAN)
    return base + 1 - (rank + 1) / (BATCH_SPAN + 1)


EVAL_MODES = ("local", "offload")
"""Where the trainer's validation-loss evaluation runs: in the trainer,
or in the `evaluate` rules on whichever machine `WORKER_GROUPS` gives
that group.
Must match `EVAL_MODES` in nowcastfoundation.finetune.stream (tested)."""


def check_eval(mode: str) -> None:
    """Raise if `mode` is not one of `EVAL_MODES`."""
    if mode not in EVAL_MODES:
        raise ValueError(
            f"finetune.eval: {mode} is not one of {', '.join(EVAL_MODES)}"
        )


ROUND_SEEDS = 100
"""Batch seeds each round has, `base` + 100 r on."""


def round_seeds(round_: int, base: int, batches: int) -> list[int]:
    """Return a round's first `batches` batch seeds, `base` + 100 r on.

    A round's seeds are its batches' seeds, each batch drawing its
    simulations independently from the grid.
    """
    first = base + ROUND_SEEDS * round_
    return list(range(first, first + batches))


def seeds_for(
    n: int, seeds: Sequence[int], kept: Callable[[int], int]
) -> list[int]:
    """Return the first seeds of `seeds` whose batches hold `n` outbreaks.

    `kept(seed)` gives a batch's outbreaks. It is asked
    in order and only until there are enough, so in a Snakemake input
    function it can wait on each batch through a checkpoint.
    """
    total = 0
    out = []
    for seed in seeds:
        if total >= n:
            break
        total += kept(seed)
        out.append(seed)
    if total < n:
        raise ValueError(f"the seed list holds only {total} outbreaks, not {n}")
    return out


def batch_outbreaks(settings: Path | str) -> int:
    """Return how many outbreaks a batch's settings file holds."""
    rows = Path(settings).read_text().splitlines()[1:]
    return len({r.split(",")[0] for r in rows if r.strip()})


def saved_state(state: Path) -> Path | None:
    """Return the folder the trainer would load its state from, if any.

    A save that stopped between its renames leaves the last state in
    `.old` (`stream.save_state`), and the trainer loads it from there.
    """
    for where in (state, state.with_suffix(".old")):
        if (where / "state.json").exists():
            return where
    return None


def _done(state: Path) -> int | None:
    where = saved_state(state)
    if where is None:
        return None
    return int(json.loads((where / "state.json").read_text())["done"])


def resume_kind(
    run: Path | str,
    prev: Path | str | None,
    prev_n: int | None,
    n: int | None = None,
) -> str:
    """Return what `resume_state` would do, changing nothing.

    "base" (first segment), "kept" (the run's own state has reached
    `prev_n`), "copied" (the state kept with that prefix replaces it) or
    "retrain". A segment retrains when its state has reached its own
    prefix `n` but checkpoint n is missing, as when the trainer stopped
    after its last save but before Snakemake recorded the job. That state
    cannot make the checkpoint again, so the segment resumes from the
    prefix before, or from the base model.

    Raises
    ------
    ValueError
        If there is no state at or past the prefix before.
    """
    run = Path(run)
    done = _done(run)
    saved = n is not None and (run.parent / f"n{n}" / "settings.json").exists()
    if n is not None and done is not None and done >= n and not saved:
        _check_prev(run, prev, prev_n)
        return "retrain"
    if prev_n is None:
        return "base"
    if done is not None and done >= prev_n:
        return "kept"
    _check_prev(run, prev, prev_n)
    return "copied"


def _check_prev(run: Path, prev: Path | str | None, prev_n: int | None) -> None:
    if prev_n is None:
        return
    if prev is None or not (Path(prev) / "state.json").exists():
        raise ValueError(
            f"no state at or past n{prev_n} to resume from: neither {run} "
            f"nor {prev}"
        )


def set_aside(run: Path, n: int) -> Path:
    """Move a state that cannot make checkpoint n beside the run's folder.

    It goes to `state.n<N>-unsaved` (then `-2`, `-3`, ...), never
    deleted, with any `.old` left by an interrupted save.
    """
    aside = run.with_name(f"{run.name}.n{n}-unsaved")
    i = 1
    while aside.exists():
        i += 1
        aside = run.with_name(f"{run.name}.n{n}-unsaved-{i}")
    old = run.with_suffix(".old")
    if run.exists():
        run.rename(aside)
        if old.exists():
            old.rename(aside / "old")
    elif old.exists():
        old.rename(aside)
    return aside


def resume_state(
    run: Path | str,
    prev: Path | str | None,
    prev_n: int | None,
    n: int | None = None,
) -> str:
    """Put the state a segment resumes from in the trainer's `run` folder.

    The trainer resumes from `run` (its `OUT/state`). That is kept if it
    has reached the prefix before, `prev_n`, as a segment that stopped
    part way, or a live run whose checkpoints kept no state, resumes
    from its own saves. Otherwise the state kept with that prefix
    (`prev`, `n<P>/state`) is copied in. A state at the segment's own
    prefix `n` without checkpoint n is set aside (`set_aside`) and the
    segment retrains from the prefix before, or from the base model.

    Returns
    -------
    str
        "base" (first segment), "kept", "copied" or "retrain".

    Raises
    ------
    ValueError
        If there is no state at or past the prefix before.
    """
    run = Path(run)
    kind = resume_kind(run, prev, prev_n, n)
    if kind in ("base", "kept"):
        return kind
    if kind == "retrain":
        assert n is not None
        set_aside(run, n)
        if prev_n is None:
            return kind
    shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(run.with_suffix(".old"), ignore_errors=True)
    shutil.copytree(prev, run)
    return kind


def reachable(n: int, seeds: Sequence[int], kept: Callable[[int], int]) -> bool:
    """Whether the seed list can hold `n` outbreaks."""
    try:
        seeds_for(n, seeds, kept)
    except ValueError:
        return False
    return True


def training_seeds(
    seed_file: Path | str | None,
    rounds: Iterable[int],
    seeds_of: Callable[[int], list[int]],
    held: Iterable[int] = (),
) -> list[int]:
    """Return a run's training seeds: `seed_file`'s, else its rounds'.

    Raise if any is one of `held`, the validation and test seeds, so no
    run trains on what scores it, whatever its seed file lists.
    """
    if seed_file:
        seeds = [int(s) for s in Path(seed_file).read_text().split()]
    else:
        seeds = [s for r in rounds for s in seeds_of(r)]
    clash = sorted(set(seeds) & {int(s) for s in held})
    if clash:
        raise ValueError(
            "training seeds include validation or test seeds: "
            + ", ".join(str(s) for s in clash)
        )
    return seeds


def available_seeds(
    order: Sequence[int], held: Iterable[int], listed: set[int] | None
) -> list[int]:
    """Return the training seeds whose batches can be had now, in order.

    `listed` None means this machine simulates them all. Else those
    before the first batch not listed, and none until every validation
    batch is listed.
    """
    if listed is None:
        return list(order)
    if not set(held) <= listed:
        return []
    for i, seed in enumerate(order):
        if seed not in listed:
            return list(order[:i])
    return list(order)


def outbreaks_or_full(settings: Iterable[Path | str], full: int) -> int:
    """Return the outbreaks of the first settings file found, else `full`."""
    for path in settings:
        if Path(path).exists():
            return batch_outbreaks(path)
    return full


def segment_seeds(
    n: int,
    order: Sequence[int],
    held: Sequence[int],
    kept: Callable[[int], int],
) -> list[int]:
    """Return segment n's seeds: n outbreaks, one spare, the validation."""
    need = seeds_for(n, order, kept)
    spare = list(order[len(need) : len(need) + 1])
    return need + spare + list(held)


def trainable(
    prefixes: Iterable[int],
    outbreaks: int,
    batch: int,
    order: Sequence[int],
    saved: Callable[[int], bool],
    kept: Callable[[int], int],
) -> list[int]:
    """Return the prefixes saved or within reach of the seed list.

    Each prefix but the run's last (`outbreaks`, every training
    simulation) needs a spare batch past it.
    """
    return [
        n
        for n in prefixes
        if saved(n) or reachable(n + batch * (n < outbreaks), order, kept)
    ]
