"""One trainer job a run, on Slurm (`SLURM_TRAINER=run`).

The run's trainer (`train_run` in rules/finetune.smk) holds one GPU for
every segment still to train, in turn, with the segment's own commands
(`prepare_segment.py`, then `finetune-stream --until N`), so its
checkpoints are those one job a segment makes. It is a Snakemake
checkpoint in parts: a part trains until the next segment would not end
before its time limit (`fits`), then records what it trained
(`record`), and the run plans another part while a segment is left
(`next_part`). A part ended by its limit fails, and its retry resumes
from the trainer's own saves, as a segment's does.

Each checkpoint is the output of a local job on the controller
(`await_segment`) that waits for it to land whole (`landed`), so its
scoring starts while the trainer goes on. The wait gives up once no
run's trainer has been queued or running for `GRACE_S` (`queued`, from
Snakemake's markers of the parts it has submitted): runs train one
after another, so a run's checkpoints wait while another trains.
Standard library only.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib.markers import checkpoint_problem
from flowlib.updaterun import marked

LEAD_S = 30 * 60
"""Seconds before its time limit by which a part ends its last segment:
the trainer's last save and the job's end."""

MARGIN = 1.25
"""How much longer than the slowest per-outbreak rate seen in the part a
segment is planned to take."""

POLL_S = 60
"""Seconds between a waiting checkpoint's looks."""

GRACE_S = 15 * 60
"""Seconds a checkpoint waits with no run's trainer queued or running
before it gives up."""

PARTS = "trainer"
"""The folder of a run's trainer parts, in its training folder."""


def part_file(train: str | Path, part: int | str) -> str:
    """Return part `part`'s record in training folder `train`."""
    return f"{train}/{PARTS}/part-{part}.json"


def parts_done(train: str | Path) -> int:
    """Return how many parts of the run's trainer have ended, in order."""
    k = 0
    while Path(part_file(train, k + 1)).is_file():
        k += 1
    return k


def next_part(train: str | Path, saved: Iterable[bool]) -> int | None:
    """Return the trainer part to plan, or None when nothing is left.

    `saved` says, for each prefix within reach, whether its checkpoint
    is saved: with one unsaved, the part after those that have ended.
    """
    if all(saved):
        return None
    return parts_done(train) + 1


def segments(
    prefixes: Iterable[int],
    prev: Mapping[int, int | None],
    saved: Callable[[int], bool],
) -> list[tuple[int, int | None]]:
    """Return the segments a part trains, in order: each with its prev.

    The prefixes within reach whose checkpoint is not saved.
    """
    return [(n, prev[n]) for n in sorted(prefixes) if not saved(n)]


def outbreaks(n: int, prev: int | None) -> int:
    """Return the outbreaks segment n trains: those past its prev."""
    return n - (prev or 0)


def fits(
    rate: float | None, todo: int, left: float, margin: float = MARGIN
) -> bool:
    """Whether a segment of `todo` outbreaks ends in `left` seconds.

    At `rate` seconds an outbreak, with `margin`; a part's first segment
    (no `rate` yet) always starts, so every part trains.
    """
    if rate is None:
        return True
    return rate * todo * margin <= left


def slowest(rate: float | None, seconds: float, todo: int) -> float:
    """Return the slowest seconds an outbreak: `rate` or this segment's."""
    this = seconds / max(todo, 1)
    return this if rate is None else max(rate, this)


def record(
    path: str | Path, part: int, trained: Iterable[int], stopped: str
) -> None:
    """Write a part's record: what it trained and why it ended.

    `stopped` is `done` (no segment left) or `time` (the next would not
    end before its limit).
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = {"part": part, "trained": list(trained), "stopped": stopped}
    Path(path).write_text(json.dumps(out) + "\n")


def landed(train: str | Path, n: int | str) -> bool:
    """Whether checkpoint n is saved whole, with its state."""
    return checkpoint_problem(Path(train, f"n{n}"), str(n)) is None


def queued(incomplete: str | Path) -> bool:
    """Whether a part of any run's trainer is queued or running.

    Snakemake marks a job's outputs in `incomplete` from its submission
    until it ends or fails (`updaterun.marked`). Any run's: runs train
    one after another, so a run's checkpoints wait while another trains.
    """
    return any(
        Path(p).name.startswith("part-")
        and Path(p).parent.name == PARTS
        and Path(p).parent.parent.name == "train"
        for p in marked(incomplete)
    )


def wait(
    is_landed: Callable[[], bool],
    alive: Callable[[], bool],
    poll: float = POLL_S,
    grace: float = GRACE_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait until a checkpoint lands; False once its trainer is gone.

    Gone: `alive` false at every look for `grace` seconds.
    """
    gone_since = None
    while True:
        if is_landed():
            return True
        if alive():
            gone_since = None
        else:
            now = clock()
            gone_since = now if gone_since is None else gone_since
            if now - gone_since >= grace:
                return False
        sleep(poll)


def main(argv: list[str]) -> int:
    """`await TRAIN N INCOMPLETE`: wait for checkpoint n of `TRAIN`."""
    if len(argv) != 4 or argv[0] != "await":
        print(__doc__, file=sys.stderr)
        return 2
    _, train, n, incomplete = argv
    print(f"waiting for {train}/n{n}", flush=True)
    ok = wait(lambda: landed(train, n), lambda: queued(incomplete))
    if ok:
        print(f"n{n} landed", flush=True)
        return 0
    print(
        f"no run's trainer has been queued or running for "
        f"{GRACE_S // 60} minutes; {train}/n{n} will not land in this run",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
