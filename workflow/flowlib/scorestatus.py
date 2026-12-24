"""What a run has scored, for `task workflow:status`, from its files alone.

Standard library only: a login node's Python has no packages. Each score
leaves a file once it is whole, so a table of those files says which are
in; the controller's log gives the steps done, running, waiting and
failed (`flowlib.dashboard.progress`).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from flowlib.dashboard import progress

COLUMNS = ("loss", "simulations", "Germany", "Ebola")
"""What is scored: the validation loss, the validation simulations'
forecasts, and the German and Ebola data."""

CHECKPOINT = (
    "train/{ck}/held-out.json",
    "train/{ck}/validation-synthetic.csv.gz",
    "scores/germany-days/{ck}.done",
    "scores/ebola-hub/{ck}.done",
)
"""A checkpoint's file for each of `COLUMNS`, under its run."""

START = "train/evals/step-0000000"
"""A run's validation loss before training, zero-shot's: `.json`, and its
shards in `-shards`."""

SYNTHETIC_KEY = re.compile(r"CHRONOS_SIZE=(\w+)\b[^\n]*?/zero-shot-(\w{12})/")
"""A zero-shot shard's command: its size, and its forecasts' key."""


def controller_log(root: Path) -> str:
    """Return the text of ROOT's newest controller log, "" if none."""
    logs = sorted(
        (root / "logs").glob("controller-*.log"),
        key=lambda p: p.stat().st_mtime,
    )
    return logs[-1].read_text(errors="replace") if logs else ""


def steps(log: str) -> str:
    """Return the line of a controller log's steps by state, "" if none."""
    got = progress.parse(log)
    if not got.total:
        return ""
    n = {s: sum(r[s] for r in got.rules.values()) for s in progress.STATES}
    return (
        f"Steps: {got.done} of {got.total} done "
        f"({100 * got.done / got.total:.0f}%), {n['running']} running, "
        f"{n['queued']} waiting, {n['failed']} failed"
    )


def saved(run: Path) -> list[str]:
    """Return a run's saved checkpoints, `n<N>`, in order."""
    names = {p.parent.name for p in run.glob("train/n*/settings.json")}
    return sorted(
        (n for n in names if n[1:].isdigit()), key=lambda n: int(n[1:])
    )


def scored(run: Path, ck: str, name: str) -> bool:
    """Return whether a checkpoint's score, a file of `CHECKPOINT`, is in.

    Its loss is once every shard is done, joined or not: as many as the
    run's step 0 was scored in.
    """
    if (run / name.format(ck=ck)).is_file():
        return True
    if name != CHECKPOINT[0] or not (run / f"{START}.json").is_file():
        return False
    shards = len(list((run / f"{START}-shards").glob("*.pkl")))
    done = len(list((run / "train" / ck / "held-out-shards").glob("*.pkl")))
    return 0 < shards <= done


def zero_shot(root: Path, log: str) -> Iterator[list[str]]:
    """Yield a row for each size's zero-shot model: `yes`, `no` or `?`.

    A size is one the runs here train. `?` is the simulations' where the
    log does not name their folder.
    """
    keys = dict(SYNTHETIC_KEY.findall(log))
    sizes: dict[str, list[Path]] = {}
    for run in sorted(root.glob("runs/*/")):
        size = run.name.split("-")[0]
        sizes.setdefault(
            size if size in ("tiny", "mini") else "base", []
        ).append(run)
    for size, runs in sorted(sizes.items()):
        label = "reference" if size == "base" else f"reference-{size}"
        folder = root / "validation-synthetic" / f"zero-shot-{keys.get(size)}"
        done = [
            any((r / f"{START}.json").is_file() for r in runs),
            (folder / "zero-shot.csv.gz").is_file(),
            (root / f"scores/germany-days/{label}.done").is_file(),
            (root / f"scores/ebola-skill/{label}.csv").is_file(),
        ]
        row = ["yes" if d else "no" for d in done]
        if size not in keys:
            row[1] = "?"
        yield [f"zero-shot {size}", *row]


def fine_tuned(root: Path) -> Iterator[list[str]]:
    """Yield a row for each run: its checkpoints with each score."""
    for run in sorted(root.glob("runs/*/")):
        if names := saved(run):
            yield [
                run.name,
                *(
                    " ".join(n for n in names if scored(run, n, f)) or "none"
                    for f in CHECKPOINT
                ),
            ]


def summary(root: Path | str) -> str:
    """Return ROOT's steps by state, then a table of the scores in."""
    where = Path(root).expanduser()
    log = controller_log(where)
    lines = [line] if (line := steps(log)) else []
    rows = [*zero_shot(where, log), *fine_tuned(where)]
    if rows:
        table = [["Scores in", *COLUMNS], *rows]
        widths = [max(map(len, column)) for column in zip(*table, strict=True)]
        lines += [
            "  ".join(
                c.ljust(w) for c, w in zip(row, widths, strict=True)
            ).rstrip()
            for row in table
        ]
    return "\n".join(lines)
