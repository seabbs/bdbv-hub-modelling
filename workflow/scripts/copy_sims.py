"""Bring finished simulation rounds from one ROOT to another.

    python3 workflow/scripts/copy_sims.py OLD_ROOT NEW_ROOT
        [--rounds "70 71"] [--where-run-lives]

So a run under a new ROOT reads the rounds the old one simulated
(`task workflow:copy-sims FROM=<old ROOT> ROOT=<new ROOT>`). With
`--where-run-lives` it runs on the host CLUSTER names, in the checkout
there. Start the run under the new ROOT once this has ended.

A round is copied if every one of its batches is whole
(`flowlib.markers.batch_problem`): its batches, then the records, manifest,
QC and READY it has. Without those the workflow makes them from the
batches; it never simulates a batch whose files are in. The test round
(`grid_rounds.test_round`) is held out and never copied.

A batch's files are hard links on one filesystem, else copies with their
times: the simulator moves each into place and nothing writes to one
after. The rest are copies. A batch's settings go last, then the round's
READY, so a copy stopped part way leaves a batch or round that is not
finished, and running this again completes it. Nothing whole under the new
ROOT is replaced, and the old ROOT is only read. Standard library only.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CHECKOUT / "workflow"), str(CHECKOUT / "workflow/scripts")]

from flowlib import localconfig, markers, segments  # noqa: E402

CONFIG = CHECKOUT / "workflow" / "config.yaml"
SCRIPT = "workflow/scripts/copy_sims.py"

LAST = ("seeds.txt", "READY")
"""What says a round is ready, placed after the rest."""


def setting(section: str, key: str) -> int:
    """Return a whole number of the workflow config.

    Read as text, as a login node's python has no YAML. Stops where there
    is none, as without the test round it cannot be left out.
    """
    inside = False
    for line in CONFIG.read_text().splitlines():
        if line[:1] not in ("", " ", "#"):
            inside = line.split("#")[0].rstrip() == f"{section}:"
        found = re.match(rf"^  {key}:\s*(\d+)\s*(#.*)?$", line)
        if inside and found:
            return int(found[1])
    raise SystemExit(f"{CONFIG} has no {section}.{key}")


def round_seeds(round_: int) -> list[int]:
    """Return a round's batch seeds."""
    return segments.round_seeds(
        round_, setting("simulate", "seed_base"), setting("simulate", "batches")
    )


def batch_files(sims: Path, seed: int) -> list[Path]:
    """Return a batch's files, its settings last."""
    names = [f"latent-{seed}.csv.gz", f"counts-{seed}.csv.gz"]
    if (sims / f"failures-{seed}.csv").exists():
        names.append(f"failures-{seed}.csv")
    return [sims / n for n in (*names, f"settings-{seed}.csv")]


def same(a: Path, b: Path) -> bool:
    """Return whether `b` is `a`, linked or copied."""
    if not b.exists():
        return False
    x, y = a.stat(), b.stat()
    return os.path.samestat(x, y) or (
        x.st_size == y.st_size and abs(x.st_mtime - y.st_mtime) < 2
    )


def place(src: Path, dst: Path, link: bool) -> None:
    """Put `src` at `dst` in one step.

    A hard link if asked and possible, else a copy with its times.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.copying")
    tmp.unlink(missing_ok=True)
    real = os.path.realpath(src)
    try:
        if not link:
            raise OSError
        os.link(real, tmp)
    except OSError:
        shutil.copy2(real, tmp)
    tmp.replace(dst)
    # A link moved onto one to the same file stays where it was.
    tmp.unlink(missing_ok=True)


def copy_batch(old: Path, new: Path, seed: int) -> bool:
    """Bring one batch over; return whether the new ROOT holds it.

    False where the new ROOT has a whole batch of its own, which is kept.
    """
    files = batch_files(old, seed)
    if not all(same(f, new / f.name) for f in files):
        if markers.batch_problem(new, str(seed)) is None:
            return False
        # The settings say a batch is in, so none stand while it changes.
        (new / files[-1].name).unlink(missing_ok=True)
        for log in sorted((old / "logs").glob(f"{seed}.*log")):
            place(log, new / "logs" / log.name, link=False)
        for f in files:
            if not same(f, new / f.name):
                place(f, new / f.name, link=True)
    return True


def copy_round(old: Path, new: Path, seeds: Sequence[int]) -> bool:
    """Bring one finished round over; return whether all of it is the old's."""
    held = [copy_batch(old / "sims", new / "sims", seed) for seed in seeds]
    if not all(held):
        return False
    made = [
        *(old / "records" / f"record-{s}.csv" for s in seeds),
        *(old / "arrived" / f"{s}.done" for s in seeds),
        old / "manifest.csv",
        *sorted((old / "qc").rglob("*")),
        *(old / name for name in LAST),
    ]
    for f in made:
        to = new / f.relative_to(old)
        if f.is_file() and not to.exists():
            place(f, to, link=False)
    return True


def problem(sims: Path, seeds: Sequence[int]) -> str | None:
    """Return why a round is not finished, or None if it is."""
    found = (markers.batch_problem(sims, str(s)) for s in seeds)
    return next((p for p in found if p), None)


def copy(old: Path, new: Path, asked: Sequence[int]) -> int:
    """Bring the rounds `asked` (empty: every finished one) to `new`."""
    test = setting("grid_rounds", "test_round")
    if not (old / "rounds").is_dir():
        print(f"{old} has no rounds", file=sys.stderr)
        return 1
    if old.resolve() == new.resolve():
        print(f"{old} and {new} are one ROOT", file=sys.stderr)
        return 1
    there = {
        int(p.name[1:])
        for p in (old / "rounds").iterdir()
        if re.fullmatch(r"r\d+", p.name) and (p / "sims").is_dir()
    }
    copied = 0
    for r in sorted(set(asked) or there - {test}):
        seeds = round_seeds(r)
        src, dst = (root / "rounds" / f"r{r}" for root in (old, new))
        if why := problem(src / "sims", seeds):
            print(f"r{r} is not finished, not copied: {why}", file=sys.stderr)
            continue
        whole = copy_round(src, dst, seeds)
        copied += 1
        print(
            f"r{r}: {len(seeds)} batches in {dst}"
            + ("" if whole else ", with the new ROOT's own kept")
        )
    return 0 if copied and copied >= len(set(asked)) else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Copy the rounds, here or where the run lives."""
    parser = argparse.ArgumentParser(prog="copy_sims.py")
    parser.add_argument("old", help="the ROOT holding the rounds")
    parser.add_argument("new", help="the ROOT they go to")
    parser.add_argument("--rounds", default="", help="these alone")
    parser.add_argument("--where-run-lives", action="store_true")
    args = parser.parse_args(argv)
    asked = [int(r) for r in args.rounds.replace(",", " ").split()]
    if (test := setting("grid_rounds", "test_round")) in asked:
        print(f"round {test} is held out: never copied", file=sys.stderr)
        return 1
    if args.where_run_lives:
        import hpc

        if there := hpc.where(localconfig.read()):
            command = shlex.join(
                ["python3", SCRIPT, args.old, args.new, "--rounds", args.rounds]
            )
            return subprocess.run(hpc.on_cluster(*there, command)).returncode
    old, new = (
        Path(os.path.expandvars(p)).expanduser() for p in (args.old, args.new)
    )
    return copy(old, new, asked)


if __name__ == "__main__":
    raise SystemExit(main())
