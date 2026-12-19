"""Move a live run's worktree to newer code without breaking its training.

    LOCAL_CONFIG=<run folder>/local.env task workflow:update-run [-- --switch]

What it checks and how it switches: workflow/README.md, Moving a live run
to newer code. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

from flowlib import localconfig, updaterun  # noqa: E402

TRAINER_PACKAGES = (
    "torch",
    "peft",
    "transformers",
    "accelerate",
    "chronos-forecasting",
    "safetensors",
)
"""Locked packages the trainer runs on; a change is reported, not refused."""

POLL = 15
"""Seconds between checks while waiting for the safe point."""


def say(text: str, notes: str = "") -> None:
    """Print a timestamped line, and append it to the notes file if set."""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} update-run: {text}"
    print(line, flush=True)
    if notes:
        with Path(notes).open("a") as f:
            f.write(f"- {datetime.now():%H:%M} update-run: {text}\n")


def git(*args: str, cwd: Path = ROOT, check: bool = True) -> str:
    """Run git in `cwd` and return its output."""
    out = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    if check and out.returncode:
        raise SystemExit(f"git {' '.join(args)} failed:\n{out.stderr.strip()}")
    return out.stdout.strip()


def candidate(base: str, commits: list[str]) -> tuple[Path, str]:
    """Make the candidate head in `<worktree>-update`; return it and its sha."""
    remote = base.split("/", 1)[0] if "/" in base else ""
    if remote and remote in git("remote").split():
        git("fetch", "-q", remote)
    where = ROOT.parent / f"{ROOT.name}-update"
    if not where.exists():
        git("worktree", "add", "--detach", str(where), base)
    git("checkout", "-q", "--detach", base, cwd=where)
    git("reset", "-q", "--hard", base, cwd=where)
    for c in commits:
        merged = subprocess.run(
            ["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=where
        ).returncode
        if merged == 0:
            continue
        picked = subprocess.run(
            ["git", "cherry-pick", c], cwd=where, capture_output=True, text=True
        )
        if picked.returncode:
            git("cherry-pick", "--abort", cwd=where, check=False)
            raise SystemExit(
                f"commit {c} does not apply on {base}:\n{picked.stderr}"
            )
    return where, git("rev-parse", "HEAD", cwd=where)


def dry_run(where: Path, log: Path) -> tuple[int, str]:
    """Dry-run a worktree's tick into `log`; return its exit code and text."""
    with log.open("w") as f:
        rc = subprocess.run(
            [sys.executable, "workflow/scripts/tick.py", "--dry-run"],
            cwd=where,
            stdout=f,
            stderr=subprocess.STDOUT,
        ).returncode
    return rc, log.read_text()


def kind_at(where: Path) -> updaterun.Kind:
    """Ask the candidate's code what a segment's resume would do."""

    def kind(
        train_state: str,
        prev: str | None,
        prev_n: int | None,
        n: int | None = None,
    ) -> str:
        train = str(Path(train_state).parent)
        cmd = [sys.executable, "workflow/scripts/prepare_segment.py", train]
        if prev_n is not None:
            cmd += ["--prev", str(prev), "--prev-n", str(prev_n)]
        if n is not None:
            cmd += ["--n", str(n)]
        out = subprocess.run(
            [*cmd, "--check"], cwd=where, capture_output=True, text=True
        )
        if out.returncode:
            lines = out.stderr.strip().splitlines()
            return f"error: {lines[-1] if lines else 'no output'}"
        return out.stdout.strip().removeprefix("state:").strip()

    return kind


TRAINER = (
    "import json, sys\n"
    "from nowcastutils import stages\n"
    "v = sys.argv[1]\n"
    "print(json.dumps([stages.stage_value('trainer', '.', v), "
    "stages.stage_parts('trainer', '.', v)]))"
)
"""Print the trainer's code key and parts in a checkout, for a variant."""


def trainer_code(checkout: Path, variant: str) -> tuple[Any, dict[str, str]]:
    """Return the trainer's code key and parts in `checkout`.

    Run in the checkout's own environment, as this script's python has
    no packages.
    """
    got = subprocess.run(
        ["uv", "run", "python", "-c", TRAINER, variant],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    )
    key, parts = json.loads(got.stdout.strip().splitlines()[-1])
    return key, parts


def code_refusals(
    root: str, head: str, cand: str, where: Path | None = None
) -> list[str]:
    """Return the saved checkpoints whose hashed code the candidate changes.

    A checkpoint keyed by the trainer's code key is checked against the
    key in the candidate's worktree `where`.
    """
    changed = set(git("diff", "--name-only", head, cand).split())
    found: dict[tuple[str, str], tuple[Any, dict[str, str]]] = {}

    def trainer_at(variant: str) -> Any:
        def side(name: str) -> tuple[Any, dict[str, str]]:
            checkout = ROOT if name == "head" else where
            if checkout is None:
                return None, {}
            if (name, variant) not in found:
                found[name, variant] = trainer_code(checkout, variant)
            return found[name, variant]

        return side

    def texts(path: str) -> tuple[str, str]:
        return (
            git("show", f"{head}:{path}", check=False),
            git("show", f"{cand}:{path}", check=False),
        )

    out = []
    for run in sorted(Path(root, "runs").glob("*/train")):
        saved = sorted(
            run.glob("n*/settings.json"),
            key=lambda p: (
                int(p.parent.name[1:]) if p.parent.name[1:].isdigit() else -1
            ),
        )
        if not saved:
            continue
        settings = json.loads(saved[-1].read_text())
        names = updaterun.code_changes(
            settings.get("code_sha256", {}),
            settings.get("code_paths", {}),
            changed,
            texts,
            trainer_at(str(settings.get("code_variant", ""))),
        )
        if names:
            out.append(
                f"trainer code the run's checkpoints hash changes "
                f"({saved[-1].parent}): {', '.join(names)}"
            )
    return out


def package_changes(head: str, cand: str) -> list[str]:
    """Return the trainer's locked packages whose version changes."""

    def versions(rev: str) -> dict[str, str]:
        text = git("show", f"{rev}:uv.lock", check=False)
        if not text:
            return {}
        return {
            p["name"]: p.get("version", "")
            for p in tomllib.loads(text).get("package", [])
        }

    old, new = versions(head), versions(cand)
    return [
        f"{name} {old.get(name)} -> {new.get(name)}"
        for name in TRAINER_PACKAGES
        if old.get(name) != new.get(name)
    ]


def check(cfg: dict[str, str], notes: str) -> tuple[Path, str] | None:
    """Make and check the candidate; return it if the run may move to it."""
    commits = cfg.get("UPDATE_COMMITS", "").split()
    base = cfg.get("UPDATE_BASE") or "origin/main"
    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("the run's worktree has uncommitted changes")
    where, cand = candidate(base, commits)
    say(
        f"candidate {cand[:9]} ({base} + {len(commits)} local) in {where}",
        notes,
    )
    logs = ROOT / "output" / "update-run"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    rc_cur, cur = dry_run(ROOT, logs / f"{stamp}-current.log")
    rc_new, new = dry_run(where, logs / f"{stamp}-candidate.log")
    current, planned = updaterun.parse(cur), updaterun.parse(new)
    print(updaterun.report(current, planned))
    why = []
    if rc_cur:
        why.append(f"the running head's dry run failed (exit {rc_cur})")
    if rc_new:
        why.append(f"the candidate's dry run failed (exit {rc_new})")
    why += updaterun.refusals(planned, kind_at(where))
    why += code_refusals(cfg["ROOT"], head, cand, where)
    for change in package_changes(head, cand):
        print(f"note: trainer package changes: {change}")
    counts = updaterun.counts(planned)
    summary = ", ".join(f"{r} {n}" for r, n in sorted(counts.items()))
    say(f"dry runs in {logs}/{stamp}-*.log; candidate plans {summary}", notes)
    if why:
        for w in why:
            print(f"REFUSED: {w}")
        say(f"refused {cand[:9]}: {'; '.join(why)}", notes)
        return None
    say(f"candidate {cand[:9]} passes: no finished training job reruns", notes)
    return where, cand


def pids(match: str, dry: bool = True) -> list[int]:
    """Return the pids of processes whose command line contains `match`.

    With `dry=False`, Snakemake dry runs (`-n`) are left out.
    """
    out = subprocess.run(
        ["ps", "-eo", "pid=,args="], capture_output=True, text=True
    ).stdout
    found = []
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if match not in args or int(pid) == os.getpid():
            continue
        if not dry and " -n " in f" {args} ":
            continue
        found.append(int(pid))
    return found


def coordinators() -> list[int]:
    """Return the coordinators running from this worktree."""
    out = []
    for pid in pids("workflow/scripts/coordinate.py"):
        try:
            if Path(f"/proc/{pid}/cwd").resolve() == ROOT:
                out.append(pid)
        except OSError:
            continue
    return out


def switch(
    cfg: dict[str, str], cand: str, args: argparse.Namespace, notes: str
) -> int:
    """Stop the run at its safe point, move the worktree and restart it."""
    root = cfg["ROOT"]
    snake = f"{ROOT}/.venv/bin/snakemake"
    trainer = f"{ROOT}/.venv/bin/finetune-stream"
    incomplete = ROOT / ".snakemake" / "incomplete"
    stop = ROOT / "output" / "coordinator.stop"
    stop.touch()
    say("armed: coordinator.stop touched; Snakemake starts no new job", notes)
    asked: set[int] = set()
    safe = False
    rechecked = False
    while True:
        for pid in pids(snake, dry=False):
            if pid not in asked:
                # Snakemake's graceful stop: the running jobs finish.
                os.kill(pid, signal.SIGTERM)
                asked.add(pid)
        left = [] if safe else updaterun.unrecorded(incomplete, root)
        if not safe and updaterun.safe_point(pids(trainer), left):
            safe = True
            say(
                "safe point: no trainer runs, every saved checkpoint recorded",
                notes,
            )
            if args.interrupt_side_jobs:
                for pid in pids(snake, dry=False):
                    os.kill(pid, signal.SIGINT)
                say("side jobs interrupted (SIGINT to Snakemake)", notes)
        coords, snakes = coordinators(), pids(snake, dry=False)
        if updaterun.stopped(safe, coords, snakes):
            break
        if not safe and not coords and not snakes:
            # Nothing left can record a checkpoint or end a trainer: after
            # one more check the safe point never comes.
            if rechecked:
                why = left or [f"trainer pids {pids(trainer)}"]
                say(
                    "not restarting: no Snakemake or coordinator runs and the "
                    f"safe point is not reached: {why}",
                    notes,
                )
                return 1
            rechecked = True
        time.sleep(POLL)
    left = updaterun.unrecorded(incomplete, root)
    if left:
        say(f"not restarting: unrecorded checkpoints {left}", notes)
        return 1
    stop.unlink(missing_ok=True)
    if git("status", "--porcelain", "--untracked-files=no"):
        say("not restarting: the worktree has uncommitted changes", notes)
        return 1
    head = git("rev-parse", "HEAD")
    keep = f"update-run-before-{datetime.now():%Y%m%d-%H%M}"
    git("branch", keep, head)
    git("reset", "-q", "--hard", cand)
    say(f"moved {head[:9]} -> {cand[:9]} (old head kept as {keep})", notes)
    start = cfg.get("UPDATE_START") or (
        f"nohup task workflow:run >> {ROOT}/output/coordinator.log 2>&1 &"
    )
    rc = subprocess.run(["bash", "-c", start], cwd=ROOT).returncode
    say(f"started: {start} (exit {rc})", notes)
    return rc


def main(argv: list[str] | None = None) -> int:
    """Check the candidate head and, with --switch, move the run to it."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--switch", action="store_true")
    p.add_argument("--interrupt-side-jobs", action="store_true")
    args = p.parse_args(argv)
    cfg = localconfig.read()
    notes = cfg.get("UPDATE_NOTES", "")
    passed = check(cfg, notes)
    if passed is None:
        return 1
    if not args.switch:
        print("run again with --switch to move the run to it")
        return 0
    return switch(cfg, passed[1], args, notes)


if __name__ == "__main__":
    sys.exit(main())
