"""Run this machine's scheduled workflow targets once (one tick).

    python3 workflow/scripts/tick.py [--dry-run]

What a tick runs, and in what order, is `flowlib.schedule.plan`'s
(`SCHEDULE_TARGETS` in config/local.env). It is skipped when another
tick is running (a lock in output/) or there is too little memory or
disk (`MIN_FREE_GB`, `MIN_DISK_GB`). Before its steps it checks
Snakemake's incomplete markers on files that exist (`flowlib.markers`):
whole files have their metadata cleaned up, and any other stops the tick
with `HALT` and a notification line (`flowlib.notify`). `--dry-run` runs
each step's Snakemake command with `-n` instead, with no lock, room
check, status or cleanup, and prints what the marker check finds.
Standard library only, so a timer
can run it with any python3.
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

from flowlib import (  # noqa: E402
    localconfig,
    markers,
    notify,
    runstatus,
    schedule,
)

HALT = 3
"""A tick's exit code when the run needs a human: the coordinator stops."""


def say(text: str) -> None:
    """Print a timestamped line (the tick's log)."""
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}", flush=True)


def report(cfg: dict[str, str], step: str, alive: bool) -> None:
    """Write this machine's status for the monitor (`flowlib.runstatus`).

    The newest run's jobs are shown, as running only while it is alive.
    """
    log = runstatus.newest_log(ROOT)
    runstatus.write(runstatus.status(cfg, step, log, alive), cfg)


def watch(cmd: list[str], step: str, cfg: dict[str, str]) -> int:
    """Run a step, writing the status every STATUS_EVERY seconds."""
    every = int(cfg.get("STATUS_EVERY") or 60)
    proc = subprocess.Popen(cmd, cwd=ROOT)
    while True:
        try:
            return proc.wait(timeout=every)
        except subprocess.TimeoutExpired:
            report(cfg, step, alive=True)


def cleanup_command(cfg: dict[str, str], files: list[str]) -> list[str]:
    """Return the Snakemake command that drops `files`' marks and records."""
    return [*schedule.snakemake_command(cfg, []), "--cleanup-metadata", *files]


def cleanup(cfg: dict[str, str], files: list[str]) -> int:
    """Clean up the metadata of `files`; return Snakemake's exit code."""
    return subprocess.run(cleanup_command(cfg, files), cwd=ROOT).returncode


def check_markers(cfg: dict[str, str], dry: bool = False) -> str | None:
    """Clean up the marks on whole files; return why the run must stop.

    A dry run changes nothing and only says what it finds.
    """
    found = markers.stale(ROOT / ".snakemake" / "incomplete", ROOT)
    if not found:
        return None
    clean, bad = markers.triage(found, ROOT)
    for why in bad:
        say(f"incomplete marker: {why}")
    if dry:
        if clean:
            say(f"{len(clean)} marked files are whole; a tick cleans them up")
        return None
    if bad:
        return f"{len(bad)} marked files are not whole: " + "; ".join(bad)
    rc = cleanup(cfg, clean)
    if rc:
        return f"cleaning up the metadata of {len(clean)} files failed ({rc})"
    say(f"cleaned up the metadata of {len(clean)} whole marked files")
    return None


def main(argv: list[str] | None = None) -> int:
    """Run one tick; return its exit code."""
    cfg = localconfig.read()
    steps = schedule.plan(cfg)
    if not steps:
        say("no SCHEDULE_TARGETS set; nothing to run")
        return 0
    if argv == ["--dry-run"]:
        check_markers(cfg, dry=True)
        failed = 0
        for target, cmd, _ in steps:
            say(f"{target}: dry run")
            failed = failed or subprocess.run([*cmd, "-n"], cwd=ROOT).returncode
        return failed
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    with schedule.locked(out / "workflow-tick.lock") as held:
        if not held:
            # The running tick reports for itself.
            say("another tick is running; skipped")
            return 0
        ok, why = schedule.room(cfg, out)
        if not ok:
            say(f"skipped: {why}")
            report(cfg, f"skipped: {why}", alive=False)
            return 0
        why = check_markers(cfg)
        if why:
            say(f"stopped: {why}")
            report(cfg, "stopped: incomplete markers", alive=False)
            notify.post(f"run stopped: {why}", cfg)
            return HALT
        failed = 0
        for target, cmd, pool in steps:
            if failed and target in schedule.NEEDS_POOL:
                say(f"{target}: skipped after a failed run")
                continue
            say(f"{target}: start")
            report(cfg, target, alive=True)
            rc = watch(cmd, target, cfg)
            say(f"{target}: {'done' if rc == 0 else f'FAILED (exit {rc})'}")
            if rc and not pool:
                # An outward target's failure stops the tick.
                report(cfg, f"failed: {target}", alive=False)
                return rc
            failed = failed or rc
        report(cfg, "idle", alive=False)
    return failed


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
