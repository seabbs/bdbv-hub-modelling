"""Publish the dashboard's public copy again and again while a run lives.

`task workflow:dashboard-publish EVERY=<minutes>`. It publishes at once
(`hpc.publish_dashboard`), then every so many minutes until the run ends,
however it ends, and once more then. A copy or a look that fails, as
where the connection drops or a laptop slept, is tried again at the next.
It starts and stops nothing.

    publish_every.py --every MINUTES [--root ROOT]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parent))

import hpc
import run_all
from flowlib import controllerstate, localconfig

LEAST = 15
"""The fewest minutes between copies: one takes about five to make."""


def live() -> bool | None:
    """Whether the run is queued or running; None where it is not seen."""
    try:
        found = run_all.look(localconfig.read())
    except run_all.UnseenError as e:
        print(f"{time.strftime('%H:%M')} not read, trying again: {e}")
        return None
    return controllerstate.stage(found) in controllerstate.LIVE


def follow(
    minutes: float,
    publish: Callable[[], int] = hpc.publish_dashboard,
    look: Callable[[], bool | None] = live,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Publish every `minutes` until the run ends; the last copy's code."""
    while True:
        # Looked at first, so the copy after the run's end has all of it.
        goes_on = look() is not False
        if code := publish():
            print(f"{time.strftime('%H:%M')} not published (exit {code})")
        if not goes_on:
            print("The run has ended: this was its last copy.")
            return code
        sys.stdout.flush()
        sleep(60 * minutes)


def main(argv: Sequence[str] | None = None) -> int:
    """Follow the run."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--every", type=float, required=True, metavar="MINUTES")
    p.add_argument("--root", default="")
    a = p.parse_args(argv)
    if a.every < LEAST:
        p.error(f"--every is at least {LEAST} minutes")
    if a.root:
        hpc.use_root(a.root)
    return follow(a.every)


if __name__ == "__main__":
    raise SystemExit(main())
