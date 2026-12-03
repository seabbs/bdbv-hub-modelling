"""The persistent coordinator run: one tick after another until stopped.

    python3 workflow/scripts/coordinate.py      # or `task workflow:run`

Each pass is a tick (workflow/scripts/tick.py: this machine's
SCHEDULE_TARGETS, with its lock and room checks). As soon as a pass
ends the next starts, after `COORDINATE_PAUSE` seconds (60), or
`COORDINATE_BACKOFF` (600) after a failed pass, so new releases and
batches are planned as soon as the run before ends. A pass that needs a
human (`tick.HALT`, such as an incomplete marker on a file that is not
whole) ends it. No timer runs it:
start it once (under nohup or a service of the machine's own)
and stop it with `touch output/coordinator.stop`, which ends it after
the running pass, or by its pid. Standard library only.
"""

import os
import sys
import time
import traceback
from collections.abc import Callable, Collection
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

from flowlib import localconfig  # noqa: E402

STOP = ROOT / "output" / "coordinator.stop"


def run(
    tick: Callable[[], int],
    stop: Path,
    pause: float,
    backoff: float,
    sleep: Callable[[float], object] = time.sleep,
    halt: Collection[int] = (),
) -> int:
    """Run `tick` until `stop` exists; remove it and return 0.

    A pass whose code is in `halt` ends the run with that code.
    """
    while not stop.exists():
        try:
            rc = tick()
        except Exception:
            # A failed pass, such as a worker going away mid-plan.
            traceback.print_exc()
            rc = 1
        if rc in halt:
            return rc
        if stop.exists():
            break
        sleep(backoff if rc else pause)
    stop.unlink(missing_ok=True)
    return 0


def main() -> int:
    """Run the coordinator with this machine's settings."""
    import tick

    cfg = localconfig.read()
    # A dashboard served with the run (flowlib.dashboard.serve) lives as
    # long as this coordinator, not one tick.
    os.environ["WORKFLOW_DRIVER_PID"] = str(os.getpid())
    return run(
        tick.main,
        STOP,
        pause=float(cfg.get("COORDINATE_PAUSE") or 60),
        backoff=float(cfg.get("COORDINATE_BACKOFF") or 600),
        halt=(tick.HALT,),
    )


if __name__ == "__main__":
    sys.exit(main())
