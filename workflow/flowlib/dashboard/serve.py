"""Write the dashboard's snapshot with a workflow run.

`ensure` starts `workflow/scripts/dashboard.py` detached, unless the one
in the pid file (`pidfile`) is still alive. It writes both dashboards as
files under ROOT every `SNAPSHOT_EVERY` seconds (`snapshot_dir`), on
every backend alike, and ends by itself when the process it was started
for ends (`--while-pid`): the coordinator run (`DRIVER_ENV`, set by
workflow/scripts/coordinate.py), else the Snakemake run. The workflow
calls it from its `onstart` when `dashboard.serve` is true (the
default); with no runs named it shows every run under ROOT, and their
simulations under /sims/. `task workflow:dashboard` serves the snapshot
on DASHBOARD_HOST:DASHBOARD_PORT, copied first from the host the run
lives on where that is another. The same hook keeps one long-lived
monitor serving (`ensure_monitor`), which passes /finetune/ and /sims/
on to the dashboard.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "dashboard.py"
"""The dashboard's server (workflow/scripts/dashboard.py)."""

MONITOR = Path(__file__).parents[1] / "monitor_server.py"
"""The monitor's server (flowlib/monitor_server.py), the machine's one
entry, with the dashboard under /finetune/."""

DRIVER_ENV = "WORKFLOW_DRIVER_PID"
"""The process a served dashboard lives as long as, when set."""


def root(local: Mapping[str, str]) -> Path:
    """Return the ROOT whose runs the dashboard shows (DASHBOARD_ROOT)."""
    return Path(local.get("DASHBOARD_ROOT") or local["ROOT"]).expanduser()


def pidfile(local: Mapping[str, str]) -> Path:
    """Return the pid file of the snapshot writer of `root`."""
    return root(local) / "dashboard" / "serve.pid"


def alive(pid: int) -> bool:
    """Return whether process `pid` is running (not a zombie)."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    status = Path(f"/proc/{pid}/status")
    if status.is_file():
        return "\nState:\tZ" not in status.read_text()
    return True


def serving(pid: int, script: Path | str) -> bool:
    """Return whether `pid` is alive and running `script`.

    A pid the system has since given to another process is not ours.
    Where there is no /proc (macOS), alive is enough.
    """
    if not alive(pid):
        return False
    cmdline = Path(f"/proc/{pid}/cmdline")
    if not cmdline.parent.is_dir():
        return True
    try:
        return Path(script).name.encode() in cmdline.read_bytes()
    except OSError:
        # It ended between the two checks.
        return False


def _recorded(path: Path) -> int:
    """Return the pid a pid file holds, 0 if none or unreadable."""
    try:
        return int(path.read_text().split()[0])
    except (OSError, IndexError, ValueError):
        return 0


JOB_ENV = "WORKFLOW_JOB"
"""Set in a worker's job (flowlib.compute.job_env), which serves nothing."""


SERVED_FOR = ("finetune", "simulate", "push")
"""The targets a run serves the dashboard for: it fine-tunes or simulates."""


def wanted(config: Mapping[str, object], targets: list[str]) -> bool:
    """Return whether this run serves the dashboard.

    It does when `dashboard.serve` is true, its targets include
    `finetune`, `simulate` or `push` (`SERVED_FOR`), and it is not one
    job of another machine's run.
    """
    dash = config.get("dashboard") or {}
    on = bool(dash.get("serve")) if isinstance(dash, Mapping) else False
    named = any(t in SERVED_FOR for t in targets)
    return on and named and not os.environ.get(JOB_ENV)


def driver_pid() -> int:
    """Return the process a served dashboard should outlive no longer."""
    return int(os.environ.get(DRIVER_ENV) or os.getpid())


def _start(path: Path, argv: list[str], env: Mapping[str, str] | None) -> int:
    """Start `argv` detached, logging beside the pid file `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "serve.log").open("ab") as log:
        proc = subprocess.Popen(
            argv,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=None if env is None else {**os.environ, **env},
        )
    path.write_text(f"{proc.pid}\n")
    return proc.pid


def on_slurm(local: Mapping[str, str]) -> bool:
    """Return whether this machine runs the workflow on Slurm."""
    return (local.get("COMPUTE") or "single") == "slurm"


def monitor_pidfile(local: Mapping[str, str]) -> Path:
    """Return the pid file of the monitor serving this machine."""
    return Path(local["ROOT"]).expanduser() / "monitor" / "serve.pid"


def ensure_monitor(
    local: Mapping[str, str], script: Path | str = MONITOR
) -> int:
    """Start the monitor unless one is serving; return its pid.

    One per machine and long-lived: it outlives the runs that start it,
    with its database in `<ROOT>/monitor/`. On Slurm (`on_slurm`) none:
    no run reports to it (flowlib.monitor), so it starts none and
    returns 0.
    """
    if on_slurm(local):
        return 0
    path = monitor_pidfile(local)
    old = _recorded(path)
    if old and serving(old, script):
        return old
    db = Path(local["ROOT"]).expanduser() / "monitor" / "panoptes.db"
    return _start(
        path,
        [sys.executable, str(script)],
        {"PANOPTES_DB_URL": f"sqlite:///{db}"},
    )


def ensure(
    local: Mapping[str, str],
    driver: int,
    script: Path | str = SCRIPT,
    runs: Sequence[str] = (),
) -> int:
    """Start the snapshot writer unless one is alive; return its pid.

    Parameters
    ----------
    local : mapping
        This machine's settings (`localconfig.read`).
    driver : int
        The process the writer ends with.
    script : path
        The dashboard script to run.
    runs : sequence of str
        The runs it shows, the first live (`--run`); empty: the config's.

    Returns
    -------
    int
        The pid of the writer of `root(local)`'s snapshot.
    """
    path = pidfile(local)
    old = _recorded(path)
    if old and serving(old, script):
        return old
    return _start(path, command(local, script, driver, runs), None)


SNAPSHOT_EVERY = 300
"""Seconds between the dashboard snapshots a run writes, and between the
copies `task workflow:dashboard` takes of them from another host."""


def snapshot_dir(local: Mapping[str, str], run: str = "") -> Path:
    """Return where the dashboards' snapshot is written under ROOT.

    `run`'s own, of that run alone, in a folder of its own.
    """
    name = "dashboard-snapshot" + (f"-{run}" if run else "")
    return root(local) / "reports" / name


def writing(local: Mapping[str, str], script: Path | str = SCRIPT) -> bool:
    """Return whether a run's snapshot writer is alive (`pidfile`)."""
    pid = _recorded(pidfile(local))
    return bool(pid) and serving(pid, script)


def command(
    local: Mapping[str, str],
    script: Path | str,
    driver: int,
    runs: Sequence[str] = (),
) -> list[str]:
    """Return the snapshot writer's command line.

    At the lowest priority (`nice -n 19`) it writes both dashboards as
    files every `SNAPSHOT_EVERY` seconds (`snapshot_dir`), on every
    backend, which `task workflow:dashboard` serves. Each build is logged
    in the `serve.log` beside the pid file (`pidfile`).
    """
    return [
        "nice", "-n", "19",
        sys.executable, str(script),
        "--while-pid", str(driver),
        *(a for run in runs for a in ("--run", run)),
        "--snapshot", str(snapshot_dir(local)),
        "--every", str(SNAPSHOT_EVERY),
    ]  # fmt: skip
