"""How the run under a ROOT stands: not started, live, finished or not.

The controller of a run (`hpc.py controller`) records how it stands in
`<ROOT>/logs/controller-state.json` (`write`): `submitted`, `running`,
then `finished` or `failed`. A controller that is killed records no end,
so a record of a run that is no longer live is a run that stopped.

`read` gathers what shows it, on the machine the run lives on: the
record, whether its controller is live, and the newest controller log.
`shell` sends it there from its source, so the host's checkout may be at
any commit. `stage` says what it means. Standard library only.
"""

from __future__ import annotations

import inspect
import json
import os
import shlex
import socket
import textwrap
from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RECORD = "logs/controller-state.json"
"""The record's place under ROOT."""

MARK = "controller-state: "
"""What starts the line `shell` prints, after any the login shell does."""

LIVE = ("queued", "running")
"""The stages of a live run, which nothing starts another beside."""

UNSEEN = 75
"""The exit code of `shell` where Slurm did not list the jobs."""


def write(root: Path | str, state: str, **more: Any) -> None:
    """Record how the run under `root` stands, with `more` about it.

    A `submitted` run has no process or job of its own yet.
    """
    path = Path(root).expanduser() / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "")
    mine: dict[str, Any] = {"job": job} if job else {"pid": os.getpid()}
    if state == "submitted":
        mine = {}
    found = {
        "state": state,
        "at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "host": socket.gethostname(),
        **mine,
        **more,
    }
    part = path.with_name(f"{path.name}.part")
    part.write_text(json.dumps(found, indent=1) + "\n")
    part.replace(path)


def read(root: str, jobs: str) -> dict[str, Any]:
    """Return what shows how the run under `root` stands.

    `jobs` has a line for each of its controllers Slurm lists: its id and
    state. The result has them as `jobs`; the `record`; `alive`, whether
    the process of a controller outside Slurm is there (None on another
    host than its own); `coordinator`, whether one runs in this checkout
    (or in one the system does not tell, as macOS does not); the
    newest controller `log`; and `slurm`, how Slurm says a controller no
    longer listed ended. Runs from its source on the host (`shell`).
    """
    import json
    import os
    import re
    import socket
    import subprocess
    from pathlib import Path

    def said(*command: str) -> str:
        try:
            got = subprocess.run(
                command, capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return got.stdout.strip()

    logs = Path(root).expanduser() / "logs"
    try:
        record = json.loads((logs / "controller-state.json").read_text())
    except (OSError, ValueError):
        record = {}
    live = [line.split()[:2] for line in jobs.splitlines() if line.strip()]
    found = sorted(
        logs.glob("controller-*.log"), key=lambda p: p.stat().st_mtime
    )
    log = str(found[-1]) if found else ""
    alive = False
    pid = record.get("pid")
    if pid and record.get("state") == "running":
        if record.get("host") != socket.gethostname():
            alive = None
        else:
            try:
                os.kill(int(pid), 0)
                alive = True
            except OSError:
                alive = False
            # Another program may have taken the pid since.
            command = said("ps", "-p", str(pid), "-o", "command=")
            if alive and command:
                alive = bool(re.search(r"(hpc|run_all)\.py", command))
    named = re.fullmatch(r"controller-(\d+)\.log", Path(log).name)
    job = record.get("job") or (named[1] if named and not record else "")
    slurm = ""
    if job and not live and record.get("state") not in ("finished", "failed"):
        ended = said("sacct", "-n", "-X", "-j", str(job), "-o", "State%30")
        slurm = ended.split()[0] if ended else ""

    def in_this_checkout(process: str) -> bool:
        try:
            return Path(f"/proc/{process}/cwd").readlink() == Path.cwd()
        except OSError:
            return True

    coordinators = said(
        "pgrep", "-u", str(os.getuid()), "-f", "scripts/[c]oordinate.py"
    )
    return {
        "jobs": live,
        "record": record,
        "alive": alive,
        "coordinator": any(map(in_this_checkout, coordinators.split())),
        "log": log,
        "slurm": slurm,
    }


def shell(jobs: str, root: str) -> str:
    """Return the shell printing `read` as JSON, after `MARK`.

    `jobs` is the shell setting `jobs` to this ROOT's controllers, which
    fails where Slurm does not answer: the jobs are then not known, which
    is not the same as none (`UNSEEN`). `root` is a word of the shell. In
    braces, so after a failed `cd` none of it runs.
    """
    script = "\n".join(
        [
            "from __future__ import annotations",
            textwrap.dedent(inspect.getsource(read)),
            "import json, sys",
            f"print({MARK!r} + json.dumps(read(sys.argv[1], sys.argv[2])))",
        ]
    )
    return (
        f'{{ jobs=; {jobs}; python3 -c {shlex.quote(script)} {root} "$jobs"; }}'
    )


def parse(text: str) -> dict[str, Any] | None:
    """Return what `shell` printed, or None where it printed nothing."""
    for line in reversed(text.splitlines()):
        if line.startswith(MARK):
            return dict(json.loads(line.removeprefix(MARK)))
    return None


def covers(
    record: Mapping[str, Any],
    runs: Sequence[str],
    variant: str,
    every: Collection[str],
) -> bool:
    """Return whether the recorded run is the one asked for.

    The same variant, and each run asked for among its own. `runs` and
    the record's are as RUNS names them, empty for `every` one of
    `train_runs`.
    """
    if (record.get("variant") or "") != variant:
        return False
    trained = set(record.get("runs") or [])
    if not trained and not runs:
        return True
    return set(runs or every) <= (trained or set(every))


def trained(record: Mapping[str, Any]) -> bool:
    """Return whether the recorded run trained to its end.

    It stays so whatever became of the paper stage. A record that names no
    stages `done` says so by its target and state.
    """
    done = record.get("done")
    if done is not None:
        return "finetune" in done
    target = str(record.get("target") or "finetune").split()
    return record.get("state") == "finished" and "finetune" in target


def stage(
    found: Mapping[str, Any],
    runs: Sequence[str] = (),
    variant: str = "",
    every: Collection[str] = (),
) -> str:
    """Return the stage `found` (`read`) shows the run asked for is at.

    `queued` or `running`; `coordinator`, a coordinator runs there, which
    has no end; `finished`; `other`, a run of other options finished
    (`covers`); `failed`; `stopped`, it ended with no end recorded;
    `unrecorded`, an earlier run with no record of its training; or `new`.
    """
    record = found.get("record") or {}
    if live := found.get("jobs"):
        waiting = all(state == "PENDING" for _, state in live)
        return "queued" if waiting else "running"
    if found.get("alive") is not False:
        return "running"
    if found.get("coordinator"):
        return "coordinator"
    state = record.get("state")
    if trained(record):
        return "finished" if covers(record, runs, variant, every) else "other"
    if state == "finished":
        return "unrecorded"  # Another target ended, such as the paper alone.
    if state == "failed":
        return "failed"
    if state:
        return "stopped"
    ended = str(found.get("slurm") or "")
    if ended == "COMPLETED":
        # What it trained is not recorded, so no answer on named runs.
        return "unrecorded" if runs or variant else "finished"
    if ended:
        return "failed" if ended == "FAILED" else "stopped"
    return "unrecorded" if found.get("log") else "new"
