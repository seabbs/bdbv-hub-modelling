"""A controller at its job's time limit starts itself again.

The controller of a run (`hpc.py controller`) is a Slurm job of 7 days,
and a run may take longer. As a trainer's part does (flowlib.trainrun),
it ends itself `LEAD_S` before its limit (`stop_by`, `limited`), and has
Slurm put the same job back in the queue (`again`). The job keeps its id,
name, environment and command, so it is the same run: one controller a
ROOT, which a stop cancels whether it is queued or running, and which a
job waiting on it (`afterany`, `singleton`) waits on until its last
restart ends.

Snakemake is killed, not asked to stop: asked, it waits for its jobs, or
cancels them. Its cluster jobs run on. Snakemake cannot take up a job it
did not submit, and would submit it again, so the restarted controller
waits until they have ended (`wait`). Each clears its own marks
as it ends, so what it made is not made again.

A controller restarts at most `MOST` times. It never does where it
finished, failed or was stopped, nor where Slurm starts its job again for
another reason, such as a failed node (`begun`). `controllerstate` holds
the record, with the restarts so far. Standard library only.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from flowlib import controllerstate
from flowlib.trainrun import LEAD_S

LIMIT_S = 7 * 24 * 3600
"""Seconds a controller job may run (`hpc.CONTROLLER`), for a Slurm that
does not tell a job when it ends."""

MOST = 3
"""The most times a controller restarts."""

POLL_S = 60
"""Seconds between looks at the clock and at the jobs waited for."""

KILL_S = 600
"""Seconds a requeued controller waits for Slurm to end it."""

RESTARTING = "restarting"
"""The recorded state of a controller put back in the queue."""

clock = time.time
"""The time now; a test sets its own."""


class OutOfTimeError(Exception):
    """The controller's time is up, with work left."""


class CutOffError(Exception):
    """Slurm started the job again, and not for its time limit."""


def stop_by(
    env: Mapping[str, str], name: str, now: float | None = None
) -> float | None:
    """Return when the controller must end, or None where it has no limit.

    Only the job named `name` has one: outside Slurm, or in another job
    (an interactive shell), there is nothing of its own to requeue.
    """
    if not env.get("SLURM_JOB_ID") or env.get("SLURM_JOB_NAME") != name:
        return None
    try:
        end = float(env.get("SLURM_JOB_END_TIME") or "")
    except ValueError:
        end = (clock() if now is None else now) + LIMIT_S
    return end - LEAD_S


def _tree(pid: int) -> list[int]:
    """Return `pid` and the processes below it, parents first."""
    try:
        listed = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return [pid]
    below: dict[int, list[int]] = {}
    for line in listed.splitlines():
        child, parent = map(int, line.split())
        below.setdefault(parent, []).append(child)
    out = [pid]
    for p in out:
        out.extend(below.get(p, []))
    return out


def kill(pid: int) -> None:
    """Kill a process and all below it at once.

    All are paused first, so none sees another end: Snakemake would take
    a killed wait for a failed job, and remove the checkpoint it waits for.
    """
    paused: list[int] = []
    while new := [p for p in _tree(pid) if p not in paused]:
        for p in new:
            with contextlib.suppress(ProcessLookupError):
                os.kill(p, signal.SIGSTOP)
        paused += new
    for p in paused:
        with contextlib.suppress(ProcessLookupError):
            os.kill(p, signal.SIGKILL)


def limited(by: float) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return a `subprocess.run` that ends, with what it runs, at `by`.

    Raises
    ------
    OutOfTimeError
        From the returned function, once `by` has passed.
    """

    def run(
        argv: Sequence[str], capture_output: bool = False, **more: Any
    ) -> subprocess.CompletedProcess[str]:
        if clock() >= by:
            raise OutOfTimeError
        pipe = subprocess.PIPE if capture_output else None
        process = subprocess.Popen(argv, stdout=pipe, stderr=pipe, **more)
        while True:
            try:
                out, err = process.communicate(timeout=POLL_S)
            except subprocess.TimeoutExpired:
                if clock() < by:
                    continue
                kill(process.pid)
                process.wait()
                raise OutOfTimeError from None
            return subprocess.CompletedProcess(
                argv, process.returncode, out, err
            )

    return run


def begun(root: Path | str, env: Mapping[str, str]) -> int:
    """Return how many times this controller has restarted.

    Raises
    ------
    CutOffError
        If Slurm started the job again though it did not end on its
        time limit.
    """
    if not int(env.get("SLURM_RESTART_COUNT") or 0):
        return 0
    record = controllerstate.recorded(root)
    if record.get("job") != env["SLURM_JOB_ID"]:
        return 0  # It ended before it began, so it is a first start.
    if record.get("state") != RESTARTING:
        raise CutOffError
    return int(record.get("restarts") or 0)


def wait(
    jobs: Callable[[], Sequence[str]],
    by: float,
    say: Callable[[Sequence[str]], None],
) -> None:
    """Wait until none of `jobs` is queued or running.

    `say` is told the jobs whenever they change. A queue that cannot be
    read is not an empty one.

    Raises
    ------
    OutOfTimeError
        If they are still there at `by`.
    """
    said: list[str] = []
    while True:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            left = list(jobs())
            if left != said:
                say(left)
                said = left
            if not left:
                return
        if clock() >= by:
            raise OutOfTimeError
        time.sleep(POLL_S)


def again(root: Path | str, about: Mapping[str, Any], job: str) -> None:
    """Put the controller's own job back in the queue, and be ended.

    It returns only where it is not: after `MOST` restarts, or where
    Slurm refuses. The record then says the run stopped.
    """
    done = int(about["restarts"])
    if done >= MOST:
        print(f"out of time, with work left, after {MOST} restarts", flush=True)
        controllerstate.write(root, "stopped", **about)
        return
    print(
        f"out of time, with work left: restart {done + 1} of {MOST}", flush=True
    )
    # First, as Slurm ends this process once it has the job back.
    controllerstate.write(root, RESTARTING, **{**about, "restarts": done + 1})
    got = subprocess.run(["scontrol", "requeue", job])
    if got.returncode:
        print(f"Slurm did not requeue job {job}", flush=True)
        controllerstate.write(root, "stopped", **about)
        return
    time.sleep(KILL_S)


def note(root: Path | str) -> str:
    """Return the line `status` shows of the restarts, or nothing."""
    record = controllerstate.recorded(root)
    if "restarts" not in record:
        return ""
    line = (
        f"controller {record.get('job', '-')}: {record.get('state')}, "
        f"restart {record['restarts']} of {MOST}"
    )
    if waiting := record.get("waiting"):
        line += f", waiting for jobs {' '.join(waiting)} to end"
    return line
