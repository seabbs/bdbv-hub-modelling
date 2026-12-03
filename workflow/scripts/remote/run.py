"""Run one placed job on its worker (started by submit.py).

    python3 workflow/scripts/remote/run.py JOBID

Waits until the job fits on a worker beside the jobs placed there
(flowlib.compute.place; budgets from the launch), then runs it. On this
machine's own root and checkout the jobscript runs as it is. Elsewhere:
the worker's checkout must be at this commit; the inputs are pushed by
rsync; the worker's Snakemake runs the job with the coordinator's run
settings; then the log, and on success the outputs and
`params.copy_back`, are pulled back. Files a job reads that no rule
declares (`params.copy_in`) are pushed with its inputs if they exist.
The exit code is written last, so the status script reports success
only once the files are here.
"""

import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flowlib import compute, localconfig


def say(text: str) -> None:
    """Print a timestamped line to the job's log."""
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {text}", flush=True)


def busy(state: Path, me: str) -> dict[str, list[dict]]:
    """Return the needs of the jobs running on each worker now."""
    out: dict[str, list[dict]] = {}
    for placed in state.glob("*.placed"):
        jid = placed.stem
        if jid == me or (state / f"{jid}.exit").exists():
            continue
        rec = json.loads(placed.read_text())
        try:
            os.kill(rec["pid"], 0)
        except OSError:
            continue
        out.setdefault(rec["worker"], []).append(rec["need"])
    return out


def wait_for_room(state: Path, jid: str, rec: dict) -> str:
    """Return the worker the job is placed on, once it fits."""
    need = compute.need(rec["job"])
    path = state / "budgets.json"
    budgets = json.loads(path.read_text()) if path.is_file() else {}
    budgets = {n: budgets.get(n, {}) for n in rec["workers"]}
    poll = float(os.environ.get("REMOTE_POLL") or 30)
    waited = False
    while True:
        with (state / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            name = compute.place(rec["target"], need, budgets, busy(state, jid))
            if name:
                mine = {"worker": name, "need": need, "pid": os.getpid()}
                (state / f"{jid}.placed").write_text(json.dumps(mine))
                return name
        if not waited:
            say(f"waiting for room on {rec['target']}")
            waited = True
        time.sleep(poll)


def rsync(
    src: str, dst: str, missing_ok: bool = False, follow: bool = False
) -> int:
    """Copy one file or folder; return rsync's exit code.

    With `follow`, a symbolic link is copied as the file it points to,
    as a job's inputs are (a run's batches link to its round's).
    """
    cmd = ["rsync", "-a", "-e", " ".join(compute.SSH)]
    if follow:
        cmd.append("--copy-links")
    if missing_ok:
        cmd.extend(compute.RSYNC_FLAGS)
    return subprocess.run([*cmd, src, dst]).returncode


def files(value) -> list[str]:
    """Return a job field (a path, a list or a dict of them) as paths."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in value or []]


def elsewhere(cfg: dict, worker: compute.Worker, rec: dict) -> int:
    """Run the job on another root or checkout; return its exit code."""
    job, checkout = rec["job"], rec["checkout"]
    q = shlex.quote
    here = subprocess.run(
        ["git", "-C", checkout, "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    there = subprocess.run(
        compute.on(worker, f"git -C {q(worker.checkout)} rev-parse HEAD"),
        capture_output=True,
        text=True,
    )
    if there.returncode or there.stdout.strip() != here:
        say(
            f"{worker.name}'s checkout is at commit {there.stdout.strip()!r},"
            f" not the coordinator's {here}"
        )
        return 1
    at = compute.mapper(cfg["ROOT"], checkout, worker)
    inputs = files(job.get("input"))
    back = files(job.get("output")) + files(job.get("log"))
    extra = files(job.get("params", {}).get("copy_back"))
    inputs += [
        p
        for p in files(job.get("params", {}).get("copy_in"))
        if Path(p).exists()
    ]
    dirs = {str(Path(at(p)).parent) for p in inputs + back + extra}
    mk = "mkdir -p " + " ".join(q(d) for d in sorted(dirs))
    if subprocess.run(compute.on(worker, mk)).returncode:
        say(f"cannot make the job's folders on {worker.name}")
        return 1

    def addr(path: str) -> str:
        return path if worker.local else f"{worker.host}:{path}"

    for path in inputs:
        src, dst = path, at(path)
        if Path(path).is_dir():
            src, dst = path.rstrip("/") + "/", dst.rstrip("/") + "/"
        if rsync(src, addr(dst), follow=True):
            say(f"cannot push {path} to {worker.name}")
            return 1
    env = compute.job_env(cfg, worker)
    snakemake = cfg.get("WORKER_SNAKEMAKE") or "uv run --group paper snakemake"
    command = compute.job_command(worker, job, env, snakemake, rec["argv"])
    say(f"running on {worker.name}: {job['rule']}")
    rc = subprocess.run(compute.on(worker, command, compute.SSH_JOB)).returncode
    if rc == 75:
        say(f"the job is still running on {worker.name}")
    pull = back + extra if rc == 0 else files(job.get("log"))
    for path in pull:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        src, dst = addr(at(path)), path
        if path.endswith("/"):
            # A folder's contents, so it is not copied into itself.
            src, dst = src.rstrip("/") + "/", dst.rstrip("/") + "/"
        got = rsync(src, dst, missing_ok=True)
        if got and rc == 0:
            say(f"cannot pull {path} from {worker.name}")
            rc = 1
    return rc


def tell(runner_log: Path, logs: list[str]) -> None:
    """Append the runner's log to a failed job's logs.

    The log Snakemake's error names then says why, even when the runner
    refused the job before it ran.
    """
    text = runner_log.read_text() if runner_log.is_file() else ""
    for path in logs:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("a") as log:
            log.write(f"\n[remote runner]\n{text}")


def main() -> int:
    """Run job `sys.argv[1]`, writing its exit code; return it."""
    jid = sys.argv[1]
    state = compute.state_dir(Path.cwd())
    rec = json.loads((state / f"{jid}.json").read_text())
    rc = 1
    try:
        cfg = localconfig.read()
        found = compute.workers(cfg, rec["checkout"])
        name = wait_for_room(state, jid, rec)
        worker = found[name]
        if not compute.copies(worker, cfg["ROOT"], rec["checkout"]):
            script = state / f"{jid}.sh"
            script.write_text(rec["jobscript"])
            say(f"running here: {rec['job']['rule']}")
            rc = subprocess.run(["sh", str(script)]).returncode
        else:
            rc = elsewhere(cfg, worker, rec)
    finally:
        # The exit file first: a failure to append the log must not leave
        # the job without one.
        tmp = state / f"{jid}.exit.tmp"
        tmp.write_text(f"{rc}\n")
        tmp.replace(state / f"{jid}.exit")
        say(f"exit {rc}")
        if rc != 0:
            try:
                tell(state / f"{jid}.log", files(rec["job"].get("log")))
            except (OSError, KeyError, TypeError) as err:
                say(f"could not append the runner log: {err}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
