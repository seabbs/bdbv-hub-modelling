"""A coordinator run placing a job on a worker with its own root and checkout.

The worker is this machine (`local`) with another root and checkout, so
the push, the run, the pull and the status are the ones an ssh worker
gets, without a second machine.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# The jobs run `python -m snakemake`, which the `paper` group installs.
pytest.importorskip("snakemake")

REPO = Path(__file__).parents[2]
SCRIPTS = REPO / "workflow" / "scripts" / "remote"

SNAKEFILE = """
import os
ROOT = os.environ["ROOT"]

rule all:
    input: f"{ROOT}/b.txt"

rule a:
    output: f"{ROOT}/a.txt"
    localrule: True
    shell:
        "mkdir -p {ROOT}/store; echo from-coordinator > {ROOT}/store/a; "
        "ln -sr {ROOT}/store/a {output}; "
        "mkdir -p {ROOT}/side; echo side > {ROOT}/side/s.txt"

rule b:
    input: f"{ROOT}/a.txt"
    output: f"{ROOT}/b.txt"
    log: f"{ROOT}/logs/b.log"
    params:
        copy_back=[f"{ROOT}/extra.txt", f"{ROOT}/rows/"],
        copy_in=[f"{ROOT}/side/", f"{ROOT}/absent.txt"],
    threads: 1
    resources: mem_mb=10
    shell:
        "echo ran-in $(pwd) > {log}; "
        "cat {input} > {output}; echo $ROOT >> {output}; "
        "echo extra > {ROOT}/extra.txt; "
        "mkdir -p {ROOT}/rows; echo r > {ROOT}/rows/r.csv"
"""


# macOS's /usr/bin/rsync (openrsync): no --ignore-missing-args.
OPENRSYNC = """#!/bin/sh
for a in "$@"; do
  case "$a" in --ignore-missing-args)
    echo "rsync: unrecognized option --ignore-missing-args" >&2; exit 1;;
  esac
done
echo "openrsync: protocol version 29"
"""


def _git(where, *args):
    subprocess.run(
        ["git", "-C", str(where), *args],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    )


@pytest.fixture
def setup(tmp_path):
    coord = tmp_path / "coord"
    coord.mkdir()
    (coord / "Snakefile").write_text(SNAKEFILE)
    _git(coord, "init", "-q")
    _git(coord, "add", "Snakefile")
    _git(coord, "commit", "-q", "-m", "x")
    worker = tmp_path / "worker"
    _git(tmp_path, "clone", "-q", str(coord), str(worker))
    roots = tmp_path / "croot", tmp_path / "wroot"
    for r in roots:
        r.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    return coord, worker, roots, state


def _run(coord, worker_spec, croot, state, path=None):
    local = coord.parent / "local.env"
    local.write_text(f"COMPUTE=ssh\nROOT={croot}\nWORKERS={worker_spec}\n")
    (state / "budgets.json").write_text(
        json.dumps({"w": {"cores": 2, "mem_mb": 1000, "gpu": 1}})
    )
    py = sys.executable
    env = {
        **os.environ,
        "LOCAL_CONFIG": str(local),
        "ROOT": str(croot),
        "REMOTE_STATE": str(state),
        "REMOTE_POLL": "1",
        "WORKER_SNAKEMAKE": f"{py} -m snakemake",
    }
    if path:
        env["PATH"] = f"{path}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        [
            py,
            "-m",
            "snakemake",
            "--executor",
            "cluster-generic",
            "--cluster-generic-submit-cmd",
            f"{py} {SCRIPTS / 'submit.py'}",
            "--cluster-generic-status-cmd",
            f"{py} {SCRIPTS / 'status.py'}",
            "--cluster-generic-cancel-cmd",
            f"{py} {SCRIPTS / 'cancel.py'}",
            "--jobs",
            "1",
            "--latency-wait",
            "5",
            "--max-status-checks-per-second",
            "2",
        ],
        cwd=coord,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.mark.slow
def test_a_job_runs_on_the_worker_and_comes_back(setup):
    coord, worker, (croot, wroot), state = setup
    got = _run(coord, f"w=local:{wroot}:{worker}", croot, state)
    assert got.returncode == 0, got.stderr
    # The input was pushed, the file a link points to rather than the
    # link, the job ran in the worker's checkout on its root, and the
    # outputs, the log and the files to copy back came back.
    assert not (wroot / "a.txt").is_symlink()
    assert (wroot / "a.txt").read_text() == "from-coordinator\n"
    assert (croot / "b.txt").read_text() == f"from-coordinator\n{wroot}\n"
    assert str(worker) in (croot / "logs" / "b.log").read_text()
    assert (croot / "extra.txt").read_text() == "extra\n"
    # A folder to copy back lands at its own path, not inside itself.
    assert (croot / "rows" / "r.csv").read_text() == "r\n"
    assert not (croot / "rows" / "rows").exists()
    # Files no rule declares but the job reads go over too (copy_in);
    # one that does not exist is left out.
    assert (wroot / "side" / "s.txt").read_text() == "side\n"
    assert not (wroot / "side" / "side").exists()


@pytest.mark.slow
def test_a_worker_on_another_commit_fails_the_job(setup):
    coord, worker, (croot, wroot), state = setup
    (coord / "new.txt").write_text("x")
    _git(coord, "add", "new.txt")
    _git(coord, "commit", "-q", "-m", "y")
    got = _run(coord, f"w=local:{wroot}:{worker}", croot, state)
    assert got.returncode != 0
    assert not (croot / "b.txt").exists()
    logs = "".join(p.read_text() for p in state.glob("*.log"))
    assert "commit" in logs
    # The job's own log, which Snakemake's error names, says why too.
    assert "commit" in (croot / "logs" / "b.log").read_text()


@pytest.mark.slow
def test_an_unreachable_worker_fails_at_submit(setup):
    coord, _, (croot, _), state = setup
    got = _run(coord, "w=nohost.invalid:/x:/y", croot, state)
    assert got.returncode != 0
    assert not (croot / "b.txt").exists()
    assert "nohost.invalid" in got.stderr + got.stdout


@pytest.mark.slow
def test_an_rsync_that_cannot_copy_fails_at_submit(setup, tmp_path):
    # The coordinator's rsync is checked before any job goes to a
    # worker, so a job is not run there only for its copies to fail.
    coord, worker, (croot, wroot), state = setup
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "rsync"
    fake.write_text(OPENRSYNC)
    fake.chmod(0o755)
    got = _run(coord, f"w=local:{wroot}:{worker}", croot, state, bin_dir)
    assert got.returncode != 0
    assert not (wroot / "a.txt").exists()
    assert "--ignore-missing-args" in got.stderr + got.stdout
    assert str(fake) in got.stderr + got.stdout


@pytest.mark.slow
def test_a_job_still_running_on_the_worker_is_not_started_twice(setup):
    # A dropped ssh can leave the job running on the worker; its retry
    # must not start a second copy beside it.
    sys.path.insert(0, str(REPO / "workflow"))
    from flowlib import compute

    coord, worker, (croot, wroot), state = setup
    w = compute.Worker("w", "local", str(wroot), str(worker))
    pid_file = Path(compute.remote_pid_file(w, {"rule": "b", "wildcards": {}}))
    pid_file.parent.mkdir(parents=True)
    alive = subprocess.Popen(["sleep", "60"])
    try:
        pid_file.write_text(f"{alive.pid}\n")
        got = _run(coord, f"w=local:{wroot}:{worker}", croot, state)
    finally:
        alive.kill()
    assert got.returncode != 0
    assert not (wroot / "b.txt").exists()
    logs = "".join(p.read_text() for p in state.glob("*.log"))
    assert "still running" in logs


def test_cancel_stops_the_job_on_the_worker(setup, monkeypatch):
    sys.path.insert(0, str(REPO / "workflow"))
    sys.path.insert(0, str(SCRIPTS))
    import cancel
    from flowlib import compute

    coord, worker, (croot, wroot), state = setup
    local = coord.parent / "local.env"
    local.write_text(
        f"COMPUTE=ssh\nROOT={croot}\nWORKERS=w=local:{wroot}:{worker}\n"
    )
    monkeypatch.setenv("LOCAL_CONFIG", str(local))
    job = {"rule": "b", "wildcards": {}}
    (state / "7.json").write_text(
        json.dumps({"job": job, "checkout": str(coord)})
    )
    (state / "7.placed").write_text(json.dumps({"worker": "w"}))
    w = compute.Worker("w", "local", str(wroot), str(worker))
    pid_file = Path(compute.remote_pid_file(w, job))
    pid_file.parent.mkdir(parents=True)
    alive = subprocess.Popen(["sleep", "60"])
    pid_file.write_text(f"{alive.pid}\n")
    cancel.stop_remote(state, "7")
    assert alive.wait(timeout=10) != 0
