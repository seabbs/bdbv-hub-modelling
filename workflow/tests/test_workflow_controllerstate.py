"""How a run stands, read where it lives (flowlib.controllerstate).

`squeue`, `sacct` and `pgrep` stand in; nothing reaches a cluster.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
from flowlib import compute, controllerstate, localconfig  # noqa: E402

RUNS = ("tiny", "base")


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A Slurm host's checkout and ROOT; return a reader of its state."""
    root, here, bin_ = (tmp_path / n for n in ("root", "checkout", "bin"))
    (root / "logs").mkdir(parents=True)
    bin_.mkdir()
    here.mkdir()
    (here / "workflow").symlink_to(ROOT / "workflow")
    (tmp_path / "local.env").write_text(f"ROOT={root}\nCOMPUTE=slurm\n")
    monkeypatch.setenv("LOCAL_CONFIG", str(tmp_path / "local.env"))
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    for name in ("ROOT", "COMPUTE", "SLURM_JOB_ID", "RUNS", "VARIANT"):
        monkeypatch.delenv(name, raising=False)

    class Host:
        def __init__(self):
            self.root, self.checkout = root, here
            self.jobs()
            self.program("sacct", "exit 0")
            self.program("pgrep", "exit 1")

        def program(self, name, body):
            (bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
            (bin_ / name).chmod(0o755)

        def jobs(self, *rows):
            lines = "\n".join(rows)
            self.program("squeue", f"cat <<'END'\n{lines}\nEND")

        def look(self):
            got = subprocess.run(
                ["bash", "-c", hpc.state_shell()],
                cwd=here,
                capture_output=True,
                text=True,
            )
            return got.returncode, controllerstate.parse(got.stdout)

        def stage(self, *a):
            code, found = self.look()
            assert code == 0
            return controllerstate.stage(found, *a, every=RUNS)

    return Host()


def _name(root):
    return f"bdbv-controller-{compute.root_key(root)}"


def test_a_root_with_no_run_is_new(host):
    assert host.stage() == "new"


def test_its_controller_in_the_queue_is_live(host):
    host.jobs(f"7 {_name(host.root)} PENDING")
    assert host.stage() == "queued"
    host.jobs(f"7 {_name(host.root)} RUNNING", "8 x RUNNING")
    assert host.stage() == "running"
    assert host.look()[1]["jobs"] == [["7", "RUNNING"]]


def test_a_controller_of_another_root_or_a_trainer_alone_is_not_live(host):
    host.jobs(
        "7 bdbv-controller-00000000 RUNNING",
        f"8 bdbv-{compute.root_key(host.root)}_u RUNNING",
    )
    assert host.stage() == "new"


def test_a_live_controller_wins_over_an_old_record(host):
    controllerstate.write(host.root, "finished")
    host.jobs(f"7 {_name(host.root)} RUNNING")
    assert host.stage() == "running"


def test_slurm_not_answering_is_not_a_run_that_ended(host):
    controllerstate.write(host.root, "running")
    host.program("squeue", "echo down >&2; exit 1")
    code, found = host.look()
    assert code == controllerstate.UNSEEN
    assert found is None


def test_a_record_of_a_run_no_longer_there_is_a_stopped_run(host, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "41")
    controllerstate.write(host.root, "running")
    host.program("sacct", 'echo "$@" | grep -q "41" && echo TIMEOUT')
    code, found = host.look()
    assert code == 0
    assert found["slurm"] == "TIMEOUT"
    assert controllerstate.stage(found) == "stopped"


@pytest.mark.parametrize("state", ["finished", "failed"])
def test_an_end_is_as_recorded(host, state):
    controllerstate.write(host.root, state)
    assert host.stage() == state


def test_a_run_from_before_the_record_ended_as_slurm_says(host):
    (host.root / "logs" / "controller-12.log").write_text("")
    assert host.stage() == "unrecorded"
    host.program("sacct", 'echo "$@" | grep -q " 12 " && echo COMPLETED')
    assert host.stage() == "finished"
    # What it trained is not known.
    assert host.stage(["tiny"]) == "unrecorded"
    host.program("sacct", "echo FAILED")
    assert host.stage() == "failed"
    host.program("sacct", "echo CANCELLED by 5")
    assert host.stage() == "stopped"


def test_a_finished_run_of_other_options_is_another(host):
    controllerstate.write(host.root, "finished", runs=["tiny"], variant="")
    assert host.stage(["tiny"]) == "finished"
    assert host.stage() == "other"
    assert host.stage(["base"]) == "other"
    assert host.stage(["tiny"], "half-lr") == "other"
    controllerstate.write(host.root, "finished", runs=[], variant="")
    assert host.stage() == "finished"
    assert host.stage(["base"]) == "finished"
    assert host.stage(["not-in-train-runs"]) == "other"


def _process(root, name, pid):
    found = {"state": "running", "host": name, "pid": pid}
    (root / controllerstate.RECORD).write_text(json.dumps(found))


def test_a_controller_outside_slurm_is_live_with_its_process(host):
    here = socket.gethostname()
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", "hpc.py"]
    )
    try:
        _process(host.root, here, sleeper.pid)
        assert host.stage() == "running"
    finally:
        sleeper.kill()
        sleeper.wait()
    assert host.stage() == "stopped"
    # On another login node it cannot be seen, so nothing starts beside it.
    _process(host.root, "another", 1)
    assert host.stage() == "running"


def test_a_coordinator_has_no_end_to_wait_for(host):
    # No such process, so its checkout is not told and it counts.
    host.program("pgrep", "echo 999999999")
    assert host.stage() == "coordinator"


def test_the_controller_records_its_run_and_its_end(host, monkeypatch):
    monkeypatch.setattr(hpc, "CHECKOUT", host.checkout)
    monkeypatch.setenv("RUNS", "tiny base")
    monkeypatch.setenv("BDBV_CODE_COMMIT", "abc")
    path = host.root / controllerstate.RECORD
    for code, state in ((0, "finished"), (1, "failed")):
        seen = []

        def run(target, stop, code=code, seen=seen):
            assert stop is None
            seen.append((target, json.loads(path.read_text())["state"]))
            return code

        monkeypatch.setattr(hpc, "controller", run)
        assert hpc.main(["controller", "finetune"]) == code
        assert seen == [("finetune", "running")]
        got = json.loads(path.read_text())
        assert got["state"] == state
        assert got["runs"] == ["tiny", "base"]
        assert (got["commit"], got["checkout"]) == ("abc", str(host.checkout))


def test_a_controller_out_of_passes_has_not_finished(capsys):
    plans = iter(range(2, 100))

    def run(argv, **_):
        out = f"train_run {next(plans)}\n" if "-n" in argv else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    assert hpc.controller("finetune", run) == 1
    assert "work is left" in capsys.readouterr().err


def test_the_stop_file_ends_a_controller_after_its_pass(tmp_path):
    stop = tmp_path / "stop"

    def run(argv, **_):
        stop.touch()
        out = "train_run 1\n" if "-n" in argv else ""
        return subprocess.CompletedProcess(argv, 0, out, "")

    assert hpc.controller("finetune", run, stop=stop) == hpc.STOPPED
    assert not stop.exists()


@pytest.fixture
def submits(host, monkeypatch):
    monkeypatch.setattr(hpc, "CHECKOUT", host.checkout)
    monkeypatch.setenv(hpc.ONCE, "1")
    monkeypatch.setenv("AUTO_RELEASE", "dev")
    done = []

    def submit(target):
        path = host.root / controllerstate.RECORD
        done.append((target, json.loads(path.read_text())["state"]))
        assert localconfig.read()["AUTO_RELEASE"] == "off"
        return submit.code

    submit.code = 0
    monkeypatch.setattr(hpc, "login_submit", submit)
    return done, submit


def test_a_submit_once_never_submits_beside_a_live_run(host, submits):
    done, _ = submits
    host.jobs(f"7 {_name(host.root)} PENDING")
    assert hpc.main(["login-submit", "finetune"]) == 0
    assert done == []


def test_a_submit_once_with_no_answer_from_slurm_submits_nothing(host, submits):
    done, _ = submits
    host.program("squeue", "exit 1")
    assert hpc.main(["login-submit", "finetune"]) == 1
    assert done == []


def test_a_submit_that_fails_leaves_the_state_as_it_was(
    host, submits, monkeypatch
):
    done, submit = submits
    submit.code = 1
    assert hpc.main(["login-submit", "finetune"]) == 1
    assert done == [("finetune", "submitted")]
    assert host.stage() == "new"
    controllerstate.write(host.root, "failed")
    monkeypatch.setenv(hpc.ONCE, "1")
    assert hpc.main(["login-submit", "finetune"]) == 1
    assert host.stage() == "failed"
    # Submitted, then cancelled before it began.
    submit.code = 0
    monkeypatch.setenv(hpc.ONCE, "1")
    assert hpc.main(["login-submit", "finetune"]) == 0
    assert host.stage() == "stopped"


def test_on_a_host_without_slurm_the_controller_starts_not_the_coordinator(
    host, monkeypatch
):
    monkeypatch.setattr(hpc, "CHECKOUT", host.checkout)
    monkeypatch.setenv("COMPUTE", "single")
    monkeypatch.setenv(hpc.ONCE, "1")
    monkeypatch.setattr(hpc.doctor, "checks", lambda: [])
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("ok", 0))
    started = []
    real = subprocess.Popen

    def popen(cmd, **kw):
        if "controller" not in cmd:
            return real(cmd, **kw)
        started.append(cmd)
        return None

    monkeypatch.setattr(hpc.subprocess, "Popen", popen)
    assert hpc.main(["login-submit", "finetune"]) == 0
    ((_, *rest),) = started
    assert rest == ["workflow/scripts/hpc.py", "controller", "finetune"]


@pytest.fixture
def alone(host, monkeypatch):
    """Run the paper stage alone after a run with `record`."""
    monkeypatch.setattr(hpc, "CHECKOUT", host.checkout)
    monkeypatch.setenv("BDBV_CODE_COMMIT", "new")

    def run(code, **record):
        if record:
            controllerstate.write(host.root, **record)
        monkeypatch.setattr(hpc, "controller", lambda *_, **__: code)
        plan = subprocess.CompletedProcess([], 0, "", "")
        with monkeypatch.context() as m:
            m.setattr(hpc.subprocess, "run", lambda *_, **__: plan)
            assert hpc.main(["controller", "paper-development"]) == code
        return json.loads((host.root / controllerstate.RECORD).read_text())

    return run


@pytest.mark.parametrize("code", [0, 1])
def test_the_paper_stage_alone_keeps_what_trained(host, alone, code):
    got = alone(code, state="failed", done=["finetune"], runs=["tiny"])
    assert got["done"][0] == "finetune"
    assert ("paper-development" in got["done"]) == (code == 0)
    assert host.stage(["tiny"]) == "finished"
    assert host.stage() == "other"


def test_the_paper_stage_after_a_record_with_no_stages(host, alone):
    alone(1, state="finished", target="finetune", runs=[])
    assert host.stage() == "finished"


def test_the_paper_stage_alone_is_no_finished_training(host, alone):
    alone(0)
    assert host.stage() != "finished"
    alone(0, state="failed", target="finetune", done=[])
    assert host.stage() != "finished"
