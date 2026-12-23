"""The run's tasks work out where the run lives and how it runs.

`CLUSTER` names the host a run lives on; empty, it is this machine.
Each command acts there, and the host's own `COMPUTE` picks how: the
Slurm controller and its jobs, or the coordinator elsewhere.
"""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))

import hpc

ROOT = Path(__file__).parents[2]


def _machine(monkeypatch, tmp_path, cluster="", compute=""):
    """Run `hpc.main` with these settings, recording each command."""
    sent = []
    cfg = {"ROOT": str(tmp_path), "CLUSTER": cluster}
    if compute:
        cfg["COMPUTE"] = compute
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "pushed_commit", lambda _ref: ("abc", "url"))
    monkeypatch.setattr(hpc, "remote_value", lambda *_: "/r")

    def run(cmd, **_):
        sent.append(cmd)
        return type("R", (), {"returncode": 0, "stdout": "{}"})

    monkeypatch.setattr(hpc.subprocess, "run", run)
    return sent


def _shell(cmd):
    """Return the shell a command runs, here (bash -c) or there (ssh)."""
    if cmd[0] == "ssh":
        return shlex.split(cmd[2])[2]
    assert cmd[:2] == ["bash", "-c"], cmd
    return cmd[2]


@pytest.mark.parametrize("what", ["status", "stop"])
def test_the_host_s_backend_picks_the_commands(what, monkeypatch, tmp_path):
    # The same shell, here or on the host: it asks the host's COMPUTE.
    for cluster, first in (("h:p", "ssh"), ("", "bash")):
        sent = _machine(monkeypatch, tmp_path, cluster)
        assert hpc.main([what]) == 0
        (cmd,) = sent
        assert cmd[0] == first
        shell = _shell(cmd)
        assert "localconfig.py COMPUTE" in shell
        assert "= slurm" in shell


def test_stop_on_slurm_is_the_controller_s_and_elsewhere_the_coordinator():
    got = hpc.stop_shell("")
    slurm, _, other = got.partition("; else ")
    assert hpc.stop_command("") in slurm
    assert "touch output/coordinator.stop" in other
    assert "scancel" not in other


def test_stop_all_on_slurm_cancels_every_job_and_elsewhere_the_coordinator():
    got = hpc.stop_shell("", everything=True)
    slurm, _, other = got.partition("; else ")
    assert hpc.stop_command("", everything=True) in slurm
    assert "touch output/coordinator.stop" in other
    assert "scancel" not in other


def test_status_on_slurm_adds_the_jobs_to_the_runs():
    got = hpc.status_shell()
    assert hpc.status_command() in got
    _, _, other = got.partition("; else ")
    assert "hpc.py runs" in other
    assert "squeue" not in other


def test_the_backend_shell_runs_each_branch(tmp_path):
    # Run with a stand-in localconfig.py that says the backend.
    flowlib = tmp_path / "workflow" / "flowlib"
    flowlib.mkdir(parents=True)
    for compute, want in (("slurm", "A"), ("single", "B")):
        (flowlib / "localconfig.py").write_text(f"print({compute!r})\n")
        got = subprocess.run(
            ["bash", "-c", hpc.on_slurm("echo A", "echo B")],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert got.stdout.strip() == want


def test_logs_read_the_run_s_root_wherever_it_lives(monkeypatch, tmp_path):
    sent = _machine(monkeypatch, tmp_path, "h:p")
    assert hpc.main(["logs"]) == 0
    assert "/r/logs/controller-" in _shell(sent[0])
    sent = _machine(monkeypatch, tmp_path)
    assert hpc.main(["logs"]) == 0
    assert f"{tmp_path}/logs/controller-" in _shell(sent[0])


def test_train_on_a_slurm_login_node_submits_there(monkeypatch, tmp_path):
    # Set first, so what `train` sets is undone after the test.
    monkeypatch.setenv("RUNS", "")
    _machine(monkeypatch, tmp_path, compute="slurm")
    seen = []

    def submit(target):
        seen.append((target, hpc.os.environ.get("RUNS")))
        return 0

    monkeypatch.setattr(hpc, "login_submit", submit)
    monkeypatch.delenv("RUNS", raising=False)
    assert hpc.main(["train", "--run", "tiny-finetuned"]) == 0
    assert seen == [("finetune", "tiny-finetuned")]


def test_train_elsewhere_here_runs_the_target(monkeypatch, tmp_path):
    sent = _machine(monkeypatch, tmp_path, compute="single")
    assert hpc.main(["train", "--run", "tiny-finetuned"]) == 0
    assert sent == [["task", "workflow:finetune", "RUNS=tiny-finetuned"]]


def test_a_submit_on_a_host_without_slurm_starts_its_coordinator(
    monkeypatch, tmp_path
):
    # From another machine, the run starts detached on the host: its
    # coordinator, which `stop` stops and `logs` reads.
    cfg = {"ROOT": str(tmp_path), "COMPUTE": "single"}
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc.doctor, "checks", lambda: [])
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("ok", 0))
    started = []

    class Started:
        def __init__(self, cmd, **kw):
            started.append((cmd, kw))

    monkeypatch.setattr(hpc.subprocess, "Popen", Started)
    monkeypatch.setattr(
        hpc.subprocess,
        "run",
        lambda cmd, **_: pytest.fail(f"ran {cmd}"),
    )
    assert hpc.login_submit("finetune") == 0
    ((cmd, kw),) = started
    assert cmd == ["task", "workflow:run", "TARGET=finetune"]
    assert kw["start_new_session"]
    (log,) = (tmp_path / "logs").glob("controller-*.log")
    assert log.is_file()


def test_setup_here_readies_this_checkout_without_ssh(monkeypatch, tmp_path):
    sent = _machine(monkeypatch, tmp_path)
    assert hpc.main(["setup"]) == 0
    (cmd,) = sent
    shell = _shell(cmd)
    assert "uv sync --all-groups" in shell
    assert "git checkout" not in shell
    sent = _machine(monkeypatch, tmp_path, "h:p")
    assert hpc.main(["setup"]) == 0
    assert sent[0][:2] == ["ssh", "h"]
    assert "git checkout" in _shell(sent[0])


def test_clean_acts_where_the_run_lives(monkeypatch, tmp_path):
    sent = _machine(monkeypatch, tmp_path, "h:p")
    assert hpc.main(["clean", "--yes"]) == 0
    (cmd,) = sent
    assert cmd[:2] == ["ssh", "h"]
    assert _shell(cmd).endswith("hpc.py clean --yes")
    sent = _machine(monkeypatch, tmp_path)
    (tmp_path / "blocks").mkdir()
    assert hpc.main(["clean", "--yes"]) == 0
    assert sent == []
    assert not (tmp_path / "blocks").exists()


def test_no_command_takes_a_local_flag(monkeypatch, tmp_path):
    _machine(monkeypatch, tmp_path)
    with pytest.raises(SystemExit):
        hpc._options(["--local"])


def _dry(*args):
    out = subprocess.run(
        ["task", "--dry", *args], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return " ".join((out.stdout + out.stderr).split("\n"))


needs_task = pytest.mark.skipif(
    subprocess.run(["which", "task"], capture_output=True).returncode,
    reason="needs task",
)


@needs_task
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("hpc-setup", "hpc.py setup"),
        ("hpc-clean", "hpc.py clean"),
        ("submit", "hpc.py train"),
    ],
)
def test_the_old_names_still_run_the_new_tasks(old, new):
    assert new in _dry(f"workflow:{old}")


@needs_task
def test_the_new_names_run_where_the_run_lives():
    assert "hpc.py setup" in _dry("workflow:setup")
    assert "hpc.py clean" in _dry("workflow:clean")


@needs_task
@pytest.mark.parametrize(
    "task", ["train", "status", "logs", "stop", "results", "tiny-finetuned"]
)
def test_local_1_still_means_the_run_on_this_machine(task):
    got = _dry(f"workflow:{task}", "LOCAL=1")
    assert "CLUSTER= python3 workflow/scripts/hpc.py" in got
    assert "--local" not in got
    assert "CLUSTER=" not in _dry(f"workflow:{task}")


@needs_task
def test_the_run_tasks_name_no_backend():
    import json

    out = subprocess.run(
        ["task", "--list-all", "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    tasks = {t["name"]: t for t in json.loads(out)["tasks"]}
    names = [
        "train", "*", "status", "logs", "stop", "results", "setup",
        "clean", "release-checkpoint", "dashboard", "dashboard-write",
    ]  # fmt: skip
    for name in names:
        desc = tasks[f"workflow:{name}"]["desc"]
        assert "HPC" not in desc, name
        assert "LOCAL" not in desc, name
    assert not [n for n in tasks if n.startswith("workflow:hpc-")]


def test_a_host_without_slurm_moves_its_checkout_quietly(tmp_path):
    # No squeue on the host: no controller can be queued, and nothing
    # is said.
    got = subprocess.run(
        ["/bin/bash", "-c", hpc.busy_command()],
        env={"PATH": str(tmp_path), "USER": "u"},
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0
    assert got.stderr == ""
