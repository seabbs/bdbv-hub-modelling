"""Controllers queued one behind another (`CONTROLLERS`).

The queue and Slurm's commands are stubs; nothing reaches a cluster.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
from flowlib import controllerstate, localconfig  # noqa: E402

TRAINER = ("2", "rule_train_run_wildcards_finetuned_1")
SCORING = ("3", "rule_score_germany_shard_wildcards_x_2")


@pytest.fixture
def login(monkeypatch, tmp_path):
    """Stub the login node's checks; return its config and what it sent."""
    sent = []
    cfg = {"ROOT": str(tmp_path), "COMPUTE": "slurm"}
    codes = []
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc.doctor, "checks", lambda: [])
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("ok", 0))
    monkeypatch.setattr(hpc.doctor, "grid_file", lambda: "g")
    monkeypatch.setattr(hpc, "clean_markers", lambda _cfg: None)
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    for name in ("_workflow_jobs", "unknown_jobs", "own_controllers"):
        monkeypatch.setattr(hpc, name, lambda: [])
    monkeypatch.setattr(hpc, "other_runs", lambda: [("9", "other")])
    state = type("S", (), {"commit": "abc", "env": lambda _self: {}})()
    monkeypatch.setattr(hpc.codestate, "of", lambda *_: state)

    def run(cmd, **kw):
        if cmd[0] == "sbatch":
            sent.append((cmd, kw["env"]))
            return subprocess.CompletedProcess(
                cmd, codes.pop(0) if codes else 0
            )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(hpc.subprocess, "run", run)
    return cfg, sent, codes


def test_two_controllers_are_queued_by_default(login):
    _, sent, _ = login
    assert hpc.login_submit("finetune") == 0
    assert [env[hpc.PLACE] for _, env in sent] == ["1", "2"]
    # The same job, so one runs at a time and a stop cancels both.
    assert sent[0][0] == sent[1][0]
    assert float(sent[0][1][hpc.QUEUED_AT]) == float(sent[1][1][hpc.QUEUED_AT])
    assert "--dependency=singleton,afterany:9" in sent[1][0]
    assert dict(localconfig.DEFAULTS)["CONTROLLERS"] == "2"


@pytest.mark.parametrize("given", ["1", "3"])
def test_the_config_sets_how_many(login, given):
    cfg, sent, _ = login
    cfg["CONTROLLERS"] = given
    assert hpc.login_submit("finetune") == 0
    assert len(sent) == int(given)


@pytest.mark.parametrize("bad", ["0", "two", "-1"])
def test_a_count_that_is_not_one_submits_nothing(login, capsys, bad):
    cfg, sent, _ = login
    cfg["CONTROLLERS"] = bad
    assert hpc.login_submit("finetune") == 1
    assert not sent
    assert f"CONTROLLERS={bad}" in capsys.readouterr().err


def test_a_first_that_is_refused_queues_none_behind_it(login):
    _, sent, codes = login
    codes.append(1)
    assert hpc.login_submit("finetune") == 1
    assert len(sent) == 1


def test_a_run_whose_spare_is_refused_is_still_submitted(login, capsys):
    _, _, codes = login
    codes.extend([0, 1])
    assert hpc.login_submit("finetune") == 0
    assert "1 of 2 controllers" in capsys.readouterr().err


@pytest.fixture
def next_up(monkeypatch, tmp_path):
    """A controller that follows another; return what it does."""
    did = []
    cfg = {"ROOT": str(tmp_path), "COMPUTE": "slurm"}
    looks = []

    def jobs():
        return looks.pop(0) if looks else []

    def run(cmd, **_kw):
        did.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "_workflow_jobs", jobs)
    monkeypatch.setattr(hpc, "clean_markers", lambda _c: did.append("clean"))
    monkeypatch.setattr(hpc.subprocess, "run", run)
    monkeypatch.setattr(hpc.time, "sleep", lambda _s: did.append("sleep"))
    monkeypatch.setattr(hpc, "wait_for_others", lambda _me: None)
    monkeypatch.setattr(hpc, "recorded", lambda t: did.append(t) or 0)
    monkeypatch.setenv("SLURM_JOB_ID", "20")
    monkeypatch.setenv(hpc.PLACE, "2")
    monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    return tmp_path, did, looks


def test_it_waits_for_the_trainers_and_cancels_the_scoring(next_up):
    root, did, looks = next_up
    controllerstate.write(root, "running", target="finetune")
    lock = root / ".snakemake" / "locks" / "0.input.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()
    looks.extend([[TRAINER, SCORING], [TRAINER, SCORING], [TRAINER]])
    assert hpc.main(["controller", "finetune"]) == 0
    # Its scoring is cancelled once, and nothing is planned before all end.
    assert did == [
        ["scancel", "3"], "sleep", "sleep", "sleep", "clean", "finetune",
    ]  # fmt: skip
    assert not lock.exists()


def test_it_ends_at_once_where_the_run_finished(next_up):
    root, did, looks = next_up
    controllerstate.write(root, "finished", target="finetune")
    looks.append([TRAINER, SCORING])
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == []
    assert hpc._read_json(root / controllerstate.RECORD)["state"] == "finished"


def test_an_earlier_run_that_finished_does_not_end_it(next_up, monkeypatch):
    # The first of its queue ended before it recorded anything.
    root, did, _ = next_up
    controllerstate.write(root, "finished", target="finetune")
    written = (root / controllerstate.RECORD).stat().st_mtime
    monkeypatch.setenv(hpc.QUEUED_AT, str(written + 10))
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == ["clean", "finetune"]


@pytest.mark.parametrize("state", ["failed", "running"])
def test_it_carries_on_a_run_that_did_not_finish(next_up, state):
    root, did, _ = next_up
    controllerstate.write(root, state, target="finetune")
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == ["clean", "finetune"]


def test_marks_it_cannot_clean_end_it_as_failed(next_up, monkeypatch):
    root, did, _ = next_up
    monkeypatch.setattr(hpc, "clean_markers", lambda _c: "1 file is not whole")
    assert hpc.main(["controller", "finetune"]) == 1
    assert "finetune" not in did
    assert hpc._read_json(root / controllerstate.RECORD)["state"] == "failed"


def test_a_queue_that_does_not_answer_is_asked_again(next_up, monkeypatch):
    _, did, _ = next_up
    looks = [subprocess.CalledProcessError(1, "squeue"), []]

    def jobs():
        got = looks.pop(0)
        if isinstance(got, Exception):
            raise got
        return got

    monkeypatch.setattr(hpc, "_workflow_jobs", jobs)
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == ["sleep", "clean", "finetune"]


def test_the_first_controller_starts_at_once(next_up, monkeypatch):
    _, did, looks = next_up
    monkeypatch.setenv(hpc.PLACE, "1")
    looks.append([TRAINER])
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == ["finetune"]


def test_one_slurm_starts_again_takes_over_from_itself(next_up, monkeypatch):
    # A node that failed: its jobs may still run, and its lock is left.
    _, did, looks = next_up
    monkeypatch.setenv(hpc.PLACE, "1")
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")
    looks.append([TRAINER])
    assert hpc.main(["controller", "finetune"]) == 0
    assert did == ["sleep", "clean", "finetune"]
