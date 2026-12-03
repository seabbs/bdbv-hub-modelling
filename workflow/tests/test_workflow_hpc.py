"""A cluster run driven from a laptop (workflow/scripts/hpc.py)."""

import shlex
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))

import hpc


def test_the_cluster_is_one_setting():
    assert hpc.cluster({"CLUSTER": "hpc:bdbv-hub-modelling"}) == (
        "hpc",
        "bdbv-hub-modelling",
    )
    with pytest.raises(SystemExit, match="CLUSTER="):
        hpc.cluster({})


def test_commands_run_in_a_login_shell_in_the_checkout():
    got = hpc.on_cluster("hpc", "repo dir", "task workflow:doctor")
    assert got[:2] == ["ssh", "hpc"]
    assert got[2].startswith("bash -lc ")
    assert shlex.split(got[2])[2].startswith("cd 'repo dir' && ")


def test_the_checkout_never_moves_under_running_jobs():
    got = hpc.update_command("repo", "https://github.com/x/y", "abc123")
    assert got.index("squeue") < got.index("git fetch")
    assert "exit 1" in got
    assert "--detach abc123" in got


def test_the_controller_is_a_small_long_job_with_the_target():
    cfg = {"ROOT": "/r", "SLURM_ACCOUNT": "acct"}
    got = hpc.sbatch_command(cfg, "finetune")
    assert "--cpus-per-task=1" in got
    assert "--account=acct" in got
    assert "--wrap=task workflow:finetune" in got
    assert "--output=/r/logs/controller-%j.log" in got
    assert any(a.startswith("--job-name=bdbv") for a in got)


def test_stop_cancels_the_controller_alone():
    got = hpc.stop_command()
    assert "coordinator.stop" in got
    assert "-n bdbv-controller" in got
    assert "scancel -u" in got
    assert got.count("scancel") == 1


def test_results_leave_what_can_be_remade(tmp_path):
    got = hpc.rsync_results("hpc", "/r", tmp_path)
    assert "--exclude=/rounds/*/sims/" in got
    assert "--exclude=/blocks/" in got
    assert got[-2:] == ["hpc:/r/", f"{tmp_path}/"]


def test_clean_lists_only_what_can_be_remade(tmp_path):
    for d in (
        "rounds/r1/sims",
        "runs/a/sims",
        "runs/a/train/state",
        "runs/a/train/n100",
        "blocks",
        "reports",
    ):
        (tmp_path / d).mkdir(parents=True)
    got = {
        p.relative_to(tmp_path).as_posix() for p in hpc.clean_paths(tmp_path)
    }
    assert got == {
        "rounds/r1/sims",
        "runs/a/sims",
        "runs/a/train/state",
        "blocks",
    }


def test_the_dashboard_copy_is_the_snapshot_alone(tmp_path):
    got = hpc.rsync_snapshot("hpc", "/r", tmp_path)
    assert got[-2] == "hpc:/r/reports/dashboard-snapshot/"
