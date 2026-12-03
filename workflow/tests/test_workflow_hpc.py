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
    assert "bdbv-controller" in got
    assert "scancel" in got
    assert got.count("scancel") == 1


def test_one_controller_runs_per_root_and_names_its_variant():
    # Two controllers on one ROOT could write the same shared file at
    # once (their Snakemake locks are each checkout's), so Slurm runs
    # them one after another: one job name per ROOT, `singleton`.
    cfg = {"ROOT": "/r"}
    got = hpc.sbatch_command(
        cfg, "finetune", variant="half-lr", commit="a" * 40
    )
    assert "--dependency=singleton" in got
    name = next(a for a in got if a.startswith("--job-name="))
    other = hpc.sbatch_command({"ROOT": "/s"}, "finetune")
    assert name != next(a for a in other if a.startswith("--job-name="))
    assert name.startswith("--job-name=bdbv-controller-")
    assert "--comment=variant=half-lr;commit=aaaaaaaaaaaa" in got


def test_stop_can_stop_one_variant():
    got = hpc.stop_command("half-lr")
    assert "variant=half-lr;" in got
    assert got.count("scancel") == 1
    # A variant's stop leaves the coordinator of the others running.
    assert "coordinator.stop" not in got


def test_a_ref_runs_in_its_own_worktree_beside_the_checkout():
    got = hpc.worktree_command("repo", "a" * 40)
    assert "git worktree add" in got
    assert "repo-aaaaaaaaaaaa" in got
    assert "uv sync --all-groups" in got
    # Nothing running moves: the worktree is new or already at the commit.
    assert "squeue" not in got


def test_runs_are_listed_with_their_variant_commit_and_newest_checkpoint(
    tmp_path,
):
    import json

    run = tmp_path / "runs" / "half-lr-finetuned"
    (run / "train" / "n100").mkdir(parents=True)
    (run / "train" / "n100" / "settings.json").write_text("{}")
    (run / "train" / "n200").mkdir(parents=True)
    (run / "variant.json").write_text(
        json.dumps({"variant": "half-lr", "commit": "b" * 40, "overlay": ""})
    )
    (tmp_path / "runs" / "finetuned" / "train").mkdir(parents=True)
    got = hpc.runs_summary(tmp_path)
    assert "half-lr-finetuned  half-lr  bbbbbbbbbbbb  n100" in got
    assert "finetuned  -  -  none" in got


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
