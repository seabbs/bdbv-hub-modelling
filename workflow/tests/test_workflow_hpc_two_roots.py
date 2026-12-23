"""Two runs under two ROOTs: each command acts on its own ROOT's jobs.

`squeue` and `scancel` stand in; nothing reaches a cluster.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
from flowlib import compute, localconfig  # noqa: E402

LOGGED = "bdbv_c3b8963e-a6c6-4d29-9625-f2b49158a81d"
"""An untagged run's job name, which its controller's log gives."""

UNKNOWN = "bdbv_39aaa580-0199-4e9e-b75c-c9334a148b5b"
"""An untagged run's job name that no log here gives."""


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Two ROOTs' jobs in the queue; return ours and what is cancelled."""
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    (ours / "logs").mkdir(parents=True)
    (ours / "logs" / "controller-1.log").write_text(
        f"Using profile\nSLURM run ID: {LOGGED}\nBuilding DAG\n"
    )
    mine, other = compute.root_key(ours), compute.root_key(theirs)
    rows = [
        (1, f"bdbv-controller-{mine}", "variant=-;commit=a"),
        (2, f"bdbv-{mine}_u1", "rule_train_run_wildcards_finetuned_1"),
        (3, f"bdbv-{mine}_u1", "rule_score_germany_shard_wildcards_x_2"),
        (4, f"bdbv-controller-{other}", "variant=-;commit=b"),
        (5, f"bdbv-{other}_u2", "rule_train_run_wildcards_finetuned_1"),
        (6, f"bdbv-{other}_u2", "rule_score_germany_shard_wildcards_x_2"),
        (7, LOGGED, "rule_train_run_wildcards_nobiases_1"),
        (8, LOGGED, "rule_gpu-nobiases-n6400_ebola"),
        (9, UNKNOWN, "rule_train_run_wildcards_tiny_1"),
        (10, UNKNOWN, "rule_gpu-tiny-n100_ebola"),
        (11, "hub-forecast-2026-12-26", "(null)"),
        (12, "someone", "rule_score"),
    ]
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    # The stand-in fills the format given, as squeue does.
    lines = "\n".join(f"{i} {n} RUNNING {c}" for i, n, c in rows)
    (bin_ / "squeue").write_text(
        "#!/bin/sh\nfor f; do :; done\n"
        f"while read -r i n s c; do printf '%s\\n' \"$f\" | "
        'sed -e "s|%i|$i|" -e "s|%j|$n|" -e "s|%T|$s|" -e "s|%k|$c|"; '
        f"done <<'END'\n{lines}\nEND\n"
    )
    record = tmp_path / "cancelled"
    (bin_ / "scancel").write_text(f'#!/bin/sh\necho "$@" >>{record}\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("ROOT", str(ours))
    # A checkout of its own, as a stop touches its coordinator's file.
    here = tmp_path / "checkout"
    here.mkdir()
    (here / "workflow").symlink_to(ROOT / "workflow")
    monkeypatch.setattr(localconfig, "read", lambda: {"ROOT": str(ours)})

    def run(command):
        got = subprocess.run(
            ["bash", "-c", command],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        )
        ids = record.read_text().split() if record.exists() else []
        return got.stdout + got.stderr, sorted(ids, key=int)

    return run


@pytest.mark.usefixtures("two")
def test_a_restart_acts_on_its_own_root_s_jobs():
    assert hpc.stale_jobs() == ["3", "8"]
    assert hpc.old_jobs() == ["2", "7"]


@pytest.mark.usefixtures("two")
def test_a_job_of_no_known_root_is_named_and_left():
    assert [job for job, *_ in hpc.unknown_jobs()] == ["9", "10"]
    text = hpc.left_alone()
    assert UNKNOWN in text
    assert "9" in text.split()
    # Another ROOT's jobs are known to be another's.
    assert "hub-forecast" not in text


@pytest.mark.usefixtures("two")
def test_a_trainer_of_no_known_root_still_blocks_its_fresh_run():
    # Its state may be ours, so FRESH moves nothing under it.
    assert hpc.trainer_jobs(["tiny"]) == ["9"]
    assert hpc.trainer_jobs(["finetuned"]) == ["2"]


def test_stop_cancels_only_this_root_s_controller_and_scoring(two):
    text, cancelled = two(hpc.stop_command())
    assert cancelled == ["1", "3", "8"]
    assert UNKNOWN in text


def test_stop_all_cancels_only_this_root_s_jobs(two):
    text, cancelled = two(hpc.stop_command(everything=True))
    assert cancelled == ["1", "2", "3", "7", "8"]
    assert UNKNOWN in text


def test_a_variant_s_stop_is_this_root_s_controller(two):
    assert two(hpc.stop_command("-"))[1] == ["1"]


def test_status_counts_this_root_s_jobs_and_names_the_unknown(two):
    text, cancelled = two(hpc.status_command())
    assert cancelled == []
    mine = text.split("not known")[0]
    assert "variant=-;commit=a" in mine
    assert "commit=b" not in text
    assert UNKNOWN not in mine
    assert UNKNOWN in text


def test_a_run_s_jobs_are_named_for_its_root():
    got = compute.slurm_args({"ROOT": "/r/a", "SLURM_JOBS": "4"})
    prefix = got[got.index("--slurm-jobname-prefix") + 1]
    assert prefix == f"{hpc.JOB_PREFIX}-{compute.root_key('/r/a')}"
    assert hpc.controller_name("/r/a").endswith(compute.root_key("/r/a"))
    assert compute.root_key("/r/a") == compute.root_key("/r/a/")
    assert compute.root_key("/r/a") != compute.root_key("/r/b")
