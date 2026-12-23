"""A controller at its time limit starts again (flowlib.controllerrestart).

`squeue`, `scontrol` and `task` stand in; nothing reaches a cluster. The
last test runs Snakemake itself on a toy workflow, its jobs detached as
Slurm's are.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
from flowlib import controllerrestart as restart  # noqa: E402
from flowlib import controllerstate  # noqa: E402

JOB = "41"


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A controller job of a ROOT, with its Slurm and `task` stood in."""
    root, here, bin_ = (tmp_path / n for n in ("root", "checkout", "bin"))
    (root / "logs").mkdir(parents=True)
    bin_.mkdir()
    here.mkdir()
    (here / "workflow").symlink_to(ROOT / "workflow")
    (tmp_path / "local.env").write_text(f"ROOT={root}\nCOMPUTE=slurm\n")
    monkeypatch.setenv("LOCAL_CONFIG", str(tmp_path / "local.env"))
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    for name in ("ROOT", "COMPUTE", "VARIANT", "SLURM_RESTART_COUNT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RUNS", "tiny base")
    monkeypatch.setenv("BDBV_CODE_COMMIT", "abc")
    monkeypatch.setenv("SLURM_JOB_ID", JOB)
    monkeypatch.setenv("SLURM_JOB_NAME", hpc.controller_name(str(root)))
    monkeypatch.setattr(hpc, "CHECKOUT", here)
    monkeypatch.setattr(restart, "POLL_S", 0.05)
    monkeypatch.setattr(restart, "KILL_S", 0)

    class Cluster:
        def __init__(self):
            self.root, self.checkout, self.tmp = root, here, tmp_path
            self.program("squeue", "exit 0")
            self.program("scontrol", f'echo "$@" >>{tmp_path}/scontrol')
            self.program("scancel", f'echo "$@" >>{tmp_path}/scancel')
            self.program("uv", f'echo "$@" >>{tmp_path}/uv')
            self.task("exit 0", "exit 0")

        def program(self, name, body):
            (bin_ / name).write_text(f"#!/bin/sh\n{body}\n")
            (bin_ / name).chmod(0o755)

        def task(self, work, plan):
            """Stand in for the target's pass (`work`) and dry run."""
            self.program(
                "task",
                f'echo "$@" >>{tmp_path}/task\n'
                f'case " $* " in *" -n "*) {plan};; *) {work};; esac',
            )

        def jobs(self, *ids):
            key = hpc.compute.root_key(root)
            lines = "\n".join(
                f"{i} bdbv-{key}_u rule_train_run_wildcards_tiny_1" for i in ids
            )
            self.program("squeue", f"cat <<'END'\n{lines}\nEND")

        def ends_in(self, seconds):
            by = time.time() + restart.LEAD_S + seconds
            monkeypatch.setenv("SLURM_JOB_END_TIME", str(by))

        def said(self, name):
            path = tmp_path / name
            return path.read_text().splitlines() if path.exists() else []

        @property
        def record(self):
            return json.loads((root / controllerstate.RECORD).read_text())

        def requeued(self, count=1):
            """Be the job as Slurm starts it again."""
            monkeypatch.setenv("SLURM_RESTART_COUNT", str(count))

        def run(self):
            return hpc.main(["controller", "finetune"])

    got = Cluster()
    got.ends_in(3600)
    return got


def test_a_controller_out_of_time_requeues_its_own_job(cluster):
    cluster.ends_in(1)
    cluster.task("sleep 60", "exit 0")
    started = time.time()
    assert cluster.run() != 0
    assert time.time() - started < 30
    assert cluster.said("scontrol") == [f"requeue {JOB}"]
    got = cluster.record
    assert (got["state"], got["restarts"]) == ("restarting", 1)
    assert (got["target"], got["runs"]) == ("finetune", ["tiny", "base"])
    assert got["commit"] == "abc"
    assert cluster.said("scancel") == []


def test_out_of_time_between_passes_also_restarts(cluster):
    cluster.ends_in(-1)
    assert cluster.run() != 0
    assert cluster.said("task") == []
    assert cluster.said("scontrol") == [f"requeue {JOB}"]


@pytest.mark.parametrize(
    ("work", "state"), [("exit 0", "finished"), ("exit 3", "failed")]
)
def test_a_controller_that_ended_never_restarts(cluster, work, state):
    cluster.task(work, "exit 0")
    cluster.run()
    assert cluster.record["state"] == state
    assert cluster.said("scontrol") == []


def test_a_stopped_controller_never_restarts(cluster):
    # A stop is `scancel`: Slurm sends the job SIGTERM.
    cluster.task(f"touch {cluster.tmp}/on; exec sleep 60", "exit 0")
    process = subprocess.Popen(
        [sys.executable, "workflow/scripts/hpc.py", "controller", "finetune"],
        cwd=cluster.checkout,
    )
    while not (cluster.tmp / "on").exists():
        time.sleep(0.05)
    process.terminate()
    assert process.wait(10) != 0
    assert cluster.said("scontrol") == []
    assert cluster.record["state"] == "running"


def test_a_restart_carries_on_the_same_run(cluster):
    cluster.ends_in(-1)
    cluster.run()
    cluster.requeued()
    cluster.ends_in(3600)
    assert cluster.run() == 0
    got = cluster.record
    assert (got["state"], got["restarts"]) == ("finished", 1)
    assert (got["target"], got["runs"]) == ("finetune", ["tiny", "base"])
    # The last controller was killed, so its lock is still there, and a
    # job killed with it may have left part of a file.
    assert any("--unlock" in c for c in cluster.said("uv"))
    first, plan = cluster.said("task")
    assert first == "workflow:finetune -- --rerun-incomplete"
    assert "--rerun-incomplete" not in plan


def test_a_restart_waits_for_the_jobs_still_running(cluster):
    cluster.ends_in(-1)
    cluster.run()
    cluster.requeued()
    cluster.jobs(11, 12)
    cluster.ends_in(1)
    assert cluster.run() != 0
    # It ran and cancelled nothing while they were there, and its own
    # time ran out, so it restarts again.
    assert cluster.said("task") == []
    assert cluster.said("scancel") == []
    assert cluster.record["restarts"] == 2


def test_a_queue_that_does_not_answer_is_not_an_empty_one(cluster):
    cluster.ends_in(-1)
    cluster.run()
    cluster.requeued()
    cluster.program("squeue", "exit 1")
    cluster.ends_in(1)
    cluster.run()
    assert cluster.said("task") == []


def test_restarts_are_limited(cluster, capsys):
    for n in range(restart.MOST + 1):
        cluster.requeued(n)
        cluster.ends_in(-1)
        assert cluster.run() != 0
    assert len(cluster.said("scontrol")) == restart.MOST
    assert cluster.record["state"] == "stopped"
    assert f"{restart.MOST} restarts" in capsys.readouterr().out


def test_a_requeue_that_slurm_refuses_is_a_stopped_run(cluster):
    cluster.program("scontrol", "exit 1")
    cluster.ends_in(-1)
    assert cluster.run() != 0
    got = cluster.record
    assert (got["state"], got["restarts"]) == ("stopped", 0)


@pytest.mark.parametrize("state", ["running", "failed", "finished"])
def test_a_job_slurm_starts_again_itself_does_nothing(cluster, state):
    # A node that failed, say: not a time limit.
    controllerstate.write(cluster.root, state)
    cluster.requeued()
    assert cluster.run() != 0
    assert cluster.said("task") == []
    want = "stopped" if state == "running" else state
    assert cluster.record["state"] == want


def test_a_job_that_never_began_is_not_a_restart(cluster):
    controllerstate.write(cluster.root, "finished", job="7")
    cluster.requeued()
    assert cluster.run() == 0
    assert cluster.record["restarts"] == 0


def test_only_the_controller_s_own_job_has_a_limit(cluster, monkeypatch):
    cluster.ends_in(-1)
    monkeypatch.setenv("SLURM_JOB_NAME", "an-interactive-shell")
    assert cluster.run() == 0
    assert "restarts" not in cluster.record
    monkeypatch.delenv("SLURM_JOB_ID")
    assert cluster.run() == 0
    assert cluster.said("scontrol") == []


def test_the_limit_is_the_job_s_request_where_slurm_does_not_say():
    env = {"SLURM_JOB_ID": "1", "SLURM_JOB_NAME": "c"}
    week = 7 * 24 * 3600
    assert "--time=7-00:00:00" in hpc.CONTROLLER
    assert restart.stop_by(env, "c", now=0) == week - restart.LEAD_S


def test_the_job_may_be_requeued_and_keeps_its_log(cluster):
    got = hpc.sbatch_command({"ROOT": str(cluster.root)}, "finetune")
    assert "--requeue" in got
    assert "--open-mode=append" in got
    assert "--dependency=singleton" in got


def test_status_shows_the_restarts(cluster, capsys):
    cluster.ends_in(-1)
    cluster.run()
    capsys.readouterr()
    assert hpc.main(["runs"]) == 0
    said = capsys.readouterr().out
    assert f"restart 1 of {restart.MOST}" in said
    controllerstate.write(cluster.root, "running", restarts=2, waiting=["11"])
    assert "waiting for jobs 11" in restart.note(cluster.root)
    controllerstate.write(cluster.root, "running")
    assert restart.note(cluster.root) == ""


@pytest.mark.parametrize(
    ("squeue", "stage"),
    [("41 {name} PENDING", "queued"), ("", "stopped")],
)
def test_a_restarting_run_is_live_until_it_is_cancelled(cluster, squeue, stage):
    cluster.ends_in(-1)
    cluster.run()
    line = squeue.format(name=hpc.controller_name(str(cluster.root)))
    cluster.program("squeue", f"echo '{line}'")
    cluster.program("sacct", "exit 0")
    cluster.program("pgrep", "exit 1")
    got = subprocess.run(
        ["bash", "-c", hpc.state_shell()],
        cwd=cluster.checkout, capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert controllerstate.stage(controllerstate.parse(got.stdout)) == stage


def test_a_restart_repeats_a_part_file_but_never_a_checkpoint(
    cluster, monkeypatch
):
    marked = ["runs/a/train/n100/settings.json", "runs/a/scores/x.csv"]
    monkeypatch.setattr(hpc.markers, "stale", lambda *_: marked)
    assert "n100" in hpc.clean_markers({}, restarted=True)
    monkeypatch.setattr(hpc.markers, "stale", lambda *_: marked[1:])
    assert hpc.clean_markers({}, restarted=True) is None
    assert "x.csv" in hpc.clean_markers({})
    assert cluster.said("uv") == []


SNAKEFILE = """
rule all:
    input: "long.txt", "late.txt", "cut.txt"

rule long:
    output: "long.txt"
    shell: "echo ran >>long.ran; while [ ! -e cut ]; do sleep 1; done; "
        "touch started; sleep 8; echo whole > {output}"

rule cut:
    output: "cut.txt"
    shell: "echo ran >>cut.ran; echo part > {output}; "
        "[ -e cut ] || {{ touch cut; kill -9 0; }}; echo whole > {output}"

rule wait:
    output: "wait.txt"
    localrule: True
    shell: "echo ran >>wait.ran; while [ ! -e long.txt ]; do sleep 1; done; "
        "echo landed > {output}"

rule late:
    input: "long.txt", "wait.txt"
    output: "late.txt"
    shell: "echo ran >>late.ran; echo late > {output}"
"""


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
def test_snakemake_picks_up_a_job_that_outlived_its_controller(
    cluster, monkeypatch
):
    pytest.importorskip("snakemake_executor_plugin_cluster_generic")
    here, tmp = cluster.checkout, cluster.tmp
    (here / "Snakefile").write_text(SNAKEFILE)
    snakemake = f"{sys.executable} -m snakemake"
    # A job is a process of its own session, listed while it is there.
    submit = tmp / "submit.py"
    submit.write_text(
        "import subprocess, sys\nfrom pathlib import Path\n"
        "null = subprocess.DEVNULL\n"
        "job = subprocess.Popen(['sh', sys.argv[1]], stdin=null,\n"
        "    stdout=null, stderr=null, start_new_session=True)\n"
        f"Path({str(tmp)!r}, 'live', str(job.pid)).touch()\n"
        "print(job.pid)\n"
    )
    (tmp / "live").mkdir()
    cluster.program("submit", f'exec {sys.executable} {submit} "$1"')
    key = hpc.compute.root_key(cluster.root)
    cluster.program(
        "squeue",
        f"for i in $(ls {tmp}/live); do kill -0 $i 2>/dev/null && "
        f'echo "$i bdbv-{key}_u rule_long"; done; exit 0',
    )
    options = (
        "--executor cluster-generic --cluster-generic-submit-cmd submit "
        "--jobs 4 --cores 2 --latency-wait 5 --rerun-triggers mtime"
    )
    cluster.program(
        "task",
        f'shift; [ "$1" = -- ] && shift\nexec {snakemake} {options} "$@"',
    )
    cluster.program("uv", f'shift 4\nexec {snakemake} "$@"')
    monkeypatch.setattr(hpc.compute, "args", lambda _: ["--cores", "1"])

    # Out of time once the long job is running.
    end = time.time() + 3600 + restart.LEAD_S
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(end))
    monkeypatch.setattr(
        restart, "clock", lambda: end if (here / "started").exists() else 0
    )
    assert cluster.run() != 0
    assert cluster.said("scontrol") == [f"requeue {JOB}"]
    # The job outlived it, and what it was making is not there yet.
    assert len(hpc.old_jobs() + hpc.stale_jobs()) == 1
    assert (here / "cut.txt").read_text() == "part\n"
    assert not (here / "long.txt").exists()
    assert list((here / ".snakemake" / "locks").iterdir())

    cluster.requeued()
    monkeypatch.setattr(restart, "clock", lambda: 0)
    assert cluster.run() == 0
    assert (here / "late.txt").read_text() == "late\n"
    assert (here / "long.ran").read_text() == "ran\n"
    assert cluster.record["state"] == "finished"
    assert (here / "late.ran").read_text() == "ran\n"
    # Killed part way, so it is made again.
    assert (here / "cut.ran").read_text() == "ran\nran\n"
    assert (here / "cut.txt").read_text() == "whole\n"
