"""A cluster run driven from a laptop (workflow/scripts/hpc.py)."""

import inspect
import os
import shlex
import subprocess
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


SQUEUE = """\
#!/bin/sh
cat <<'END'
{}
END
"""


def _fake_squeue(tmp_path, monkeypatch, listing):
    """Put an `squeue` printing `listing` first on PATH."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(parents=True)
    squeue = bin_ / "squeue"
    squeue.write_text(SQUEUE.format(listing))
    squeue.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    # The jobs are this ROOT's, as its controller's log names them, and
    # the shell runs in a checkout with this one's workflow.
    root = tmp_path / "root"
    (root / "logs").mkdir(parents=True)
    names = [w for w in listing.split() if w.startswith("bdbv")]
    (root / "logs" / "controller-1.log").write_text(
        "".join(f"SLURM run ID: {n}\n" for n in names)
    )
    monkeypatch.setenv("ROOT", str(root))
    (tmp_path / "workflow").symlink_to(Path(__file__).parents[1])


def test_old_jobs_wait_and_only_a_live_controller_refuses(
    tmp_path, monkeypatch
):
    # A stopped run's jobs still queued or running do not stop the
    # checkout moving; another controller does.
    _fake_squeue(tmp_path, monkeypatch, "bdbv_rule_train_run\nbdbv_rule_score")
    busy = ["bash", "-c", hpc.busy_command()]
    assert subprocess.run(busy).returncode == 0
    _fake_squeue(
        tmp_path / "live", monkeypatch, "bdbv_rule_score\nbdbv-controller-1"
    )
    got = subprocess.run(busy, capture_output=True, text=True)
    assert got.returncode == 1
    assert "controller" in got.stderr


OLD = (
    "101 bdbv_u rule_train_segment_wildcards_tiny_200\n"
    "102 bdbv_u rule_score_germany_shard_wildcards_label=x\n"
    "103 bdbv_u rule_simulate_chunk_wildcards_round=369\n"
    "104 bdbv_u rule_simulate_batch_wildcards_round=369\n"
    "105 bdbv_u rule_validation_forecasts_base_shard\n"
    "106 bdbv_u rule_simulate_part_3020\n"
    "9 bdbv-controller-1 variant=;commit=a\n"
    "7 other_job rule_train_segment"
)


def test_the_controller_waits_only_on_old_sims_and_trainers(
    tmp_path, monkeypatch
):
    # Sims and the trainer write files the new run plans on; old scoring
    # is planned again, its finished dates kept, so it is cancelled.
    _fake_squeue(tmp_path, monkeypatch, OLD)
    # A partly done chunk's job (`simulate_part_<stem>`) is kept too.
    assert hpc.old_jobs() == ["101", "103", "104", "106"]
    assert hpc.stale_jobs() == ["102", "105"]
    got = hpc.sbatch_command({"ROOT": "/r"}, "finetune", after=["101", "103"])
    assert "--dependency=singleton,afterany:101:103" in got


RULES = Path(__file__).parents[2] / "workflow" / "rules"


def _rules() -> dict[str, str]:
    """Return each rule of the workflow's rule files with its body."""
    out: dict[str, str] = {}
    name = None
    for smk in sorted(RULES.glob("*.smk")):
        for line in smk.read_text().splitlines():
            if line.startswith(("rule ", "checkpoint ")):
                name = line.split()[1].rstrip(":")
                out[name] = ""
            elif line and not line[0].isspace():
                name = None
            elif name:
                out[name] += line + "\n"
    return out


def test_every_trainer_and_sim_rule_is_kept():
    # A trainer (it takes the GPU) or a sim job a stop or a relaunch
    # cancelled would be lost work; each must be in KEEP_RULES, and each
    # kept rule a rule of the workflow.
    rules = _rules()
    trainers = {r for r, body in rules.items() if "gpu=1," in body}
    sims = {
        r
        for r, body in rules.items()
        if r.startswith("simulate_") and "localrule: True" not in body
    }
    assert {"train_run", "train_real", "simulate_batch"} <= trainers | sims
    assert trainers | sims == set(hpc.KEEP_RULES)
    # The partly done chunks' rules, named in a loop.
    part = (RULES / "simulate.smk").read_text()
    assert 'f"simulate_part_{_stem}"' in part


REAL = (
    "201 bdbv_0d64d55c rule_train_run_wildcards_tiny-finetuned_1\n"
    "202 bdbv_cf3f6a99 rule_train_run_wildcards_mini-finetuned_1\n"
    "203 bdbv_a96f2f00 rule_gpu-tiny-finetuned-n200_ebola_run_forecast_"
    "shard_tiny-finetuned_n200_3\n"
    "204 bdbv_7e1527a7 rule_simulate_part_3020\n"
    "205 bdbv_7e1527a8 rule_simulate_chunk_wildcards_369_3\n"
    "206 bdbv_7e1527a9 rule_score_germany_shard_wildcards_x_2\n"
    "207 bdbv_7e1527aa rule_train_real_wildcards_real-tiny_100\n"
    "8216337 bdbv-controller-20ec36d2 variant=-;commit=72dd850d4c84"
)
"""squeue lines as the Slurm executor writes them: its comment is
`rule_<rule or group>_wildcards_<the wildcards' values, joined by _>`."""


def test_a_relaunch_waits_on_live_trainers_and_cancels_scoring(
    tmp_path, monkeypatch
):
    _fake_squeue(tmp_path, monkeypatch, REAL)
    assert hpc.old_jobs() == ["201", "202", "204", "205", "207"]
    assert hpc.stale_jobs() == ["203", "206"]


def test_a_run_s_trainer_is_found_by_its_wildcards(tmp_path, monkeypatch):
    # FRESH refuses while one of its runs trains (`trainer_jobs`).
    _fake_squeue(tmp_path, monkeypatch, REAL)
    assert hpc.trainer_jobs(["tiny-finetuned"]) == ["201"]
    assert hpc.trainer_jobs(["real-tiny"]) == ["207"]
    assert hpc.trainer_jobs(["tiny"]) == []


def _fake_scancel(tmp_path):
    record = tmp_path / "cancelled"
    scancel = tmp_path / "bin" / "scancel"
    scancel.write_text(f'#!/bin/sh\necho "$@" >>{record}\n')
    scancel.chmod(0o755)
    return record


def test_stop_cancels_the_controller_and_old_scoring(tmp_path, monkeypatch):
    _fake_squeue(tmp_path, monkeypatch, OLD)
    record = _fake_scancel(tmp_path)
    got = subprocess.run(
        ["bash", "-c", hpc.stop_command()], cwd=tmp_path, check=False
    )
    assert got.returncode == 0
    cancelled = record.read_text().split()
    assert sorted(cancelled) == ["102", "105", "9"]


def test_stop_keeps_live_trainers_and_sims(tmp_path, monkeypatch):
    _fake_squeue(tmp_path, monkeypatch, REAL)
    record = _fake_scancel(tmp_path)
    subprocess.run(["bash", "-c", hpc.stop_command()], cwd=tmp_path, check=True)
    assert sorted(record.read_text().split()) == ["203", "206", "8216337"]


def test_a_variant_s_stop_leaves_the_scoring(tmp_path, monkeypatch):
    _fake_squeue(tmp_path, monkeypatch, OLD.replace("variant=;", "variant=v;"))
    record = _fake_scancel(tmp_path)
    subprocess.run(
        ["bash", "-c", hpc.stop_command("v")], cwd=tmp_path, check=True
    )
    assert record.read_text().split() == ["9"]


def test_stop_all_cancels_every_job_of_this_root(tmp_path, monkeypatch):
    # Trainers and sims too, but not another user's job of ours.
    _fake_squeue(tmp_path, monkeypatch, REAL + "\n300 other rule_x")
    record = _fake_scancel(tmp_path)
    subprocess.run(
        ["bash", "-c", hpc.stop_command(everything=True)],
        cwd=tmp_path,
        check=True,
    )
    assert sorted(record.read_text().split()) == sorted(
        ["201", "202", "203", "204", "205", "206", "207", "8216337"]
    )
    assert (tmp_path / "output" / "coordinator.stop").exists()


def test_the_stop_task_passes_all(monkeypatch, tmp_path):
    sent = _laptop(monkeypatch, tmp_path)
    assert hpc.main(["stop", "--all"]) == 0
    assert sent[-1] == hpc.on_cluster("h", "p", hpc.stop_shell(everything=True))
    block = (RULES.parent / "Taskfile.yml").read_text()
    block = block.split("\n  stop:\n", 1)[1].split("\n\n", 1)[0]
    assert '{{if eq (.ALL | default "0") "1"}} --all{{end}}' in block


def test_stop_all_is_not_for_one_variant(monkeypatch, tmp_path):
    _laptop(monkeypatch, tmp_path)
    assert hpc.main(["stop", "--all", "--variant", "v"]) == 2


def test_the_controller_is_a_small_long_job_with_the_target():
    cfg = {"ROOT": "/r", "SLURM_ACCOUNT": "acct"}
    got = hpc.sbatch_command(cfg, "finetune")
    assert "--cpus-per-task=1" in got
    assert "--account=acct" in got
    assert "--wrap=python3 workflow/scripts/hpc.py controller finetune" in got
    assert "--output=/r/logs/controller-%j.log" in got
    assert any(a.startswith("--job-name=bdbv") for a in got)


def test_the_controller_asks_for_no_more_time_than_a_partition_gives(tmp_path):
    parts = tmp_path / "partitions.yaml"
    cfg = {"ROOT": "/r", "SLURM_PARTITIONS": str(parts)}

    def minutes(text):
        parts.write_text(text)
        got = hpc.sbatch_command(cfg, "finetune")
        return [a for a in got if a.startswith("--time=")]

    gpu = "  gpu:\n    max_runtime: 4320\n    max_gpu: 2\n"
    cpu = "partitions:\n  normal:\n    max_runtime: {}\n"
    assert minutes(cpu.format(25200) + gpu) == [f"--time={14 * 1440}"]
    assert minutes(cpu.format(10080) + gpu) == [f"--time={7 * 1440}"]
    assert minutes("partitions:\n" + gpu) == [f"--time={7 * 1440}"]
    del cfg["SLURM_PARTITIONS"]
    assert f"--time={7 * 1440}" in hpc.sbatch_command(cfg, "finetune")


def test_stop_tells_the_coordinator():
    got = hpc.stop_command()
    assert "coordinator.stop" in got
    assert "bdbv-controller" in got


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
    for left in ("runs/*/sims", "runs/*/train/state", "blocks", "jax-cache"):
        assert f"--exclude=/{left}/" in got
    assert "--update" in got
    assert got[-2:] == ["hpc:/r/", f"{tmp_path}/"]


def test_results_bring_the_rounds_simulations_home(tmp_path):
    # The paper's simulation figures and the validation forecasts read
    # them: counts, settings and latent paths alike.
    got = hpc.rsync_results("hpc", "/r", tmp_path)
    rounds = [a for a in got if a.startswith("--exclude=/rounds/")]
    assert rounds == ["--exclude=/rounds/r74/"]
    # Archive mode keeps the HPC's file times, so nothing older reruns.
    assert "-az" in got


def test_results_never_bring_the_test_round(tmp_path):
    assert hpc.config_test_round() == 74
    got = hpc.rsync_results("hpc", "/r", tmp_path)
    filters = [a for a in got if a.startswith(("--include", "--exclude"))]
    assert filters[0] == "--exclude=/rounds/r74/"
    one = hpc.rsync_results("hpc", "/r", tmp_path, run="tiny")
    assert "--exclude=/rounds/r74/" in one


def test_the_test_round_is_read_from_the_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "runs:\n  a: {}\ngrid_rounds:\n  # test\n  rounds: [1]\n"
        "  test_round: 12\nother:\n  test_round: 3\n"
    )
    assert hpc.config_test_round(config) == 12
    config.write_text("grid_rounds:\n  rounds: [1]\n")
    assert hpc.config_test_round(config) is None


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


def test_the_controller_has_room_for_the_dashboard_snapshot():
    # The snapshot's builds run in the controller's job, beside it:
    # Snakemake's 4 GB and a build's peak (under 1 GB), with room to
    # spare, but not a node's worth.
    mem = next(x for x in hpc.CONTROLLER if x.startswith("--mem="))
    assert mem.endswith("G")
    assert 8 <= int(mem[6:-1]) < 16


def test_a_stale_snapshot_is_named(tmp_path):
    import json

    assert hpc.snapshot_note(tmp_path) is None
    (tmp_path / "build.json").write_text(
        json.dumps(
            {
                "ok": False,
                "at": "2026-01-02T10:00:00+00:00",
                "outcome": "failed: killed by SIGKILL after 90 s",
                "last_ok": "2026-01-02T08:00:00+00:00",
            }
        )
    )
    note = hpc.snapshot_note(tmp_path)
    assert "SIGKILL" in note
    assert "08:00" in note
    (tmp_path / "build.json").write_text(json.dumps({"ok": True}))
    assert hpc.snapshot_note(tmp_path) is None


def test_the_dashboard_copies_as_often_as_a_run_writes():
    from flowlib.dashboard import serve

    every = inspect.signature(hpc.dashboard).parameters["every"].default
    assert every == serve.SNAPSHOT_EVERY == 300


def _mark(incomplete, path):
    import base64

    name = base64.urlsafe_b64encode(str(path).encode()).decode()
    incomplete.mkdir(parents=True, exist_ok=True)
    (incomplete / name).write_text("")


def test_submit_cleans_up_the_marks_left_on_whole_checkpoints(
    tmp_path, monkeypatch
):
    # A controller stopped while it waited for a checkpoint leaves
    # Snakemake's mark on it; the trainer then saves it whole. The next
    # submit cleans the mark up, so Snakemake plans; any other marked
    # file stops the submit.
    import json

    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    where = tmp_path / "root" / "runs" / "a" / "train" / "n100"
    (where / "finetuned-ckpt").mkdir(parents=True)
    (where / "finetuned-ckpt" / "adapter_model.safetensors").write_text("w")
    (where / "settings.json").write_text(json.dumps({"hash": "abc"}))
    (where / "state").mkdir()
    (where / "state" / "state.json").write_text('{"done": 100}')
    incomplete = tmp_path / ".snakemake" / "incomplete"
    ran = []

    def run(cmd, cwd):
        assert cwd == tmp_path
        ran.append(cmd)
        return type("Done", (), {"returncode": 0})()

    cfg = {"COMPUTE": "slurm"}
    assert hpc.clean_markers(cfg, run) is None
    assert ran == []
    _mark(incomplete, where / "settings.json")
    assert hpc.clean_markers(cfg, run) is None
    (cmd,) = ran
    assert "--cleanup-metadata" in cmd
    assert str(where / "settings.json") in cmd
    (where / "state" / "state.json").write_text('{"done": 50}')
    got = hpc.clean_markers(cfg, run)
    assert got is not None
    assert "not whole" in got
    assert len(ran) == 1


def test_submit_passes_the_runs_at_once_to_the_controller(monkeypatch):
    sent = []
    monkeypatch.setattr(hpc.localconfig, "read", lambda: {"CLUSTER": "h:p"})
    monkeypatch.setattr(hpc, "pushed_commit", lambda _ref: ("abc", "url"))
    monkeypatch.setattr(hpc, "live_there", lambda *_: [])
    monkeypatch.setattr(
        hpc.subprocess,
        "run",
        lambda cmd, **_: sent.append(cmd) or type("R", (), {"returncode": 0}),
    )
    assert hpc.main(["train", "--share", "large", "--parallel-runs", "2"]) == 0
    command = shlex.split(sent[-1][2])[2]
    assert "HPC_SHARE=large PARALLEL_RUNS=2 " in command


def _laptop(monkeypatch, tmp_path, cluster="h:p"):
    """Run `hpc.main` where CLUSTER is `cluster`, recording commands."""
    sent = []
    cfg = {"CLUSTER": cluster, "ROOT": str(tmp_path), "DASHBOARD_PORT": "8"}
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "pushed_commit", lambda _ref: ("abc", "url"))
    monkeypatch.setattr(hpc, "live_there", lambda *_: [])
    monkeypatch.setattr(hpc, "remote_value", lambda *_: "/r")

    def run(cmd, **_):
        sent.append(cmd)
        return type("R", (), {"returncode": 0, "stdout": "{}"})

    monkeypatch.setattr(hpc.subprocess, "run", run)
    return sent


@pytest.mark.parametrize("what", ["train", "status", "logs", "stop", "results"])
def test_each_command_goes_to_the_host_the_run_lives_on(
    what, monkeypatch, tmp_path
):
    sent = _laptop(monkeypatch, tmp_path)
    assert hpc.main([what]) == 0
    assert sent
    assert sent[-1][0] in ("ssh", "rsync")
    assert "h" in sent[-1] or any(a.startswith("h:") for a in sent[-1])
    sent.clear()
    monkeypatch.setitem(hpc.localconfig.read(), "CLUSTER", "")
    assert hpc.main([what]) == 0
    assert all(cmd[0] not in ("ssh", "rsync") for cmd in sent)


class _StoppedError(Exception):
    pass


def _serving(monkeypatch):
    """Record the dashboard's static server; stop its loop at the sleep."""
    served = []

    class Server:
        def __init__(self, cmd):
            served.append(cmd)

        def terminate(self):
            pass

    def stop(_):
        raise _StoppedError

    monkeypatch.setattr(hpc.subprocess, "Popen", Server)
    monkeypatch.setattr(hpc.time, "sleep", stop)
    return served


def _snapshot_writes(sent):
    return [c for c in sent if "workflow/scripts/dashboard.py" in " ".join(c)]


def test_the_dashboard_copies_the_snapshot_from_where_the_run_lives(
    monkeypatch, tmp_path
):
    sent = _laptop(monkeypatch, tmp_path)
    served = _serving(monkeypatch)
    with pytest.raises(_StoppedError):
        hpc.main(["dashboard"])
    assert sent[0][0] == "rsync"
    assert sent[0][-2] == "h:/r/reports/dashboard-snapshot/"
    copy = tmp_path / "output" / "dashboard-snapshot"
    assert sent[0][-1] == f"{copy}/"
    (server,) = served
    assert server[server.index("-d") + 1] == str(copy)
    # The hub reports are this machine's, wherever the run lives.
    assert server[server.index("--hub") + 1] == str(tmp_path / "hub")
    assert server[-1] == "8"


@pytest.mark.parametrize("writing", [True, False])
def test_the_dashboard_serves_the_snapshot_here_when_the_run_is_here(
    writing, monkeypatch, tmp_path
):
    sent = _laptop(monkeypatch, tmp_path, cluster="")
    served = _serving(monkeypatch)
    monkeypatch.setattr(hpc.serve, "writing", lambda _cfg: writing)
    with pytest.raises(_StoppedError):
        hpc.main(["dashboard"])
    assert all(c[0] not in ("ssh", "rsync") for c in sent)
    folder = tmp_path / "reports" / "dashboard-snapshot"
    (server,) = served
    assert server[server.index("-d") + 1] == str(folder)
    # A run writing the snapshot here leaves it to the run; with none,
    # the dashboard writes it.
    writes = _snapshot_writes(sent)
    if writing:
        assert writes == []
    else:
        (write,) = writes
        assert write[write.index("--snapshot") + 1] == str(folder)


def test_the_dashboard_of_one_run_writes_that_run_alone(monkeypatch, tmp_path):
    sent = _laptop(monkeypatch, tmp_path, cluster="")
    served = _serving(monkeypatch)
    monkeypatch.setattr(hpc.serve, "writing", lambda _cfg: True)
    with pytest.raises(_StoppedError):
        hpc.main(["dashboard", "--run", "tiny-finetuned"])
    folder = tmp_path / "reports" / "dashboard-snapshot-tiny-finetuned"
    (write,) = _snapshot_writes(sent)
    assert write[write.index("--snapshot") + 1] == str(folder)
    assert write[-2:] == ["--run", "tiny-finetuned"]
    assert served[0][served[0].index("-d") + 1] == str(folder)


def test_writing_the_dashboard_once_writes_it_where_the_run_lives(
    monkeypatch, tmp_path
):
    sent = _laptop(monkeypatch, tmp_path)
    assert hpc.main(["dashboard-write"]) == 0
    (ssh,) = sent
    assert ssh[:2] == ["ssh", "h"]
    assert "--snapshot /r/reports/dashboard-snapshot" in ssh[2]
    sent.clear()
    monkeypatch.setitem(hpc.localconfig.read(), "CLUSTER", "")
    assert hpc.main(["dashboard-write", "--run", "tiny"]) == 0
    (write,) = sent
    folder = tmp_path / "reports" / "dashboard-snapshot-tiny"
    assert write[write.index("--snapshot") + 1] == str(folder)
    assert write[-2:] == ["--run", "tiny"]


def test_train_starts_one_run_by_name(monkeypatch, tmp_path):
    sent = _laptop(monkeypatch, tmp_path)
    assert hpc.main(["train", "--run", "tiny-finetuned"]) == 0
    command = shlex.split(sent[0][2])[2]
    assert "RUNS=tiny-finetuned " in command
    assert command.endswith("hpc.py login-submit finetune")
    sent.clear()
    monkeypatch.setitem(hpc.localconfig.read(), "CLUSTER", "")
    assert hpc.main(["train", "--run", "tiny-finetuned"]) == 0
    assert sent == [["task", "workflow:finetune", "RUNS=tiny-finetuned"]]


def test_status_shows_each_run_s_step_speed_and_scoring(tmp_path):
    import json

    train = tmp_path / "runs" / "tiny-finetuned" / "train"
    for n in (10, 20):
        (train / f"n{n}").mkdir(parents=True)
        (train / f"n{n}" / "settings.json").write_text("{}")
    (train / "stream-status.json").write_text(
        json.dumps(
            {"stage": "training", "step": 79, "outbreaks": 20, "target": 8000}
        )
    )
    (train / "timings").mkdir()
    (train / "timings" / "n20.json").write_text(
        json.dumps(
            {
                "chunks": [
                    {"first": 1, "last": 10, "steps": 30, "seconds": 60.0},
                    {"first": 11, "last": 20, "steps": 50, "seconds": 60.0},
                ]
            }
        )
    )
    scores = tmp_path / "runs" / "tiny-finetuned" / "scores" / "germany-days"
    scores.mkdir(parents=True)
    (scores / "n10.done").write_text("")
    got = hpc.runs_summary(tmp_path)
    assert "tiny-finetuned  -  -  n20" in got
    assert "training, step 79, 20/8000 simulations" in got
    # 20 simulations and 80 steps in 120 s.
    assert "600 simulations/h, 40.0 steps/min" in got
    assert "scored 1/2" in got


def test_logs_tail_the_controller_and_the_run_s_trainer():
    got = hpc.logs_command("/r", "tiny-finetuned", 40)
    assert "/r/logs/controller-*.log" in got
    assert "/r/runs/tiny-finetuned/train/*.log" in got
    assert "tail -n 40" in got
    assert "/r/runs/*/train/*.log" in hpc.logs_command("/r", "", 40)


def test_status_counts_the_unit_the_scoring_writes():
    from flowlib import scoring

    assert scoring.GERMANY_UNIT == hpc.SCORED


def test_an_unknown_run_name_is_an_error(monkeypatch, tmp_path, capsys):
    sent = _laptop(monkeypatch, tmp_path)
    assert hpc.main(["train", "--run", "no-such-run"]) != 0
    assert sent == []
    assert "no-such-run" in capsys.readouterr().err
    assert "tiny-finetuned" in hpc.config_runs()


class _Fake:
    """A stand-in `subprocess.run` for the controller: each target pass
    returns the next of `codes`, each dry run the next of `plans`."""

    def __init__(self, codes, plans):
        self.codes, self.plans, self.calls = list(codes), list(plans), []

    def __call__(self, argv, **_kw):
        self.calls.append(argv)
        if "-n" in argv:
            return subprocess.CompletedProcess(argv, 0, self.plans.pop(0), "")
        return subprocess.CompletedProcess(argv, self.codes.pop(0), "", "")


def _passes(fake):
    return [c for c in fake.calls if "-n" not in c]


def test_the_controller_runs_the_target_again_while_work_appears():
    # A run's turn comes once the run before it ends, so its work is
    # planned only by a pass after: one controller trains every run.
    fake = _Fake(
        [0, 0, 0],
        [
            "train_run 1\nawait_segment 2\ntotal 3\n",
            "train_run 1\ntotal 1\n",
            "",
        ],
    )
    assert hpc.controller("finetune", run=fake) == 0
    assert _passes(fake) == [["task", "workflow:finetune"]] * 3
    plan = next(c for c in fake.calls if "-n" in c)
    assert plan[:3] == ["task", "workflow:finetune", "--"]


def test_the_controller_stops_when_a_pass_fails():
    fake = _Fake([1], [])
    assert hpc.controller("finetune", run=fake) == 1
    assert len(fake.calls) == 1


def test_the_controller_stops_when_a_pass_makes_no_progress(capsys):
    stuck = "train_run 1\ntotal 1\n"
    fake = _Fake([0, 0], [stuck, stuck])
    assert hpc.controller("finetune", run=fake) == 1
    assert len(_passes(fake)) == 2
    assert "no progress" in capsys.readouterr().err


def test_status_counts_the_partly_done_chunks_as_one_rule():
    listing = (
        "bdbv_rule_simulate_part_3020 RUNNING\n"
        "bdbv_rule_simulate_part_3021 RUNNING\n"
    )
    got = subprocess.run(
        ["bash", "-c", f"printf '{listing}' | {hpc.FAMILY_SED}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert got.stdout.split("\n")[:2] == ["bdbv_rule_simulate_part RUNNING"] * 2
    assert hpc.FAMILY_SED in hpc.status_command()
