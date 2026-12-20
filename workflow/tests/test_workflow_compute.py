"""Where jobs run: one coordinator run placing jobs on its workers."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from flowlib import compute, forecast, machine

ROOT = Path(__file__).parents[2]

CFG = {
    "COMPUTE": "ssh",
    "ROOT": "/srv/rounds",
    "SCORE_CACHE": "/srv/rounds/scores",
    "WORKERS": "server=local workstation=mac:/Users/me/rounds:/Users/me/repo",
    "WORKER_GROUPS": "train=workstation score=server",
}


def test_single_is_the_default_and_has_no_workers():
    assert compute.mode({}) == "single"
    assert compute.workers({}) == {}


def test_workers_are_named_hosts_with_their_root_and_checkout():
    got = compute.workers(CFG, checkout="/home/me/repo")
    assert list(got) == ["server", "workstation"]
    assert got["server"] == compute.Worker(
        "server", "local", "/srv/rounds", "/home/me/repo"
    )
    assert got["workstation"] == compute.Worker(
        "workstation", "mac", "/Users/me/rounds", "/Users/me/repo"
    )


def test_a_worker_needs_a_root_and_checkout_unless_local():
    with pytest.raises(ValueError, match="workstation"):
        compute.workers({**CFG, "WORKERS": "workstation=mac"}, checkout="/r")


def test_groups_name_a_worker_or_any():
    got = compute.groups(CFG, ["server", "workstation"])
    assert got == {"train": "workstation", "score": "server"}
    with pytest.raises(ValueError, match="nowhere"):
        compute.groups({**CFG, "WORKER_GROUPS": "train=nowhere"}, ["server"])
    with pytest.raises(ValueError, match="group"):
        compute.groups(
            {**CFG, "WORKER_GROUPS": "trains=workstation"}, ["workstation"]
        )


def test_every_heavy_rule_has_a_group():
    assert compute.group_of("train_segment") == "train"
    assert compute.group_of("simulate_batch") == "simulate"
    assert compute.group_of("score_germany") == "score"
    assert compute.group_of("an_unlisted_rule") == "any"
    assert set(compute.RULE_GROUPS.values()) <= set(compute.GROUPS)


def test_paths_under_the_root_or_checkout_move_to_the_worker():
    workstation = compute.workers(CFG, checkout="/home/me/repo")["workstation"]
    at = compute.mapper("/srv/rounds", "/home/me/repo", workstation)
    assert (
        at("/srv/rounds/checkpoints/r6/x")
        == "/Users/me/rounds/checkpoints/r6/x"
    )
    assert at("output/foo.txt") == "/Users/me/repo/output/foo.txt"
    assert at("/home/me/repo/data/a.csv") == "/Users/me/repo/data/a.csv"
    with pytest.raises(ValueError, match="/etc/passwd"):
        at("/etc/passwd")


def test_a_job_elsewhere_takes_the_run_settings_but_not_the_machine_ones():
    workstation = compute.workers(CFG, checkout="/home/me/repo")["workstation"]
    cfg = {
        **CFG,
        "SIMS_FROM": "local",
        "DEVICE": "cuda",
        "HEADROOM_GB": "8",
        "HOST_NAME": "server",
        "HF_HOME": "/srv/hf",
    }
    env = compute.job_env(cfg, workstation)
    assert env["ROOT"] == "/Users/me/rounds"
    assert env["SCORE_CACHE"] == "/Users/me/rounds/scores"
    assert env["SIMS_FROM"] == "local"
    assert env["COMPUTE"] == "single"
    for key in ("DEVICE", "HEADROOM_GB", "HOST_NAME", "HF_HOME", "WORKERS"):
        assert key not in env


def test_a_job_fits_a_worker_with_room_left():
    budget = {"cores": 8, "mem_mb": 16000, "gpu": 1}
    need = {"cores": 2, "mem_mb": 4000, "gpu": 1}
    assert compute.fits(need, budget, [])
    assert not compute.fits(need, budget, [{"cores": 1, "mem_mb": 1, "gpu": 1}])
    assert not compute.fits({**need, "mem_mb": 20000}, budget, [])
    assert compute.fits({**need, "gpu": 0}, budget, [need])


def test_placement_takes_the_group_worker_or_the_first_that_fits():
    budgets = {
        "server": {"cores": 4, "mem_mb": 8000, "gpu": 1},
        "workstation": {"cores": 8, "mem_mb": 16000, "gpu": 1},
    }
    need = {"cores": 2, "mem_mb": 4000, "gpu": 0}
    busy = {"server": [{"cores": 4, "mem_mb": 0, "gpu": 0}], "workstation": []}
    assert compute.place("workstation", need, budgets, busy) == "workstation"
    assert compute.place("server", need, budgets, busy) is None
    assert compute.place("any", need, budgets, busy) == "workstation"
    idle = {"server": [], "workstation": []}
    assert compute.place("any", need, budgets, idle) == "server"


def test_the_train_worker_keeps_the_trainer_s_cores():
    # As `side_cores` under COMPUTE=single, the jobs beside the
    # trainer share the train worker's cores less the trainer's, and the
    # trainer's own threads are not kept twice.
    budget = {"cores": 16, "mem_mb": 64000, "gpu": 1, "trainer_cores": 4}
    side = compute.need({"rule": "score_germany", "threads": 12})
    trainer = compute.need(
        {"rule": "train_segment", "threads": 4, "resources": {"gpu": 1}}
    )
    assert side["side_cores"] == 12
    assert trainer["side_cores"] == 0
    assert compute.need({"rule": "train_real", "threads": 4})["side_cores"] == 0
    # Before the trainer starts: the side jobs leave its cores free.
    assert compute.fits(side, budget, [])
    assert not compute.fits(
        compute.need({"rule": "score_germany", "threads": 4}), budget, [side]
    )
    assert compute.fits(trainer, budget, [side])
    # With the trainer running: the side jobs still have their 12.
    assert compute.fits(side, budget, [trainer])
    # An older record has no `side_cores` and claims none.
    assert compute.fits(side, budget, [{"cores": 2, "mem_mb": 0, "gpu": 0}])
    # A worker with nothing kept is as before.
    plain = {k: v for k, v in budget.items() if k != "trainer_cores"}
    assert compute.fits({**side, "cores": 16, "side_cores": 16}, plain, [])


def test_a_job_wider_than_the_side_cores_still_runs_on_the_train_worker():
    # As `side_cores=min(threads, side)` under single: a side job claims
    # at most the side cores, so it never waits for ever on an idle worker.
    budget = {"cores": 16, "mem_mb": 64000, "gpu": 1, "trainer_cores": 4}
    wide = compute.need({"rule": "evaluate_checkpoint", "threads": 13})
    trainer = compute.need({"rule": "train_segment", "threads": 4})
    assert compute.fits(wide, budget, [])
    assert not compute.fits(wide, budget, [trainer])
    assert not compute.fits(trainer, budget, [wide])
    side = compute.need({"rule": "score_germany", "threads": 2})
    assert not compute.fits(wide, budget, [side])


def test_trainer_cores_leaving_no_core_keep_nothing():
    # As `machine.side_cores` under single (and `worker_budget`, which
    # then reports no `trainer_cores`): with no side core left nothing is
    # kept, so the jobs share the cores as on a worker with no trainer.
    for kept in (8, 10):
        budget = {"cores": 8, "mem_mb": 64000, "gpu": 1, "trainer_cores": kept}
        side = compute.need({"rule": "score_germany", "threads": 4})
        assert compute.fits(side, budget, [side])
        assert not compute.fits(side, budget, [side, side])


def test_a_worker_s_budget_names_the_cores_its_trainers_keep():
    cfg = {"CORES": "16", "MEM_MB": "32768", "GPUS": "0", "TRAINER_CORES": "4"}
    assert machine.worker_budget(cfg) == {
        "cores": 16,
        "mem_mb": 32768,
        "gpu": 1,
        "trainer_cores": 4,
    }
    # Nothing kept where nothing trains, or no core would be left.
    assert "trainer_cores" not in machine.worker_budget(
        {**cfg, "TRAINER_CORES": "0"}
    )
    assert "trainer_cores" not in machine.worker_budget({**cfg, "CORES": "4"})


def test_only_the_train_group_s_worker_keeps_trainer_cores(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("REMOTE_STATE", str(tmp_path))

    def budget_of(worker, _checkout, _cfg):
        return {**BUDGETS[worker.name], "trainer_cores": 4}

    monkeypatch.setattr(compute, "budget_of", budget_of)
    compute.args(CFG)
    saved = json.loads((tmp_path / "budgets.json").read_text())
    assert saved["workstation"]["trainer_cores"] == 4
    assert "trainer_cores" not in saved["server"]
    # With `train` on any worker, no worker keeps cores for it.
    compute.args({**CFG, "WORKER_GROUPS": "score=server"})
    saved = json.loads((tmp_path / "budgets.json").read_text())
    assert not any("trainer_cores" in b for b in saved.values())


def test_single_keeps_this_machine_and_the_default_profile():
    cfg = {"CORES": "8", "MEM_MB": "32768"}
    got = compute.args(cfg, path="")
    assert got[:2] == ["--workflow-profile", "workflow/profiles/default"]
    assert got[2:] == machine.args(cfg, path="")


def test_ssh_pools_the_workers_and_submits_through_the_scripts():
    budgets = {
        "server": {"cores": 12, "mem_mb": 50000, "gpu": 1},
        "workstation": {"cores": 10, "mem_mb": 24000, "gpu": 1},
    }
    got = compute.args(
        {**CFG, "SIM_SLOTS": "6", "SYNTH_SLOTS": "3"}, budgets=budgets
    )
    assert got[:2] == ["--workflow-profile", "workflow/profiles/ssh"]
    assert got[got.index("--jobs") + 1] == "22"
    res = got[got.index("--resources") + 1 :]
    assert "mem_mb=74000" in res
    assert "gpu=2" in res
    assert "sim_slots=6" in res
    assert "synth_slots=3" in res


def test_the_ssh_profile_names_the_scripts():
    text = (ROOT / "workflow" / "profiles" / "ssh" / "config.yaml").read_text()
    for name in ("submit", "status", "cancel"):
        script = f"workflow/scripts/remote/{name}.py"
        assert script in text
        assert (ROOT / script).is_file()


def test_the_budget_prints_as_json(tmp_path):
    local = tmp_path / "local.env"
    local.write_text("CORES=2\nMEM_MB=4096\n")
    env = {**os.environ, "LOCAL_CONFIG": str(local)}
    script = ROOT / "workflow" / "flowlib" / "machine.py"
    out = subprocess.run(
        ["python3", str(script), "budget"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    got = json.loads(out)
    assert got["cores"] == 2
    assert got["mem_mb"] == 4096
    assert got["gpu"] >= 1


def test_the_jobscript_gives_the_job_and_its_snakemake_arguments():
    script = (
        "#!/bin/sh\n"
        '# properties = {"rule": "b", "input": ["out/a-1.txt"], '
        '"output": ["out/b-1.txt"], "log": [], "threads": 2, '
        '"resources": {"mem_mb": 100, "gpu": 1}, "params": {}, "jobid": 1}\n'
        "cd /home/me/repo && /venv/bin/python -m snakemake "
        "--snakefile '/home/me/repo/Snakefile' --target-jobs 'b:x=1' "
        "--allowed-rules b --cores 'all' --attempt 1 --force-use-threads "
        "--wait-for-files '/home/me/repo/.snakemake/tmp.1' 'out/a-1.txt' "
        "--force --nolock --config 'rounds=[21]' --latency-wait 5 "
        "--scheduler-solver-path '/venv/bin' --mode 'remote' && touch x || "
        "(touch y; exit 1)\n"
    )
    job, argv = compute.read_jobscript(script)
    assert job["rule"] == "b"
    assert job["output"] == ["out/b-1.txt"]
    assert "--target-jobs" in argv
    assert "b:x=1" in argv
    assert argv[argv.index("--cores") + 1] == "2"
    assert "rounds=[21]" in argv
    for gone in ("--snakefile", "--wait-for-files", "--scheduler-solver-path"):
        assert gone not in argv
    assert "/home/me/repo/.snakemake/tmp.1" not in argv


BUDGETS = {
    "server": {"cores": 12, "mem_mb": 50000, "gpu": 1},
    "workstation": {"cores": 10, "mem_mb": 24000, "gpu": 1},
}


def test_a_worker_s_gpu_is_its_own_for_the_groups_placed_on_it():
    # Two pooled GPUs must not let two server score units start while the
    # workstation's GPU waits for the trainer.
    got = compute.args(CFG, budgets=BUDGETS)
    res = got[got.index("--resources") + 1 :]
    assert "gpu_workstation=1" in res
    assert "gpu_server=1" in res
    sets = got[got.index("--set-resources") + 1 : got.index("--resources")]
    assert "train_segment:gpu_workstation=1" in sets
    assert not any(s.startswith("score_germany:") for s in sets)
    assert not any(s.startswith("score_bdbv:") for s in sets)


def test_only_the_trainer_takes_the_gpu():
    # The GPU is the trainer's for the whole run: evaluation, scoring and
    # figures run beside it on the CPU and never hold the next segment up.
    # On Slurm a run's trainer is one job for every segment (`train_run`).
    assert {"train_segment", "train_run", "train_real"} == compute.GPU_RULES


def test_the_trainer_comes_before_every_other_job():
    rules = ROOT / "workflow" / "rules"
    seen = {}
    for smk in rules.glob("*.smk"):
        rule = None
        for line in smk.read_text().splitlines():
            if line.startswith(("rule ", "checkpoint ")):
                rule = line.split()[1].rstrip(":")
            elif line.strip().startswith("priority:"):
                seen[rule] = line.split(":", 1)[1].strip()
    assert seen.pop("train_segment") == "TRAINING.trainer_priority"
    assert seen.pop("train_run") == "TRAINING.trainer_priority"
    assert seen.pop("train_real") == "TRAINING.trainer_priority"
    for rule, value in seen.items():
        numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", value)]
        assert all(x < compute.TRAIN_PRIORITY for x in numbers), rule
    assert compute.side_priority(15, 3200) < compute.TRAIN_PRIORITY


def test_side_jobs_take_the_newest_checkpoint_first():
    assert compute.side_priority(15, 800) > compute.side_priority(15, 400)
    assert compute.side_priority(15, 100) > 15


def test_the_gpu_rules_are_those_that_take_the_gpu():
    rules = ROOT / "workflow" / "rules"
    found = set()
    for smk in rules.glob("*.smk"):
        rule = None
        for line in smk.read_text().splitlines():
            if line.startswith(("rule ", "checkpoint ")):
                rule = line.split()[1].rstrip(":")
            elif line.strip() == "gpu=1,":
                found.add(rule)
    assert found == compute.GPU_RULES


def test_a_worker_that_does_not_answer_is_left_out(tmp_path, monkeypatch):
    monkeypatch.setenv("REMOTE_STATE", str(tmp_path))

    def budget_of(worker, _checkout, _cfg):
        if worker.name == "workstation":
            raise subprocess.CalledProcessError(255, "ssh")
        return BUDGETS[worker.name]

    monkeypatch.setattr(compute, "budget_of", budget_of)
    got = compute.args(CFG)
    assert got[got.index("--jobs") + 1] == "12"
    saved = json.loads((tmp_path / "budgets.json").read_text())
    assert list(saved) == ["server"]


def test_another_compute_names_its_profile_and_nothing_else(tmp_path):
    # A cluster or cloud profile is configuration only: COMPUTE names
    # workflow/profiles/<name>, whose executor brings its own resources.
    (tmp_path / "workflow" / "profiles" / "hpc").mkdir(parents=True)
    cfg = {"COMPUTE": "hpc"}
    assert compute.mode(cfg, checkout=tmp_path) == "hpc"
    got = compute.args(cfg, checkout=tmp_path)
    assert got == ["--workflow-profile", "workflow/profiles/hpc"]
    with pytest.raises(ValueError, match="workflow/profiles/nowhere"):
        compute.mode({"COMPUTE": "nowhere"}, checkout=tmp_path)


def test_only_the_profiles_this_setup_uses_ship():
    profiles = ROOT / "workflow" / "profiles"
    assert sorted(p.name for p in profiles.iterdir()) == [
        "ci",
        "default",
        "slurm",
        "ssh",
    ]


def test_evaluation_is_a_group_a_host_can_place():
    # Validation-loss evaluation runs off the trainer's machine, wherever
    # WORKER_GROUPS puts `evaluate`.
    assert "evaluate" in compute.GROUPS
    for rule in ("evaluate_base", "evaluate_checkpoint"):
        assert compute.RULE_GROUPS[rule] == "evaluate"


def test_a_job_on_a_worker_reads_nothing_from_the_session(tmp_path):
    # ssh -tt gives the job a terminal; a job reading it (an interactive
    # shell, which may start a terminal multiplexer from its rc file)
    # would wait forever.
    w = compute.Worker("w", "local", str(tmp_path / "root"), str(tmp_path))
    command = compute.job_command(
        w, {"rule": "b", "wildcards": {}}, {"ROOT": str(tmp_path)}, "cat", []
    )
    got = subprocess.run(
        compute.on(w, command),
        input="from the session\n",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert got.returncode == 0, got.stderr
    assert got.stdout == ""


OPENRSYNC = """#!/bin/sh
for a in "$@"; do
  case "$a" in --ignore-missing-args)
    echo "rsync: unrecognized option --ignore-missing-args" >&2; exit 1;;
  esac
done
echo "openrsync: protocol version 29"
"""


def test_an_rsync_without_the_flags_the_copies_use_is_named(
    tmp_path, monkeypatch
):
    # macOS's /usr/bin/rsync (openrsync) rejects --ignore-missing-args,
    # so every copy of a job on a worker would fail after it ran.
    fake = tmp_path / "rsync"
    fake.write_text(OPENRSYNC)
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    got = compute.rsync_problem()
    assert str(fake) in got
    assert "--ignore-missing-args" in got
    assert "3.1" in got


def test_no_rsync_on_the_path_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert "no rsync" in compute.rsync_problem()


def test_gnu_rsync_takes_the_flags_the_copies_use():
    assert compute.rsync_problem() is None


def test_newer_segments_beside_the_trainer_come_first():
    priority = compute.newest_first(10)

    class W:
        n = "200"

    class V:
        n = "100"

    assert priority(W) > priority(V) >= 10


@pytest.mark.parametrize(
    ("gpus", "training", "device"),
    [(1, 1, "cpu"), (1, 0, "cuda"), (2, 1, "cuda"), (0, 0, "cpu")],
)
def test_checkpoint_scoring_takes_a_gpu_no_trainer_needs(
    gpus, training, device
):
    # Training has the GPU while a run trains; scoring takes a whole GPU
    # only when one is left over.
    fc = forecast.Forecast("cpu", 2)
    got = compute.scoring_forecast(fc, gpus, training)
    assert (got.device, got.threads, got.gpu) == (device, 2, device == "cuda")


def test_a_cuda_forecast_device_stays_the_scoring_device():
    fc = forecast.Forecast("cuda", 2)
    assert compute.scoring_forecast(fc, 1, 1) == fc


@pytest.mark.parametrize("scoring", ["cpu", "cuda"])
def test_german_units_take_their_own_device_when_set(scoring):
    # `score.device: cpu` keeps a German unit off the GPU, even one no
    # run trains on: its CPU workers beat a small GPU.
    fc = forecast.Forecast(scoring, 2)
    got = compute.germany_forecast(fc, "cpu")
    assert (got.device, got.threads, got.gpu) == ("cpu", 2, 0)


def test_german_units_follow_the_scoring_device_when_unset():
    fc = forecast.Forecast("cuda", 2)
    assert compute.germany_forecast(fc, None) == fc


def test_the_options_survive_the_task_s_unquoted_substitution():
    # The workflow Taskfile passes `$(python3 workflow/flowlib/compute.py)`
    # unquoted, so the shell splits the line on spaces and keeps any quotes
    # as literal text: a quoted `side_cores=min(threads,8)` reached
    # Snakemake with its quotes and every `task workflow:<target>` failed.
    opts = [
        "--default-resources",
        *compute.SLURM_DEFAULTS,
        "side_cores=min(threads,8)",
        "--resources",
        "side_cores=8",
    ]
    got = subprocess.run(
        [
            "sh",
            "-c",
            'set -- $1; printf %s\\\\n "$@"',
            "sh",
            compute.words(opts),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert got == opts


def test_an_option_the_shell_would_split_is_refused():
    with pytest.raises(ValueError, match="a b"):
        compute.words(["--x", "a b"])


def test_a_partly_done_chunk_runs_its_missing_seeds_on_up_to_a_chunk_s_cores():
    assert compute.part_cores(9) == compute.CHUNK_CORES
    assert compute.part_cores(3) == 3
