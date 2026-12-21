"""On Slurm a checkpoint's scoring is one GPU job, its shards in turn.

With `SLURM_SCORING=gpu`, the default, every scoring shard of one
checkpoint is in one Snakemake group (`compute.score_group`), as is
every shard of each zero-shot or baseline reference. The group is one
Slurm job of one GPU: a local `gpu_turn` resource of 1 puts each shard
in a layer of its own, so the job asks for the largest shard's memory
and CPUs and the sum of their runtimes, and a lock runs the shards one
at a time on its GPU (`compute.turn_shell`). A retry of a failed group
job puts back the shards that had finished (`claims.kept`). Each shard
plans the same command as with `SLURM_SCORING=gpu-shards`, where each is
a GPU job of its own. Simulation batches go 10 consecutive to a job on 5
cores, held to `SLURM_SIM_CORES` cores at once by `sim_slots`.
"""

import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml
from flowlib import claims, compute, doctor, localconfig, memory, runs, scoring

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm"

sys.path.insert(0, str(Path(__file__).parent))
from test_workflow_slurm_trainer import SCORING_SHARDS, _dry  # noqa: E402

CHECKPOINT_RULES = {
    "evaluate_checkpoint_shard",
    "seven_day_check",
    "validation_forecasts",
    "validation_synthetic_shard",
    "score_run_germany_shard",
    "ebola_run_forecast_shard",
}
"""The rules that score one checkpoint of a run, by `run` and `n`."""


def _profile() -> dict:
    return yaml.safe_load((PROFILE / "config.yaml").read_text())


def _option(args: list[str], name: str) -> list[str]:
    """Return the values after option `name` in `args`."""
    if name not in args:
        return []
    start = args.index(name) + 1
    end = next(
        (i for i, a in enumerate(args[start:], start) if a.startswith("--")),
        len(args),
    )
    return args[start:end]


def _caps(cfg: dict) -> dict[str, str]:
    args = compute.args({"COMPUTE": "slurm", **cfg})
    return dict(r.split("=") for r in _option(args, "--resources"))


# The settings.


def test_slurm_scores_in_one_job_a_checkpoint_by_default():
    slurm = {"COMPUTE": "slurm"}
    assert compute.SLURM_SCORINGS == ("gpu", "gpu-shards", "cpu")
    assert compute.slurm_scoring(slurm) == "gpu"
    for mode, grouped, on_gpu in (
        ("gpu", True, True),
        ("gpu-shards", False, True),
        ("cpu", False, False),
    ):
        cfg = {**slurm, "SLURM_SCORING": mode}
        assert compute.grouped_gpu(cfg) is grouped, mode
        assert compute.scores_on_gpu(cfg) is on_gpu, mode
    # Off Slurm none of them applies.
    assert not compute.grouped_gpu({"SLURM_SCORING": "gpu"})
    assert not compute.scores_on_gpu({"SLURM_SCORING": "gpu"})


def test_a_group_takes_one_gpu_turn_at_a_time():
    # The turn is a local resource of 1: it holds each group job's
    # shards to one a layer, and never caps the jobs in flight.
    args = compute.args({"COMPUTE": "slurm"})
    assert _caps({})[compute.GPU_TURN] == "1"
    assert _option(args, "--set-resource-scopes") == [
        f"{compute.GPU_TURN}=local"
    ]
    for mode in ("gpu-shards", "cpu"):
        args = compute.args({"COMPUTE": "slurm", "SLURM_SCORING": mode})
        assert compute.GPU_TURN not in _caps({"SLURM_SCORING": mode}), mode
        assert "--set-resource-scopes" not in args, mode
    # With no GPU kept for scoring, the GPU jobs in flight are as with a
    # job a shard.
    normal = {"HPC_SHARE": "normal"}
    assert (
        _caps(normal)["gpu"]
        == _caps({**normal, "SLURM_SCORING": "gpu-shards"})["gpu"]
    )


def test_score_groups_by_mode():
    gpu = {"COMPUTE": "slurm"}
    cpu = {**gpu, "SLURM_SCORING": "cpu"}
    shards = {**gpu, "SLURM_SCORING": "gpu-shards"}
    for key, template in compute.GPU_SCORE_GROUPS.items():
        assert template.startswith("gpu-"), key
        assert compute.score_group(gpu, key) == template
        assert compute.score_group(gpu, key, cpu=True) == template
        assert compute.score_group(shards, key, cpu=True) is None
        assert compute.score_group(cpu, key) is None
        assert compute.score_group(cpu, key, cpu=True) == "score"
        assert compute.score_group({}, key, cpu=True) is None
    assert compute.GPU_SCORE_GROUPS["checkpoint"] == "gpu-{run}-n{n}"


def test_the_turn_lock_and_keep_store_wrap_a_command_only_when_grouped():
    cmd = "echo {output} > {log}"
    gpu = compute.turn_shell({"COMPUTE": "slurm"}, cmd, "/root")
    # One shard at a time, its outputs kept for a retry of its job.
    assert gpu == (
        f"( flock 9; {claims.kept('/root', cmd)} ) "
        '9>"${{TMPDIR:-/tmp}}/bdbv-gpu-turn.lock"'
    )
    for cfg in (
        {"COMPUTE": "slurm", "SLURM_SCORING": "gpu-shards"},
        {"COMPUTE": "slurm", "SLURM_SCORING": "cpu"},
        {},
    ):
        assert compute.turn_shell(cfg, cmd, "/root") == cmd


def test_by_default_scoring_runs_on_a_second_gpu_beside_the_trainer():
    # The default share (HPC_SHARE=large): two GPUs, one kept for scoring
    # (SLURM_SCORE_GPUS). The trainer takes one and the checkpoints' and
    # references' GPU jobs the other, one at a time, so a run holds two
    # GPUs at most.
    from flowlib import doctor

    assert compute.slurm_gpus({"COMPUTE": "slurm"}) == (2, 1)
    for cfg in ({}, {"HPC_SHARE": "large"}):
        assert _caps(cfg)["gpu"] == "2"
        assert _caps(cfg)["train_gpus"] == "1"
    # One GPU (HPC_SHARE=normal), or none kept: the GPU jobs queue for
    # any free GPU, as with a job a shard.
    half = str(doctor.profile_jobs() // 2)
    normal = {"HPC_SHARE": "normal"}
    assert compute.slurm_gpus({"COMPUTE": "slurm", **normal}) == (1, 0)
    assert _caps(normal)["gpu"] == half
    assert _caps({"SLURM_SCORE_GPUS": "0"})["gpu"] == half
    assert _caps({"SLURM_SCORING": "gpu-shards"})["gpu"] == half


def test_every_scoring_shard_rule_is_grouped_and_limited():
    # The rules that take a group, a turn and their own runtime limit.
    rules = (ROOT / "workflow" / "rules").glob("*.smk")
    found = set()
    for f in rules:
        for block in re.split(r"\n(?=rule )", f.read_text()):
            m = re.match(r"rule (\w+):", block)
            if m and "**SHARD_LIMIT" in block:
                assert re.search(
                    r"group:\s+(score|zero_shot|germany|check)_group\(", block
                ), m[1]
                assert "**gpu_turn()" in block, m[1]
                assert "turn_shell(" in block, m[1]
                found.add(m[1])
    assert found == compute.SCORE_SHARD_RULES == set(SCORING_SHARDS)


def test_the_doctor_counts_grouped_scoring_shards_as_grouped(tmp_path):
    from flowlib import doctor

    cfg = {"COMPUTE": "slurm", "ROOT": str(tmp_path)}
    grouped = doctor.env_facts(cfg)["grouped"]
    assert set(grouped) >= compute.SCORE_SHARD_RULES
    shards = doctor.env_facts({**cfg, "SLURM_SCORING": "gpu-shards"})
    assert not compute.SCORE_SHARD_RULES & set(shards["grouped"])


def test_the_profile_merges_every_gpu_score_group():
    merged = dict(g.split("=") for g in _profile()["group-components"])
    for template in compute.GPU_SCORE_GROUPS.values():
        # A size's zero-shot group is named, a size each.
        names = (
            [template.format(size=s) for s in runs.SIZES]
            if "{size}" in template
            else [template]
        )
        for name in names:
            assert int(merged[name]) == compute.GROUP_COMPONENTS, name
    assert merged["score"] == "4"


def test_each_simulation_batch_is_a_one_core_job_of_its_own():
    # A Slurm group job runs its jobs one at a time (the executor's
    # `--jobs 1`), so a group of batches would hold its cores idle.
    profile = _profile()
    assert "simulate_batch" not in {
        g.split("=")[0] for g in profile.get("groups", [])
    }
    merged = dict(g.split("=") for g in profile["group-components"])
    assert "sims" not in merged


def test_a_shard_s_runtime_fits_its_group_in_the_gpu_limit(tmp_path):
    gpu = {"COMPUTE": "slurm"}
    shards = {**gpu, "SLURM_SCORING": "gpu-shards"}
    assert compute.shard_runtime(shards, 32) == compute.SHARD_RUNTIME == 240
    assert compute.shard_runtime({**gpu, "SLURM_SCORING": "cpu"}, 32) == 240
    got = compute.shard_runtime(gpu, 32)
    assert 32 * got <= compute.GPU_RUNTIME - compute.GROUP_LEAD
    assert compute.shard_runtime(gpu, 2) == compute.SHARD_RUNTIME
    # The partitions file's tightest GPU limit.
    parts = tmp_path / "partitions.yaml"
    parts.write_text(
        "partitions:\n  normal:\n    max_runtime: 25200\n"
        "  gpu:\n    max_runtime: 1440\n    max_gpu: 2\n"
    )
    short = {**gpu, "SLURM_PARTITIONS": str(parts)}
    assert compute.gpu_runtime(short) == 1440
    assert compute.shard_runtime(short, 10) == (1440 - compute.GROUP_LEAD) // 10
    with pytest.raises(ValueError, match="shards"):
        compute.shard_runtime(gpu, 1000)


# The simulations' share.


def test_the_simulation_cores_set_the_chunk_jobs_at_once():
    # A job is 10 consecutive batches on 5 cores, two even rounds; the
    # cores budget gives the jobs at once.
    assert (compute.CHUNK_SEEDS, compute.CHUNK_CORES) == (10, 5)
    assert compute.CHUNK_SEEDS % compute.CHUNK_CORES == 0
    assert compute.slurm_sim_cores({"COMPUTE": "slurm"}) == 40
    assert compute.sim_jobs({"COMPUTE": "slurm"}) == 8
    assert _caps({})["sim_slots"] == "40"
    assert _caps({"SLURM_SIM_CORES": "20"})["sim_slots"] == "20"
    for bad in ("0", "-1", "many", "7"):
        with pytest.raises(ValueError, match="SLURM_SIM_CORES"):
            compute.slurm_sim_cores(
                {"COMPUTE": "slurm", "SLURM_SIM_CORES": bad}
            )


def test_the_doctor_reports_the_simulation_shape():
    got = doctor.check_simulations({"COMPUTE": "slurm"})
    assert got.status == doctor.OK
    assert "8 jobs at once" in got.detail
    assert "10 batches on 5 cores" in got.detail
    per_job = 5 * memory.cluster_mb("simulate_batch")
    assert f"{8 * per_job // 1024} GB" in got.detail


def test_the_share_s_cores_leave_the_simulations_to_their_cap():
    sized = {}
    for line in _profile()["set-resources"]:
        rule, value = line.split(":", 1)
        name, got = value.split("=", 1)
        sized.setdefault(rule, {})[name] = got
    assert sized["simulate_batch"]["cluster_cores"] == "0"


# Dry runs with the slurm profile.


def _jobs(stdout: str) -> list[dict]:
    """Return a dry run's jobs: rule, group (or None) and fields."""
    jobs: list[dict] = []
    group = None
    stamp = re.compile(r"^(\s*)\[\w{3} \w{3} +\d+ [\d:]+ \d{4}\](.*)$")
    current: dict | None = None
    for line in stdout.splitlines():
        m = stamp.match(line)
        if m:
            indent, rest = m.groups()
            if rest.strip().startswith("Group job"):
                group = rest.split("Group job", 1)[1].split()[0]
                current = None
                continue
            if not indent:
                group = None
            current = {"group": group, "shell": ""}
            jobs.append(current)
            continue
        if current is None:
            continue
        rule = re.match(r"\s*(?:rule|checkpoint|localrule) (\w+):", line)
        if rule and "rule" not in current:
            current["rule"] = rule[1]
        field = re.match(r"\s+(\w+): (.*)", line)
        if field and field[1] in (
            "priority",
            "wildcards",
            "resources",
            "input",
            "output",
            "threads",
        ):
            current[field[1]] = field[2]
        if line.startswith("Shell command: "):
            current["shell"] = line.removeprefix("Shell command: ")
    return [j for j in jobs if "rule" in j]


def _res(job: dict) -> dict[str, str]:
    return dict(
        kv.split("=", 1)
        for kv in job.get("resources", "").split(", ")
        if "=" in kv
    )


def _wc(job: dict) -> dict[str, str]:
    return dict(
        kv.split("=", 1)
        for kv in job.get("wildcards", "").split(", ")
        if "=" in kv
    )


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    """The jobs of the default (grouped) and per-shard dry runs, each
    run's own folder written <ROOT>."""
    got = {}
    for mode in ("gpu", "gpu-shards"):
        root = tmp_path_factory.mktemp(mode)
        out, _blocks = _dry(root, f"SLURM_SCORING={mode}\n")
        for path in (str(root), str(root).removeprefix("/private")):
            out = out.replace(path, "<ROOT>")
        got[mode] = _jobs(out)
    return got


def _scoring(jobs: list[dict]) -> list[dict]:
    return [j for j in jobs if j["rule"] in SCORING_SHARDS]


def test_a_checkpoint_scores_in_one_gpu_job(plans):
    # The CPU baselines aside (test_a_size_s_zero_shot_work_is_one_gpu_job).
    jobs = [j for j in _scoring(plans["gpu"]) if _res(j)["gpu"] == "1"]
    assert jobs
    # Every scoring shard is in a group: no shard is a job of its own.
    assert [j for j in jobs if j["group"] is None] == []
    for job in jobs:
        res = _res(job)
        assert (res["gpu"], res[compute.GPU_TURN]) == ("1", "1"), job["rule"]
        assert job["shell"].startswith("( flock 9; "), job["rule"]
    checkpoints = {
        (_wc(j)["run"], _wc(j)["n"])
        for j in jobs
        if j["rule"] in CHECKPOINT_RULES
    }
    assert len(checkpoints) == 2
    for run, n in checkpoints:
        mine = [
            j
            for j in jobs
            if j["rule"] in CHECKPOINT_RULES
            and (_wc(j)["run"], _wc(j)["n"]) == (run, n)
        ]
        # One group a checkpoint, holding each of its units whole: one
        # process a unit, no shards.
        assert {j["group"] for j in mine} == {f"gpu-{run}-n{n}"}
        assert Counter(j["rule"] for j in mine) == dict.fromkeys(
            CHECKPOINT_RULES, 1
        )
        # With one GPU job a shard, the units are split.
        before = [
            j
            for j in _scoring(plans["gpu-shards"])
            if j["rule"] in CHECKPOINT_RULES
            and (_wc(j)["run"], _wc(j)["n"]) == (run, n)
        ]
        assert len(before) == 32


def test_the_german_nowcasts_are_fitted_on_cpus_before_german_scoring(plans):
    jobs = plans["gpu"]
    fits = [j for j in jobs if j["rule"] == "germany_nowcasts_shard"]
    assert fits
    for job in fits:
        res = _res(job)
        # A CPU job of its own, its dates over worker processes.
        assert job["group"] is None
        assert res.get("gpu", "0") == "0"
        assert "JAX_PLATFORMS=cpu " in job["shell"]
        assert "SCORE_WORKERS=" in job["shell"]
    done = {_wc(j)["shard"]: j["output"] for j in fits}
    german = [
        j
        for j in jobs
        if j["rule"] in ("score_germany_shard", "score_run_germany_shard")
    ]
    assert german
    # A whole German unit reads every shard's nowcasts, fitted on CPUs
    # in shards.
    assert len(fits) > 1
    for job in german:
        assert set(done.values()) <= set(job["input"].split(", ")), job["rule"]
        # and its unit's code key, so it reruns when that moves.
        assert "<ROOT>/scores/keys/" in job["input"], job["rule"]


def test_a_whole_german_unit_feeds_its_gpu_from_worker_processes(plans):
    german = [
        j
        for j in _scoring(plans["gpu"])
        if j["rule"] in ("score_germany_shard", "score_run_germany_shard")
    ]
    assert german
    workers = compute.GPU_UNIT_WORKERS
    # Its rules take that many threads (`Scoring.score_workers`), which
    # the dry run caps at its one core.
    rules = (ROOT / "workflow" / "rules" / "score.smk").read_text()
    for rule in ("score_germany_shard", "score_run_germany_shard"):
        block = rules.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        assert "threads: SCORE_WORKERS" in block, rule
    for job in german:
        # Its workers, one a thread, each prepare dates and call the model
        # on the card.
        threads = re.search(r" SCORE_WORKERS=(\d+) ", job["shell"])[1]
        assert f"CUDA_SCORE_WORKERS={threads} " in job["shell"], job["rule"]
        # Each worker's measured peak with a margin, not the table's
        # floor for one process alone.
        floor = workers * scoring.GPU_WORKER_MB + scoring.COORDINATOR_MB
        assert int(_res(job)["mem_mb"]) == floor, job["rule"]
    for job in _scoring(plans["gpu"]):
        on_gpu = _res(job)["gpu"] == "1"
        if on_gpu:
            # Its card's memory in segments that grow, not fragments.
            assert (
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
                in (job["shell"])
            ), job["rule"]
        # Every GPU job logs its card's use (nowcastutils.gpulog), a row
        # a job; a CPU job none.
        wrapped = f"gpulog.py wrap <ROOT>/scores/{scoring.GPU_JOBS} "
        assert (wrapped in job["shell"]) == on_gpu, job["rule"]


SYNTHETIC_RULES = (
    "validation_synthetic_shard",
    "validation_synthetic_base_shard",
    "validation_synthetic_reference_shard",
)
"""The synthetic validation's forecasting shards: a checkpoint's,
zero-shot's and each further zero-shot model's."""


def test_a_whole_synthetic_shard_feeds_its_gpu_from_worker_processes(plans):
    workers = compute.GPU_SYNTHETIC_WORKERS
    assert workers > 1
    # Its rules take a thread a worker at least (`Scoring.synthetic_
    # threads`), which the dry run caps at its one core.
    rules = (ROOT / "workflow" / "rules" / "evaluate.smk").read_text()
    for rule in SYNTHETIC_RULES:
        block = rules.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        assert "threads: SYNTHETIC_THREADS" in block, rule
        assert "--workers {params.workers}" in block, rule
    for mode, want in (("gpu", workers), ("gpu-shards", 1)):
        jobs = [j for j in plans[mode] if j["rule"] in SYNTHETIC_RULES]
        assert {j["rule"] for j in jobs} >= {"validation_synthetic_shard"}
        for job in jobs:
            # On a GPU of its own its outbreaks go over the workers; a
            # shard of a split unit runs in one process.
            assert f" --workers {want} " in job["shell"], (mode, job["rule"])
            # Each worker holds what one process does.
            least = want * memory.padded(3264)
            assert int(_res(job)["mem_mb"]) >= least, (mode, job["rule"])


def test_the_german_nowcasts_start_at_the_top_of_the_run(plans):
    # On CPUs, wanted from the start whatever German unit waits for them,
    # and ranked just below the trainer's next batches: no size's
    # zero-shot job then waits on them.
    jobs = plans["gpu"]
    fits = [j for j in jobs if j["rule"] == "germany_nowcasts_shard"]
    assert len(fits) == scoring_counts()["nowcasts"]
    for job in fits:
        assert float(job["priority"]) == compute.NOWCAST_PRIORITY
    assert compute.EVALUATION_PRIORITY < compute.NOWCAST_PRIORITY
    assert compute.NOWCAST_PRIORITY < compute.NEXT_BATCH_PRIORITY
    rules = (ROOT / "workflow" / "rules" / "finetune.smk").read_text()
    block = rules.split("rule finetune:", 1)[1].split("\nrule ", 1)[0]
    assert "german_nowcasts" in block
    # A group job is submitted only once every input from outside it is
    # there: each size's zero-shot group holds its German reference unit,
    # which reads the nowcasts, so the group waits on all of them.
    stamps = {j["output"] for j in fits}
    zero_shot = [
        j
        for j in jobs
        if (j["group"] or "").startswith("gpu-zero-shot-")
        or j["rule"] == "score_germany_shard"
    ]
    german = [j for j in zero_shot if j["rule"] == "score_germany_shard"]
    assert german
    for job in german:
        assert job["group"].startswith("gpu-zero-shot-"), job
        assert all(s in job["input"] for s in stamps), job["wildcards"]


def test_the_german_nowcasts_fit_again_when_their_code_moves(plans):
    # Their stamps stand for the nowcast code too (a key file), so a
    # change to it fits them again on CPUs before any unit waits on them.
    fits = [j for j in plans["gpu"] if j["rule"] == "germany_nowcasts_shard"]
    assert fits
    for job in fits:
        assert "<ROOT>/scores/keys/germany-nowcasts-" in job["input"], job


def scoring_counts():
    config = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
    return {"nowcasts": int(config["score"]["germany_shards"])}


def test_a_size_s_zero_shot_work_is_one_gpu_job(plans):
    jobs = [
        j for j in _scoring(plans["gpu"]) if j["rule"] not in CHECKPOINT_RULES
    ]
    on_gpu = [j for j in jobs if _res(j).get("gpu", "0") == "1"]
    # The run's zero-shot validation loss and forecasts, the synthetic
    # zero-shot references, the German reference and the zero-shot check
    # and Ebola forecasts, at the run's size: one group, each unit whole.
    assert {j["group"] for j in on_gpu} == {f"gpu-zero-shot-{runs.SIZE}"}
    assert {j["rule"] for j in on_gpu} == {
        "evaluate_base_shard",
        "validation_forecasts_base",
        "validation_synthetic_base_shard",
        "validation_synthetic_reference_shard",
        "score_germany_shard",
        "ft_check_forecast_shard",
    }
    units = Counter(
        (j["rule"], _wc(j).get("fmodel"), _wc(j).get("prefix")) for j in on_gpu
    )
    assert set(units.values()) == {1}
    # The baselines need no GPU: CPU jobs, in shards.
    cpu = [j for j in jobs if _res(j).get("gpu", "0") == "0"]
    assert cpu
    assert {_wc(j)["fmodel"] for j in cpu} == {"randomwalknowcast"}
    assert {j["group"] for j in cpu} == {None}
    assert "DEVICE=cpu" in cpu[0]["shell"]
    assert len(cpu) > 1


def test_every_size_s_zero_shot_group_takes_all_its_units():
    sizes = dict(g.split("=") for g in _profile()["group-components"])
    for size in runs.SIZES:
        assert int(sizes[f"gpu-zero-shot-{size}"]) >= 16, size


def test_a_group_s_summed_runtime_fits_the_gpu_partition(plans):
    totals: dict[str, int] = {}
    for job in _scoring(plans["gpu"]):
        totals[job["group"]] = totals.get(job["group"], 0) + int(
            _res(job)["runtime"]
        )
    assert max(totals.values()) <= compute.GPU_RUNTIME - compute.GROUP_LEAD
    # One job a shard keeps each shard's own limit.
    for job in _scoring(plans["gpu-shards"]):
        assert _res(job)["runtime"] == str(compute.SHARD_RUNTIME), job["rule"]


def test_one_gpu_job_a_shard_is_an_option(plans):
    jobs = _scoring(plans["gpu-shards"])
    assert {j["group"] for j in jobs} == {None}
    for job in jobs:
        baseline = _wc(job).get("fmodel") == "randomwalknowcast"
        assert _res(job)["gpu"] == ("0" if baseline else "1"), job["rule"]
        assert compute.GPU_TURN not in _res(job), job["rule"]
        assert "flock" not in job["shell"], job["rule"]


# Snakemake's group semantics, on a small workflow run through the
# cluster-generic executor, which submits a group as one job script the
# way the Slurm executor does.

TOY = """
rule all:
    input: "out/ck.joined"

rule shard:
    output: "out/{ck}/{k}.txt"
    group: "gpu-{ck}"
    threads: 1
    resources:
        gpu=1,
        gpu_turn=1,
        mem_mb=lambda wc, attempt: 1000 * (int(wc.k) + 1) * attempt,
        runtime=10,
    shell:
        @SHELL@

rule join:
    input: expand("out/{{ck}}/{k}.txt", k=range(4))
    output: "out/{ck}.joined"
    localrule: True
    shell: "cat {input} > {output}"
"""

SHARD = (
    "mkdir -p out/ck && "
    "echo start {wildcards.k} $(ls out/ck | wc -l) >> out/trace.txt && "
    "sleep 1 && "
    "if [ -e FAIL ] && [ {wildcards.k} = 2 ]; then exit 1; fi && "
    "if [ -e ONCE ] && [ {wildcards.k} = 2 ]; then rm ONCE; exit 1; fi && "
    'if [ "$MEM" -lt "${{NEEDS:-0}}" ] && [ {wildcards.k} = 2 ]; '
    "then exit 137; fi && "
    "echo {wildcards.k} > {output} && echo end {wildcards.k} >> out/trace.txt"
)
"""A shard: it notes how many shards' outputs it found written. Shard 2
fails while FAIL exists, once if ONCE exists, and as if killed for its
memory while its job has less than NEEDS megabytes."""


def _toy(
    tmp_path: Path, *extra: str, needs: int = 0
) -> subprocess.CompletedProcess:
    pytest.importorskip("snakemake_executor_plugin_cluster_generic")
    if shutil.which("flock") is None:
        pytest.skip("no flock")
    shell = compute.turn_shell({"COMPUTE": "slurm"}, SHARD, str(tmp_path))
    # The keep store's helper, where the shard's shell runs it.
    (tmp_path / "workflow").mkdir(exist_ok=True)
    flowlib = tmp_path / "workflow" / "flowlib"
    if not flowlib.exists():
        flowlib.symlink_to(Path(compute.__file__).parent)
    (tmp_path / "Snakefile").write_text(TOY.replace("@SHELL@", repr(shell)))
    (tmp_path / "submit.sh").write_text(
        "#!/bin/bash\n"
        'echo "gpu=$1 mem_mb=$2 runtime=$3 threads=$4" >> out/submits.txt\n'
        'MEM=$2 bash "${@: -1}" > /dev/null 2>&1\n'
        "echo job$RANDOM\n"
    )
    (tmp_path / "submit.sh").chmod(0o755)
    (tmp_path / "out").mkdir(exist_ok=True)
    (tmp_path / "tmp").mkdir(exist_ok=True)
    args = compute.args({"COMPUTE": "slurm"})
    turn = [r for r in _option(args, "--resources") if r.startswith("gpu_turn")]
    env = {
        **os.environ,
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "TMPDIR": str(tmp_path / "tmp"),
        "NEEDS": str(needs),
        claims.RUN: "run-1",
    }
    snakemake = Path(sys.executable).parent / "snakemake"
    return subprocess.run(
        [
            str(snakemake),
            "--executor",
            "cluster-generic",
            "--cluster-generic-submit-cmd",
            "./submit.sh {resources.gpu} {resources.mem_mb}"
            " {resources.runtime} {threads}",
            "--jobs",
            "4",
            "--resources",
            "gpu=4",
            *turn,
            "--set-resource-scopes",
            *_option(args, "--set-resource-scopes"),
            "--group-components",
            "gpu-{ck}=10",
            "--latency-wait",
            "2",
            *extra,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _trace(tmp_path: Path) -> list[list[str]]:
    text = (tmp_path / "out" / "trace.txt").read_text()
    return [line.split() for line in text.splitlines() if line]


def test_a_group_job_runs_its_shards_in_turn_on_one_gpu(tmp_path):
    out = _toy(tmp_path)
    assert out.returncode == 0, out.stderr
    # One job: one GPU, the largest shard's memory and CPUs, the sum of
    # the shards' runtimes.
    assert (tmp_path / "out" / "submits.txt").read_text().split() == [
        "gpu=1",
        "mem_mb=4000",
        "runtime=40",
        "threads=1",
    ]
    # One shard at a time: each ends before the next starts.
    assert [step[0] for step in _trace(tmp_path)] == ["start", "end"] * 4


def test_a_group_job_writes_each_shard_as_it_ends(tmp_path):
    # Each shard's output is on disk as soon as it ends, while its group
    # job runs on, so the dashboard sees it before the job ends.
    out = _toy(tmp_path)
    assert out.returncode == 0, out.stderr
    found = [int(step[2]) for step in _trace(tmp_path) if step[0] == "start"]
    assert found == [0, 1, 2, 3]


def test_a_failed_group_job_keeps_its_finished_shards_for_its_retry(
    tmp_path,
):
    # A shard that fails does not stop the others in its job: they run on
    # and write their outputs. When the job ends failed, Snakemake removes
    # the outputs of every job in the group; the retry puts back the
    # finished shards' from the keep store and runs only the one that
    # failed.
    (tmp_path / "ONCE").write_text("")
    out = _toy(tmp_path, "--retries", "1")
    assert out.returncode == 0, out.stderr
    starts = sorted(step[1] for step in _trace(tmp_path) if step[0] == "start")
    assert starts == ["0", "1", "2", "2", "3"]
    for k in range(4):
        assert (tmp_path / "out" / "ck" / f"{k}.txt").read_text() == f"{k}\n"


def test_a_group_job_retried_with_more_memory_keeps_its_finished_shards(
    tmp_path,
):
    # Shard 2 dies as if killed for its memory; the retry asks for twice
    # the memory and runs shard 2 alone.
    out = _toy(tmp_path, "--retries", "1", needs=8000)
    assert out.returncode == 0, out.stderr
    mems = [
        line.split()[1]
        for line in (tmp_path / "out" / "submits.txt").read_text().splitlines()
    ]
    assert mems == ["mem_mb=4000", "mem_mb=8000"]
    starts = sorted(step[1] for step in _trace(tmp_path) if step[0] == "start")
    assert starts == ["0", "1", "2", "2", "3"]


def test_a_group_job_that_fails_again_keeps_nothing_half_written(tmp_path):
    # A shard that never ends well is never kept: its retry runs it again,
    # and with it failing for good the run fails with no output of it.
    (tmp_path / "FAIL").write_text("")
    out = _toy(tmp_path, "--retries", "1")
    assert out.returncode != 0
    starts = sorted(step[1] for step in _trace(tmp_path) if step[0] == "start")
    assert starts == ["0", "1", "2", "2", "3"]
    assert not (tmp_path / "out" / "ck" / "2.txt").exists()


def test_each_run_passes_its_own_id_to_its_jobs():
    # The keep store serves only retries within the run that kept a
    # shard: the planning Snakemake names the run, and its jobs get it.
    common = (
        Path(compute.__file__).parents[1] / "rules" / "common.smk"
    ).read_text()
    assert "claims.RUN" in common
    assert "register_envvars(claims.RUN)" in common


# Several runs training at once (`PARALLEL_RUNS`).


def test_parallel_runs_trains_that_many_runs_at_once_beside_scoring():
    # PARALLEL_RUNS=<n> on Slurm: n trainers at once, a GPU each, and the
    # scoring keeps its own GPU; Slurm starts each trainer as a GPU frees.
    slurm = {"COMPUTE": "slurm"}
    assert compute.parallel_runs(slurm) == 1
    assert (_caps({})["train_gpus"], _caps({})["gpu"]) == ("1", "2")
    many = {"PARALLEL_RUNS": "3"}
    assert compute.parallel_runs({**slurm, **many}) == 3
    assert compute.slurm_gpus({**slurm, **many})[1] == 1
    assert (_caps(many)["train_gpus"], _caps(many)["gpu"]) == ("3", "4")
    # With one GPU's share and none kept, as many as asked.
    normal = {"HPC_SHARE": "normal", **many}
    assert _caps(normal)["train_gpus"] == "3"
    with pytest.raises(ValueError, match="PARALLEL_RUNS"):
        compute.parallel_runs({**slurm, "PARALLEL_RUNS": "0"})


def _runs_dry(tmp_path: Path, local: str) -> tuple[list[str], str]:
    """Return a Slurm dry run's trainer jobs for three runs, and its args."""
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    from test_workflow_dryrun import FT, dry_run

    tmp_path.mkdir(exist_ok=True)
    parts = tmp_path / "partitions.yaml"
    example = (PROFILE / "partitions.example.yaml").read_text()
    parts.write_text(
        example.replace("  # neilGPU:", "  neilGPU:").replace("  #   ", "    ")
    )
    text = f"COMPUTE=slurm\nDEVICE=cuda\nSLURM_PARTITIONS={parts}\n{local}"
    cfg = dict(line.split("=", 1) for line in text.split())
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n{text}\n"
    )
    runs = ["a", "b", "c"]
    config = {
        **FT,
        "runs": {r: {} for r in runs},
        "train_runs": runs,
        "finetune": {**FT["finetune"], "eval": "offload"},
    }
    args = compute.args(cfg)
    out = dry_run(
        tmp_path,
        "finetune",
        config=config,
        quiet=False,
        extra=["-p", *args, "--cores", "1"],
    )
    assert out.returncode == 0, out.stderr + out.stdout
    blocks = [
        b
        for b in re.split(r"\n(?=\s*(?:rule|checkpoint) \w+:)", out.stdout)
        if re.match(r"\s*(?:rule|checkpoint) train_run:", b)
    ]
    return blocks, " ".join(_option(args, "--resources"))


def test_a_dry_run_caps_the_trainers_at_parallel_runs(tmp_path):
    # Each run's trainer is one GPU job, on any GPU partition the site
    # lists, and none waits on another run's last checkpoint: the cap is
    # the run's `train_gpus`, which Slurm fills as GPUs free.
    blocks, caps = _runs_dry(tmp_path, "PARALLEL_RUNS=3\n")
    trained = {re.search(r"wildcards: .*run=(\w+)", b)[1] for b in blocks}
    assert trained == {"a", "b", "c"}
    for block in blocks:
        res = dict(
            kv.split("=", 1)
            for kv in re.search(r"resources: (.*)", block)[1].split(", ")
            if "=" in kv
        )
        assert (res["gpu"], res["train_gpus"]) == ("1", "1")
        assert res["slurm_partition"] == "gpu,neilGPU"
    assert "train_gpus=3" in caps
    assert "gpu=4" in caps
    # By default one trainer at once, beside the scoring's GPU.
    _blocks, caps = _runs_dry(tmp_path / "default", "")
    assert "train_gpus=1" in caps
    assert "gpu=2" in caps


# CPU work off the scoring GPU.


def test_no_gpu_job_does_cpu_only_work(plans):
    # Each GPU unit's CPU-only part is a CPU job of its own, before it
    # (`compute.CPU_PARTS`): the German reference's randomwalknowcast
    # (score_germany_cpu_shard), every German unit's baselinenowcast
    # nowcasts (germany_nowcasts_shard) and the synthetic baselinenowcast
    # reference's nowcasts (validation_synthetic_nowcasts_shard). The GPU
    # unit reads its CPU part's stamps, so its job starts once they are
    # done and only loads what they made. With a GPU job a group or a
    # shard alike.
    assert set(compute.CPU_PARTS) <= compute.SCORE_SHARD_RULES
    cpu_rules = {r for rs in compute.CPU_PARTS.values() for r in rs}
    assert cpu_rules == {
        "germany_nowcasts_shard",
        "score_germany_cpu_shard",
        "validation_synthetic_nowcasts_shard",
    }
    assert not cpu_rules & compute.SCORE_SHARD_RULES
    for mode in ("gpu", "gpu-shards"):
        jobs = plans[mode]
        parts = {r: [j for j in jobs if j["rule"] == r] for r in cpu_rules}
        for rule, mine in parts.items():
            assert mine, (mode, rule)
            for job in mine:
                # On CPUs, in no GPU group.
                assert job["group"] is None, (mode, rule)
                assert _res(job).get("gpu", "0") == "0", (mode, rule)
                assert "JAX_PLATFORMS=cpu " in job["shell"], (mode, rule)
                assert "DEVICE=cpu " in job["shell"], (mode, rule)
        for gpu_rule, rules in compute.CPU_PARTS.items():
            units = [
                j
                for j in jobs
                if j["rule"] == gpu_rule and _res(j).get("gpu") == "1"
            ]
            assert units, (mode, gpu_rule)
            for job in units:
                inputs = set(job["input"].split(", "))
                theirs = [
                    p
                    for r in rules
                    for p in (j["output"] for j in parts[r])
                    if _same_unit(job, p, whole=mode == "gpu")
                ]
                assert theirs, (mode, gpu_rule, job["wildcards"])
                assert set(theirs) <= inputs, (mode, gpu_rule)


def _same_unit(job: dict, stamp: str, whole: bool) -> bool:
    """Whether a CPU part's stamp is of the GPU unit `job`'s work.

    A whole unit reads every shard's; a unit's shard its own.
    """
    wc = _wc(job)
    shard = re.search(r"(\d+)\.done$", stamp)[1]
    if not whole and shard != wc["shard"]:
        return False
    if job["rule"] == "validation_synthetic_reference_shard":
        return f"/{wc['prefix']}-{wc['key']}/" in stamp
    if "/nowcast-shards/" in stamp:
        return True
    return f"/{wc.get('label')}-{shard}.done" in stamp


def test_the_german_reference_forecasts_its_cpu_models_on_cpus(plans):
    # Its randomwalknowcast in shards on CPUs (SCORE_MODELS=cpu), over
    # worker processes, with the unit's code key, so it is redone when
    # that moves; a checkpoint runs Chronos-3 alone and has none.
    jobs = plans["gpu"]
    cpu = [j for j in jobs if j["rule"] == "score_germany_cpu_shard"]
    assert len(cpu) == scoring_counts()["nowcasts"]
    for job in cpu:
        assert _wc(job)["label"] == "reference"
        assert "SCORE_MODELS=cpu " in job["shell"]
        assert "SCORE_WORKERS=" in job["shell"]
        assert "<ROOT>/scores/keys/" in job["input"]
    gpu = [j for j in jobs if j["rule"] == "score_germany_shard"]
    assert gpu
    for job in gpu:
        assert "SCORE_MODELS" not in job["shell"]


def test_the_synthetic_reference_fits_its_nowcasts_on_cpus(plans):
    # The prime pass of each shard (prime_synthetic.py): the forecast's
    # arguments, on the CPU, into the score cache's nowcasts.
    jobs = plans["gpu"]
    prime = [
        j for j in jobs if j["rule"] == "validation_synthetic_nowcasts_shard"
    ]
    (gpu,) = [
        j for j in jobs if j["rule"] == "validation_synthetic_reference_shard"
    ]
    assert len(prime) == int(_config()["score"]["validation"]["shards"])
    for job in prime:
        assert "paper/scripts/prime_synthetic.py " in job["shell"]
        assert (
            "BASELINENOWCAST_CACHE=<ROOT>/scores/baselinenowcast "
            in (job["shell"])
        )
        for flag in ("--seeds", "--models", "--outbreaks", "--samples"):
            mine = job["shell"].split(flag, 1)[1].split(" --", 1)[0]
            theirs = gpu["shell"].split(flag, 1)[1].split(" --", 1)[0]
            assert mine == theirs, flag
    assert (
        "BASELINENOWCAST_CACHE=<ROOT>/scores/baselinenowcast " in (gpu["shell"])
    )


def _config() -> dict:
    return yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())


def test_a_checkpoint_s_gpu_job_outranks_every_zero_shot_job(plans):
    # Snakemake ranks a group job by its highest member's priority, so
    # when the scoring GPU frees, every checkpoint's job (its run's
    # checkpoint, a released checkpoint's German unit, its BDBV check)
    # is picked before any size's zero-shot job: no member of a zero-shot
    # group is above the references' priority.
    groups: dict[str, list[float]] = {}
    for job in plans["gpu"]:
        if (job["group"] or "").startswith("gpu-"):
            groups.setdefault(job["group"], []).append(float(job["priority"]))
    zero = {g: max(p) for g, p in groups.items() if "zero-shot" in g}
    rest = {g: max(p) for g, p in groups.items() if "zero-shot" not in g}
    assert zero
    assert rest
    assert max(zero.values()) == compute.REFERENCE_PRIORITY
    assert min(rest.values()) >= compute.CHECKPOINT_PRIORITY
    assert compute.REFERENCE_PRIORITY < compute.CHECKPOINT_PRIORITY
    # One GPU job a shard: step 0 keeps its place among the evaluations.
    base = [
        j
        for j in plans["gpu-shards"]
        if j["rule"] in ("evaluate_base_shard", "validation_forecasts_base")
    ]
    assert base
    for job in base:
        assert float(job["priority"]) > compute.CHECKPOINT_PRIORITY


def test_a_smaller_card_runs_fewer_german_workers(tmp_path):
    # Eight workers, each holding the model and a pass, filled a 40 GB
    # A100 (Unicorn), so a machine sets fewer (`GPU_UNIT_WORKERS`).
    assert compute.GPU_UNIT_WORKERS == 8
    out, _blocks = _dry(tmp_path, "SLURM_SCORING=gpu\nGPU_UNIT_WORKERS=3\n")
    german = [
        j
        for j in _scoring(_jobs(out))
        if j["rule"] in ("score_germany_shard", "score_run_germany_shard")
    ]
    assert german
    for job in german:
        # Its workers are its threads (which the dry run caps at its one
        # core, as every dry run here), and its memory is for three of
        # them, not the default eight.
        threads = re.search(r" SCORE_WORKERS=(\d+) ", job["shell"])[1]
        assert f"CUDA_SCORE_WORKERS={threads} " in job["shell"], job["rule"]
        floor = 3 * scoring.GPU_WORKER_MB + scoring.COORDINATOR_MB
        assert int(_res(job)["mem_mb"]) == floor, job["rule"]
    # A machine's own setting, with no default, like SCORE_WORKERS.
    assert "GPU_UNIT_WORKERS" in localconfig.OPTIONAL
