"""On Slurm a run trains as one job and each scoring shard runs on a GPU.

The trainer (`train_run`, flowlib.trainrun) holds one GPU for every
segment, a part at a time within the GPU partitions' 3-day limit, while
each checkpoint is the output of a local job that waits for it, so its
scoring is submitted as it lands, one GPU job a checkpoint
(test_workflow_slurm_grouped.py) or, with `SLURM_SCORING=gpu-shards`,
one GPU job a shard. One job a segment (`SLURM_TRAINER=segment`) and
scoring on the CPU (`SLURM_SCORING=cpu`) are options; one machine and
ssh workers train one job a segment.
"""

import re
import sys
from pathlib import Path

import pytest
import yaml
from flowlib import compute, doctor, memory, trainrun

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm"

SCORING_SHARDS = (
    "evaluate_base_shard",
    "evaluate_checkpoint_shard",
    "seven_day_check",
    "validation_forecasts",
    "validation_forecasts_base",
    "validation_synthetic_shard",
    "validation_synthetic_base_shard",
    "validation_synthetic_reference_shard",
    "score_germany_shard",
    "score_run_germany_shard",
    "ebola_run_forecast_shard",
    "ft_check_forecast_shard",
)
"""Every checkpoint scoring unit that forecasts, each on a GPU."""


def _profile() -> dict:
    return yaml.safe_load((PROFILE / "config.yaml").read_text())


def _caps(cfg):
    args = compute.args({"COMPUTE": "slurm", **cfg})
    start = args.index("--resources") + 1
    end = next(
        (i for i, a in enumerate(args[start:], start) if a.startswith("--")),
        len(args),
    )
    return dict(r.split("=") for r in args[start:end])


# The settings.


def test_a_slurm_run_trains_by_run_and_scores_on_gpus_by_default():
    slurm = {"COMPUTE": "slurm"}
    assert compute.slurm_trainer(slurm) == "run"
    assert compute.slurm_scoring(slurm) == "gpu"
    assert compute.trains_by_run(slurm)
    seg = {**slurm, "SLURM_TRAINER": "segment", "SLURM_SCORING": "cpu"}
    assert compute.slurm_trainer(seg) == "segment"
    assert compute.slurm_scoring(seg) == "cpu"
    assert not compute.trains_by_run(seg)
    with pytest.raises(ValueError, match="SLURM_TRAINER"):
        compute.slurm_trainer({**slurm, "SLURM_TRAINER": "job"})
    with pytest.raises(ValueError, match="SLURM_SCORING"):
        compute.slurm_scoring({**slurm, "SLURM_SCORING": "tpu"})


@pytest.mark.parametrize("mode", ["single", "ssh"])
def test_one_machine_and_ssh_train_by_segment_as_before(mode):
    cfg = {"COMPUTE": mode, "SLURM_TRAINER": "run", "SLURM_SCORING": "gpu"}
    assert compute.slurm_trainer(cfg) is None
    assert compute.slurm_scoring(cfg) is None
    assert not compute.trains_by_run(cfg)
    assert compute.gpu_partitions(cfg) == ""


def test_gpu_scoring_jobs_queue_within_half_the_job_limit():
    # Each shard queues for a GPU of its own: the run holds at most half
    # its jobs in flight as GPU jobs, so the CPU jobs keep the rest; the
    # trainers still take one GPU, the share's less the kept one.
    # With one GPU (HPC_SHARE=normal), none kept for scoring.
    normal = {"HPC_SHARE": "normal"}
    assert compute.gpu_jobs({"COMPUTE": "slurm"}) == doctor.profile_jobs() // 2
    assert _caps(normal) | {"cluster_cores": "-"} == {
        "cluster_cores": "-",
        "gpu": str(doctor.profile_jobs() // 2),
        "train_gpus": "1",
        "sim_slots": "40",
        "awaiting": "1",
        "gpu_turn": "1",
    }
    assert _caps({**normal, "SLURM_JOBS": "20"})["gpu"] == "10"
    assert _caps({})["train_gpus"] == "1"
    # The trainers take as many GPUs as runs train at once.
    large = {"HPC_SHARE": "large", "SLURM_SCORE_GPUS": "0"}
    assert _caps(large)["train_gpus"] == "2"
    assert _caps({**large, "PARALLEL_RUNS": "1"})["train_gpus"] == "1"
    # On the CPU, the GPUs in flight are the share's, as before.
    cpu = {"SLURM_SCORING": "cpu"}
    assert _caps({**cpu, **normal})["gpu"] == "1"
    assert _caps(cpu)["gpu"] == "2"


def test_a_gpu_job_goes_to_every_gpu_partition_at_once(tmp_path):
    parts = tmp_path / "partitions.yaml"
    parts.write_text(
        "partitions:\n  normal:\n    max_threads: 64\n"
        "  gpu:\n    max_gpu: 2\n  neilGPU:\n    max_gpu: 2\n"
    )
    cfg = {"COMPUTE": "slurm", "SLURM_PARTITIONS": str(parts)}
    assert compute.gpu_partitions(cfg) == "gpu,neilGPU"
    # One GPU partition: the plugin picks it.
    parts.write_text("partitions:\n  normal: {}\n  gpu:\n    max_gpu: 2\n")
    assert compute.gpu_partitions(cfg) == ""


def test_the_example_lists_every_partition_neil_gpu_commented():
    text = (PROFILE / "partitions.example.yaml").read_text()
    got = compute.read_partitions(PROFILE / "partitions.example.yaml")
    assert list(got) == ["normal", "amd", "intel", "gpu"]
    assert {int(got[p].get("max_gpu") or 0) for p in got} == {0, 2}
    assert int(got["gpu"]["max_runtime"]) == 4320
    assert re.search(r"^  # neilGPU:$", text, re.M)


def test_the_trainer_holds_its_gpu_close_to_the_partition_limit():
    sized = {}
    for line in _profile()["set-resources"]:
        rule, value = line.split(":", 1)
        name, got = value.split("=", 1)
        sized.setdefault(rule, {})[name] = got
    limit = int(
        compute.read_partitions(PROFILE / "partitions.example.yaml")["gpu"][
            "max_runtime"
        ]
    )
    runtime = int(sized["train_run"]["runtime"])
    assert limit - 60 <= runtime <= limit
    # A part ends its last segment before then, with room to save.
    assert 10 * 60 <= trainrun.LEAD_S <= 60 * 60
    threads = dict(r.split("=") for r in _profile()["set-threads"])
    assert threads["train_run"] == threads["train_segment"]
    assert memory.cluster_mb("train_run", 8) == memory.cluster_mb(
        "train_segment", 8
    )


def test_scoring_shards_are_not_grouped_in_the_profile():
    assert not _profile().get("groups")


def test_the_doctor_knows_the_trainers():
    assert doctor.GPU_RULES == compute.GPU_RULES
    assert "train_run" in compute.GPU_RULES
    assert compute.RULE_GROUPS["train_run"] == "train"


# Dry runs with the slurm profile.


def _dry(tmp_path, local=""):
    """Return the job blocks of a Slurm dry run of `finetune`."""
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    text = f"COMPUTE=slurm\nDEVICE=cuda\n{local}"
    cfg = dict(line.split("=", 1) for line in text.split())
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n{text}\n"
    )
    config = {**FT, "finetune": {**FT["finetune"], "eval": "offload"}}
    out = dry_run(
        tmp_path,
        "finetune",
        config=config,
        quiet=False,
        extra=["-p", *compute.args(cfg), "--cores", "1"],
    )
    assert out.returncode == 0, out.stderr + out.stdout
    blocks: dict[str, list[str]] = {}
    # A grouped job's rules are indented under the group.
    for block in re.split(r"\n(?=\s*(?:rule|checkpoint) \w+:)", out.stdout):
        m = re.match(r"\s*(rule|checkpoint) (\w+):", block)
        if m:
            blocks.setdefault(m[2], []).append(block)
    return out.stdout, blocks


def _resources(block):
    got = re.search(r"resources: (.*)", block)
    return (
        dict(kv.split("=", 1) for kv in got[1].split(", ") if "=" in kv)
        if got
        else {}
    )


def test_a_slurm_run_trains_in_one_gpu_job_and_waits_for_each_checkpoint(
    tmp_path,
):
    _out, blocks = _dry(tmp_path)
    assert "train_segment" not in blocks
    # One trainer job for the run's two segments, on a GPU for the
    # partition's limit, a checkpoint whose part the run plans again.
    assert len(blocks["train_run"]) == 1
    (trainer,) = blocks["train_run"]
    assert trainer.startswith("checkpoint train_run:")
    assert "part-1.json" in trainer
    res = _resources(trainer)
    assert (res["gpu"], res["train_gpus"], res["runtime"]) == ("1", "1", "4320")
    # Each checkpoint: a wait on the controller, holding no core.
    waits = blocks["await_segment"]
    assert len(waits) == 2
    sims = set(re.findall(r"\S+/sims/settings-\d+\.csv", trainer))
    assert sims
    for block in waits:
        assert "threads: 0" in block
        assert "trainrun.py await" in block
        assert "gpu" not in _resources(block)
        # It waits on the trainer's batches, so its clock starts only
        # once the trainer can be queued, not while they are simulated.
        assert sims <= set(re.findall(r"\S+/sims/settings-\d+\.csv", block))


def test_each_scoring_shard_can_be_a_gpu_job_of_its_own(tmp_path):
    out, blocks = _dry(tmp_path, "SLURM_SCORING=gpu-shards\n")
    for rule in SCORING_SHARDS:
        assert rule in blocks, rule
        for block in blocks[rule]:
            # The check's baseline runs on CPUs.
            if "fmodel=randomwalknowcast" in block:
                assert _resources(block).get("gpu") == "0", rule
                assert "DEVICE=cpu" in block, rule
                continue
            assert _resources(block).get("gpu") == "1", rule
            assert "DEVICE=cuda" in block, rule
    # None grouped: one shard a job.
    assert "Group job score" not in out
    assert "Group job gpu-" not in out
    # The joins forecast nothing and hold no GPU, on the CPU.
    for rule in ("score_run_germany", "ebola_run_forecast", "score_germany"):
        for block in blocks[rule]:
            assert _resources(block).get("gpu", "0") == "0", rule
            assert "DEVICE=cpu" in block, rule


def test_slurm_can_train_by_segment_and_score_on_the_cpu(tmp_path):
    # One GPU, the trainer's: the scoring runs on the CPU nodes.
    out, blocks = _dry(
        tmp_path,
        "SLURM_TRAINER=segment\nSLURM_SCORING=cpu\nHPC_SHARE=normal\n",
    )
    assert "train_run" not in blocks
    assert "await_segment" not in blocks
    assert len(blocks["train_segment"]) == 2
    for rule in ("score_run_germany_shard", "evaluate_checkpoint_shard"):
        for block in blocks[rule]:
            assert _resources(block).get("gpu") == "0", rule
    assert "Group job score" in out


def test_gpu_jobs_name_every_gpu_partition(tmp_path):
    parts = tmp_path / "partitions.yaml"
    example = (PROFILE / "partitions.example.yaml").read_text()
    parts.write_text(
        example.replace("  # neilGPU:", "  neilGPU:").replace("  #   ", "    ")
    )
    _out, blocks = _dry(tmp_path, f"SLURM_PARTITIONS={parts}\n")
    want = "slurm_partition=gpu,neilGPU"
    for rule in ("train_run", "score_run_germany_shard", "seven_day_check"):
        for block in blocks[rule]:
            assert want in block, rule
    for block in blocks["score_run_germany"]:
        assert "slurm_partition" not in block


def test_the_run_trains_in_one_process_with_the_segment_s_commands():
    # One machine's segment command and the run trainer's are one
    # template (`train_shell`): the run's trains from its first prefix
    # left through the last it follows on to in one process, keeping each
    # prefix's state and stopping before its time limit.
    text = (ROOT / "workflow" / "rules" / "finetune.smk").read_text()
    shell = text.split('SEGMENT_SHELL = """', 1)[1].split('"""', 1)[0]
    assert "--until @UNTIL@@EXTRA@" in shell
    assert "prepare_segment.py" in shell
    rule = text.split("checkpoint train_run:", 1)[1].split("\nrule ", 1)[0]
    assert "train_run_part(" in rule
    common = (ROOT / "workflow" / "rules" / "common.smk").read_text()
    trainer = common.split("def train_run_part(", 1)[1].split("\ndef ", 1)[0]
    assert "train_shell(" in trainer
    assert "trainrun.span(" in trainer
    assert "--keep-states --stop-by" in trainer
    assert "runs.resume_options(" in trainer
    segment = text.split("rule train_segment:", 1)[1].split("\nrule ", 1)[0]
    assert "segment_shell(" in segment
