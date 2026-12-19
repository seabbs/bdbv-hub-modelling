"""The Slurm profile: every job a Slurm job, sized by its rule."""

import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml
from flowlib import compute, memory

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm" / "config.yaml"


def _profile() -> dict:
    return yaml.safe_load(PROFILE.read_text())


def _set(key: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in _profile()[key]:
        rule, value = line.split(":", 1)
        name, got = value.split("=", 1)
        out.setdefault(rule, {})[name] = got
    return out


def _option(args, flag):
    start = args.index(flag) + 1
    end = next(
        (i for i, a in enumerate(args[start:], start) if a.startswith("--")),
        len(args),
    )
    return args[start:end]


def test_compute_slurm_runs_the_slurm_profile_with_its_defaults():
    args = compute.args({"COMPUTE": "slurm"})
    assert args[:2] == ["--workflow-profile", "workflow/profiles/slurm"]
    defaults = dict(r.split("=") for r in _option(args, "--default-resources"))
    # A rule that names no memory doubles it at each attempt.
    mem = [eval(defaults["mem_mb"], {"attempt": a}) for a in (1, 2, 3)]
    assert mem[0] > 0
    assert mem == [mem[0], 2 * mem[0], 4 * mem[0]]
    assert int(defaults["runtime"]) > 0
    assert "slurm_account" not in defaults
    assert "--slurm-partition-config" not in args


def test_a_node_s_memory_is_the_largest_partition_s(tmp_path):
    parts = tmp_path / "partitions.yaml"
    parts.write_text(
        "partitions:\n"
        "  normal:\n    max_mem_mb: 320000\n"
        "  amd:\n    max_mem_mb: 750000\n"
        "  gpu:\n    max_mem_mb: 500000\n    max_gpu: 2\n"
    )
    assert compute.node_mem_mb(parts) == 750_000
    assert compute.node_mem_mb(tmp_path / "missing.yaml") is None
    assert compute.node_mem_mb(None) is None


def test_the_site_s_account_and_partitions_come_from_the_local_config():
    cfg = {
        "COMPUTE": "slurm",
        "SLURM_ACCOUNT": "proj123",
        "SLURM_PARTITIONS": "/site/partitions.yaml",
    }
    args = compute.args(cfg)
    assert "slurm_account=proj123" in _option(args, "--default-resources")
    assert _option(args, "--slurm-partition-config") == [
        "/site/partitions.yaml"
    ]


def _caps(cfg):
    args = compute.args({"COMPUTE": "slurm", **cfg})
    return dict(r.split("=") for r in _option(args, "--resources"))


def test_a_cluster_run_takes_two_nodes_cores_and_two_gpus_by_default(
    tmp_path,
):
    # Two GPUs, one kept for scoring: the trainer takes the other; the
    # trainer's kept cores (side_cores) are one machine's.
    args = compute.args({"COMPUTE": "slurm", "TRAINER_CORES": "4"})
    flat = " ".join(args)
    assert "side_cores" not in flat
    assert "--nice" not in flat
    assert "cluster_cores=threads" in _option(args, "--default-resources")
    # The run's GPU jobs in flight are its share's two: the trainer and,
    # in turn, the scoring. Simulations hold 8 jobs of 16 batches
    # (`sim_slots`); a grouped job's shards take their turn on its GPU
    # (`gpu_turn`); one batch wait runs at a time (`awaiting`).
    cpu = {"SLURM_SCORING": "cpu"}
    sims = {"sim_slots": "40", "awaiting": "1"}
    assert _caps(cpu) == {
        "cluster_cores": "128",
        "gpu": "2",
        "train_gpus": "1",
        **sims,
    }
    assert _caps({}) == {
        "cluster_cores": "128",
        "gpu": "2",
        "train_gpus": "1",
        **sims,
        "gpu_turn": "1",
    }
    # One node is the partitions file's CPU partition's cores.
    parts = tmp_path / "partitions.yaml"
    parts.write_text(
        "partitions:\n  normal:\n    max_threads: 40\n"
        "  gpu:\n    max_threads: 32\n    max_gpu: 2\n"
    )
    normal = {**cpu, "SLURM_PARTITIONS": str(parts), "HPC_SHARE": "normal"}
    assert _caps(normal) == {
        "cluster_cores": "40",
        "gpu": "1",
        "train_gpus": "1",
        **sims,
    }
    # The default share, large; or set outright.
    # With two GPUs one is kept for the scoring: the trainers take one.
    large = {**cpu, "SLURM_PARTITIONS": str(parts)}
    assert (
        _caps(large)
        == _caps({**large, "HPC_SHARE": "large"})
        == {
            "cluster_cores": "80",
            "gpu": "2",
            "train_gpus": "1",
            **sims,
        }
    )
    assert _caps({**cpu, "MAX_CORES": "16", "MAX_GPUS": "2"}) == {
        "cluster_cores": "16",
        "gpu": "2",
        "train_gpus": "1",
        **sims,
    }
    with pytest.raises(ValueError, match="HPC_SHARE"):
        _caps({"HPC_SHARE": "huge"})
    nice = compute.args({"COMPUTE": "slurm", "SLURM_NICE": "50"})
    assert "slurm_extra='--nice=50'" in nice
    # The run's own --resources replaces the profile's, so the profile
    # sets no caps and every cap a Slurm run needs is on its command line.
    assert "resources" not in _profile()


def test_one_batch_wait_runs_at_a_time_on_slurm():
    caps = _caps({"COMPUTE": "slurm"})
    assert caps["awaiting"] == "1"


def test_a_site_profile_replaces_the_one_compute_gives():
    cfg = {"COMPUTE": "single", "SNAKEMAKE_PROFILE": "/site/profile"}
    assert compute.args(cfg) == ["--workflow-profile", "/site/profile"]


def test_a_copied_slurm_profile_keeps_the_site_s_settings(tmp_path):
    # A copy of the slurm profile (SNAKEMAKE_PROFILE), as the README says
    # to make for other job sizes, replaces the profile but not the
    # site's account, partitions file and share: without them a GPU
    # trainer went to a CPU partition and sbatch refused it.
    parts = tmp_path / "partitions.yaml"
    parts.write_text("partitions: {}\n")
    site = {"COMPUTE": "slurm", "SLURM_ACCOUNT": "lab",
            "SLURM_PARTITIONS": str(parts)}  # fmt: skip
    got = compute.args({**site, "SNAKEMAKE_PROFILE": "/site/profile"})
    assert got[:2] == ["--workflow-profile", "/site/profile"]
    assert "workflow/profiles/slurm" not in got
    assert got[2:] == compute.slurm_args(site)
    assert "slurm_account=lab" in got
    assert got[got.index("--slurm-partition-config") + 1] == str(parts)


def test_the_example_partitions_send_gpu_jobs_to_a_gpu_partition():
    partitions = pytest.importorskip(
        "snakemake_executor_plugin_slurm.partitions"
    )
    example = PROFILE.parent / "partitions.example.yaml"
    got = {p.name: p.limits for p in partitions.read_partition_file(example)}
    assert any(limits.max_gpu >= 1 for limits in got.values())
    assert any(limits.max_gpu == 0 for limits in got.values())


def test_batches_and_the_trainer_claim_what_they_use():
    # A Slurm job without a claim gets the whole node or the partition's
    # default. Each one's memory is its rule's (flowlib.memory: its last
    # peak, at least its measured one on a cluster), never the profile's;
    # the trainer's GPU comes from its rule (`gpu=1`).
    sized = _set("set-resources")
    assert not any("mem_mb" in v for v in sized.values())
    for rule in ("simulate_batch", "train_segment"):
        assert int(sized[rule]["runtime"]) > 0, rule
    threads = dict(r.split("=") for r in _profile()["set-threads"])
    assert threads["simulate_batch"] == "1"
    assert int(threads["train_segment"]) > 1


def test_the_one_machine_caps_hold_on_the_cluster():
    caps = dict(r.split("=") for r in _profile()["resources"])
    assert {"sim_slots", "awaiting"} <= set(caps)
    assert caps["awaiting"] == "1"


def test_no_cluster_names_are_committed():
    # Account and partitions are each site's, in config/local.env.
    got = _profile()
    assert "default-resources" not in got
    for key in ("slurm_partition", "slurm_account"):
        assert not any(key in v for v in got["set-resources"]), key


def test_a_dry_run_sizes_each_chunk_of_batches_as_a_slurm_job(tmp_path):
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    snakemake = Path(sys.executable).parent / "snakemake"
    local = tmp_path / "local.env"
    local.write_text(f"ROOT={tmp_path}\nHOST_NAME=test-host\nCOMPUTE=slurm\n")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("rounds: [4]\n")
    out = subprocess.run(
        [
            str(snakemake),
            "simulate",
            "-s",
            "workflow/Snakefile",
            "-n",
            *compute.args({"COMPUTE": "slurm"}),
            "--configfile",
            str(overlay),
        ],
        cwd=ROOT,
        env={
            "PATH": f"{snakemake.parent}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "LOCAL_CONFIG": str(local),
        },
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    # A round's 40 batches, 10 consecutive a job on 5 cores.
    assert "rule simulate_batch:" not in out.stdout
    chunks = out.stdout.split("rule simulate_chunk:")[1:]
    assert len(chunks) == 4
    per_job = compute.CHUNK_CORES * memory.cluster_mb("simulate_batch")
    assert all(f"mem_mb={per_job}," in c and "runtime=60" in c for c in chunks)


def test_every_gpu_job_asks_slurm_for_its_gpu(tmp_path):
    # The trainer and, with forecast.device cuda, every forecasting job
    # but the German units (`score.device: cpu`) take `gpu=1`, which the
    # plugin submits as --gpus=1.
    pytest.importorskip("snakemake")
    utils = pytest.importorskip("snakemake_executor_plugin_slurm.utils")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nCOMPUTE=slurm\n"
        "DEVICE=cuda\nFORECAST_DEVICE=cuda\n"
    )
    config = {**FT, "finetune": {**FT["finetune"], "eval": "offload"}}
    out = dry_run(
        tmp_path,
        "finetune",
        config=config,
        quiet=False,
        extra=[*compute.args({"COMPUTE": "slurm"}), "--cores", "1"],
    )
    assert out.returncode == 0, out.stderr + out.stdout
    gpu = {}
    # A grouped job's rules are indented under its group.
    for block in re.split(r"\n\s*(?:rule|checkpoint) ", out.stdout)[1:]:
        rule = block.split(":", 1)[0]
        res = re.search(r"resources: (.*)", block)
        if res:
            gpu.setdefault(rule, set()).add("gpu=1" in res[1])
    for rule in (
        "train_run",
        "evaluate_base_shard",
        "evaluate_checkpoint_shard",
        "seven_day_check",
    ):
        assert gpu[rule] == {True}, rule
    assert gpu["evaluate_base"] == {False}
    assert gpu["score_run_germany"] == {False}
    job = types.SimpleNamespace(resources={"gpu": 1})
    assert "--gpus=1" in utils.set_gres_string(job)


def _commands(out: str) -> dict[str, str]:
    # A grouped job's rules are indented under its group.
    blocks = re.split(r"\n\s*rule ", out)[1:]
    return {b.split(":", 1)[0]: b for b in blocks if ":" in b}


def test_the_launcher_is_off_under_slurm_and_on_one_machine(tmp_path):
    # Slurm gives each job its cores and memory; on one machine the
    # launcher pins them and waits for the memory (flowlib.launch).
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    config = {**FT, "finetune": {**FT["finetune"], "eval": "offload"}}
    rules = ("train_segment", "evaluate_base_shard", "score_run_germany")
    for compute_mode, on in (("single", True), ("slurm", False)):
        root = tmp_path / compute_mode
        root.mkdir()
        # One job a segment on Slurm too, so its command shows; a run's
        # trainer (`train_run`) has no launcher either (`launch=""`).
        (root / "local.env").write_text(
            f"ROOT={root}\nHOST_NAME=test-host\nCOMPUTE={compute_mode}\n"
            "SLURM_TRAINER=segment\n"
        )
        extra = (
            [*compute.args({"COMPUTE": "slurm"}), "--cores", "1"]
            if compute_mode == "slurm"
            else []
        )
        out = dry_run(
            root, "finetune", config=config, quiet=False, extra=["-p", *extra]
        )
        assert out.returncode == 0, out.stderr + out.stdout
        got = _commands(out.stdout)
        for rule in rules:
            assert ("flowlib/launch.py" in got[rule]) is on, (
                compute_mode,
                rule,
            )


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        ({}, (2, 1)),
        ({"HPC_SHARE": "normal"}, (1, 0)),
        ({"HPC_SHARE": "large"}, (2, 1)),
        ({"HPC_SHARE": "large", "SLURM_SCORE_GPUS": "0"}, (2, 0)),
        ({"MAX_GPUS": "4", "SLURM_SCORE_GPUS": "2"}, (4, 2)),
    ],
)
def test_a_slurm_run_keeps_its_second_gpu_for_scoring(cfg, expected):
    assert compute.slurm_gpus(cfg) == expected
    gpus, kept = expected
    caps = _caps({**cfg, "SLURM_SCORING": "cpu"})
    assert (caps["gpu"], caps["train_gpus"]) == (str(gpus), str(gpus - kept))


def test_a_trainer_always_keeps_a_gpu():
    with pytest.raises(ValueError, match="SLURM_SCORE_GPUS"):
        compute.slurm_gpus({"HPC_SHARE": "normal", "SLURM_SCORE_GPUS": "1"})


def _gpu_rules(tmp_path, share):
    """Return each rule's `gpu=1` claims in a Slurm dry run at `share`."""
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    cfg = {"COMPUTE": "slurm", "HPC_SHARE": share, "SLURM_SCORING": "cpu"}
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nCOMPUTE=slurm\n"
        f"HPC_SHARE={share}\nDEVICE=cuda\nSLURM_SCORING=cpu\n"
    )
    config = {**FT, "finetune": {**FT["finetune"], "eval": "offload"}}
    out = dry_run(
        tmp_path,
        "finetune",
        config=config,
        quiet=False,
        extra=[*compute.args(cfg), "--cores", "1"],
    )
    assert out.returncode == 0, out.stderr + out.stdout
    gpu = {}
    for block in re.split(r"\n\s*(?:rule|checkpoint) ", out.stdout)[1:]:
        rule = block.split(":", 1)[0]
        res = re.search(r"resources: (.*)", block)
        if res:
            gpu.setdefault(rule, set()).add("gpu=1" in res[1])
    return gpu


@pytest.mark.parametrize(
    ("share", "on_gpu"), [("normal", False), ("large", True)]
)
def test_slurm_scoring_takes_the_kept_gpu_or_the_cpu(tmp_path, share, on_gpu):
    # Scoring on the CPU (SLURM_SCORING=cpu): with one GPU (normal) the
    # trainer has it and the held-out scoring runs on the CPU while the
    # run trains; with two (large) the scoring takes the second, whole,
    # by the same gres as the trainer.
    gpu = _gpu_rules(tmp_path, share)
    assert gpu["train_run"] == {True}
    for rule in ("evaluate_base_shard", "evaluate_checkpoint_shard"):
        assert gpu[rule] == {on_gpu}, (share, rule)
    assert gpu["evaluate_base"] == {False}
