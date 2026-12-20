"""One default profile: this machine's cores, memory and GPU, less headroom."""

import os
import subprocess
from pathlib import Path

from flowlib import machine

ROOT = Path(__file__).parents[2]


def _nvidia_smi(tmp_path, gpus):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    lines = "".join(f"echo 'GPU {i}: Fake (UUID: x)'\n" for i in range(gpus))
    (bin_dir / "nvidia-smi").write_text(f"#!/bin/sh\n{lines}")
    (bin_dir / "nvidia-smi").chmod(0o755)
    return str(bin_dir)


def test_a_set_device_wins():
    assert machine.device({"DEVICE": "cpu"}, path="") == "cpu"


def test_cuda_is_found_with_nvidia_smi(tmp_path):
    path = _nvidia_smi(tmp_path, 2)
    assert machine.device({}, path=path) == "cuda"
    assert machine.gpus(path=path) == 2


def test_apple_silicon_has_mps():
    got = machine.device({}, path="", system="Darwin", arch="arm64")
    assert got == "mps"


def test_otherwise_the_cpu():
    assert machine.device({}, path="", system="Linux", arch="x86_64") == "cpu"


def test_cores_and_memory_less_the_headroom():
    cfg = {"HEADROOM_CORES": "4", "HEADROOM_GB": "16"}
    got = machine.budget(cfg, cores=16, total_mb=65536)
    assert got["cores"] == 12
    assert got["mem_mb"] == 65536 - 16 * 1024


def test_set_cores_and_memory_win_over_the_machine():
    cfg = {"CORES": "3", "MEM_MB": "8000", "HEADROOM_CORES": "4"}
    got = machine.budget(cfg, cores=16, total_mb=65536)
    assert got["cores"] == 3
    assert got["mem_mb"] == 8000


def test_headroom_never_leaves_less_than_one_core():
    got = machine.budget({"HEADROOM_CORES": "40"}, cores=8, total_mb=4096)
    assert got["cores"] == 1


def test_the_arguments_hold_cores_and_resources():
    args = machine.args({"SIM_SLOTS": "3"}, cores=8, total_mb=32768, path="")
    assert args[:2] == ["--cores", "8"]
    res = args[args.index("--resources") + 1 :]
    assert "mem_mb=32768" in res
    assert "sim_slots=3" in res
    assert "synth_slots=2" in res
    assert "gpu=1" in res
    assert "awaiting=1" in res


def test_synth_slots_caps_the_synthetic_validations():
    args = machine.args({"SYNTH_SLOTS": "1"}, cores=8, total_mb=32768, path="")
    assert "synth_slots=1" in args[args.index("--resources") + 1 :]


def test_the_command_line_prints_the_arguments_and_device(tmp_path):
    local = tmp_path / "local.env"
    local.write_text("CORES=2\nMEM_MB=4096\nDEVICE=cpu\n")
    env = {**os.environ, "LOCAL_CONFIG": str(local)}
    script = ROOT / "workflow" / "flowlib" / "machine.py"
    out = subprocess.run(
        ["python3", str(script), "args"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert out[:2] == ["--cores", "2"]
    dev = subprocess.run(
        ["python3", str(script), "device"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert dev == "cpu\n"


def test_this_machine_reads():
    got = machine.budget({})
    assert got["cores"] >= 1
    assert got["mem_mb"] > 0


def test_torch_runs_on_the_machine_device_with_the_rule_threads():
    env = machine.torch_env({"DEVICE": "cuda:1"}, threads=6)
    assert env["DEVICE"] == "cuda:1"
    for name in ("TORCH_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert env[name] == "6"
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "CHRONOS_BATCH" not in env
    # JAX reads none of the *_NUM_THREADS settings; its Eigen pool is
    # made single-threaded. No TensorFlow-only option is passed to XLA.
    assert "--xla_cpu_multi_thread_eigen=false" in env["XLA_FLAGS"].split()
    assert "intra_op_parallelism_threads" not in env["XLA_FLAGS"]


def test_inherited_xla_flags_are_kept(monkeypatch):
    count = "--xla_force_host_platform_device_count=4"
    monkeypatch.setenv("XLA_FLAGS", count)
    flags = machine.torch_env({}, threads=2, device="cpu")["XLA_FLAGS"].split()
    assert flags == [count, "--xla_cpu_multi_thread_eigen=false"]
    # Given twice, the flag is not repeated.
    monkeypatch.setenv(
        "XLA_FLAGS", f"{count} --xla_cpu_multi_thread_eigen=false"
    )
    flags = machine.torch_env({}, threads=2, device="cpu")["XLA_FLAGS"].split()
    assert flags == [count, "--xla_cpu_multi_thread_eigen=false"]


def test_a_device_can_be_asked_for_and_the_chronos_batch_set():
    env = machine.torch_env({"CHRONOS_BATCH": "128"}, threads=1, device="cpu")
    assert env["DEVICE"] == "cpu"
    assert env["CHRONOS_BATCH"] == "128"


def test_the_dates_a_scoring_unit_forecasts_together_come_from_local_config():
    env = machine.torch_env({"SCORE_DATES": "40"}, threads=1, device="cpu")
    assert env["SCORE_DATES"] == "40"
    assert "SCORE_DATES" not in machine.torch_env({}, threads=1, device="cpu")


def test_the_inference_precision_comes_from_local_config_auto_by_default():
    env = machine.torch_env({"PRECISION": "fp32"}, threads=1, device="cuda")
    assert env["PRECISION"] == "fp32"
    assert machine.torch_env({}, threads=1, device="cuda")["PRECISION"] == (
        "auto"
    )


def test_every_torch_job_finds_chronos_where_the_trainer_does():
    # Scoring runs Chronos-3 too: with HF_HUB_OFFLINE=1 on a cluster it
    # must look in the cache the trainer and evaluation use.
    assert machine.hf_home({}) == "output/finetune/hf"
    assert machine.hf_home({"HF_HOME": "/srv/hf"}) == "/srv/hf"
    env = machine.torch_env({}, threads=1, device="cpu")
    assert env["HF_HOME"] == machine.hf_home({})
    env = machine.torch_env({"HF_HOME": "/srv/hf"}, threads=1, device="cpu")
    assert env["HF_HOME"] == "/srv/hf"


def test_no_rule_reads_the_model_cache_setting_itself():
    # One helper (machine.hf_home), so the rules' paths cannot drift.
    for smk in sorted((ROOT / "workflow" / "rules").glob("*.smk")):
        assert 'LOCAL.get("HF_HOME"' not in smk.read_text(), smk.name


def test_torch_env_as_shell_assignments():
    got = machine.shell_env({"DEVICE": "cpu", "TORCH_THREADS": "2"})
    assert got == "DEVICE=cpu TORCH_THREADS=2"


def test_a_value_with_a_space_stays_one_assignment(monkeypatch):
    import shlex

    monkeypatch.setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
    env = machine.torch_env({}, threads=2, device="cpu")
    words = shlex.split(machine.shell_env(env))
    assert dict(w.split("=", 1) for w in words)["XLA_FLAGS"] == env["XLA_FLAGS"]


def test_a_run_on_this_machine_holds_its_jobs_to_its_memory():
    # A run started with no memory of its own (a bare `snakemake` call)
    # still holds its jobs together to this machine's budget, so German
    # scoring shards that each want most of it run one at a time.
    cfg = {"HEADROOM_GB": "16"}
    mb = 64 * 1024
    assert machine.pool_mem_mb(cfg, {}, total_mb=mb) == 48 * 1024
    assert machine.pool_mem_mb({"MEM_MB": "9000"}, {}, total_mb=mb) == 9000
    assert machine.pool_mem_mb({**cfg, "COMPUTE": "single"}, {}, total_mb=mb)
    # The command line's figure stands.
    assert machine.pool_mem_mb(cfg, {"mem_mb": 1000}, total_mb=mb) is None
    # Jobs run elsewhere, each on its own node's memory.
    for where in ("slurm", "ssh"):
        assert machine.pool_mem_mb({"COMPUTE": where}, {}, total_mb=mb) is None
