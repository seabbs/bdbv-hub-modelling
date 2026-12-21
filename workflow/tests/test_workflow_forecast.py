"""One device and thread count for every forecasting job (flowlib.forecast)."""

import re
from pathlib import Path

import pytest
import yaml
from flowlib import forecast

ROOT = Path(__file__).parents[2]
CONFIG = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())


def test_the_config_names_the_device_and_threads():
    got = forecast.settings(CONFIG, {})
    assert got.device in forecast.DEVICES
    assert got.threads >= 1


def test_a_machine_overrides_the_config():
    got = forecast.settings(
        CONFIG, {"FORECAST_DEVICE": "cuda", "FORECAST_THREADS": "8"}
    )
    assert (got.device, got.threads) == ("cuda", 8)


def test_an_unknown_device_is_refused():
    with pytest.raises(ValueError, match="not one of"):
        forecast.settings(CONFIG, {"FORECAST_DEVICE": "auto"})


@pytest.mark.parametrize(
    ("device", "gpu"), [("cuda", 1), ("cpu", 0), ("mps", 0)]
)
def test_a_cuda_job_takes_a_whole_gpu(device, gpu):
    # Jobs never share a GPU: a CUDA job waits for a free one.
    assert forecast.Forecast(device, 2).gpu == gpu


def test_the_config_has_no_gpu_mode():
    assert set(CONFIG["forecast"]) == {"device", "threads", "block_limit"}


def test_the_env_names_torch_and_jax_devices_and_threads():
    env = forecast.Forecast("mps", 3).variables()
    assert env["DEVICE"] == "mps"
    # JAX has no MPS backend, so its models run on the CPU.
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["OMP_NUM_THREADS"] == "3"


PICKED = r"--device (cpu|cuda|mps|auto)\b|EVAL_DEVICE"
"""A device named in a rule rather than read from FORECAST."""


def _rule_shells() -> dict[str, str]:
    files = [
        *ROOT.glob("workflow/rules/*.smk"),
        ROOT / "paper/workflow/Snakefile",
    ]
    return {str(f.relative_to(ROOT)): f.read_text() for f in files}


def test_no_rule_picks_a_device_itself():
    # Every forecasting rule reads FORECAST; only the trainer and the
    # simulator (JAX on the CPU by design) name a device in their shells.
    found = []
    for name, text in _rule_shells().items():
        if name.endswith(("finetune.smk", "simulate.smk")):
            continue
        found += [f"{name}: {m.group(0)}" for m in re.finditer(PICKED, text)]
    assert found == []


def test_cuda_lets_jax_fall_back_to_the_cpu():
    # Chronos-3 (torch) uses CUDA; JAX picks CUDA where jaxlib has it and
    # the CPU where it has not (archie's jaxlib): `cuda,cpu` fails there.
    fc = forecast.Forecast("cuda", 2)
    assert fc.variables()["DEVICE"] == "cuda"
    assert fc.variables()["JAX_PLATFORMS"] == ""
    assert "JAX_PLATFORMS=''" in fc.env


def test_jax_starts_with_the_cuda_platform_list_without_cuda():
    import os
    import subprocess
    import sys

    pytest.importorskip("jax")
    env = {**os.environ, **forecast.Forecast("cuda", 1).variables()}
    out = subprocess.run(
        [sys.executable, "-c", "import jax; print(jax.devices()[0].platform)"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-1000:]
    assert out.stdout.strip() in {"cpu", "gpu", "cuda"}


SCORING_RULES = ("score_germany_shard", "score_run_germany_shard")
"""The German units' shards, on their own device (`score.device`)."""


def _rule_text(name: str) -> str:
    for text in _rule_shells().values():
        if f"rule {name}:" in text:
            block = text.split(f"rule {name}:", 1)[1]
            return re.split(r"\nrule ", block, maxsplit=1)[0]
    raise AssertionError(f"no rule {name}")


def test_german_units_run_on_their_own_device():
    for name in SCORING_RULES:
        text = _rule_text(name)
        assert "gpu=GERMANY_FORECAST.gpu" in text, name
        assert "env=germany_env" in text, name
        assert "CHECKPOINT_FORECAST" not in text, name
    # The BDBV check stays on the forecasting device, its blocks too large
    # for an 8 GB GPU (`check_forecast`), but on Slurm's A40s; its
    # baselines on CPUs (`check_on_gpu`).
    text = _rule_text("ft_check_forecast_shard")
    assert "gpu=lambda wc: int(check_on_gpu(wc.fmodel))" in text
    assert "env=check_env" in text


EVALUATION_RULES = (
    "evaluate_base_shard",
    "evaluate_checkpoint_shard",
    "seven_day_check",
    "validation_forecasts",
    "validation_forecasts_base",
    "validation_synthetic_shard",
    "validation_synthetic_base_shard",
)
"""A checkpoint's validation-loss scoring: on the CPU while a run trains, a
whole GPU once none does, never pausing training."""


SHARD_RULES = ("evaluate_base_shard", "evaluate_checkpoint_shard")
"""The validation-loss passes, each in `score.eval_shards` small jobs."""

GATHER_RULES = ("evaluate_base", "evaluate_checkpoint")
"""Each pass's shards joined: one cheap job off the forecasting device."""


def test_the_validation_loss_pass_runs_in_shards_then_a_gather():
    for name in SHARD_RULES:
        text = _rule_text(name)
        assert "--shard {wildcards.shard}" in text, name
        assert "--shards {params.shards}" in text, name
        assert "EVALUATION_MEMORY" in text, name
    for name in GATHER_RULES:
        text = _rule_text(name)
        assert "--gather {input.shards}" in text, name
        assert "priority: evaluation_priority" in text, name
        assert "threads: 1" in text, name
        assert "gpu=" not in text, name


VALIDATION_SHARD_RULES = (
    "validation_synthetic_shard",
    "validation_synthetic_base_shard",
)
"""The validation forecasts, each in `score.validation.shards` small jobs."""

VALIDATION_GATHER_RULES = ("validation_synthetic", "validation_synthetic_base")
"""Each one's shards joined, in the whole run's order."""


ZERO_SHOT_RULES = (
    "validation_synthetic_base_shard",
    "validation_synthetic_base",
)
"""Zero-shot's validation forecasts: a reference, at its priority."""

STEP_ZERO_RULES = ("evaluate_base_shard", "validation_forecasts_base")
"""Base Chronos-3's validation loss and forecasts: the evaluations'
priority, the references' in a size's zero-shot GPU job."""


def test_the_validation_forecasts_run_in_shards_then_a_gather():
    for name in VALIDATION_SHARD_RULES:
        text = _rule_text(name)
        assert "--shard {wildcards.shard}" in text, name
        assert "--shards {params.shards}" in text, name
        # One runner process's memory a worker (`SYNTHETIC_MEMORY`).
        assert "SYNTHETIC_MEMORY" in text, name
        assert "--workers {params.workers}" in text, name
        assert "benchmark:" in text, name
    for name in VALIDATION_GATHER_RULES:
        text = _rule_text(name)
        assert "scripts/gather_synthetic.py" in text, name
        assert "{output} {input.shards}" in text, name
        # Step 0's units are in a size's zero-shot GPU job on Slurm,
        # where they take the references' priority (`base_priority`).
        priority = (
            "REFERENCE_PRIORITY"
            if name in ZERO_SHOT_RULES
            else "base_priority"
            if name in STEP_ZERO_RULES
            else "evaluation_priority"
        )
        assert f"priority: {priority}" in text, name
        assert "threads: 1" in text, name
        assert "gpu=" not in text, name
        assert "--group chronos" not in text, name


def test_evaluation_never_pauses_training():
    for name in EVALUATION_RULES:
        text = _rule_text(name)
        assert "gpu=CHECKPOINT_FORECAST.gpu" in text, name
        assert "env=checkpoint_env" in text, name
        # Step 0's units are in a size's zero-shot GPU job on Slurm,
        # where they take the references' priority (`base_priority`).
        priority = (
            "REFERENCE_PRIORITY"
            if name in ZERO_SHOT_RULES
            else "base_priority"
            if name in STEP_ZERO_RULES
            else "evaluation_priority"
        )
        assert f"priority: {priority}" in text, name
        # A synthetic shard takes a thread a worker at least.
        threads = (
            "SYNTHETIC_THREADS"
            if name in VALIDATION_SHARD_RULES
            else "EVALUATION_THREADS"
        )
        assert f"threads: {threads}" in text, name
        assert "BOUNDARY" not in text, name


def test_evaluation_reruns_only_when_its_code_or_validation_set_moves():
    # Sam, 25 Nov: outputs keyed by their inputs' content, so a restart
    # or another module's change never recomputes them.
    for name in EVALUATION_RULES[:5]:
        text = _rule_text(name)
        assert "code=SCORING.evaluator_key_input" in text, name
        assert "validation_set=validation_set_key" in text, name


def test_jobs_ask_for_the_memory_their_benchmarks_show():
    # Each from its own last benchmark (flowlib.memory), with a minimum in
    # the rule; no machine's figures in the config (Sam, 25 Nov).
    assert "memory" not in CONFIG
    assert "mem_mb" not in CONFIG["score"]
    # The trainer's, capped at the reserve made at launch (`memory.within`).
    trainer = re.sub(r"\s+", "", _rule_text("train_segment"))
    assert "mem_mb=memory.within(TRAINER_MB," in trainer
    for name in (
        "ft_check_forecast_shard",
        "ebola_run_forecast_shard",
        "seven_day_check",
        "evaluate_checkpoint_shard",
        "evaluate_base_shard",
        "validation_forecasts",
        "score_germany_shard",
        "score_run_germany_shard",
    ):
        assert "mem_mb=memory.from_benchmark(" in _rule_text(name), name
