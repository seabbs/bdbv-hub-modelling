"""The attention biases' GPU check (`workflow/scripts/check_biases.sh`)."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "workflow" / "scripts" / "check_biases.sh"
LOCAL = {"ROOT": "", "SIMS_FROM": ""}


@pytest.fixture
def check():
    return runpy.run_path(str(SCRIPT.with_suffix(".py")))


def _timed(run, losses):
    run.mkdir()
    (run / "run.log").write_text(
        "[W] memory allocation failed with OOM on device 0\n"
        "t [train] worst-block check: 2,190 series, peak 13.78 GB\n"
    )
    bench = {"losses": losses, "steps_per_min": 41.26, "series_per_s": 400.2}
    (run / "bench.json").write_text(json.dumps(bench))
    (run / "memory.csv").write_text(
        "series,tokens,recomputed,predicted,measured,cost,step\n"
        "428,4,False,1,8000000000,1,1\n"
        "1395,12,True,1,4000000000,1,2\n"
    )


def test_a_timed_run_reports_its_rate_and_memory(tmp_path, check):
    _timed(tmp_path / "base", [1.0, 3.0])
    assert check["main"]([str(tmp_path), "speed", "base"]) == 0
    got = json.loads((tmp_path / "results.jsonl").read_text())
    assert got["steps_per_min"] == 41.3
    assert got["peak_gb"] == 8.0
    assert got["recomputed"] == 1
    assert got["largest_held"] == 428
    assert got["out_of_memory"] == 1
    assert got["costliest_steps"] == [
        "worst-block check: 2,190 series, peak 13.78 GB"
    ]


def test_a_loss_not_finite_or_a_missing_run_fails_and_is_recorded(
    tmp_path, check
):
    _timed(tmp_path / "base", [1.0, float("nan")])
    assert check["main"]([str(tmp_path), "speed", "base"]) == 1
    assert check["main"]([str(tmp_path), "speed", "absent"]) == 1
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    first, second = (json.loads(line) for line in lines)
    assert not first["ok"]
    assert "FileNotFoundError" in second["error"]


def _adapter(folder, values):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    folder.mkdir()
    tensors = {
        f"base_model.model.series_bias.{k}": torch.tensor(values)
        for k in ("delays", "up", "down")
    }
    save_file(tensors, str(folder / "adapter_model.safetensors"))
    return folder


@pytest.mark.parametrize(
    ("values", "ok"),
    [
        ([[0.1, 0.2], [0.3, 0.4]], True),
        ([[0.1, 0.2], [0.1, 0.2]], False),  # every layer the same
        ([[0.1, 0.1], [0.2, 0.2]], False),  # every head the same
        ([[0.1, 0.0], [0.3, 0.4]], False),  # one never moved
        ([[0.1, 0.2]], False),
        ([0.1, 0.2], True),  # one value a layer
        ([0.1, 0.1], False),  # every layer the same
        ([0.1, 0.0], False),
    ],
)
def test_trained_biases_differ_between_layers_and_heads(
    tmp_path, check, values, ok
):
    pytest.importorskip("chronos.chronos3")
    got = check["moved"](_adapter(tmp_path / "ad", values))
    assert got["ok"] == ok
    assert got["shape"]["up"] == list(np.shape(values))


def test_the_check_trains_with_the_run_s_own_options(check, monkeypatch):
    # What the trainer rule gives the run, LoRA settings included.
    from flowlib import runs

    found = runs.resolve(runs.load_config(), LOCAL)
    options = check["run_options"]
    want = runs.trainer_options(found["finetuned"])
    assert "--series-bias" in want
    assert options("finetuned") == want
    assert options("finetuned", biases=False) == runs.trainer_options(
        found["nobiases"]
    )
    # The size alone changes: base has one bias a layer, tiny one a head.
    tiny = runs.trainer_options(found["tiny-finetuned"])
    assert options("finetuned", size="tiny") == tiny.replace(
        " --bias-per-head", ""
    )
    given = runs.trainer_options
    monkeypatch.setattr(
        runs, "trainer_options", lambda run: f"{given(run)} --lora-new"
    )
    assert options("finetuned", size="tiny").endswith("--lora-new")


def test_the_check_reads_a_variant_s_run(check):
    from flowlib import runs, variants

    cfg = variants.apply(runs.load_config(), "bias-heads", [])
    run = runs.resolve(cfg, LOCAL)["bias-heads-tiny-per-head"]
    got = check["run_options"]("tiny-per-head", "bias-heads")
    assert got == runs.trainer_options(run)


def test_a_run_not_in_the_config_is_refused(check):
    with pytest.raises(ValueError, match="absent"):
        check["run_options"]("absent")


def test_a_checkpoint_s_lora_is_rebuilt_as_it_was_saved(tmp_path, check):
    pytest.importorskip("chronos.chronos3")
    pytest.importorskip("peft")
    import sys

    sys.path.insert(0, str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import tiny_model
    from peft import LoraConfig, get_peft_model

    from nowcastfoundation import series_bias

    def names(model):
        return {n for n, p in model.named_parameters() if p.requires_grad}

    model = tiny_model()
    series_bias.attach(model)
    config = LoraConfig(
        r=3,
        lora_alpha=6,
        target_modules=r"encoder\.block\.\d+\.layer\.2\.mlp\.(wi|wo)",
        modules_to_save=[series_bias.BIAS_MODULE],
    )
    saved = get_peft_model(model, config)
    saved.save_pretrained(tmp_path / "ad")
    got = check["as_saved"](tiny_model(), tmp_path / "ad")
    assert names(got) == names(saved)
    assert any(".mlp.wi.lora_A" in n for n in names(got))
    assert series_bias.model_shape(got) == series_bias.model_shape(saved)
    assert check["lora"](tmp_path / "ad") == {
        "rank": 3,
        "alpha": 6,
        "layers": ["mlp.wi", "mlp.wo"],
        "moved": False,
    }
    # B starts at zero, so an adapter moved once every B has left it.
    for name, p in saved.named_parameters():
        if "lora_B" in name:
            p.data.fill_(0.1)
    saved.save_pretrained(tmp_path / "ad")
    assert check["lora"](tmp_path / "ad")["moved"]


@pytest.mark.parametrize("biases", [True, False])
def test_a_step_at_the_block_limit_trains_the_run_s_layers(
    monkeypatch, check, biases
):
    pytest.importorskip("chronos.chronos3")
    peft = pytest.importorskip("peft")
    import sys

    sys.path.insert(0, str(ROOT / "packages/nowcastfoundation/tests"))
    from chronos_toy import toy_base

    from nowcastfoundation.finetune import adapter

    monkeypatch.setattr(adapter, "load_base", toy_base)
    trained = []
    wrap = peft.get_peft_model

    def keep(model, config):
        out = wrap(model, config)
        trained.extend(n for n, p in out.named_parameters() if p.requires_grad)
        return out

    monkeypatch.setattr(peft, "get_peft_model", keep)
    options = check["run_options"]("finetuned", biases=biases)
    got = check["limit_step"](options, 24, "cpu", steps=2)
    assert got["ok"]
    assert got["series"] == 24
    assert got["seconds_per_step"] > 0
    assert any(".mlp.wo.lora_B" in n for n in trained)
    assert any("series_bias" in n for n in trained) == biases


def test_the_check_s_parts_end_within_its_time_limit():
    script = SCRIPT.read_text()
    trained = [
        int(line.split()[2].removesuffix("m"))
        for line in script.splitlines()
        if line.startswith("train ")
    ]
    checks = sum(line.startswith("check ") for line in script.splitlines())
    assert len(trained) == 4
    assert "--time=02:15:00" in script
    assert "limit 5m" in script
    assert sum(trained) + 5 * checks < 135
