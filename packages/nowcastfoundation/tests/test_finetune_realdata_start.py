"""The real-data trainer's start from another run's reported checkpoint."""

import json
import pickle
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import tiny_model  # noqa: E402
from peft import get_peft_model  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter, verify  # noqa: E402
from nowcastfoundation.finetune import chronos as ft  # noqa: E402
from nowcastfoundation.finetune import realdata as fr  # noqa: E402

H = 16
DAYS = [f"2021-{m:02d}-{d:02d}" for m in (1, 4, 7, 10) for d in (1, 15)]


def _block(cut: str, seed: int) -> dict:
    # Two places' counts, each with one lag series, 40 days to the cut
    # and 16 after it.
    day = np.datetime64(cut)
    days = [str(day + np.timedelta64(i, "D")) for i in range(-39, H + 1)]
    rng = np.random.default_rng(seed)
    level = np.array([5.0, 50.0, 3.0, 30.0])[:, None]
    values = rng.poisson(level, (4, len(days))).astype(np.float32)
    pad = np.full((4, ft.CONTEXT + H - len(days)), np.nan, dtype=np.float32)
    context = np.concatenate([pad, values], axis=1)
    return {
        "data": "germany",
        "cut": cut,
        "source": "daily",
        "places": ("DE", "DE-BY"),
        "lag": 1,
        "times": [""] * pad.shape[1] + days,
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
        "levels": ["national", "leaf"],
        "n_targets": 2,
        "n_covariates": 2,
        "n_future_covariates": 2,
        "prediction_length": H,
    }


@pytest.fixture
def train(tmp_path, monkeypatch):
    """Run the trainer on toy blocks to `until`; return its checkpoint."""
    blocks = tmp_path / "germany.pkl"
    with blocks.open("wb") as f:
        pickle.dump([_block(d, i) for i, d in enumerate(DAYS)], f)
    monkeypatch.setattr(
        adapter, "load_base", lambda *_: tiny_model(aggregation=True)
    )

    def run(out, until=1000, *options):
        argv = ["finetune-real", str(out), "--blocks", str(blocks)]
        argv += ["--prefixes", "500", "1000", "--until", str(until)]
        argv += ["--target-series", "48", "--validation-dates", "1"]
        argv += ["--batch-size", "8", "--series-bias", "--device", "cpu"]
        monkeypatch.setattr(sys, "argv", [*argv, *map(str, options)])
        fr.main()
        return out / f"n{until}"

    return run


def _finetuned(run, best=200):
    """Write a run of two checkpoints that reports n`best`."""
    for n in (100, 200):
        model = tiny_model(aggregation=True)
        series_bias.attach(model, shape=(model.config.num_layers,))
        model = get_peft_model(model, adapter.lora_config(True))
        torch.manual_seed(n)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(0.01 * torch.randn_like(p))
        model.save_pretrained(run / f"n{n}" / "finetuned-ckpt")
        (run / f"n{n}" / "settings.json").write_text(
            json.dumps({"hash": f"hash{n}"})
        )
    record = {"n": best, "checkpoint": f"n{best}", "hash": f"hash{best}"}
    (run / "selected.json").write_text(json.dumps(record))
    return run


def _settings(where):
    return json.loads((where / "settings.json").read_text())


def test_with_no_start_the_checkpoint_is_as_it_was(train, tmp_path):
    # Neither the settings, which are hashed, nor the state name a start.
    got = _settings(train(tmp_path / "real"))
    assert "init_adapter" not in got
    # It verifies, so it can be staged.
    assert verify.settings_problems(got) == []
    state = json.loads((tmp_path / "real/n1000/state/state.json").read_text())
    assert "init_adapter" not in state
    assert fr.build_parser().get_default("start_from") is None


def test_the_start_is_the_run_s_reported_checkpoint(train, tmp_path):
    run = _finetuned(tmp_path / "finetuned", best=100)
    plain = _settings(train(tmp_path / "real"))
    where = train(tmp_path / "tuned", 1000, "--start-from", run)
    got = _settings(where)
    # The reported checkpoint, not the last one, by its hash and weights.
    assert got["init_adapter"]["settings_hash"] == "hash100"
    sha = ft._sha256(run / "n100/finetuned-ckpt/adapter_model.safetensors")
    assert got["init_adapter"]["adapter_sha256"] == sha
    assert got["hash"] == verify.settings_hash(got) != plain["hash"]
    # The validation loss at step 0 is the start's, not base Chronos-3's.
    assert got["held_out_loss_start"] != plain["held_out_loss_start"]
    # The start is all that differs: the same blocks in the same steps.
    differ = {k for k in got | plain if got.get(k) != plain.get(k)}
    hashed = differ - set(verify.NOT_HASHED)
    assert hashed == {"init_adapter"}
    for name in ("consumed.txt", "blocks.txt"):
        assert (where / name).read_text() == (
            tmp_path / "real/n1000" / name
        ).read_text()


def test_a_resumed_checkpoint_keeps_its_start(train, tmp_path):
    run = _finetuned(tmp_path / "finetuned")
    whole = train(tmp_path / "whole", 1000, "--start-from", run)
    out = tmp_path / "parts"
    half = train(out, 500, "--start-from", run)
    prev = half / "state"
    end = train(out, 1000, "--start-from", run, "--prev", prev)
    assert _settings(end)["hash"] == _settings(whole)["hash"]
    name = "finetuned-ckpt/adapter_model.safetensors"
    assert (end / name).read_bytes() == (whole / name).read_bytes()
    # A run whose start has moved on stops, rather than mix two starts.
    other = _finetuned(tmp_path / "other", best=100)
    with pytest.raises(SystemExit, match="start"):
        train(out, 1000, "--start-from", other, "--prev", prev)
    with pytest.raises(SystemExit, match="start"):
        train(out, 1000, "--prev", prev)


def test_a_start_waits_for_the_run_s_selection(train, tmp_path):
    run = _finetuned(tmp_path / "finetuned")
    (run / "selected.json").unlink()
    with pytest.raises(FileNotFoundError, match="no checkpoint selected"):
        train(tmp_path / "tuned", 1000, "--start-from", run)


BIAS = "adapter_model.safetensors"


def _biases(where):
    """Return a checkpoint's series bias tensors, by name."""
    from safetensors.torch import load_file

    weights = load_file(str(where / "finetuned-ckpt" / BIAS))
    return {k: v for k, v in weights.items() if series_bias.BIAS_MODULE in k}


def _lay_out(where, layout):
    """Rewrite a checkpoint's biases in a layout, each value distinct."""
    from safetensors.torch import load_file, save_file

    path = str(where / "finetuned-ckpt" / BIAS)
    config = tiny_model(aggregation=True).config
    layers, heads = config.num_layers, config.num_heads
    shape = {
        "layer": (layers,),
        "layer and head": (layers, heads),
        "head": (1, heads),
    }[layout]
    weights = load_file(path)
    for name in _biases(where):
        values = 0.01 * torch.arange(1, int(np.prod(shape)) + 1)
        weights[name] = values.reshape(shape)
    save_file(weights, path, metadata={"format": "pt"})


@pytest.mark.parametrize("layout", ["layer", "layer and head", "head"])
def test_a_start_s_biases_load_as_they_are_or_stop_the_run(
    train, tmp_path, layout
):
    run = _finetuned(tmp_path / "finetuned")
    own = {k: v.shape for k, v in _biases(run / "n200").items()}
    _lay_out(run / "n200", layout)
    start = _biases(run / "n200")
    assert start
    if {k: v.shape for k, v in start.items()} != own:
        # Another layout than the model's: an error, never an average.
        with pytest.raises((RuntimeError, ValueError), match=r"shape|size mis"):
            train(tmp_path / "tuned", 1000, "--start-from", run)
        assert not (tmp_path / "tuned/n1000/settings.json").exists()
        return
    got = _biases(train(tmp_path / "tuned", 1000, "--start-from", run))
    assert got.keys() == start.keys()
    for name, value in start.items():
        # Two short steps move them little from where they started.
        assert torch.allclose(got[name], value, atol=5e-3)


@pytest.mark.parametrize(
    "other", [("--lora-feed-forward",), ("--lora-alpha", "32")]
)
def test_a_real_run_does_not_resume_with_another_lora(train, tmp_path, other):
    train(tmp_path / "real", 500)
    with pytest.raises(ValueError, match="was trained with lora"):
        train(tmp_path / "real", 1000, *other)
    train(tmp_path / "real", 1000)
