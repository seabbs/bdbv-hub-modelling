"""Training precision: fp32 as before, mixed precision kept to the step."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import batch_of, tiny_model, toy_block  # noqa: E402
from peft import get_peft_model  # noqa: E402
from test_series_bias import toy_rows  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.backends import runtime  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def toy_trainer():
    """A tiny LoRA model with the series bias, its optimiser and batches."""

    model = tiny_model()
    series_bias.attach(model)
    torch.manual_seed(1)
    model = get_peft_model(model, adapter.lora_config(True))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = fs.make_optimiser(model, 1e-3, 1e-2)
    batches = [
        {**batch_of(toy_block(seed)), "series_rows": toy_rows()}
        for seed in range(3)
    ]
    accepted = adapter.accepted_inputs()
    return model, params, optimiser, batches, accepted


def reference_steps():
    """The fp32 step as the trainer took it before precision was a setting.

    Forward with the rows' places assigned, `(loss * share).backward()`,
    then clip to 1 and step: the losses and the trained weights.
    """
    model, params, optimiser, batches, accepted = toy_trainer()
    losses = []
    for batch in batches:
        optimiser.zero_grad()
        with series_bias.assigned(model, batch["series_rows"]):
            loss = fs.forward(model, batch, accepted, "cpu").loss
            (loss * 1.0).backward()
        losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        optimiser.zero_grad()
    return losses, [p.detach().clone() for p in params]


def trainer_steps(**precision):
    """The trainer's own steps (`train_step`, `finite_step`)."""
    model, params, optimiser, batches, accepted = toy_trainer()
    losses = []
    for batch in batches:
        optimiser.zero_grad()
        value = fs.train_step(
            model, batch, accepted, "cpu", 1.0, **precision.get("step", {})
        )
        assert fs.finite_step(
            params, optimiser, value, **precision.get("finite", {})
        )
        losses.append(value)
    return losses, [p.detach().clone() for p in params]


def test_fp32_training_is_bit_identical_to_the_step_before():
    # A characterisation test: the fp32 default must not move a bit.
    want_losses, want = reference_steps()
    losses, got = trainer_steps()
    assert losses == want_losses
    for a, b in zip(want, got, strict=True):
        assert torch.equal(a, b)


def test_fp32_named_is_the_step_before_too():
    want_losses, want = reference_steps()
    scaler = runtime.grad_scaler("cpu", "fp32")
    losses, got = trainer_steps(
        step={"precision": "fp32", "scaler": scaler},
        finite={"scaler": scaler},
    )
    assert losses == want_losses
    for a, b in zip(want, got, strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize(
    ("device", "capability", "want"),
    [
        ("cuda", (7, 5), "fp16"),  # Turing: fp16 tensor cores, no bf16
        ("cuda", (8, 6), "bf16"),
        ("cuda:1", (9, 0), "bf16"),
        ("mps", None, "fp32"),
        ("cpu", None, "fp32"),
    ],
)
def test_auto_training_precision_follows_the_device(
    monkeypatch, device, capability, want
):
    if capability is not None:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *_: capability
        )
    assert runtime.training_precision(device, "auto") == want


@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_a_named_training_precision_is_kept(precision):
    assert runtime.training_precision("cpu", precision) == precision


def test_an_unknown_training_precision_is_refused():
    with pytest.raises(ValueError, match="fp8"):
        runtime.training_precision("cpu", "fp8")


def test_only_fp16_scales_its_gradients(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    assert runtime.grad_scaler("cpu", "fp16").is_enabled()
    for precision in ("fp32", "bf16"):
        assert not runtime.grad_scaler("cpu", precision).is_enabled()
    # auto on a CPU is fp32, so nothing to scale.
    assert not runtime.grad_scaler("cpu", "auto").is_enabled()


class SpyScaler:
    """A gradient scaler that records its calls and scales by 1."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def scale(self, loss):
        self.calls.append("scale")
        return loss

    def unscale_(self, _optimiser) -> None:
        self.calls.append("unscale_")

    def step(self, optimiser) -> None:
        self.calls.append("step")
        optimiser.step()

    def update(self) -> None:
        self.calls.append("update")


def test_fp16_steps_go_through_the_scaler():
    model, params, optimiser, batches, accepted = toy_trainer()
    scaler = SpyScaler()
    value = fs.train_step(
        model, batches[0], accepted, "cpu", 1.0, precision="fp16", scaler=scaler
    )
    assert scaler.calls == ["scale"]
    assert fs.finite_step(params, optimiser, value, scaler)
    assert scaler.calls == ["scale", "unscale_", "step", "update"]


def test_a_skipped_fp16_step_still_updates_the_scale():
    # Otherwise an overflowing scale never backs off and every step skips.
    model, params, optimiser, batches, accepted = toy_trainer()
    scaler = SpyScaler()
    fs.train_step(
        model, batches[0], accepted, "cpu", 1.0, precision="fp16", scaler=scaler
    )
    params[0].grad.fill_(float("inf"))
    before = [p.detach().clone() for p in params]
    assert not fs.finite_step(params, optimiser, 1.0, scaler)
    assert scaler.calls == ["scale", "unscale_", "update"]
    for a, p in zip(before, params, strict=True):
        assert torch.equal(a, p)
        assert p.grad is None or not p.grad.any()


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_mixed_precision_keeps_the_weights_and_loss_in_fp32(precision):
    model, params, optimiser, batches, accepted = toy_trainer()
    scaler = runtime.grad_scaler("cpu", precision)
    seen = []
    real = fs.forward

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(out.loss.dtype)
        return out

    fs.forward = spy
    try:
        value = fs.train_step(
            model,
            batches[0],
            accepted,
            "cpu",
            1.0,
            precision=precision,
            scaler=scaler,
        )
    finally:
        fs.forward = real
    assert seen
    assert all(d == torch.float32 for d in seen)
    assert fs.finite_step(params, optimiser, value, scaler)
    assert all(p.dtype == torch.float32 for p in params)
    assert all(
        p.dtype == torch.float32
        for n, p in model.named_parameters()
        if "lora_" in n or series_bias.BIAS_MODULE in n
    )


def test_a_mixed_precision_checkpoint_loads_as_an_fp32_one(tmp_path):
    from safetensors.torch import load_file

    model, params, optimiser, batches, accepted = toy_trainer()
    scaler = runtime.grad_scaler("cpu", "bf16")
    for batch in batches:
        value = fs.train_step(
            model, batch, accepted, "cpu", 1.0, precision="bf16", scaler=scaler
        )
        fs.finite_step(params, optimiser, value, scaler)
    fs.save_snapshot(model, tmp_path / "snap", {})
    saved = load_file(
        tmp_path / "snap" / "adapter" / "adapter_model.safetensors"
    )
    assert saved
    assert all(t.dtype == torch.float32 for t in saved.values())
    loaded = series_bias.load_adapter(
        tiny_model(), tmp_path / "snap" / "adapter"
    )
    model.eval()
    loaded.eval()
    with torch.no_grad():
        for batch in batches:
            with series_bias.assigned(model, batch["series_rows"], False):
                want = fs.forward(model, batch, accepted, "cpu", False)
            with series_bias.assigned(loaded, batch["series_rows"], False):
                got = fs.forward(loaded, batch, accepted, "cpu", False)
            assert torch.allclose(
                want.quantile_preds, got.quantile_preds, atol=1e-5
            )


def test_the_scaler_round_trips_through_the_trainer_state(tmp_path):
    model, _, optimiser, _, _ = toy_trainer()
    scaler = torch.amp.GradScaler("cpu", init_scale=256.0)
    fs.save_state(tmp_path / "state", model, optimiser, {"step": 1}, scaler)
    fresh = torch.amp.GradScaler("cpu")
    state = fs.load_state(tmp_path / "state", model, optimiser, fresh)
    assert state == {"step": 1}
    assert fresh.get_scale() == 256.0


def test_a_state_saved_without_a_scaler_still_loads(tmp_path):
    model, _, optimiser, _, _ = toy_trainer()
    fs.save_state(tmp_path / "state", model, optimiser, {"step": 1})
    fresh = torch.amp.GradScaler("cpu", init_scale=512.0)
    assert fs.load_state(tmp_path / "state", model, optimiser, fresh)
    assert fresh.get_scale() == 512.0


def test_the_cli_precision_is_fp32_unless_given():
    # The workflow passes --precision only when it is not fp32
    # (`flowlib.runs.trainer_options`), so the default must be fp32.
    argv = "sims out --train-seeds 1 2 --validation-seeds 3 4"
    args = fs.build_parser().parse_args(argv.split())
    assert args.precision == "fp32"
    args = fs.build_parser().parse_args([*argv.split(), "--precision", "fp16"])
    assert args.precision == "fp16"


def test_precision_enters_the_settings_only_when_mixed():
    # fp32 runs keep their settings hash; a mixed one states its own.
    assert fs.precision_settings("fp32") == {}
    assert fs.precision_settings("fp16") == {
        "training_precision": "fp16 autocast, gradient scaler, fp32 weights"
    }
    assert fs.precision_settings("bf16") == {
        "training_precision": "bf16 autocast, fp32 weights"
    }


def test_a_step_with_no_gradients_leaves_a_real_scaler_ready():
    # Nothing to unscale: the next step must still be able to.
    _, params, optimiser, _, _ = toy_trainer()
    scaler = torch.amp.GradScaler("cpu")
    assert not fs.finite_step(params, optimiser, float("nan"), scaler)
    assert not fs.finite_step(params, optimiser, float("nan"), scaler)
