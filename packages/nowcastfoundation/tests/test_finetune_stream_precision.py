"""Training precision: fp32 as before, mixed precision kept to the step."""

import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")
pytest.importorskip("peft")

from chronos_toy import batch_of, tiny_model, toy_block  # noqa: E402
from test_series_bias import toy_rows  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def toy_trainer():
    """A tiny LoRA model with the series bias, its optimiser and batches."""
    from chronos.chronos2.model import Chronos2Model

    model = tiny_model()
    series_bias.attach(model)
    torch.manual_seed(1)
    model = fs.lora_model(model, fs.lora_config(True))
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = fs.make_optimiser(model, 1e-3, 1e-2)
    batches = [
        {**batch_of(toy_block(seed)), "series_rows": toy_rows()}
        for seed in range(3)
    ]
    accepted = inspect.signature(Chronos2Model.forward).parameters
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
        with series_bias.assigned(model, batch["series_rows"], True):
            loss = fs.forward(model, batch, accepted, "cpu", True).loss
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
