"""A training step keeps the bias's rows until backward is done, and is
recomputed when its activations would not fit the device's memory."""

import unittest.mock as mock

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import batch_of, tiny_model, toy_block  # noqa: E402
from test_series_bias import toy_rows  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import memory, series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def bias_model():
    """The tiny model with non-zero biases, in training."""
    model = tiny_model()
    series_bias.attach(model)
    model.train()
    module = getattr(model, series_bias.BIAS_MODULE)
    with torch.no_grad():
        for i, p in enumerate(module.parameters()):
            p.fill_(0.1 * (i + 1))
    return model


def bias_batch():
    return {**batch_of(toy_block()), "series_rows": toy_rows()}


def step_grads(recompute_above: int | None):
    model = bias_model()
    ga.recompute_above(model, recompute_above)
    fs.train_step(model, bias_batch(), adapter.accepted_inputs(), "cpu", 1.0)
    module = getattr(model, series_bias.BIAS_MODULE)
    return [p.grad.clone() for p in module.parameters()]


def test_a_recomputed_step_trains_the_bias_as_a_plain_one():
    plain = step_grads(None)
    checked = step_grads(0)
    for a, b in zip(plain, checked, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def spy_checkpoints(monkeypatch) -> list[int]:
    """Count the encoder blocks recomputed in backward."""
    import torch.utils.checkpoint as tc

    calls: list[int] = []
    real = tc.checkpoint

    def spy(run, *args, **kwargs):
        # A block, not one of its groups of heads (`HeadMask._attend`).
        if "HeadMask" not in run.__qualname__:
            calls.append(1)
        return real(run, *args, **kwargs)

    monkeypatch.setattr(tc, "checkpoint", spy)
    return calls


def test_a_block_under_the_threshold_is_recomputed_when_asked(monkeypatch):
    # A block too large for memory alone is run again with every encoder
    # block checkpointed (`recompute_every_block`), whatever its series.
    calls = spy_checkpoints(monkeypatch)
    model = bias_model()
    ga.recompute_above(model, 10**9)
    batch = bias_batch()
    accepted = adapter.accepted_inputs()
    fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert not calls
    with fs.recompute_every_block():
        fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert calls
    calls.clear()
    fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert not calls


def test_assigned_restores_the_rows_it_replaced():
    model = tiny_model()
    series_bias.attach(model)
    state = getattr(model, series_bias.STATE)
    with series_bias.assigned(model, toy_rows()):
        outer = state["rows"]
        with series_bias.assigned(model, toy_rows()):
            pass
        assert state["rows"] is outer
    assert state["rows"] is None


class FakePeak:
    """A meter that reports a set peak, as `CudaPeak` does on a GPU."""

    def __init__(self, peak: int) -> None:
        self.value = peak
        self.started = 0

    def start(self) -> None:
        self.started += 1

    def peak(self) -> int:
        return self.value


def test_a_batch_over_the_budget_is_recomputed_up_front(monkeypatch):
    # A step predicted over the device's total less the trainer's footprint
    # and the margin is recomputed from the start, not after it runs out.

    calls = spy_checkpoints(monkeypatch)
    model = bias_model()
    batch = bias_batch()
    accepted = adapter.accepted_inputs()
    series, tokens = batch["context"].shape[0], fs.batch_tokens(batch)
    need = series * tokens * fs.ACTIVATION_BYTES + fs.MemoryRule.pairs(
        series, tokens
    )
    total = 8 * 10**9
    margin = int(fs.MEMORY_MARGIN * total)
    roomy = fs.MemoryRule(total, total - margin - need)
    meter = FakePeak(1234)
    fs.train_step(model, batch, accepted, "cpu", 1.0, roomy, meter)
    assert not calls
    assert meter.started == 1
    assert roomy.rows[-1] == {
        "series": series,
        "tokens": tokens,
        "recomputed": False,
        "predicted": need,
        "measured": 1234,
        "cost": fs.ACTIVATION_BYTES,
    }
    tight = fs.MemoryRule(total, total - margin - need + 1)
    fs.train_step(model, batch, accepted, "cpu", 1.0, tight, FakePeak(1))
    assert calls
    assert tight.rows[-1]["recomputed"]
    calls.clear()
    # Off CUDA there is no rule: the series threshold alone.
    fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert not calls
    # The rule does not close a recompute opened around it.
    with fs.recompute_every_block():
        fs.train_step(model, batch, accepted, "cpu", 1.0, roomy, meter)
        assert ga.RECOMPUTING["all"]
    assert roomy.rows[-1]["recomputed"]


def test_a_step_that_runs_out_raises_the_cost_to_recompute_its_size():
    model = tiny_model()
    batch = batch_of(toy_block())
    series, tokens = batch["context"].shape[0], fs.batch_tokens(batch)
    rule = fs.MemoryRule(8 * 10**9, 0)
    assert not rule.needs_recompute(series, tokens)

    def oom(*_args, **_kwargs):
        raise RuntimeError("CUDA out of memory")

    with (
        mock.patch.object(fs, "forward", oom),
        pytest.raises(RuntimeError, match="out of memory"),
    ):
        fs.train_step(model, batch, {}, "cpu", 1.0, rule, FakePeak(0))
    assert rule.needs_recompute(series, tokens)


def test_the_cost_is_fitted_from_measured_peaks_and_kept_in_the_state():
    rule = fs.MemoryRule(8 * 10**9, 10**9)
    assert rule.cost == fs.ACTIVATION_BYTES
    # Small and recomputed steps do not fit the cost.
    rule.record(10, 10, False, 10**9)
    rule.record(1000, 10, True, 10**12)
    assert rule.measured == 0
    pairs = fs.MemoryRule.pairs(1000, 10)
    for i in range(fs.FIT_AFTER - 1):
        rule.record(1000, 10, False, 1000 * 10 * (200_000 + i) + pairs)
    assert rule.cost == fs.ACTIVATION_BYTES
    rule.record(1000, 10, False, 1000 * 10 * 300_000 + pairs)
    # The most a measured step used per series and token.
    assert rule.cost == 300_000
    again = fs.MemoryRule(8 * 10**9, 10**9, rule.state())
    assert again.cost == rule.cost
    assert again.needs_recompute(2000, 10) == rule.needs_recompute(2000, 10)
    # A step that ran out sets a floor that recomputes its size.
    again.ran_out(2000, 9)
    assert again.needs_recompute(2000, 9)
    assert fs.MemoryRule(1, 0, again.state()).floor == again.floor


def test_the_memory_rows_are_written_and_trimmed_on_resume(tmp_path):
    rule = fs.MemoryRule(8 * 10**9, 10**9)
    for step in (1, 2, 3):
        rule.record(100, 10, False, 5)
        fs.record_memory(tmp_path, step, rule)
    assert not rule.rows
    fs.trim_memory(tmp_path, 2)
    frame = pd.read_csv(tmp_path / fs.MEMORY_FILE)
    assert frame["step"].tolist() == [1, 2]
    assert {"predicted", "measured", "recomputed"} <= set(frame.columns)


def test_batch_tokens_counts_context_patches_reg_and_output_patches():
    batch = {"context": np.zeros((5, 40)), "num_output_patches": 3}
    # Three input patches (40 steps), the reg token and three outputs.
    assert fs.batch_tokens(batch) == 3 + 1 + 3


def test_the_footprint_counts_weights_and_the_trained_parameters_thrice():
    model = torch.nn.Linear(4, 2)
    model.bias.requires_grad_(False)
    weights = (8 + 2) * 4
    assert fs.fixed_footprint(model) == weights + 3 * 8 * 4


@pytest.mark.parametrize(
    ("series", "tokens", "ran_out"),
    [
        # Run finetuned, n1600 on archie (RTX 2070, 8 GB): blocks under
        # `checkpoint_above` that ran out of memory alone, by series and
        # tokens (trimmed context patches, the reg token and output
        # patches), from the saved chunk blocks.
        (630, 21, True),
        (725, 18, True),
        (720, 17, True),
        (696, 17, True),
        (660, 15, True),
        # Blocks of the same chunks that trained without recomputation.
        (300, 12, False),
        (135, 15, False),
        (500, 10, False),
    ],
)
def test_archie_blocks_that_ran_out_are_recomputed(series, tokens, ran_out):
    # The model with its LoRA adapter held about 0.48 GB.
    rule = fs.MemoryRule(8_161_329_152, 480_000_000)
    assert rule.needs_recompute(series, tokens) is ran_out


def test_a_step_that_runs_out_is_run_again_recomputed():
    # Out of memory with a cheaper choice than the rule now makes: the
    # same batch is run again whole, so its gradient is unchanged.
    model = bias_model()
    batch = bias_batch()
    series, tokens = batch["context"].shape[0], fs.batch_tokens(batch)
    rule = fs.MemoryRule(8 * 10**9, 0)

    def oom(*_args, **_kwargs):
        raise RuntimeError("CUDA out of memory")

    with (
        mock.patch.object(fs, "forward", oom),
        pytest.raises(fs.RunAgainError, match="out of memory"),
    ):
        fs.train_step(model, batch, {}, "cpu", 1.0, rule, FakePeak(0))
    assert rule.needs_recompute(series, tokens)
    # Recomputed already: nothing cheaper to give up.
    with (
        mock.patch.object(fs, "forward", oom),
        pytest.raises(RuntimeError, match="out of memory") as raised,
    ):
        fs.train_step(model, batch, {}, "cpu", 1.0, rule, FakePeak(0))
    assert not isinstance(raised.value, fs.RunAgainError)


def test_with_no_series_threshold_only_a_recompute_checkpoints(monkeypatch):
    calls = spy_checkpoints(monkeypatch)
    model = bias_model()
    batch = bias_batch()
    accepted = adapter.accepted_inputs()
    fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert not calls
    with fs.recompute_every_block():
        fs.train_step(model, batch, accepted, "cpu", 1.0)
    assert len(calls) == model.config.num_layers


def test_the_series_threshold_applies_only_without_a_rule():
    assert fs.series_threshold(733, None) == 733
    assert fs.series_threshold(733, fs.MemoryRule(8 * 10**9, 0)) is None


def test_a_step_s_peak_grows_with_its_series_squared():
    # A layer's group attention scores every pair of a block's series, so a
    # step's peak has a series x series x tokens part that a cost learnt
    # from small blocks leaves out.
    rule = fs.MemoryRule(48 * 10**9, 0)
    small, large = rule.predict(4000, 8), rule.predict(8000, 8)
    # One head at a time, at half precision.
    copies = 2 * memory.GROUP_COPIES
    assert large - 2 * small == 8 * copies * (8000**2 - 2 * 4000**2)
    # The cost is learnt from what a step used beyond its pairs.
    pairs = rule.pairs(1000, 10)
    for _ in range(fs.FIT_AFTER):
        rule.record(1000, 10, False, 1000 * 10 * 300_000 + pairs)
    assert rule.cost == 300_000
    # A step that ran out still has its size recomputed.
    rule.ran_out(2000, 9)
    assert rule.needs_recompute(2000, 9)
