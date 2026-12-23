"""The per-head group mask, built and attended with a few heads at a time."""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import ragged_inputs, tiny_model, two_block_rows  # noqa: E402
from test_group_attention import _set_bias  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import memory, series_bias  # noqa: E402


def _step(model, train=True):
    """Return a pass's quantiles and, with `train`, its gradients."""
    model.train(train)
    with (
        torch.set_grad_enabled(train),
        series_bias.assigned(model, two_block_rows()),
    ):
        out = model(**ragged_inputs())
        if train:
            out.loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters()}
    return out.quantile_preds.detach(), grads


def _full(monkeypatch):
    """Give upstream's attention the whole per-head mask as one tensor."""
    from chronos.chronos3.layers import GroupSelfAttention

    forward = GroupSelfAttention.forward

    def dense(self, hidden, mask, *args, **kwargs):
        assert isinstance(mask, ga.HeadMask)
        return forward(self, hidden, mask.dense(), *args, **kwargs)

    monkeypatch.setattr(GroupSelfAttention, "forward", dense)


@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("heads", [1, 2, 3, 4])
def test_heads_in_groups_give_the_full_mask_s_result(monkeypatch, heads, train):
    model = tiny_model()
    series_bias.attach(model)
    _set_bias(model)
    whole = copy.deepcopy(model)
    monkeypatch.setattr(memory, "heads_at_once", lambda *_: heads)
    got, grads = _step(model, train)
    _full(monkeypatch)
    want, full = _step(whole, train)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    for name, grad in full.items():
        if grad is not None:
            torch.testing.assert_close(
                grads[name], grad, rtol=1e-4, atol=1e-6, msg=name
            )


@pytest.mark.parametrize("recompute", [None, 1])
def test_no_step_holds_more_than_one_group_of_heads(monkeypatch, recompute):
    model = tiny_model()
    series_bias.attach(model)
    ga.install(model, recompute)
    rows = two_block_rows().shape[1]
    heads = model.config.num_heads
    monkeypatch.setattr(memory, "heads_at_once", lambda *_: 1)
    seen = []

    class Sizes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else [out]:
                if isinstance(t, torch.Tensor) and t.shape[-2:] == (rows, rows):
                    seen.append(t.numel() // rows**2)
            return out

    with Sizes():
        _step(model)
    tokens = 48 // 16 + 2
    assert max(seen) == tokens  # one head's scores
    assert max(seen) < tokens * heads


def test_heads_that_fit_together_are_not_recomputed(monkeypatch):
    import torch.utils.checkpoint as tc

    model = tiny_model()
    series_bias.attach(model)
    calls = []
    real = tc.checkpoint

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(tc, "checkpoint", spy)
    _step(model)
    assert not calls
    monkeypatch.setattr(memory, "heads_at_once", lambda *_: 2)
    _step(model)
    assert len(calls) == 2 * model.config.num_layers


def test_autocast_keeps_the_grouped_result():
    model = tiny_model()
    series_bias.attach(model)
    _set_bias(model)
    want, _ = _step(model, train=False)
    with torch.autocast("cpu", torch.bfloat16):
        got, grads = _step(model)
    assert float((got - want).abs().max()) < 0.1 * float(want.abs().max())
    bias = [g for n, g in grads.items() if series_bias.BIAS_MODULE in n]
    assert all(g.dtype == torch.float32 and g.any() for g in bias)


def test_a_shared_bias_attends_with_one_dense_slice(monkeypatch):
    # Checkpoints with one value per layer forecast by the mask they were
    # trained with: `(time, 1, rows, rows)`, the pairs' values summed.
    from chronos.chronos3.layers import GroupSelfAttention

    model = tiny_model()
    series_bias.attach(model, shape=(model.config.num_layers,))
    _set_bias(model)
    seen = []
    forward = GroupSelfAttention.forward

    def record(self, hidden, mask, *args, **kwargs):
        seen.append(mask)
        return forward(self, hidden, mask, *args, **kwargs)

    monkeypatch.setattr(GroupSelfAttention, "forward", record)
    inputs, rows = ragged_inputs(), two_block_rows()
    with torch.no_grad(), series_bias.assigned(model, rows):
        model(**inputs)
    place, parent, _ = (torch.as_tensor(r) for r in rows)
    pairs = series_bias.pair_masks(place, parent, series_bias.PAIRS)
    ids = inputs["group_ids"]
    group = ids[:, None] == ids[None, :]
    module = getattr(model, series_bias.BIAS_MODULE)
    for layer, mask in enumerate(seen):
        assert type(mask) is torch.Tensor
        assert mask.shape[1] == 1
        value = torch.zeros(())
        for name, pair in pairs.items():
            kept = (pair & group).float()
            value = value + getattr(module, name)[layer] * kept
        at = mask[-1, 0]  # every series is observed at the last position
        assert torch.equal(at[group], value[group])
        assert (at[~group] == torch.finfo(at.dtype).min).all()
