"""A bias per head, carried in the queries and keys under one mask."""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import ragged_inputs, tiny_model, two_block_rows  # noqa: E402
from test_group_attention import _set_bias  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402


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


def _masks(monkeypatch):
    """Record the mask and queries of each biased attention call."""
    seen = []
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(query, *args, **kwargs):
        if not isinstance(kwargs.get("attn_mask"), ga.HeadMask):
            return real(query, *args, **kwargs)

        def attention(q, *a, **k):
            seen.append((q.shape, k["attn_mask"]))
            return real(q, *a, **k)

        return kwargs.pop("attn_mask")._attend(
            attention, query, *args, **kwargs
        )

    monkeypatch.setattr(
        torch.nn.functional, "scaled_dot_product_attention", spy
    )
    return seen


PAIR_SETS = [series_bias.PAIRS, ("delays",), ("up", "down")]


@pytest.mark.parametrize("pairs", PAIR_SETS)
@pytest.mark.parametrize("recompute", [None, 1])
@pytest.mark.parametrize("train", [False, True])
def test_biases_in_the_queries_give_the_full_mask_s_result(
    monkeypatch, train, recompute, pairs
):
    model = tiny_model()
    series_bias.attach(model, pairs)
    ga.install(model, recompute)
    _set_bias(model)
    whole = tiny_model()
    series_bias.attach(whole, pairs)
    whole.load_state_dict(model.state_dict())
    got, grads = _step(model, train)
    _full(monkeypatch)
    want, full = _step(whole, train)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    for name, grad in full.items():
        if grad is not None:
            torch.testing.assert_close(
                grads[name], grad, rtol=1e-4, atol=1e-6, msg=name
            )


def test_a_strong_bias_keeps_the_full_mask_s_result(monkeypatch):
    # A trained bias passes 3, where a row's own entry, which has none,
    # is a small share of its place's.
    model = tiny_model()
    series_bias.attach(model)
    with torch.no_grad():
        for p in getattr(model, series_bias.BIAS_MODULE).parameters():
            p.fill_(12.0)
    whole = copy.deepcopy(model)
    got, _ = _step(model, train=False)
    _full(monkeypatch)
    want, _ = _step(whole, train=False)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_every_head_reads_one_mask_in_one_call(monkeypatch):
    model = tiny_model()
    series_bias.attach(model)
    _set_bias(model)
    seen = _masks(monkeypatch)
    _step(model, train=False)
    assert len(seen) == model.config.num_layers
    for shape, mask in seen:
        assert shape[1] == model.config.num_heads
        assert mask.dtype == torch.bool
        assert mask.shape[1] == 1


def test_places_are_numbered_within_their_block(monkeypatch):
    # The queries widen by two columns a place of the largest block, not
    # of every block in the pass.
    model = tiny_model()
    series_bias.attach(model)
    seen = _masks(monkeypatch)
    _step(model, train=False)
    rows = two_block_rows()
    ids = ragged_inputs()["group_ids"].numpy()
    most = max(len(set(rows[0][ids == g])) for g in set(ids))
    extra = seen[0][0][-1] - model.config.d_kv
    assert 2 * most + 1 <= extra < 2 * most + 1 + 8


def test_autocast_keeps_the_result():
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
