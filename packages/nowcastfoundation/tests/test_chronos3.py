"""Chronos-3's group attention by place, hierarchy bias and adapter."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos3_toy import PER, ragged_inputs, tiny_model, two_block_rows  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.chronos3 import finetune as ft3  # noqa: E402
from nowcastfoundation.chronos3 import group_attention as ga3  # noqa: E402
from nowcastfoundation.chronos3 import series_bias as bias3  # noqa: E402


def _set_bias(model, seed=3):
    gen = torch.Generator().manual_seed(seed)
    module = getattr(model, series_bias.BIAS_MODULE)
    with torch.no_grad():
        for name in module.pairs:
            p = getattr(module, name)
            p.copy_(torch.randn(p.shape, generator=gen))


def _by_place(inputs):
    """The inputs with upstream's groups one per place, as the rows give."""
    place = torch.as_tensor(two_block_rows()[0])
    return {**inputs, "group_ids": place}


def _masks(monkeypatch):
    """Record the group mask each group attention layer gets."""
    from chronos.chronos3.layers import GroupSelfAttention

    seen = []
    forward = GroupSelfAttention.forward

    def record(self, hidden, mask, *args, **kwargs):
        seen.append(mask)
        return forward(self, hidden, mask, *args, **kwargs)

    monkeypatch.setattr(GroupSelfAttention, "forward", record)
    return seen


@pytest.mark.parametrize("train", [False, True])
def test_no_hierarchy_is_upstream_with_a_group_per_place(train):
    upstream = tiny_model()
    model = tiny_model()
    ga3.install(model)
    inputs = ragged_inputs()
    for m in (upstream, model):
        m.train(train)
    with series_bias.assigned(model, two_block_rows()):
        got = model(**inputs)
    want = upstream(**_by_place(inputs))
    assert torch.equal(got.quantile_preds, want.quantile_preds)
    if train:
        got.loss.backward()
        want.loss.backward()
        for (name, a), (_, b) in zip(
            model.named_parameters(), upstream.named_parameters(), strict=True
        ):
            if b.grad is not None:
                assert torch.equal(a.grad, b.grad), name


def test_without_rows_the_encoder_is_upstream_s():
    model = tiny_model()
    ga3.install(model)
    inputs = ragged_inputs()
    with torch.no_grad():
        assert torch.equal(
            model(**inputs).quantile_preds,
            tiny_model()(**inputs).quantile_preds,
        )


def test_parent_and_child_rows_get_the_bias_others_are_blocked(monkeypatch):
    model = tiny_model()
    bias3.attach(model)
    _set_bias(model)
    seen = _masks(monkeypatch)
    inputs = ragged_inputs()
    rows = two_block_rows()
    with torch.no_grad(), series_bias.assigned(model, rows):
        model(**inputs)
    place, parent, role = (torch.as_tensor(r) for r in rows)
    pairs = series_bias.pair_masks(place, parent, role, ("up", "down"))
    own = place[:, None] == place[None, :]
    module = getattr(model, series_bias.BIAS_MODULE)
    low = torch.finfo(seen[0].dtype).min
    for layer, mask in enumerate(seen):
        # The first position every series observes.
        at = mask[-1, 0]
        assert (at[own] == 0).all()
        assert torch.allclose(at[pairs["up"]], module.up[layer, 0])
        assert torch.allclose(at[pairs["down"]], module.down[layer, 0])
        other = ~(own | pairs["up"] | pairs["down"])
        assert other.any()
        assert (at[other] == low).all()
    # Two siblings (places 1 and 2 of a block) and the two blocks never
    # read each other.
    sibling = (place[:, None] % 3 == 1) & (place[None, :] % 3 == 2)
    assert (seen[0][-1, 0][sibling] == low).all()


def test_the_blocks_stay_apart_with_the_hierarchy():
    model = tiny_model()
    bias3.attach(model)
    _set_bias(model)
    inputs = ragged_inputs()
    moved = {**inputs, "context": inputs["context"].clone()}
    moved["context"][PER:] *= 3.0
    with torch.no_grad(), series_bias.assigned(model, two_block_rows()):
        a = model(**inputs).quantile_preds
        b = model(**moved).quantile_preds
    assert torch.equal(a[:PER], b[:PER])
    assert not torch.equal(a[PER:], b[PER:])


def test_the_hierarchy_bias_trains():
    model = tiny_model()
    bias3.attach(model)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    module = getattr(model, series_bias.BIAS_MODULE)
    assert module.pairs == ("up", "down")
    for name in module.pairs:
        grad = getattr(module, name).grad
        assert grad is not None, name
        assert grad.shape == (model.config.num_layers, 1)
        assert bool(grad.abs().sum() > 0), name


def test_the_length_scale_counts_every_key_a_query_reads():
    from chronos.chronos3.layers import query_logn

    rows = two_block_rows()
    keep = torch.ones(len(rows[0]), 5)
    pairs = ga3.reach(rows, ("up", "down"))
    _, plain = ga3._query_logn(pairs, (), keep, 1, 129.0, 16.0)
    place = torch.as_tensor(rows[0])
    _, want = query_logn(place, keep, 1, 129.0, 16.0)
    assert torch.equal(plain, want)
    _, wide = ga3._query_logn(pairs, ("up", "down"), keep, 1, 129.0, 16.0)
    n = (pairs["own"] | pairs["up"] | pairs["down"]).sum(1).float()
    assert torch.allclose(wide[:, 0], 1 + torch.log(n / 16.0) / np.log(16.0))


def test_a_chronos2_pair_is_refused():
    with pytest.raises(ValueError, match="Chronos-3"):
        bias3.attach(tiny_model(), ("delays", "up"))


def test_recomputed_blocks_give_the_same_gradients():
    base = tiny_model()
    bias3.attach(base)
    _set_bias(base)
    model = copy.deepcopy(base)
    ga3.install(model, ga.Settings(recompute_above=1))
    inputs = ragged_inputs()
    for m in (base, model):
        m.train()
        with series_bias.assigned(m, two_block_rows()):
            m(**inputs).loss.backward()
    for (name, want), (_, got) in zip(
        base.named_parameters(), model.named_parameters(), strict=True
    ):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad, msg=name)


def test_the_adapter_trains_the_encoder_and_head_not_the_aggregation():
    model = ft3.lora_model(tiny_model(aggregation=True), bias=False)
    adapted = {
        name.rsplit(".lora_A", 1)[0]
        for name, _ in model.named_parameters()
        if ".lora_A" in name
    }
    assert adapted
    assert not [n for n in adapted if "aggregation_head" in n]
    layers, kinds = tiny_model().config.num_layers, 2 * 4
    assert len(adapted) == layers * kinds + 1
    assert any(
        n.endswith("output_patch_embedding.output_layer") for n in adapted
    )


def test_a_tiny_adapter_and_bias_train_and_the_loss_falls():
    model = ft3.lora_model(tiny_model(), bias=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(params, lr=3e-2, weight_decay=0.0)
    inputs = ragged_inputs()
    losses = []
    for _ in range(40):
        with series_bias.assigned(model, two_block_rows()):
            loss = model(**inputs).loss
            loss.backward()
        optimiser.step()
        optimiser.zero_grad()
        losses.append(float(loss.detach()))
    assert np.mean(losses[-5:]) < 0.8 * np.mean(losses[:5])
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert any(series_bias.BIAS_MODULE in n for n in trained)


def test_the_loss_splits_into_nowcast_and_forecast_parts():
    model = tiny_model()
    inputs = ragged_inputs()
    steps = np.full(inputs["context"].shape[0], 5)
    with torch.no_grad():
        want = float(model(**inputs).loss)
        with ft3.loss_split(steps) as parts:
            got = float(model(**inputs).loss)
    assert got == want
    assert parts["nowcast"] > 0
    assert parts["forecast"] > 0
    assert parts["nowcast"] + parts["forecast"] == pytest.approx(want, 1e-6)


def test_the_batch_keys_are_chronos3s_inputs():
    accepted = ft3.accepted_inputs()
    assert {
        "context",
        "group_ids",
        "future_target",
        "num_output_patches",
    } <= accepted
    assert "target_idx_ranges" not in accepted
