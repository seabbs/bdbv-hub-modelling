"""Chronos-3's group attention, series bias and adapter, on a tiny model."""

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


def _dense_bias(model, rows):
    """Add each layer's bias to the dense mask, whole, as a reference.

    The bias of every pair of rows, `[heads, rows, rows]`
    (`series_bias.pair_masks`), cast to the mask's dtype and added to the
    `(time, 1, rows, rows)` mask Chronos-3's encoder builds.
    """
    from chronos.chronos3.layers import GroupSelfAttention

    place, parent, role = (torch.as_tensor(r) for r in rows)
    pairs = series_bias.pair_masks(place, parent, role)
    module = getattr(model, series_bias.BIAS_MODULE)
    groups = [m for m in model.modules() if isinstance(m, GroupSelfAttention)]
    for layer, group in enumerate(groups):
        attention = group.self_attention
        forward = attention.forward

        def with_bias(hidden, mask, *args, _f=forward, _layer=layer, **kw):
            weights = module(_layer)
            extra = sum(
                weights[i][:, None, None] * pairs[name]
                for i, name in enumerate(module.pairs)
            )
            return _f(hidden, mask + extra.to(mask.dtype), *args, **kw)

        attention.forward = with_bias


def test_group_logn_is_chronos3s_bit_for_bit():
    from chronos.chronos3.layers import query_logn

    gen = torch.Generator().manual_seed(0)
    mask = (torch.rand(40, 9, generator=gen) > 0.3).float()
    groups = torch.tensor([3] * 10 + [0] * 25 + [7] * 5)
    want = query_logn(groups, mask, 2, 129.0, 16.0)
    got = ga3._query_logn(groups, mask, 2, 129.0, 16.0)
    for w, g in zip(want, got, strict=True):
        assert torch.equal(w, g)


@pytest.mark.parametrize("chunk", [None, 64])
def test_installed_attention_forecasts_as_the_dense_mask(chunk):
    base = tiny_model()
    model = copy.deepcopy(base)
    ga3.install(model, ga.Settings(kernel="sdpa", chunk=chunk))
    inputs = ragged_inputs()
    inputs.pop("future_target")
    with torch.no_grad():
        want = base(**inputs).quantile_preds
        got = model(**inputs).quantile_preds
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_installed_attention_trains_as_the_dense_mask():
    base = tiny_model()
    model = copy.deepcopy(base)
    ga3.install(model, ga.Settings(kernel="sdpa", chunk=64))
    inputs = ragged_inputs()
    for m in (base, model):
        m.train()
        m(**inputs).loss.backward()
    torch.testing.assert_close(
        model(**inputs).loss, base(**inputs).loss, rtol=1e-5, atol=1e-6
    )
    for (name, want), (_, got) in zip(
        base.named_parameters(), model.named_parameters(), strict=True
    ):
        if want.grad is None:
            assert got.grad is None, name
            continue
        torch.testing.assert_close(got.grad, want.grad, rtol=1e-4, atol=1e-6)


def test_recomputing_large_blocks_gives_the_same_gradients():
    base = tiny_model()
    model = copy.deepcopy(base)
    ga3.install(base, ga.Settings(kernel="sdpa"))
    ga3.install(model, ga.Settings(kernel="sdpa", recompute_above=1))
    inputs = ragged_inputs()
    for m in (base, model):
        m.train()
        m(**inputs).loss.backward()
    for (_, want), (_, got) in zip(
        base.named_parameters(), model.named_parameters(), strict=True
    ):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad)


def test_the_dense_mask_is_never_built(monkeypatch):
    model = tiny_model()
    ga3.install(model, ga.Settings(kernel="sdpa"))
    einsum = torch.einsum

    def guarded(spec, *args):
        assert "tqb" not in spec.replace(" ", ""), "dense group mask built"
        return einsum(spec, *args)

    monkeypatch.setattr(torch, "einsum", guarded)
    inputs = ragged_inputs()
    model.train()
    model(**inputs).loss.backward()


def test_the_attention_gets_the_dense_mask_plus_bias_in_chunks(monkeypatch):
    """Each chunk's mask is the dense mask plus the bias at its rows.

    Chunks of half the query rows and one position each, put back
    together, are the encoder's `(time, 1, rows, rows)` mask plus each
    layer's bias of each pair, `[heads, rows, rows]`.
    """
    model = tiny_model()
    bias3.attach(model)
    _set_bias(model)
    heads, rows = model.config.num_heads, 2 * PER
    ga3.install(
        model, ga.Settings(kernel="sdpa", chunk=heads * rows * (rows // 2))
    )
    seen: dict = {}
    forward = model.encoder.forward

    def spy_encoder(*args, **kwargs):
        seen["attention_mask"] = kwargs["attention_mask"]
        seen["group_ids"] = kwargs["group_ids"]
        return forward(*args, **kwargs)

    model.encoder.forward = spy_encoder
    masks: list = []
    run = ga3._sdpa_run

    def spy_run(attention, query, key, value, mask):
        masks.append((getattr(attention, ga._LAYER), mask.detach().clone()))
        return run(attention, query, key, value, mask)

    monkeypatch.setattr(ga3, "_sdpa_run", spy_run)
    inputs = ragged_inputs()
    inputs.pop("future_target")
    with series_bias.assigned(model, two_block_rows()):
        model(**inputs)
    mask, groups = seen["attention_mask"], seen["group_ids"]
    same = (groups[:, None] == groups[None, :]).to(mask.dtype)
    dense = torch.einsum("qb, bt -> tqb", same, mask)[:, None]
    dense = (1.0 - dense) * torch.finfo(mask.dtype).min
    place, parent, role = (torch.as_tensor(r) for r in two_block_rows())
    pairs = series_bias.pair_masks(place, parent, role)
    module = getattr(model, series_bias.BIAS_MODULE)
    for layer in range(model.config.num_layers):
        got = [m for k, m in masks if k == layer]
        positions = dense.shape[0] if layer == 0 else 1
        assert len(got) == 2 * positions
        whole = torch.cat(
            [torch.cat(got[:positions]), torch.cat(got[positions:])], dim=2
        )
        weights = module(layer)
        extra = sum(
            weights[i][:, None, None] * pairs[name]
            for i, name in enumerate(module.pairs)
        )
        want = dense[-positions:] + extra.to(dense.dtype)
        torch.testing.assert_close(whole, want.detach())


def test_a_zero_bias_forecasts_as_no_bias_and_trains():
    plain = tiny_model()
    ga3.install(plain, ga.Settings(kernel="sdpa"))
    model = tiny_model()
    bias3.attach(model)
    inputs = ragged_inputs()
    with torch.no_grad(), series_bias.assigned(model, two_block_rows()):
        got = model(**inputs).quantile_preds
    with torch.no_grad():
        want = plain(**inputs).quantile_preds
    assert torch.equal(got, want)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**inputs).loss.backward()
    module = getattr(model, series_bias.BIAS_MODULE)
    # The toy blocks have no aggregate rows, so no `agg_of` pair.
    for name in ("delays", "up", "down"):
        grad = getattr(module, name).grad
        assert grad is not None, name
        assert bool(grad.abs().sum() > 0), name


def test_the_bias_forecasts_as_the_dense_bias():
    base = tiny_model()
    bias3.attach(base)
    _set_bias(base)
    reference = tiny_model()
    setattr(
        reference,
        series_bias.BIAS_MODULE,
        copy.deepcopy(getattr(base, series_bias.BIAS_MODULE)),
    )
    _dense_bias(reference, two_block_rows())
    inputs = ragged_inputs()
    inputs.pop("future_target")
    with torch.no_grad(), series_bias.assigned(base, two_block_rows()):
        got = base(**inputs).quantile_preds
    with torch.no_grad():
        want = reference(**inputs).quantile_preds
    assert not torch.allclose(got, tiny_model()(**inputs).quantile_preds)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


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


def test_recomputed_blocks_with_the_bias_give_the_same_gradients():
    """The bias's rows stay assigned through backward, which recomputes."""
    base = tiny_model()
    bias3.attach(base)
    _set_bias(base)
    model = copy.deepcopy(base)
    ga3.install(model, ga.Settings(kernel="sdpa", recompute_above=1))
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
