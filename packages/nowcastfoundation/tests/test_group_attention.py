"""Chronos-3's group attention by place, hierarchy bias and adapter."""

import copy
from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import PER, ragged_inputs, tiny_model, two_block_rows  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402


def _set_bias(model, seed=3):
    gen = torch.Generator().manual_seed(seed)
    module = getattr(model, series_bias.BIAS_MODULE)
    with torch.no_grad():
        for name in module.pairs:
            p = getattr(module, name)
            p.copy_(torch.randn(p.shape, generator=gen))


def _equal(a, b, msg=None):
    assert torch.equal(a, b), msg


def _masks(monkeypatch):
    """Record the group mask each group attention layer gets."""
    from chronos.chronos3.layers import GroupSelfAttention

    seen = []
    forward = GroupSelfAttention.forward

    def record(self, hidden, mask, *args, **kwargs):
        seen.append(mask.dense() if isinstance(mask, ga.HeadMask) else mask)
        return forward(self, hidden, mask, *args, **kwargs)

    monkeypatch.setattr(GroupSelfAttention, "forward", record)
    return seen


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("train", [False, True])
def test_a_zero_bias_is_upstream_with_a_group_per_block(train, bias):
    upstream = tiny_model()
    model = tiny_model()
    if bias:
        series_bias.attach(model)
    else:
        ga.install(model)
    inputs = ragged_inputs()
    for m in (upstream, model):
        m.train(train)
    with series_bias.assigned(model, two_block_rows()):
        got = model(**inputs)
    want = upstream(**inputs)
    # A mask holding the bias, which needs its gradient, runs SDPA's math
    # kernel, so it matches to rounding; without the bias, exactly.
    same = (
        partial(torch.testing.assert_close, rtol=1e-5, atol=1e-5)
        if bias
        else lambda a, b, msg=None: _equal(a, b, msg)
    )
    same(got.quantile_preds, want.quantile_preds)
    if train:
        got.loss.backward()
        want.loss.backward()
        theirs = dict(upstream.named_parameters())
        for name, a in model.named_parameters():
            b = theirs.get(name)
            if b is not None and b.grad is not None:
                same(a.grad, b.grad, msg=name)


def test_without_rows_the_encoder_is_upstream_s():
    model = tiny_model()
    ga.install(model)
    inputs = ragged_inputs()
    with torch.no_grad():
        assert torch.equal(
            model(**inputs).quantile_preds,
            tiny_model()(**inputs).quantile_preds,
        )


def test_the_bias_lands_on_parent_and_child_pairs_alone(monkeypatch):
    model = tiny_model()
    series_bias.attach(model)
    _set_bias(model)
    seen = _masks(monkeypatch)
    inputs = ragged_inputs()
    rows = two_block_rows()
    with torch.no_grad(), series_bias.assigned(model, rows):
        model(**inputs)
    place, parent, _ = (torch.as_tensor(r) for r in rows)
    pairs = series_bias.pair_masks(place, parent, series_bias.PAIRS)
    block = torch.arange(len(place)) // PER
    same = block[:, None] == block[None, :]
    module = getattr(model, series_bias.BIAS_MODULE)
    low = torch.finfo(seen[0].dtype).min
    for layer, mask in enumerate(seen):
        # The first position every series observes.
        rest = same & ~(pairs["delays"] | pairs["up"] | pairs["down"])
        for head, at in enumerate(mask[-1]):
            for kind in series_bias.PAIRS:
                got = at[pairs[kind]]
                assert len(got)
                want = getattr(module, kind)[layer, head]
                assert torch.allclose(got, want)
            assert (at[rest] == 0).all()
            assert (at[~same] == low).all()
    # Two siblings (places 1 and 2 of a block) read each other unbiased.
    sibling = (place[:, None] % 3 == 1) & (place[None, :] % 3 == 2) & same
    assert (seen[0][-1, 0][sibling] == 0).all()


def test_the_blocks_stay_apart_with_the_hierarchy():
    model = tiny_model()
    series_bias.attach(model)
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
    series_bias.attach(model)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    module = getattr(model, series_bias.BIAS_MODULE)
    assert module.pairs == ("delays", "up", "down")
    for name in module.pairs:
        grad = getattr(module, name).grad
        assert grad is not None, name
        assert grad.shape == (model.config.num_layers, model.config.num_heads)
        assert bool(grad.abs().sum() > 0), name


def test_the_length_scale_is_upstream_s():
    from chronos.chronos3.layers import query_logn

    group_ids = ragged_inputs()["group_ids"]
    keep = torch.ones(len(group_ids), 5)
    keep[PER:, :2] = 0
    group = ga.same_group(group_ids, two_block_rows())
    got = ga._query_logn(group, keep, 1, 129.0, 16.0)
    want = query_logn(group_ids, keep, 1, 129.0, 16.0)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b)


def test_a_pair_outside_the_hierarchy_is_refused():
    with pytest.raises(ValueError, match="unknown series bias pairs"):
        series_bias.attach(tiny_model(), ("agg_of", "up"))


def test_recomputed_blocks_give_the_same_gradients():
    base = tiny_model()
    series_bias.attach(base)
    _set_bias(base)
    model = copy.deepcopy(base)
    ga.install(model, recompute_above=1)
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
    model = adapter.lora_model(tiny_model(aggregation=True), bias=False)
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
    model = adapter.lora_model(tiny_model(), bias=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    # Low enough that rounding, which differs by CPU, does not sway it.
    optimiser = torch.optim.AdamW(params, lr=5e-3, weight_decay=0.0)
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
        with adapter.LossSplit() as split:
            split.steps = steps
            got = float(model(**inputs).loss)
    parts = split.parts
    assert got == want
    assert parts["nowcast"] > 0
    assert parts["forecast"] > 0
    assert parts["nowcast"] + parts["forecast"] == pytest.approx(want, 1e-6)


def test_the_batch_keys_are_the_models_inputs():
    accepted = adapter.accepted_inputs()
    assert {
        "context",
        "group_ids",
        "future_target",
        "num_output_patches",
    } <= accepted
    assert "target_idx_ranges" not in accepted


@pytest.mark.parametrize("bias", [False, True])
def test_the_group_mask_is_laid_out_for_the_efficient_kernel(monkeypatch, bias):
    """SDPA's memory-efficient kernel needs the mask's keys contiguous;
    without it a large block runs the math kernel and its full scores."""
    model = tiny_model()
    if bias:
        series_bias.attach(model)
    else:
        ga.install(model)
    seen = _masks(monkeypatch)
    with torch.no_grad(), series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs())
    assert seen
    for mask in seen:
        assert mask.is_contiguous(), mask.stride()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_large_block_runs_the_efficient_kernel_on_cuda():
    """A 2,288-row bf16 block (the largest Ebola view) runs with SDPA held
    to the memory-efficient kernel, which raises on a mask it can't take."""
    from chronos.chronos3.layers import GroupSelfAttention
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model = tiny_model().to("cuda", torch.bfloat16)
    ga.install(model)
    forward = GroupSelfAttention.forward

    def efficient(self, *args, **kwargs):
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            return forward(self, *args, **kwargs)

    GroupSelfAttention.forward = efficient
    try:
        places, lags = 52, 43  # 2,288 rows
        parents = [-1] + [0] * (places - 1)
        rows = series_bias.block_rows(range(places), places * lags, parents)
        n = rows.shape[1]
        context = torch.rand(n, 200, device="cuda") * 10
        inputs = {
            "context": context,
            "group_ids": torch.zeros(n, dtype=torch.long, device="cuda"),
            "num_output_patches": 3,
        }
        with torch.no_grad(), series_bias.assigned(model, rows):
            model(**inputs)
    finally:
        GroupSelfAttention.forward = forward


def test_the_group_mask_is_built_on_its_inputs_device_alone():
    # A tensor made on the host and copied to the GPU in each layer's mask
    # waits for the GPU's queued work, every layer of every step.
    from torch.utils._python_dispatch import TorchDispatchMode

    mixed = []

    class Devices(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            found = {
                a.device.type
                for a in (*args, *(kwargs or {}).values())
                if isinstance(a, torch.Tensor)
            }
            if len(found) > 1:
                mixed.append(str(func))
            return func(*args, **(kwargs or {}))

    group = torch.ones(4, 4, dtype=torch.bool, device="meta")
    attention_mask = torch.ones(4, 6, device="meta")
    with Devices():
        out = ga.group_mask(group, attention_mask, torch.bfloat16)
    assert out.device.type == "meta"
    assert mixed == []
