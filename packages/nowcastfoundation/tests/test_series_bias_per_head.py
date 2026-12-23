"""Attention biases with a value per attention head."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import (  # noqa: E402
    PER,
    ragged_inputs,
    tiny_model,
    toy_block,
    two_block_rows,
)
from test_group_attention import _masks  # noqa: E402
from test_series_bias import predict, toy_rows  # noqa: E402

from nowcastfoundation import group_attention, series_bias  # noqa: E402
from nowcastfoundation.finetune import stream  # noqa: E402


def _set(model, seed=3):
    """Set each pair's bias to random values, whatever its shape."""
    gen = torch.Generator().manual_seed(seed)
    module = getattr(model, series_bias.BIAS_MODULE)
    with torch.no_grad():
        for name in module.pairs:
            p = getattr(module, name)
            p.copy_(torch.randn(p.shape, generator=gen))


def _module(model):
    return getattr(model, series_bias.BIAS_MODULE)


def _layouts(model):
    """The shapes a saved bias may have, by what they are."""
    layers, heads = model.config.num_layers, model.config.num_heads
    return {
        "head": (1, heads),
        "layer": (layers,),
        "layer and head": (layers, heads),
    }


def test_a_bias_is_one_zero_fp32_value_a_head():
    model = tiny_model().to(torch.bfloat16)
    series_bias.attach(model)
    params = dict(_module(model).named_parameters())
    assert set(params) == set(series_bias.PAIRS)
    for p in params.values():
        assert p.shape == (1, model.config.num_heads)
        assert p.dtype == torch.float32
        assert not p.any()


def test_every_layer_gives_each_head_its_own_bias(monkeypatch):
    model = tiny_model()
    series_bias.attach(model)
    _set(model)
    seen = _masks(monkeypatch)
    rows = two_block_rows()
    with torch.no_grad(), series_bias.assigned(model, rows):
        model(**ragged_inputs())
    place, parent, _ = (torch.as_tensor(r) for r in rows)
    pairs = series_bias.pair_masks(place, parent, series_bias.PAIRS)
    block = torch.arange(len(place)) // PER
    same = block[:, None] == block[None, :]
    heads = model.config.num_heads
    assert len(seen) == model.config.num_layers
    for mask in seen:
        assert mask.shape[1] == heads
        for head in range(heads):
            at = mask[-1, head]
            for kind in series_bias.PAIRS:
                want = getattr(_module(model), kind)[0, head]
                assert torch.allclose(at[pairs[kind]], want)
            rest = same & ~(pairs["delays"] | pairs["up"] | pairs["down"])
            assert (at[rest] == 0).all()


def _spread(shape):
    """A model whose bias of `shape` holds the per-head model's values."""
    model, wide = tiny_model(), tiny_model()
    series_bias.attach(model)
    _set(model)
    series_bias.attach(wide, shape=shape)
    with torch.no_grad():
        for name in series_bias.PAIRS:
            value = getattr(_module(model), name)
            getattr(_module(wide), name).copy_(value.expand(shape))
    return model, wide


def test_every_layer_at_the_same_values_forecasts_the_same():
    model, wide = _spread(_layouts(tiny_model())["layer and head"])
    block = toy_block()
    assert torch.equal(
        predict(model, block, toy_rows()), predict(wide, block, toy_rows())
    )


@pytest.mark.parametrize("recompute", [None, 1])
def test_a_bias_s_gradient_sums_the_layers(recompute):
    # Each layer reads the one parameter, so it takes every layer's
    # gradient once, blocks recomputed in backward or not.
    model, wide = _spread(_layouts(tiny_model())["layer and head"])
    for m in (model, wide):
        group_attention.install(m, recompute)
        m.train()
        with series_bias.assigned(m, two_block_rows()):
            m(**ragged_inputs()).loss.backward()
    for name in series_bias.PAIRS:
        one = getattr(_module(model), name).grad
        each = getattr(_module(wide), name).grad
        assert one.shape == (1, model.config.num_heads)
        torch.testing.assert_close(one, each.sum(0, keepdim=True))
        # Heads read different rows, so their gradients differ.
        assert not torch.allclose(one[0, 0], one[0, 1]), name


def test_a_first_step_moves_each_value_by_the_bias_rate():
    # Adam scales a step by the gradient's own size, so a value read by
    # every layer moves at `bias_lr`, as the settings state.
    model = stream.adapter.lora_model(tiny_model(), bias=True).train()
    opt = stream.make_optimiser(model, 1e-5, 1e-3)
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    opt.step()
    moved = [
        p.detach().abs()
        for n, p in model.named_parameters()
        if series_bias.BIAS_MODULE in n and p.requires_grad
    ]
    assert len(moved) == len(series_bias.PAIRS)
    for m in moved:
        torch.testing.assert_close(m, torch.full_like(m, 1e-3), rtol=1e-2)


def test_the_settings_state_a_bias_per_head():
    got = stream.bias_settings(True, 1e-3)
    assert got["series_bias"]["per"] == (
        "attention head, the same in every encoder layer, added to the "
        "group mask"
    )


def _saved(folder, layout, layers=2):
    """Save an adapter with random biases of a layout (`_layouts`)."""
    from peft import get_peft_model

    from nowcastfoundation.finetune import adapter

    model = tiny_model(num_layers=layers)
    series_bias.attach(model, shape=_layouts(model)[layout])
    _set(model)
    peft_model = get_peft_model(model, adapter.lora_config(True)).eval()
    peft_model.save_pretrained(folder)
    return peft_model


@pytest.mark.parametrize("layout", ["head", "layer", "layer and head"])
@pytest.mark.parametrize("layers", [2, 4])
def test_a_saved_bias_loads_with_the_layout_it_holds(tmp_path, layout, layers):
    # At 4 there are as many layers as heads, so only the number of
    # dimensions tells a value per layer from one per head.
    model = tiny_model(num_layers=layers)
    saved = _saved(tmp_path / "ad", layout, layers)
    shape = _layouts(model)[layout]
    assert series_bias.adapter_shape(tmp_path / "ad") == shape
    loaded = series_bias.load_adapter(model, tmp_path / "ad")
    for name in series_bias.PAIRS:
        assert getattr(_module(loaded), name).shape == shape
    block = toy_block()
    want = predict(saved, block, toy_rows())
    assert torch.allclose(predict(loaded, block, toy_rows()), want, atol=1e-5)


@pytest.mark.parametrize("shape", [(3, 4), (2, 1), (4, 2), (1,), (2, 4, 1)])
def test_a_bias_of_no_known_layout_is_refused(shape):
    model = tiny_model()
    assert shape not in _layouts(model).values()
    with pytest.raises(ValueError, match="shape"):
        series_bias.attach(model, shape=shape)


def test_the_trainer_attaches_a_bias_per_head():
    model = tiny_model()
    stream.attach_attention(model, True)
    assert series_bias.model_shape(model) == (1, model.config.num_heads)


@pytest.mark.parametrize("layout", ["layer", "layer and head"])
def test_a_run_never_continues_another_layout(tmp_path, layout):
    from peft import get_peft_model_state_dict

    from nowcastfoundation.finetune import adapter

    old = _saved(tmp_path / "ad", layout)
    fresh = adapter.lora_model(tiny_model(), bias=True)
    with pytest.raises(ValueError, match="shape"):
        stream.start_from(fresh, tmp_path / "ad")
    torch.save(get_peft_model_state_dict(old), tmp_path / "adapter.pt")
    (tmp_path / "state.json").write_text("{}")
    with pytest.raises(ValueError, match="shape"):
        stream.load_state(tmp_path, fresh, None)


def _one_slice(group, attention_mask, dtype, pairs=None, bias=None):
    """The group mask with each pair's bias one number for every head."""
    low = torch.finfo(dtype).min
    observed = (attention_mask != 0).T[:, None, None, :]
    value = torch.zeros((), dtype=dtype, device=attention_mask.device)
    for i, pair in enumerate((pairs or {}).values()):
        value = value + bias[i].to(dtype) * pair.to(dtype)
    keep = observed & group[None, None]
    return torch.where(keep, value, low).contiguous()


@pytest.mark.parametrize("bias", ["shared", "none"])
def test_a_shared_or_absent_bias_forecasts_bit_for_bit(
    tmp_path, monkeypatch, bias
):
    # Its forecasts and scores made before stay current
    # (nowcastutils/equivalences.toml).
    if bias == "shared":
        _saved(tmp_path / "ad", "layer")
        model = series_bias.load_adapter(tiny_model(), tmp_path / "ad")
    else:
        model = tiny_model()
        group_attention.install(model)
    rows = two_block_rows()
    with torch.no_grad(), series_bias.assigned(model, rows):
        got = model(**ragged_inputs()).quantile_preds
        monkeypatch.setattr(group_attention, "group_mask", _one_slice)
        want = model(**ragged_inputs()).quantile_preds
    assert torch.equal(got, want)
