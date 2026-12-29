"""Attention biases with a value per layer and attention head."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import (  # noqa: E402
    ragged_inputs,
    tiny_model,
    toy_block,
    two_block_rows,
)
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
        "layer": (layers,),
        "layer and head": (layers, heads),
    }


def test_a_bias_is_one_zero_fp32_value_a_layer_and_head():
    model = tiny_model().to(torch.bfloat16)
    series_bias.attach(model)
    params = dict(_module(model).named_parameters())
    assert set(params) == set(series_bias.PAIRS)
    for p in params.values():
        assert p.shape == (model.config.num_layers, model.config.num_heads)
        assert p.dtype == torch.float32
        assert not p.any()


def test_equal_heads_forecast_as_one_value_per_layer():
    layer, both = tiny_model(), tiny_model()
    series_bias.attach(layer, shape=(layer.config.num_layers,))
    _set(layer)
    series_bias.attach(both)
    with torch.no_grad():
        for name in series_bias.PAIRS:
            p = getattr(_module(both), name)
            p.copy_(getattr(_module(layer), name)[:, None].expand_as(p))
    block = toy_block()
    want = predict(layer, block, toy_rows())
    assert torch.allclose(predict(both, block, toy_rows()), want, atol=1e-5)


@pytest.mark.parametrize("recompute", [None, 1])
def test_each_layer_and_head_trains_its_own_value(recompute):
    model = tiny_model()
    series_bias.attach(model)
    group_attention.install(model, recompute)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    for name in series_bias.PAIRS:
        grad = getattr(_module(model), name).grad
        assert grad.shape == (model.config.num_layers, model.config.num_heads)
        # Each reads the rows its own way, so no two gradients agree.
        assert len(grad.flatten().unique()) == grad.numel(), name


def test_a_first_step_moves_each_value_by_the_bias_rate():
    # Adam scales a step by the gradient's own size, so every value
    # moves at `bias_lr`, as the settings state.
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
        torch.testing.assert_close(
            m, torch.full_like(m, 1e-3), rtol=1e-2, atol=0
        )


@pytest.mark.parametrize("per_head", [False, True])
def test_a_run_trains_one_value_a_layer_unless_it_asks_per_head(per_head):
    model = tiny_model()
    stream.attach_attention(model, True, per_head=per_head)
    layers, heads = model.config.num_layers, model.config.num_heads
    want = (layers, heads) if per_head else (layers,)
    assert series_bias.model_shape(model) == want


def test_the_settings_state_one_bias_a_layer():
    got = stream.bias_settings(True, 1e-3)
    assert got["series_bias"]["per"] == (
        "encoder layer, read by every attention head, added to the group mask"
    )


def test_the_settings_state_a_bias_per_layer_and_head():
    got = stream.bias_settings(True, 1e-3, per_head=True)
    assert got["series_bias"]["per"] == (
        "encoder layer and attention head, added to the group mask"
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


@pytest.mark.parametrize("layout", ["layer", "layer and head"])
@pytest.mark.parametrize("layers", [2, 4])
def test_a_saved_bias_loads_with_the_layout_it_holds(tmp_path, layout, layers):
    # At 4 there are as many layers as heads.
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


@pytest.mark.parametrize(
    "shape", [(1, 4), (3, 4), (2, 1), (4, 2), (1,), (2, 4, 1)]
)
def test_a_bias_of_no_known_layout_is_refused(shape):
    model = tiny_model()
    assert shape not in _layouts(model).values()
    with pytest.raises(ValueError, match="shape"):
        series_bias.attach(model, shape=shape)


def test_the_trainer_attaches_a_bias_per_layer_and_head():
    model = tiny_model()
    stream.attach_attention(model, True)
    config = model.config
    assert series_bias.model_shape(model) == (
        config.num_layers,
        config.num_heads,
    )


@pytest.mark.parametrize("layers", [2, 4])
def test_a_run_never_continues_another_layout(tmp_path, layers):
    from peft import get_peft_model_state_dict

    from nowcastfoundation.finetune import adapter

    old = _saved(tmp_path / "ad", "layer", layers)
    fresh = adapter.lora_model(tiny_model(num_layers=layers), bias=True)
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
