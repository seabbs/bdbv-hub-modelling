"""Attention biases with a value per attention head, shared by every layer."""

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


def _module(model):
    return getattr(model, series_bias.BIAS_MODULE)


def _shared(model):
    return (1, model.config.num_heads)


def test_the_trainer_attaches_one_value_a_head_for_every_layer():
    model = tiny_model()
    stream.attach_attention(model, True, shared_layers=True)
    assert series_bias.model_shape(model) == _shared(model)
    for name in series_bias.PAIRS:
        p = getattr(_module(model), name)
        assert p.shape == _shared(model)
        assert p.dtype == torch.float32
        assert not p.any()


def test_every_layer_reads_the_same_values():
    shared, each = tiny_model(num_layers=3), tiny_model(num_layers=3)
    series_bias.attach(shared, shape=_shared(shared))
    series_bias.attach(each)
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name in series_bias.PAIRS:
            p = getattr(_module(shared), name)
            p.copy_(torch.randn(p.shape, generator=gen))
            q = getattr(_module(each), name)
            q.copy_(p.expand_as(q))
    block = toy_block()
    want = predict(each, block, toy_rows())
    assert torch.allclose(predict(shared, block, toy_rows()), want, atol=1e-5)


@pytest.mark.parametrize("recompute", [None, 1])
def test_each_head_trains_one_value_from_every_layer(recompute):
    model = tiny_model()
    series_bias.attach(model, shape=_shared(model))
    group_attention.install(model, recompute)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    for name in series_bias.PAIRS:
        grad = getattr(_module(model), name).grad
        assert grad.shape == _shared(model)
        assert grad.abs().min() > 0, name


def test_the_settings_state_a_bias_per_head_shared_by_layers():
    got = stream.bias_settings(True, 1e-3, shared_layers=True)
    assert got["series_bias"]["per"] == (
        "attention head, shared by every encoder layer, added to the group "
        "mask"
    )
    # A run per layer and head states what it always has, so it keeps its
    # hash.
    assert stream.bias_settings(True, 1e-3) == stream.bias_settings(
        True, 1e-3, shared_layers=False
    )


def _args(*extra: str):
    base = ["sims", "out", "--validation-seeds", "1", "2", "--series-bias"]
    return stream.build_parser().parse_args([*base, *extra])


def test_the_trainer_takes_shared_layers_as_an_option():
    assert not _args().bias_shared_layers
    assert _args("--bias-shared-layers").bias_shared_layers


def test_a_saved_shared_bias_loads_shared(tmp_path):
    from peft import get_peft_model

    from nowcastfoundation.finetune import adapter

    model = tiny_model()
    series_bias.attach(model, shape=_shared(model))
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name in series_bias.PAIRS:
            p = getattr(_module(model), name)
            p.copy_(torch.randn(p.shape, generator=gen))
    saved = get_peft_model(model, adapter.lora_config(True)).eval()
    saved.save_pretrained(tmp_path / "ad")
    assert series_bias.adapter_shape(tmp_path / "ad") == _shared(model)
    loaded = series_bias.load_adapter(tiny_model(), tmp_path / "ad")
    block = toy_block()
    want = predict(saved, block, toy_rows())
    assert torch.allclose(predict(loaded, block, toy_rows()), want, atol=1e-5)
