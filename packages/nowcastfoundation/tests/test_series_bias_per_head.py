"""Attention biases with a value per layer and attention head."""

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


def test_per_head_biases_are_zero_fp32_values_per_layer_and_head():
    model = tiny_model().to(torch.bfloat16)
    series_bias.attach(model)
    module = getattr(model, series_bias.BIAS_MODULE)
    shape = (model.config.num_layers, model.config.num_heads)
    for p in dict(module.named_parameters()).values():
        assert p.shape == shape
        assert p.dtype == torch.float32
        assert not p.any()
    assert series_bias.model_per_head(model)


def test_a_per_layer_bias_is_not_per_head():
    model = tiny_model()
    series_bias.attach(model, per_head=False)
    assert not series_bias.model_per_head(model)


def test_each_head_gets_its_own_bias(monkeypatch):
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
    module = getattr(model, series_bias.BIAS_MODULE)
    heads = model.config.num_heads
    for layer, mask in enumerate(seen):
        assert mask.shape[1] == heads
        for head in range(heads):
            at = mask[-1, head]
            for kind in series_bias.PAIRS:
                want = getattr(module, kind)[layer, head]
                assert torch.allclose(at[pairs[kind]], want)
            rest = same & ~(pairs["delays"] | pairs["up"] | pairs["down"])
            assert (at[rest] == 0).all()


def test_equal_heads_forecast_as_the_per_layer_bias():
    per_layer = tiny_model()
    series_bias.attach(per_layer, per_head=False)
    _set(per_layer)
    per_head = tiny_model()
    series_bias.attach(per_head)
    a = getattr(per_layer, series_bias.BIAS_MODULE)
    b = getattr(per_head, series_bias.BIAS_MODULE)
    with torch.no_grad():
        for name in a.pairs:
            shared = getattr(a, name)[:, None]
            getattr(b, name).copy_(shared.expand_as(getattr(b, name)))
    block = toy_block()
    want = predict(per_layer, block, toy_rows())
    assert torch.allclose(predict(per_head, block, toy_rows()), want, atol=1e-5)


def test_per_head_biases_train_head_by_head():
    model = tiny_model()
    series_bias.attach(model)
    model.train()
    with series_bias.assigned(model, two_block_rows()):
        model(**ragged_inputs()).loss.backward()
    module = getattr(model, series_bias.BIAS_MODULE)
    for name in module.pairs:
        grad = getattr(module, name).grad
        assert grad.shape == (model.config.num_layers, model.config.num_heads)
        # Heads read different rows, so their gradients differ.
        assert not torch.allclose(grad[:, 0], grad[:, 1]), name


def test_a_per_head_adapter_loads_per_head(tmp_path):
    from chronos_toy import batch_of
    from peft import LoraConfig, get_peft_model
    from test_series_bias import FORWARD_KEYS

    model = tiny_model()
    series_bias.attach(model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["self_attention.q"],
            modules_to_save=[series_bias.BIAS_MODULE],
        ),
    )
    params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.1)
    batch = batch_of(toy_block())
    for _ in range(3):
        with series_bias.assigned(peft_model, toy_rows()):
            loss = peft_model(
                **{k: batch[k] for k in FORWARD_KEYS},
                num_output_patches=batch["num_output_patches"],
                future_target=batch["future_target"],
            ).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    peft_model.eval().save_pretrained(tmp_path / "ad")
    assert series_bias.adapter_per_head(tmp_path / "ad")
    loaded = series_bias.load_adapter(tiny_model(), tmp_path / "ad")
    assert series_bias.model_per_head(loaded)
    block = toy_block()
    want = predict(peft_model, block, toy_rows())
    assert torch.allclose(predict(loaded, block, toy_rows()), want, atol=1e-5)


def test_the_settings_state_a_per_head_bias():
    got = stream.bias_settings(True, 1e-3)
    assert got["series_bias"]["per"] == (
        "encoder layer and attention head, added to the group mask"
    )


def test_both_trainers_attach_a_bias_per_head():
    model = tiny_model()
    stream.attach_attention(model, True)
    assert series_bias.model_per_head(model)


def _saved(folder, per_head):
    """Save an adapter with random biases of either layout."""
    from nowcastfoundation.finetune import adapter

    model = tiny_model()
    series_bias.attach(model, per_head=per_head)
    _set(model)
    from peft import get_peft_model

    peft_model = get_peft_model(model, adapter.lora_config(True)).eval()
    peft_model.save_pretrained(folder)
    return peft_model


def test_a_shared_adapter_loads_and_forecasts_shared(tmp_path):
    saved = _saved(tmp_path / "ad", per_head=False)
    assert not series_bias.adapter_per_head(tmp_path / "ad")
    loaded = series_bias.load_adapter(tiny_model(), tmp_path / "ad")
    assert not series_bias.model_per_head(loaded)
    block = toy_block()
    want = predict(saved, block, toy_rows())
    assert torch.allclose(predict(loaded, block, toy_rows()), want, atol=1e-5)


def test_a_run_starts_from_a_shared_adapter_as_the_same_model(tmp_path):
    saved = _saved(tmp_path / "ad", per_head=False)
    fresh = stream.adapter.lora_model(tiny_model(), bias=True).eval()
    assert series_bias.model_per_head(fresh)
    stream.start_from(fresh, tmp_path / "ad")
    block = toy_block()
    want = predict(saved, block, toy_rows())
    assert torch.allclose(predict(fresh, block, toy_rows()), want, atol=1e-5)


def test_a_run_never_resumes_a_shared_state(tmp_path):
    from peft import get_peft_model_state_dict

    old = tiny_model()
    series_bias.attach(old, per_head=False)
    from peft import get_peft_model

    from nowcastfoundation.finetune import adapter

    old = get_peft_model(old, adapter.lora_config(True))
    torch.save(get_peft_model_state_dict(old), tmp_path / "adapter.pt")
    (tmp_path / "state.json").write_text("{}")
    fresh = adapter.lora_model(tiny_model(), bias=True)
    with pytest.raises(ValueError, match="shared by the heads"):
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
        _saved(tmp_path / "ad", per_head=False)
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
