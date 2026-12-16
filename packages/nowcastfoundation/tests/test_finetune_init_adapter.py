"""The trainer's input scaling and a start from a saved adapter."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import tiny_model  # noqa: E402
from peft import get_peft_model  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter, stream  # noqa: E402


def lora(seed=0):
    model = tiny_model(seed)
    series_bias.attach(model)
    return get_peft_model(model, adapter.lora_config(True))


def trained(model):
    for p in model.parameters():
        if p.requires_grad:
            with torch.no_grad():
                p.add_(torch.randn_like(p))
    return model


def test_a_start_from_a_saved_adapter_loads_every_weight(tmp_path):
    saved = trained(lora())
    saved.save_pretrained(tmp_path / "ckpt")
    fresh = lora()
    stream.start_from(fresh, tmp_path / "ckpt")
    want = dict(saved.named_parameters())
    for name, p in fresh.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, want[name]), name


def test_a_start_needs_the_saved_adapter_s_bias_pairs(tmp_path):
    lora().save_pretrained(tmp_path / "ckpt")
    model = tiny_model()
    series_bias.attach(model, ("up", "down"))
    model = get_peft_model(model, adapter.lora_config(True))
    with pytest.raises(ValueError, match="pairs"):
        stream.start_from(model, tmp_path / "ckpt")


def test_the_start_enters_the_settings_with_its_hash(tmp_path):
    assert stream.init_settings(None) == {}
    segment = tmp_path / "n8000"
    lora().save_pretrained(segment / "finetuned-ckpt")
    (segment / "settings.json").write_text(json.dumps({"hash": "abc"}))
    got = stream.init_settings(segment / "finetuned-ckpt")["init_adapter"]
    assert got["settings_hash"] == "abc"
    assert len(got["adapter_sha256"]) == 64


def test_the_trainer_scales_by_place_unless_asked():
    parser = stream.build_parser()
    need = ["out", "train", "--validation-seeds", "1", "2"]
    args = parser.parse_args(need)
    assert args.scale == "place"
    assert args.init_adapter is None
    assert parser.parse_args([*need, "--scale", "row"]).scale == "row"
