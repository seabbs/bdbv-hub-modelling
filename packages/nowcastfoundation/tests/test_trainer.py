"""The trainer fine-tunes the model, its biases and, if asked, its head."""

import contextlib
import copy
import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

import chronos_toy  # noqa: E402
from chronos_toy import N_PLACES, T, toy_block  # noqa: E402

from nowcastfoundation import group_attention as ga  # noqa: E402
from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.backends import chronos3 as b3  # noqa: E402
from nowcastfoundation.finetune import adapter  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(fs.ft, "CONTEXT", T)


def blocks(n: int = 4) -> list[dict]:
    return [
        {**toy_block(i), "places": tuple(f"P{p}" for p in range(N_PLACES))}
        for i in range(n)
    ]


def test_a_run_records_its_size_and_revision():
    assert adapter.model_settings("base") == {
        "chronos_model": b3.MODELS["base"],
        "chronos_revision": b3.REVISIONS["base"],
        "size": "base",
        "context_upsampling": False,
        "groups": "one per block",
    }
    assert adapter.model_settings("base", upsampling=True)["context_upsampling"]


def test_the_parser_takes_a_size():
    parser = fs.build_parser()
    base = ["sims", "out", "--train-seeds", "1", "2"]
    base += ["--validation-seeds", "3", "4"]
    assert parser.parse_args(base).size == "base"
    assert parser.parse_args([*base, "--size", "mini"]).size == "mini"
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--size", "huge"])


def test_the_batch_keys_are_the_model_s():
    from chronos.chronos3.model import Chronos3Model

    keys = set(inspect.signature(Chronos3Model.forward).parameters)
    assert set(adapter.accepted_inputs()) == keys


def test_a_model_takes_its_attention_bias_and_adapter():
    model = chronos_toy.tiny_model()
    fs.attach_attention(model, True)
    assert ga.installed(model)
    assert series_bias.has_bias(model)
    config = adapter.lora_config(True)
    assert config.target_modules == adapter.LORA_TARGETS
    assert config.modules_to_save == [series_bias.BIAS_MODULE]


@pytest.mark.usefixtures("short")
def test_the_validation_parts_sum_to_the_loss():
    model = chronos_toy.tiny_model()
    fs.attach_attention(model, False)
    val = blocks()
    parts = fs.validation_parts(model, val, batch_size=7)
    assert parts["loss"] == pytest.approx(
        fs.validation_loss(model, val, batch_size=7), rel=1e-6
    )
    assert parts["nowcast"] + parts["forecast"] == pytest.approx(
        parts["loss"], rel=1e-5
    )
    assert parts["nowcast"] > 0
    assert parts["forecast"] > 0


@pytest.mark.usefixtures("short")
def test_every_block_recomputed_gives_the_same_gradients():
    base = chronos_toy.tiny_model()
    fs.attach_attention(base, False)
    model = copy.deepcopy(base)
    inputs = chronos_toy.ragged_inputs()
    for m, recompute in ((base, False), (model, True)):
        m.train()
        with (
            fs.recompute_every_block()
            if recompute
            else contextlib.nullcontext()
        ):
            m(**inputs).loss.backward()
    for (name, want), (_, got) in zip(
        base.named_parameters(), model.named_parameters(), strict=True
    ):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad, msg=name)
    assert ga.RECOMPUTING["all"] is False


def test_the_head_trains_only_when_asked(monkeypatch):
    from chronos_toy import ragged_inputs, tiny_model

    assert adapter.model_settings("base").get("aggregation_head") is None
    assert (
        adapter.model_settings("base", head=True)["aggregation_head"]
        == "trained"
    )
    frozen = adapter.lora_model(tiny_model(aggregation=True), bias=False)
    trained = adapter.lora_model(
        tiny_model(aggregation=True), bias=False, head=True
    )

    def head_grads(model, on):
        monkeypatch.setattr(fs, "HEAD_LOSS", on)
        model.train()
        model.zero_grad()
        accepted = inspect.signature(model.base_model.model.forward).parameters
        fs.forward(model, ragged_inputs(), accepted).loss.backward()
        return [
            p.grad
            for n, p in model.named_parameters()
            if "aggregation_head" in n and p.requires_grad
        ]

    assert head_grads(frozen, False) == []
    grads = head_grads(trained, True)
    assert grads
    assert any(g is not None and bool(g.abs().sum() > 0) for g in grads)


def test_a_trained_head_loads_with_its_adapter(tmp_path):
    from chronos_toy import tiny_model

    trained = adapter.lora_model(
        tiny_model(aggregation=True), bias=False, head=True
    )
    with torch.no_grad():
        for n, p in trained.named_parameters():
            if "aggregation_head" in n and p.requires_grad:
                p.add_(0.5)
    trained.save_pretrained(tmp_path)
    want = {
        n.split("modules_to_save.default.")[-1]: p.detach().clone()
        for n, p in trained.named_parameters()
        if "aggregation_head" in n and p.requires_grad
    }
    loaded = series_bias.load_adapter(tiny_model(aggregation=True), tmp_path)
    got = dict(loaded.aggregation_head.named_parameters())
    for name, value in want.items():
        key = name.split("aggregation_head.")[-1]
        torch.testing.assert_close(got[key], value)
