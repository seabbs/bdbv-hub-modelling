"""The trainer fine-tunes Chronos-3 as it fine-tunes Chronos-2."""

import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

import chronos3_toy  # noqa: E402
from chronos_toy import N_PLACES, T, toy_block  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.backends import chronos3 as b3  # noqa: E402
from nowcastfoundation.chronos3 import group_attention as ga3  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


@pytest.fixture
def chronos3(monkeypatch):
    monkeypatch.setattr(fs, "BACKEND", "chronos3-tiny")
    monkeypatch.setattr(fs.ft, "CONTEXT", T)


def blocks(n: int = 4) -> list[dict]:
    return [
        {**toy_block(i), "places": tuple(f"P{p}" for p in range(N_PLACES))}
        for i in range(n)
    ]


def test_chronos2_adds_nothing_to_the_settings():
    assert fs.BACKEND == "chronos2"
    assert fs.backend_settings("chronos2") == {}


def test_a_chronos3_run_records_its_backend_and_revision():
    assert fs.backend_settings("chronos3-base") == {
        "backend": "chronos3-base",
        "chronos_revision": b3.REVISIONS["base"],
        "context_upsampling": False,
        "groups": "one per place: its count row and its lag rows",
    }
    assert fs.backend_pairs("chronos3-base") == ("up", "down")
    assert fs.backend_pairs("chronos2") == series_bias.PAIRS
    assert fs.backend_settings("chronos3-base", upsampling=True)[
        "context_upsampling"
    ]
    with pytest.raises(ValueError, match="Chronos-3"):
        fs.backend_settings("chronos2", upsampling=True)


def test_the_parser_takes_a_backend():
    parser = fs.build_parser()
    base = ["sims", "out", "--train-seeds", "1", "2"]
    base += ["--validation-seeds", "3", "4"]
    assert parser.parse_args(base).backend == "chronos2"
    args = parser.parse_args([*base, "--backend", "chronos3-mini"])
    assert args.backend == "chronos3-mini"
    with pytest.raises(SystemExit):
        parser.parse_args([*base, "--backend", "chronos9"])


def test_the_batch_keys_are_the_backend_s(monkeypatch):
    from chronos.chronos2.model import Chronos2Model
    from chronos.chronos3.model import Chronos3Model

    def keys(cls):
        return set(inspect.signature(cls.forward).parameters)

    assert set(fs.forward_inputs()) == keys(Chronos2Model)
    monkeypatch.setattr(fs, "BACKEND", "chronos3-tiny")
    assert set(fs.forward_inputs()) == keys(Chronos3Model)


def test_a_chronos3_model_takes_its_attention_bias_and_adapter():
    model = chronos3_toy.tiny_model()
    fs.attach_attention(model, True, backend="chronos3-tiny")
    assert ga3.installed(model) is not None
    assert series_bias.has_bias(model)
    config = fs.backend_lora_config(True, "chronos3-tiny")
    assert config.target_modules == b3_lora_targets()
    assert config.modules_to_save == [series_bias.BIAS_MODULE]


def b3_lora_targets():
    from nowcastfoundation.chronos3 import finetune

    return finetune.LORA_TARGETS


@pytest.mark.usefixtures("chronos3")
def test_chronos3_s_validation_parts_sum_to_its_loss():
    model = chronos3_toy.tiny_model()
    fs.attach_attention(model, False, backend="chronos3-tiny")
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


@pytest.mark.usefixtures("chronos3")
def test_every_block_recomputed_gives_chronos3_the_same_gradients():
    import copy

    base = chronos3_toy.tiny_model()
    fs.attach_attention(base, False, backend="chronos3-tiny")
    model = copy.deepcopy(base)
    inputs = chronos3_toy.ragged_inputs()
    for m, recompute in ((base, False), (model, True)):
        m.train()
        with fs.recompute_every_block() if recompute else _nothing():
            m(**inputs).loss.backward()
    for (name, want), (_, got) in zip(
        base.named_parameters(), model.named_parameters(), strict=True
    ):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad, msg=name)
    assert ga3.RECOMPUTING["all"] is False


def _nothing():
    import contextlib

    return contextlib.nullcontext()


def test_chronos2_trains_as_it_did():
    """The default backend fine-tunes Chronos-2 as the trainer always did.

    Its model, group attention, bias, adapter and loss split, with nothing
    added to the settings, so Chronos-2's checkpoints keep their hashes.
    """
    from chronos.chronos2.model import Chronos2Model
    from chronos_toy import batch_of
    from chronos_toy import tiny_model as tiny2

    from nowcastfoundation import group_attention

    assert fs.BACKEND == "chronos2"
    assert fs.backend_settings(fs.BACKEND) == {}
    assert fs.model_class() is Chronos2Model
    assert fs.backend_lora_config(True, "chronos2") == fs.lora_config(True)
    assert isinstance(fs.loss_split(), fs._LossSplit)
    card = 48 * 2**30
    assert fs.ft.auto_block_limit(card, 6000) == fs.ft.auto_block_limit(
        card, 6000, backend="chronos2"
    )
    ported, before = tiny2(), tiny2()
    fs.attach_attention(ported, True)
    group_attention.install(before)
    series_bias.attach(before, series_bias.PAIRS)
    batch = batch_of(toy_block())
    for model in (ported, before):
        model.train()
        fs.forward(model, batch, fs.forward_inputs()).loss.backward()
    for (name, want), (_, got) in zip(
        before.named_parameters(), ported.named_parameters(), strict=True
    ):
        if want.grad is not None:
            torch.testing.assert_close(got.grad, want.grad, msg=name)


def test_the_head_trains_only_when_asked(monkeypatch):
    from chronos3_toy import ragged_inputs, tiny_model

    from nowcastfoundation.chronos3 import finetune as ft3

    assert fs.backend_settings("chronos3-base").get("aggregation_head") is None
    assert (
        fs.backend_settings("chronos3-base", head=True)["aggregation_head"]
        == "trained"
    )
    with pytest.raises(ValueError, match="Chronos-3"):
        fs.backend_settings("chronos2", head=True)
    frozen = ft3.lora_model(tiny_model(aggregation=True), bias=False)
    trained = ft3.lora_model(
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
    from chronos3_toy import tiny_model

    from nowcastfoundation.chronos3 import finetune as ft3
    from nowcastfoundation.chronos3 import series_bias as bias3

    trained = ft3.lora_model(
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
    loaded = bias3.load_adapter(tiny_model(aggregation=True), tmp_path)
    got = dict(loaded.aggregation_head.named_parameters())
    for name, value in want.items():
        key = name.split("aggregation_head.")[-1]
        torch.testing.assert_close(got[key], value)
