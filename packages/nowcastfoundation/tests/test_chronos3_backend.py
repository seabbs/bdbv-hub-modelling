"""The Chronos-3 backend: weights, inference options and loading."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos3_toy import tiny_model  # noqa: E402

from nowcastfoundation import forecaster  # noqa: E402
from nowcastfoundation.backends import chronos3 as b3  # noqa: E402
from nowcastfoundation.backends.chronos2 import _predict  # noqa: E402


def test_the_options_are_upstream_s_but_for_the_groups():
    """Upstream's defaults, but each block of a pass is its own group."""
    import inspect

    from chronos import Chronos3Pipeline

    upstream = {
        name: p.default
        for name, p in inspect.signature(
            Chronos3Pipeline.predict
        ).parameters.items()
        if name in b3.InferenceOptions.__dataclass_fields__
    }
    options = b3.InferenceOptions().kwargs()
    assert set(options) == set(upstream)
    assert {k for k in options if options[k] != upstream[k]} == {
        "cross_learning"
    }
    assert options["cross_learning"] is False


def test_the_pipeline_forecasts_at_upstream_s_precision(monkeypatch):
    """Our autocast around `_predict` does not reach Chronos-3's pass."""
    from chronos import Chronos3Pipeline

    seen = {}

    def predict(self, inputs, **kwargs):  # noqa: ARG001
        seen["autocast"] = torch.is_autocast_enabled("cpu")
        return [torch.zeros(1, len(self.quantiles), 4)]

    monkeypatch.setattr(Chronos3Pipeline, "predict", predict)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _pipeline().predict_quantiles(
            [np.ones(32)], prediction_length=4, quantile_levels=[0.5]
        )
    assert seen["autocast"] is False


def test_weights_take_their_sizes_pinned_revision():
    weights = b3.Chronos3Weights("base")
    assert weights.revision == b3.REVISIONS["base"]
    assert weights.model == "amazon/chronos-3-base"
    assert "base" in repr(weights)
    assert weights.revision in repr(weights)
    with pytest.raises(ValueError, match="not one of"):
        b3.Chronos3Weights("huge")


def test_other_options_are_other_weights():
    a = b3.Chronos3Weights("small")
    b = b3.Chronos3Weights(
        "small", options=b3.InferenceOptions(snap_integers=False)
    )
    assert a != b
    assert repr(a) != repr(b)
    assert hash(a) == hash(b3.Chronos3Weights("small"))


def _pipeline():
    cls = b3._pipeline_class()
    return cls(model=tiny_model())


def test_the_pipeline_predicts_with_its_options(monkeypatch):
    from chronos import Chronos3Pipeline

    seen = {}

    def predict(self, inputs, **kwargs):  # noqa: ARG001
        seen.update(kwargs)
        return [torch.zeros(1, len(self.quantiles), 4)]

    monkeypatch.setattr(Chronos3Pipeline, "predict", predict)
    pipeline = _pipeline()
    pipeline.predict_quantiles(
        [np.ones(32)], prediction_length=4, quantile_levels=[0.5]
    )
    assert seen["cross_learning"] is False
    assert seen["snap_integers"] is True
    pipeline.predict_quantiles(
        [np.ones(32)],
        prediction_length=4,
        quantile_levels=[0.5],
        snap_integers=False,
    )
    assert seen["snap_integers"] is False


def test_groups_in_one_pass_forecast_as_each_alone(monkeypatch):
    """Each group attends within itself, so packing passes changes nothing."""
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PRECISION", "fp32")
    rng = np.random.default_rng(0)
    groups = [
        {"target": rng.poisson(lam, (2, 64)).astype(float)}
        for lam in (3.0, 40.0, 400.0)
    ]
    pipeline = _pipeline()
    levels = np.array([0.1, 0.5, 0.9])
    together = _predict(pipeline, groups, 16, levels)
    for g, q in zip(groups, together, strict=True):
        alone = _predict(pipeline, [g], 16, levels)[0]
        torch.testing.assert_close(q, alone, rtol=1e-5, atol=1e-4)


@pytest.fixture
def loads(monkeypatch):
    """Record what `backends.chronos3.load` is given, loading nothing."""
    loaded = []
    monkeypatch.setattr(
        b3,
        "load",
        lambda weights, device=None: loaded.append(weights) or "c3",  # noqa: ARG005
    )
    forecaster._chronos.cache_clear()
    yield loaded
    forecaster._chronos.cache_clear()


def test_the_forecaster_loads_chronos3_weights_with_their_backend(loads):
    weights = b3.Chronos3Weights("tiny")
    assert forecaster._chronos(weights) == "c3"
    assert loads == [weights]
    assert not hasattr(b3, "dispatch")


def test_a_checkpoint_loads_with_the_backend_it_trained(
    tmp_path, monkeypatch, loads
):
    segment = tmp_path / "n100"
    adapter = segment / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    (segment / "settings.json").write_text(
        json.dumps({"hash": "abc", "backend": "chronos3-mini"})
    )
    monkeypatch.setattr(forecaster, "finetuned_adapter", lambda _: adapter)
    checkpoint = forecaster.Checkpoint("abc", ())
    assert forecaster._chronos(checkpoint) == "c3"
    assert loads == [b3.Chronos3Weights("mini", adapter=str(adapter))]


@pytest.mark.parametrize(
    ("settings", "backend"),
    [({}, "chronos2"), ({"backend": "chronos3-base"}, "chronos3-base")],
)
def test_a_checkpoint_s_backend_is_in_its_settings(tmp_path, settings, backend):
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    assert forecaster.adapter_backend(tmp_path) == backend


def test_zero_shot_chronos3_base_is_registered():
    from nowcastutils.base import get_model

    model = get_model("foundation_zeroshot_chronos3_base")
    assert model.checkpoint == b3.Chronos3Weights("base")


def test_the_compared_checkpoints_are_registered(monkeypatch):
    from nowcastutils.base import get_model

    asked = []

    def resolve(spec):
        asked.append(spec)
        return forecaster.Checkpoint(spec, ())

    resolve.cache_clear = lambda: None
    monkeypatch.setattr(forecaster, "resolve_checkpoint", resolve)
    pinned = forecaster.compared_checkpoints()
    assert pinned["foundation_chronos2"] == "checkpoint-finetuned"
    assert pinned["foundation_chronos3_mini"] == "checkpoint-chronos3mini"
    assert pinned["foundation_chronos3_tiny"] == "checkpoint-chronos3tiny"
    for name, spec in pinned.items():
        assert get_model(name).checkpoint.hash == spec
    assert asked == list(pinned.values())


def test_frame_features_from_the_cpu_are_the_features(monkeypatch):
    from chronos.chronos3 import text_layers

    original = text_layers.context_scale_features
    monkeypatch.setattr(text_layers, "context_scale_features", original)
    b3.frame_features_on_cpu()
    b3.frame_features_on_cpu()
    patched = text_layers.context_scale_features
    assert patched is not original
    gen = torch.Generator().manual_seed(0)
    context = torch.rand(5, 70, generator=gen) * 50
    context[1, :30] = torch.nan
    scale = torch.rand(5, 1, generator=gen) + 0.5
    assert torch.equal(patched(context, scale), original(context, scale))


def test_chronos2_forecasts_as_it_did(tmp_path, monkeypatch):
    # A checkpoint trained before the backend was a setting loads onto
    # Chronos-2, a pass is sized as it was, and every model registered
    # before is registered still.
    from nowcastfoundation import memory
    from nowcastfoundation.backends import chronos2
    from nowcastutils.base import list_models

    (tmp_path / "settings.json").write_text(json.dumps({"hash": "abc"}))
    assert forecaster.adapter_backend(tmp_path) == b3.CHRONOS2
    monkeypatch.setattr(chronos2, "device_memory", lambda: (2**34, 2**35))
    monkeypatch.setattr(chronos2, "inference_precision", lambda _: "bf16")
    monkeypatch.delenv("CHRONOS_BATCH", raising=False)
    assert chronos2.pass_budget("cuda") == chronos2.pass_budget(
        "cuda", "chronos2"
    )
    card = 48 * 2**30
    assert memory.forecast_budget(card, card) == memory.forecast_budget(
        card, card, backend="chronos2"
    )
    before = {
        "foundation",
        "foundation_baselinenowcast",
        "foundation_complete",
        "foundation_zeroshot",
        "foundation_zeroshot_baselinenowcast",
        "foundation_zeroshot_complete",
    }
    assert before <= {s.name for s in list_models()}


@pytest.mark.parametrize(
    ("settings", "upsampling"),
    [({"context_upsampling": False}, False), ({}, True)],
)
def test_a_checkpoint_forecasts_with_the_upsampling_it_trained_with(
    tmp_path, settings, upsampling
):
    (tmp_path / "settings.json").write_text(
        json.dumps({"backend": "chronos3-base", **settings})
    )
    adapter = tmp_path / "finetuned-ckpt"
    adapter.mkdir()
    weights = b3.weights_of("chronos3-base", str(adapter))
    assert weights.options.context_upsampling is upsampling
    # Zero-shot keeps upstream's default.
    assert b3.Chronos3Weights("base").options.context_upsampling
