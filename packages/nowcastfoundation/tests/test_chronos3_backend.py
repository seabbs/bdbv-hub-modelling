"""The Chronos-3 backend: weights, inference options and loading."""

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


def test_dispatch_loads_chronos3_weights_and_leaves_chronos2(monkeypatch):
    calls = []
    monkeypatch.setattr(
        forecaster, "_chronos", lambda checkpoint=None: calls.append(checkpoint)
    )
    monkeypatch.setattr(b3, "load", lambda weights: ("chronos3", weights))
    b3.dispatch()
    b3.dispatch()
    weights = b3.Chronos3Weights("tiny")
    assert forecaster._chronos(weights) == ("chronos3", weights)
    forecaster._chronos(None)
    assert calls == [None]


def test_the_forecaster_is_unchanged_for_chronos2():
    """The forecaster's code names no Chronos-3: its keys stay as they were."""
    from nowcastutils import codekey

    found = codekey.parts(
        ["nowcastfoundation.forecaster:FoundationModel"], registries=False
    )
    assert not [k for k in found if "chronos3" in k]


def test_registered_models_build_chronos3_weights(monkeypatch):
    from nowcastutils.base import get_model

    monkeypatch.setattr(b3, "dispatch", lambda: None)
    (name,) = b3.register_models(("mini",))
    assert name == "foundation_zeroshot_chronos3_mini"
    model = get_model(name)
    assert model.checkpoint == b3.Chronos3Weights("mini")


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
