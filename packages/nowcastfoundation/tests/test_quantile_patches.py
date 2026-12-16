"""A group's quantiles at a horizon are those of its whole output patches,
cut (`forecaster._native`)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

from chronos_toy import tiny_model  # noqa: E402

from nowcastfoundation import forecaster  # noqa: E402
from nowcastfoundation.backends.runtime import _predict  # noqa: E402


@pytest.fixture
def pipeline():
    from chronos.chronos2 import Chronos2Pipeline

    return Chronos2Pipeline(model=tiny_model())


def _ragged(horizon: int, seed: int = 0) -> dict:
    """Two places' counts and a lag each, known a few steps ahead."""
    rng = np.random.default_rng(seed)
    target = rng.poisson(20.0, (2, 40)).astype(float)
    lags = rng.poisson(8.0, (2, 40 + horizon)).astype(float)
    lags[:, 40 + 3 :] = np.nan
    return {
        "target": target,
        "past_covariates": {f"P{i}_lag_0": lags[i, :40] for i in range(2)},
        "future_covariates": {f"P{i}_lag_0": lags[i, 40:] for i in range(2)},
        "places": ["P0", "P1"],
    }


@pytest.mark.parametrize("horizon", [1, 9, 16, 17, 30, 32, 70])
def test_quantiles_at_a_horizon_are_the_whole_patches_cut(pipeline, horizon):
    # The toy predicts four patches at once, so 70 steps also take its
    # long-horizon unrolling.
    group = _ragged(horizon)
    levels = np.asarray(pipeline.quantiles, dtype=float)
    want = _predict(pipeline, [group], horizon, levels)[0].numpy()
    got = forecaster._native(pipeline, [group], horizon)[0]
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


def test_horizons_in_the_same_patches_are_one_entry(monkeypatch, pipeline):
    monkeypatch.delenv(forecaster.QUANTILE_CACHE_ENV, raising=False)
    forecaster.clear_quantiles()
    pipeline.cache_identity = "toy"
    calls = []
    real = forecaster._predict

    def counted(pipe, groups, horizon, levels, report=None):
        calls.append(horizon)
        return real(pipe, groups, horizon, levels, report)

    monkeypatch.setattr(forecaster, "_predict", counted)
    long = _ragged(30)
    # The same block asked for 25 steps ahead: its known-future lags end
    # with the not yet known.
    short = {
        **long,
        "future_covariates": {
            k: v[:25] for k, v in long["future_covariates"].items()
        },
    }
    a = forecaster._native(pipeline, [long], 30)[0]
    b = forecaster._native(pipeline, [short], 25)[0]
    assert calls == [32]
    np.testing.assert_array_equal(a[:, :25], b)
    forecaster.clear_quantiles()
