"""Chronos-2 and Mantis 2 on Chronos-3's blocks (`backends.chronos2`)."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from nowcastfoundation import forecaster
from nowcastfoundation.backends import chronos2
from nowcastutils.base import ModelUnavailableError

LEVELS = (0.1, 0.5, 0.9)


class Echo:
    """A network whose quantiles are each row's last value and -1, 0, 1."""

    device = "cpu"
    chronos_config = SimpleNamespace(quantiles=list(LEVELS))

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, **inputs):
        self.calls.append(dict(inputs))
        steps = inputs["num_output_patches"] * chronos2.PATCH
        last = inputs["context"][:, -1]
        shift = last.new_tensor([-1.0, 0.0, 1.0])
        preds = (last[:, None] + shift)[:, :, None].expand(-1, -1, steps)
        return SimpleNamespace(quantile_preds=preds)


def _block(places: int = 2, lags: int = 2, weeks: int = 10) -> dict:
    target = np.arange(places * weeks, dtype=float).reshape(places, weeks)
    names = [f"p{v}l{i}" for v in range(places) for i in range(lags)]
    return {
        "target": target,
        "past_covariates": {
            n: np.full(weeks, 100.0 + i) for i, n in enumerate(names)
        },
        "future_covariates": {
            n: np.array([200.0 + i, np.nan]) for i, n in enumerate(names)
        },
    }


def _predict(weights, block, steps=3, levels=LEVELS):
    network = Echo()
    pipeline = chronos2.PlacePipeline(network, weights)
    got, _ = pipeline.predict_quantiles(
        [block], prediction_length=steps, quantile_levels=levels
    )
    return got[0].numpy(), network


def test_a_block_splits_into_each_places_counts_and_lags():
    groups = chronos2.place_groups(_block(), 16)
    assert len(groups) == 2
    context, ahead = groups[1]
    np.testing.assert_array_equal(context[0], np.arange(10, 20))
    np.testing.assert_array_equal(context[1:, 0], [102.0, 103.0])
    assert ahead.shape == (3, 16)
    # The counts are never known ahead; a lag is where it was released.
    assert np.isnan(ahead[0]).all()
    np.testing.assert_array_equal(ahead[1:, 0], [202.0, 203.0])
    assert np.isnan(ahead[1:, 1:]).all()


def test_lags_must_divide_over_the_places():
    block = _block()
    block["past_covariates"].popitem()
    with pytest.raises(ValueError, match="3 lag series for 2 places"):
        chronos2.place_groups(block, 16)


def test_chronos2_forecasts_the_counts_as_they_are():
    pytest.importorskip("torch")
    got, network = _predict(chronos2.CHRONOS2, _block())
    assert got.shape == (2, 3, 3)
    np.testing.assert_allclose(got[1, 0], [18.0, 19.0, 20.0])
    call = network.calls[0]
    assert call["context"].shape == (6, 10)
    np.testing.assert_array_equal(call["group_ids"], [0, 0, 0, 1, 1, 1])


def test_mantis_reads_asinh_counts_and_the_time_of_year():
    pytest.importorskip("torch")
    got, network = _predict(chronos2.MANTIS2, _block())
    context = network.calls[0]["context"].numpy()
    # Each place's three rows and the two for the time of year.
    assert context.shape == (10, 10)
    np.testing.assert_allclose(
        context[5], np.arcsinh(np.arange(10, 20)), rtol=1e-6
    )
    season = chronos2.calendar_rows(0, 26)
    np.testing.assert_allclose(context[8:10], season[:, :10])
    ahead = network.calls[0]["future_covariates"].numpy()
    np.testing.assert_allclose(ahead[8:10], season[:, 10:])
    np.testing.assert_allclose(
        got[1, 0], np.sinh(np.arcsinh(19) + np.array([-1, 0, 1])), rtol=1e-5
    )


def test_mantis_reads_the_time_of_year_from_the_start_week():
    # As the authors' R package counts from `start_iso_week`.
    later = chronos2.calendar_rows(0, 10, start_week=40)
    weeks = np.array([40, 41, 42, 43, 44, 45, 46, 47, 48, 49])
    angle = 2 * np.pi * weeks / 52.18
    np.testing.assert_allclose(
        later, [np.sin(angle), np.cos(angle)], rtol=1e-5, atol=1e-6
    )
    # Week 1 follows week 52.
    turn = 2 * np.pi * np.array([52, 1]) / 52.18
    np.testing.assert_allclose(
        chronos2.calendar_rows(0, 2, start_week=52)[0],
        np.sin(turn),
        atol=1e-6,
    )
    # The history's first week keeps its week when the history is cut.
    np.testing.assert_array_equal(
        chronos2.calendar_rows(5, 5, start_week=40), later[:, 5:]
    )


@pytest.mark.parametrize("week", [0, 53])
def test_a_start_week_is_one_of_52(week):
    with pytest.raises(ValueError, match="not a week of 1 to 52"):
        chronos2.Chronos2Weights("mantis2", "main", start_week=week)


def test_the_start_week_reaches_mantis():
    pytest.importorskip("torch")
    weights = dataclasses.replace(chronos2.MANTIS2, start_week=40)
    _, network = _predict(weights, _block())
    season = network.calls[0]["context"].numpy()[8:10, 0]
    angle = 2 * np.pi * 40 / 52.18
    np.testing.assert_allclose(
        season, [np.sin(angle), np.cos(angle)], rtol=1e-5
    )


def test_mantis_keeps_its_limits():
    pytest.importorskip("torch")
    with pytest.raises(ModelUnavailableError, match="at least 8 weeks"):
        _predict(chronos2.MANTIS2, _block(weeks=7))
    with pytest.raises(ModelUnavailableError, match="at most 16 weeks"):
        _predict(chronos2.MANTIS2, _block(), steps=17)
    _, network = _predict(chronos2.MANTIS2, _block(weeks=600))
    assert network.calls[0]["context"].shape[1] == 512


def test_mantis_quantiles_stay_finite_in_single_precision():
    pytest.importorskip("torch")
    network = Echo()
    pipeline = chronos2.PlacePipeline(network, chronos2.MANTIS2)
    context = np.full((1, 16), 118.0, dtype=np.float32)
    ahead = np.full((1, chronos2.PATCH), np.nan, dtype=np.float32)
    out = pipeline._pass([(context, ahead)], 1)[0]
    assert np.isfinite(out.astype(np.float32)).all()


def test_shorter_histories_are_padded_on_the_left():
    pytest.importorskip("torch")
    network = Echo()
    pipeline = chronos2.PlacePipeline(network, chronos2.CHRONOS2)
    got, _ = pipeline.predict_quantiles(
        [_block(1, 0, 4), _block(1, 0, 6)],
        prediction_length=1,
        quantile_levels=[0.5],
    )
    context = network.calls[0]["context"].numpy()
    assert np.isnan(context[0, :2]).all()
    assert [float(g) for g in got] == [3.0, 5.0]


def test_only_the_two_models_have_weights():
    with pytest.raises(ValueError, match="not chronos2 or mantis2"):
        chronos2.Chronos2Weights("chronos3", "main")


def test_the_forecaster_loads_them_here(monkeypatch):
    monkeypatch.setattr(chronos2, "load", lambda weights: weights)
    forecaster._chronos.cache_clear()
    try:
        assert forecaster._chronos(chronos2.MANTIS2) is chronos2.MANTIS2
    finally:
        forecaster._chronos.cache_clear()


def test_a_download_that_is_not_the_pinned_file_is_refused(
    tmp_path, monkeypatch
):
    bad = tmp_path / "release"
    bad.mkdir()
    (bad / "config.json").write_text("{}")
    monkeypatch.setattr(chronos2, "MANTIS_URL", bad.as_uri())
    with pytest.raises(ValueError, match=r"config\.json of Mantis 2 is"):
        chronos2._mantis_folder(tmp_path / "cache")
    assert not list((tmp_path / "cache" / "mantis-v2.0.0").iterdir())
