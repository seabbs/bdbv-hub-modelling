"""The German baselinenowcast fits are made before any checkpoint scores.

`germany_nowcasts` fits each date's nowcasts of the baselinenowcast models
into the on-disk cache, with no Chronos-3 weights, so a checkpoint's
forecasts only read them. A forecast that has to fit one logs it.
"""

from __future__ import annotations

import importlib.util
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster as foundation
from nowcastgermany.data import read_triangle
from nowcastgermany.evaluation import germany_forecasts, germany_nowcasts

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "germany"
    / "germany_covid19_hosp.csv.gz"
)
DATES = ["2021-10-11", "2021-10-13"]
NOWCAST_MODELS = [
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
]
N_SAMPLES = 30
MAX_DELAY = 40


class _Pipeline:
    """Quantiles set by each group's own values, as Chronos-3's stand-in."""

    def predict_quantiles(
        self, inputs, prediction_length, quantile_levels, **_kw
    ):
        import torch

        out = []
        for g in inputs:
            own = np.atleast_2d(g["target"]).mean(axis=1)
            week = np.arange(prediction_length)
            level = np.asarray(quantile_levels)
            q = own[:, None, None] + week[None, :, None] + level[None, None]
            out.append(torch.tensor(q, dtype=torch.float32))
        return out, None


@pytest.fixture(scope="module")
def triangle() -> pd.DataFrame:
    return read_triangle(FIXTURE)


@pytest.fixture
def cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """A stand-in Chronos-3 and checkpoint, and an empty nowcast cache."""
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _Pipeline())
    monkeypatch.setattr(
        foundation,
        "finetuned_checkpoint",
        lambda: foundation.Checkpoint("abc", ()),
    )
    folder = tmp_path / "nowcasts"
    monkeypatch.setenv(foundation.BASELINENOWCAST_CACHE_ENV, str(folder))
    foundation.clear_nowcasts()
    yield folder
    foundation.clear_nowcasts()


def _forecast(triangle: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    return germany_forecasts(
        models,
        triangle,
        DATES,
        N_SAMPLES,
        1,
        max_delay=MAX_DELAY,
        targets=("7day", "daily"),
    )


def _refuse(*_args, **_kw):
    raise AssertionError("a primed nowcast was fitted again")


def test_primed_nowcasts_serve_every_baselinenowcast_model(
    triangle: pd.DataFrame, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The German config's models, of which only the baselinenowcast ones
    # have nowcasts to fit.
    models = ["randomwalknowcast", "foundation", *NOWCAST_MODELS]
    germany_nowcasts(models, triangle, DATES, N_SAMPLES, 1, max_delay=MAX_DELAY)
    assert len(list(cache.glob("*.npz"))) == len(DATES) * len(NOWCAST_MODELS)
    # Another process, the checkpoint's: every nowcast is read back.
    foundation.clear_nowcasts()
    monkeypatch.setattr(foundation, "baselinenowcast_draws", _refuse)
    out = _forecast(triangle, NOWCAST_MODELS)
    assert set(out["model"]) == set(NOWCAST_MODELS)


def test_a_forecast_logs_each_nowcast_it_has_to_fit(
    triangle: pd.DataFrame,
    cache: Path,  # noqa: ARG001
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = NOWCAST_MODELS[1]
    with caplog.at_level(logging.WARNING, logger=foundation.log.name):
        _forecast(triangle, [model])
    missed = [r for r in caplog.records if "not in the cache" in r.message]
    assert len(missed) == len(DATES)
    caplog.clear()
    foundation.clear_nowcasts()
    with caplog.at_level(logging.WARNING, logger=foundation.log.name):
        _forecast(triangle, [model])
    assert not [r for r in caplog.records if "not in the cache" in r.message]


def test_priming_fits_without_logging_a_miss(
    triangle: pd.DataFrame,
    cache: Path,  # noqa: ARG001
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger=foundation.log.name):
        germany_nowcasts(
            NOWCAST_MODELS[:1], triangle, DATES, N_SAMPLES, 1, max_delay=40
        )
    assert not [r for r in caplog.records if "not in the cache" in r.message]


def test_a_nowcast_shard_fits_its_share_of_the_development_dates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nowcastgermany import checkpoint
    from nowcastgermany import evaluation as de

    seen: list[list[str]] = []

    def record(models, _triangle, dates, *_args, **_kw):
        assert set(NOWCAST_MODELS) <= set(models)
        seen.append(list(dates))

    monkeypatch.setattr(de, "germany_nowcasts", record)
    monkeypatch.setattr(checkpoint, "german_tasks_dir", lambda *_: tmp_path)
    monkeypatch.setattr("nowcastgermany.data.hub_triangle", lambda _: None)
    monkeypatch.setenv(checkpoint.WORKERS_ENV, "1")
    monkeypatch.setenv("SCORE_DATES", "5")
    monkeypatch.setenv(checkpoint.SHARD_ENV, "1/2")
    checkpoint.main(["nowcasts", str(tmp_path)])
    config = de.load_germany_config(checkpoint.GERMANY_CONFIG)
    every = sorted(de.nowcast_dates(config, held_out=False))
    assert [d for c in seen for d in c] == every[1::2]
    assert {len(c) for c in seen[:-1]} == {5}
