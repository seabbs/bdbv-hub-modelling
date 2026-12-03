"""The baselinenowcast models' nowcast is made once per task and stream.

Its nowcast to the cut-off (`baselinenowcast_draws`, `seven_day_nowcast`)
does not depend on Chronos-2's weights, so the prefetch and the forecasts
of a task share one, and an on-disk cache shares it across processes and
checkpoints. Either way the rows are those made with none.
"""

from __future__ import annotations

import dataclasses
import importlib.util
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster as foundation
from nowcastgermany.data import nowcast_tasks, read_triangle
from nowcastgermany.evaluation import germany_forecasts
from nowcastutils.base import get_model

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
DATE = "2021-10-13"
MODEL = "foundation_zeroshot_baselinenowcast"
N_SAMPLES = 30


class _Pipeline:
    """Quantiles set by each group's own values, as Chronos-2's stand-in."""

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
def counted(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Count each nowcast made, with a stand-in Chronos-2 and no cache."""
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _Pipeline())
    monkeypatch.delenv(foundation.BASELINENOWCAST_CACHE_ENV, raising=False)
    foundation.clear_nowcasts()
    seen: list[str] = []
    draws = foundation.baselinenowcast_draws
    seven = foundation.seven_day_nowcast

    def count_draws(tri, places, task, stream):
        seen.append("draws")
        return draws(tri, places, task, stream)

    def count_seven(task, places, tri):
        seen.append("seven")
        return seven(task, places, tri)

    monkeypatch.setattr(foundation, "baselinenowcast_draws", count_draws)
    monkeypatch.setattr(foundation, "seven_day_nowcast", count_seven)
    yield seen
    foundation.clear_nowcasts()


def _forecast(
    triangle: pd.DataFrame, dates: tuple[str, ...] = (DATE,)
) -> pd.DataFrame:
    return germany_forecasts(
        [MODEL],
        triangle,
        list(dates),
        N_SAMPLES,
        1,
        targets=("7day", "daily"),
    )


def test_a_task_is_nowcast_once_when_prefetched_then_forecast(
    triangle: pd.DataFrame, counted: list[str]
) -> None:
    # The prefetch's pass over every date's tasks, then each task's 7-day
    # and daily quantiles, read one nowcast of each task.
    dates = ("2021-10-11", DATE, "2021-10-15")
    tasks = [t for d in dates for t in nowcast_tasks(triangle, d, N_SAMPLES, 1)]
    out = _forecast(triangle, dates)
    assert not out.empty
    assert counted.count("draws") == len(tasks)
    assert counted.count("seven") == len(tasks)


def test_cached_and_uncached_rows_are_identical(
    triangle: pd.DataFrame,
    counted: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    alone = _forecast(triangle)
    cache = tmp_path / "nowcasts"
    monkeypatch.setenv(foundation.BASELINENOWCAST_CACHE_ENV, str(cache))
    foundation.clear_nowcasts()
    cold = _forecast(triangle)
    assert any(cache.iterdir())
    # Another process: nothing held in memory, every nowcast read back.
    foundation.clear_nowcasts()
    counted.clear()
    warm = _forecast(triangle)
    assert counted == []
    pd.testing.assert_frame_equal(cold, alone, check_exact=True)
    pd.testing.assert_frame_equal(warm, alone, check_exact=True)


def _inputs(triangle: pd.DataFrame):
    task = nowcast_tasks(triangle, DATE, N_SAMPLES, 1)[0]
    model = get_model(MODEL).for_task(task)
    rows, places, weeks = model._rows(task)
    return model._triangle(rows, places, weeks[-1]), places, task


def test_the_key_covers_what_the_nowcast_depends_on(
    triangle: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    tri, places, task = _inputs(triangle)
    key = foundation.nowcast_key
    one = key(tri, places, task, MODEL)
    assert one == key(tri, places, task, MODEL)
    final = tri.final.copy()
    final[0, -1] += 1
    history = task.daily_history.copy()
    history.loc[history.index[-1], "observed"] += 1
    changed = [
        key(tri, places, task, "other"),
        key(tri, places[:-1], task, MODEL),
        key(dataclasses.replace(tri, final=final), places, task, MODEL),
        key(tri, places, dataclasses.replace(task, seed=2), MODEL),
        key(tri, places, dataclasses.replace(task, n_samples=31), MODEL),
        key(tri, places, dataclasses.replace(task, max_delay=7), MODEL),
        key(
            tri, places, dataclasses.replace(task, daily_history=history), MODEL
        ),
    ]
    monkeypatch.setattr(foundation, "BASELINENOWCAST_DELAY", 20)
    changed.append(key(tri, places, task, MODEL))
    assert one not in changed
    assert len(set(changed)) == len(changed)


def test_a_changed_input_misses_the_cache(
    triangle: pd.DataFrame,
    counted: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv(
        foundation.BASELINENOWCAST_CACHE_ENV, str(tmp_path / "nowcasts")
    )
    tri, places, task = _inputs(triangle)
    first = foundation.cached_nowcast(tri, places, task, MODEL)
    foundation.clear_nowcasts()
    again = foundation.cached_nowcast(tri, places, task, MODEL)
    assert counted == ["draws", "seven"]
    np.testing.assert_array_equal(first[1], again[1])
    foundation.cached_nowcast(tri, places, task, "other")
    foundation.cached_nowcast(
        tri, places, dataclasses.replace(task, seed=2), MODEL
    )
    assert counted.count("draws") == 3


@pytest.mark.usefixtures("counted")
def test_dates_together_give_each_date_s_rows_alone(
    triangle: pd.DataFrame,
) -> None:
    # The nowcasts held over a chunk of dates leave each date's rows as
    # forecasting it alone gives them.
    dates = ("2021-10-11", DATE, "2021-10-15")
    together = _forecast(triangle, dates)
    alone = []
    for d in dates:
        foundation.clear_nowcasts()
        alone.append(_forecast(triangle, (d,)))
    pd.testing.assert_frame_equal(
        together.reset_index(drop=True),
        pd.concat(alone, ignore_index=True)
        .sort_values([*together.columns[:6], "quantile"], kind="stable")
        .reset_index(drop=True),
        check_exact=True,
    )
