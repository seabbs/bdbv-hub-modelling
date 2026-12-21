"""Lag rows stop at the truth delay $T$.

A step's lag series past lag $T$ repeat its count as reported $T$ days
after it ends, its rolling target, so they carry nothing past it. In a
source of $k$-day steps the stop is lag $T / k$ rounded down, the last
lag reported by $T$ days on. Training blocks and forecasts with a
known $T$ lay out the same rows.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster
from nowcastfoundation.finetune import (
    releases,
    rolling_counts,
    training_block,
)
from nowcastfoundation.forecaster import FoundationModel, HubTriangle
from nowcastutils.base import NATIONAL, ForecastTask
from nowcastutils.dates import epiweek_end

PLACES = (NATIONAL, "A", "B")


def _late(days: int = 40) -> pd.DataFrame:
    """Two places, onsets from 10-05, reported 0, 3 and 9 days on.

    A reports one case at each delay, B two.
    """
    rows = []
    for place, scale in (("A", 1), ("B", 2)):
        for onset in pd.date_range("2026-10-05", periods=days):
            for delay in (0, 3, 9):
                report = onset + pd.Timedelta(days=delay)
                rows.append((place, onset, report, scale))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def _days(first: str, n: int, step: int = 1) -> list[str]:
    return [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range(first, periods=n, freq=f"{step}D")
    ]


def _lags(block: dict, place: int) -> np.ndarray:
    """A place's lag rows of a block, `[D, S + H]`."""
    lags = block["n_covariates"] // len(block["places"])
    first = block["n_targets"] + place * lags
    return block["context"][first : first + lags]


def _block(source: str, cutoffs: list[str], lags: int, delay: int) -> dict:
    return training_block(
        _late(), source, PLACES, cutoffs, max_lag=lags, truth_delay=delay
    )


DAILY = _days("2026-10-05", 16)
"""Daily releases from 10-05 to 10-20."""


def test_daily_lags_past_t_repeat_the_count_t_days_on() -> None:
    block = _block("daily", DAILY, 10, 5)
    rows = _lags(block, 1)
    # A's count by 5 days on is its 0- and 3-day reports, 2 a day.
    past = rows[6:]
    assert np.isfinite(past).any()
    assert (past[np.isfinite(past)] == 2.0).all()
    # Every lag-9 cell released holds 2, not the 3 reported then.
    lag9 = rows[9][np.isfinite(rows[9])]
    assert lag9.size
    assert (lag9 == 2.0).all()


def test_lags_up_to_t_are_unchanged() -> None:
    stopped = _block("daily", DAILY, 10, 5)
    # A truth delay past every lag stops nothing.
    whole = _block("daily", DAILY, 10, 30)
    for place in range(len(PLACES)):
        np.testing.assert_array_equal(
            _lags(stopped, place)[:6], _lags(whole, place)[:6]
        )
    assert not np.array_equal(_lags(stopped, 1), _lags(whole, 1), True)


def test_blocks_with_no_lag_past_t_are_unchanged() -> None:
    # D = T + 1 lags hold lags 0 to T.
    stopped = _block("daily", DAILY, 6, 5)
    whole = _block("daily", DAILY, 6, 30)
    for place in range(len(PLACES)):
        np.testing.assert_array_equal(
            _lags(stopped, place), _lags(whole, place)
        )


def test_steps_not_yet_reported_t_days_on_are_unchanged() -> None:
    stopped = _block("daily", DAILY, 10, 5)
    whole = _block("daily", DAILY, 10, 30)
    # Steps within T of the last release, 10-20, have no lag past T.
    days = _days("2026-10-05", stopped["context"].shape[1])
    recent = np.array([d > "2026-10-15" for d in days])
    for place in range(len(PLACES)):
        np.testing.assert_array_equal(
            _lags(stopped, place)[:, recent], _lags(whole, place)[:, recent]
        )


def test_weekly_releases_repeat_the_latest_release_by_t() -> None:
    cutoffs = ["2026-10-07", "2026-10-14", "2026-10-21"]
    block = _block("daily", cutoffs, 17, 5)
    rows = _lags(block, 1)
    days = _days("2026-10-05", block["context"].shape[1])
    # 10-05 has no release at lag 5 (10-10): its count by then is the
    # 10-07 release's, the 0-day report alone, as its target reads it.
    want = rolling_counts(
        releases(_late(), "daily", cutoffs), "daily", PLACES, days[:1], 5
    )
    assert want[1, 0] == 1.0
    col = rows[:, 0]
    assert col[2] == 1.0
    assert col[9] == want[1, 0]
    assert col[16] == want[1, 0]
    # No release fell on its other lags, so they stay missing.
    assert np.isnan(np.delete(col, [2, 9, 16])).all()


def test_three_day_bins_stop_at_the_last_lag_reported_by_t() -> None:
    # T = 7 days is lag 2 in 3-day bins: lag 2 is reported 6 days after
    # a bin's last day, lag 3 nine days after.
    stopped = _block("3day", DAILY, 4, 7)
    whole = _block("3day", DAILY, 4, 30)
    for place in range(len(PLACES)):
        mine, all_ = _lags(stopped, place), _lags(whole, place)
        np.testing.assert_array_equal(mine[:3], all_[:3])
        have = np.isfinite(mine[3])
        assert have.any()
        np.testing.assert_array_equal(mine[3][have], mine[2][have])
    assert not np.array_equal(_lags(stopped, 1), _lags(whole, 1), True)


def _weeks() -> pd.DataFrame:
    """Two places, onsets over five weeks, reported 0, 3 and 9 days on."""
    rows = []
    for onset in pd.date_range("2026-09-01", "2026-12-31"):
        for place, n in (("A", 3), ("B", 5)):
            for delay in (0, 3, 9):
                rows.append((place, onset, onset + pd.Timedelta(days=delay), n))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def test_weekly_steps_stop_at_whole_weeks_within_t() -> None:
    cutoffs = _days("2026-09-05", 5, 7)
    # T = 9 days is lag 1 in weeks.
    stopped = training_block(
        _weeks(), "weekly", PLACES, cutoffs, max_lag=4, truth_delay=9
    )
    whole = training_block(
        _weeks(), "weekly", PLACES, cutoffs, max_lag=4, truth_delay=60
    )
    for place in range(len(PLACES)):
        mine, all_ = _lags(stopped, place), _lags(whole, place)
        np.testing.assert_array_equal(mine[:2], all_[:2])
        for d in (2, 3):
            have = np.isfinite(mine[d])
            np.testing.assert_array_equal(mine[d][have], mine[1][have])
    assert not np.array_equal(_lags(stopped, 1), _lags(whole, 1), True)


def test_the_stop_leaves_a_triangle_with_no_lag_past_t() -> None:
    partial = np.arange(12, dtype=float).reshape(1, 3, 4)
    tri = HubTriangle(["a", "b", "c"], partial[:, :, -1], partial, 2)
    assert forecaster.stop_lags(tri, 3, 1) is tri
    assert forecaster.stop_lags(tri, 7, 7) is not tri


def _task(cutoffs: list[str]) -> ForecastTask:
    rows = releases(_late(), "daily", cutoffs)
    rows.insert(0, "kind", "simulated")
    weekly = releases(_late(), "weekly", cutoffs)
    weekly.insert(0, "kind", "simulated")
    cut = cutoffs[-1]
    ref = epiweek_end(cut)
    return ForecastTask(
        vintage=cut,
        reference_date=ref,
        kind="simulated",
        cutoff=cut,
        target=pd.DataFrame(),
        delays=None,
        locations=("A", "B"),
        target_end_dates=(ref.isoformat(),),
        n_samples=2,
        target_history=weekly,
        daily_history=rows,
    )


def _laid(model: FoundationModel, task: ForecastTask) -> list[dict]:
    """The groups the model would predict for `task`."""
    seen: list = []
    with pytest.raises(forecaster._CollectedError):
        replace(model, collect=seen, coupling=False).forecast_both(task)
    return [group for group, _ in seen]


def test_a_forecast_with_a_known_t_stops_its_lag_rows_there() -> None:
    task = _task(DAILY)
    model = FoundationModel("x", "daily", "ragged", lags=10)
    (stopped,) = _laid(replace(model, truth_delay=5), task)
    (whole,) = _laid(model, task)
    block = _block("daily", DAILY, 10, 5)
    names = list(stopped["past_covariates"])
    assert names == list(whole["past_covariates"])
    for d in range(10):
        a = stopped["past_covariates"][f"A_lag_{d}"]
        b = whole["past_covariates"][f"A_lag_{d}"]
        if d <= 5:
            np.testing.assert_array_equal(a, b)
    lag9 = stopped["past_covariates"]["A_lag_9"]
    assert (lag9[np.isfinite(lag9)] == 2.0).all()
    # The training block of the same releases lays out the same rows.
    start = block["start"]
    laid = np.stack(
        [stopped["past_covariates"][f"A_lag_{d}"] for d in range(10)]
    )
    np.testing.assert_array_equal(_lags(block, 1)[:, :start], laid)


def test_a_forecast_with_no_t_lays_out_every_lag_as_it_was() -> None:
    # The hub forecasts set no T: each block is the triangle's own layout,
    # every lag kept, and the model's repr (its stored fits' key) is as
    # it was.
    task = _task(DAILY)
    for source in ("daily", "weekly", "3day"):
        model = FoundationModel("x", source, "ragged", lags=10)
        assert model.truth_delay is None
        assert "truth_delay" not in repr(model)
        (got,) = _laid(model, task)
        rows, places, weeks = model._rows(task)
        tri = model._triangle(rows, places, weeks[-1])
        want = forecaster.layout_block(tri, "ragged", places, tri.n_context)
        assert list(got["past_covariates"]) == list(want["past_covariates"])
        for part in ("past_covariates", "future_covariates"):
            for name, values in want[part].items():
                np.testing.assert_array_equal(got[part][name], values)
        np.testing.assert_array_equal(got["target"], want["target"])
