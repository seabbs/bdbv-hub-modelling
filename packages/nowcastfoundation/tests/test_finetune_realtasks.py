"""Real-data blocks laid out as the fine-tuned model forecasts."""

import datetime as dt

import numpy as np
import pytest

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realtasks as rt


def test_the_lag_jitter_is_the_simulated_blocks():
    assert rt.lag_jitter() == (0.1, 0.05)


def test_a_share_of_blocks_scale_their_lag_count():
    rng = np.random.default_rng(3)
    scales = np.array([rt.lag_scale(rng, (0.1, 0.05)) for _ in range(4000)])
    jittered = scales != 1.0
    assert 0.07 < jittered.mean() < 0.13
    assert abs(scales[jittered].mean() - 1.0) < 0.02
    assert 0.03 < scales[jittered].std() < 0.07


def test_levels_name_the_country_totals_and_leaves():
    places = ("CD", "CD-IT", "CD-IT-01", "CD-NK")
    assert rt.levels_of(places) == ("national", "intermediate", "leaf", "leaf")


def test_truth_rows_are_missing_where_the_truth_has_none():
    truth = rt.Truth(
        ("CD", "CD-IT"),
        ["2026-09-01", "2026-09-02"],
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        "2026-09-30",
    )
    got = truth.rows(("CD-IT", "CD-NK"), ["2026-08-31", "2026-09-02"])
    assert np.isnan(got[0, 0])
    assert got[0, 1] == 4.0
    assert np.isnan(got[1]).all()


def _days(first: str, n: int) -> list[str]:
    start = dt.date.fromisoformat(first)
    return [(start + dt.timedelta(days=i)).isoformat() for i in range(n)]


def test_the_last_dates_validate_and_a_purge_gap_parts_them_from_training():
    cuts = _days("2021-04-01", 200)
    train, val = rt.split_cuts(cuts, validation_dates=3, purge_days=80)
    assert val == cuts[-3:]
    gap = dt.date.fromisoformat(val[0]) - dt.date.fromisoformat(train[-1])
    assert gap.days == 80
    # Every date before the gap trains; those inside it are neither.
    assert train == cuts[: cuts.index(train[-1]) + 1]
    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == len(cuts) - 79


def test_no_validation_dates_train_on_every_date():
    cuts = _days("2021-04-01", 10)
    assert rt.split_cuts(cuts, 0, 80) == (cuts, [])


def _target_block(cut: str, lags: int, ahead: int) -> dict:
    # A padded block: its targets are the days from the context on, the
    # `lags` days to its cut and `ahead` days after.
    day = dt.date.fromisoformat(cut)
    first = day - dt.timedelta(days=lags - 1)
    targets = _days(first.isoformat(), lags + ahead)
    times = [""] * (ft.CONTEXT - 5) + _days(
        (first - dt.timedelta(days=5)).isoformat(), 5
    )
    return {
        "cut": cut,
        "source": "daily+rolling7",
        "times": times + targets + ["", ""],
    }


def test_a_block_s_targets_reach_back_by_its_rolling_window():
    block = _target_block("2021-09-01", lags=41, ahead=28)
    # Its first target is 40 days before the cut; the 7-day sum there
    # adds the 6 days before it.
    assert rt.target_days(block) == ("2021-07-17", "2021-09-29")
    daily = block | {"source": "daily"}
    assert rt.target_days(daily) == ("2021-07-23", "2021-09-29")


def test_validation_targets_that_training_targets_reach_are_refused():
    val = [_target_block("2021-12-03", lags=41, ahead=28)]
    # Training to 75 days before: its last target, 28 days ahead, is the
    # day before the validation targets' first 7-day sum starts.
    clean = [_target_block("2021-09-19", lags=41, ahead=28)]
    rt.check_purged(clean, val)
    near = [_target_block("2021-09-20", lags=41, ahead=28)]
    with pytest.raises(ValueError, match="2021-09-20"):
        rt.check_purged(near, val)
    # A jittered validation block with more lags reaches back further.
    long = [_target_block("2021-12-03", lags=47, ahead=28)]
    with pytest.raises(ValueError, match="2021-09-19"):
        rt.check_purged(clean, long)
