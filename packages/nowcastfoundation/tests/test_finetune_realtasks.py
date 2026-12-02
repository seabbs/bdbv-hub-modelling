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
        40,
    )
    got = truth.rows(("CD-IT", "CD-NK"), ["2026-08-31", "2026-09-02"])
    assert np.isnan(got[0, 0])
    assert got[0, 1] == 4.0
    assert np.isnan(got[1]).all()


def _days(first: str, n: int) -> list[str]:
    start = dt.date.fromisoformat(first)
    return [(start + dt.timedelta(days=i)).isoformat() for i in range(n)]


def test_the_last_dates_validate_and_every_earlier_date_trains():
    cuts = _days("2021-04-01", 200)
    train, val = rt.split_cuts(cuts, validation_dates=3)
    # Consecutive: training to the day before the first validation date.
    assert val == cuts[-3:]
    assert train == cuts[:-3]


def test_no_validation_dates_train_on_every_date():
    cuts = _days("2021-04-01", 10)
    assert rt.split_cuts(cuts, 0) == (cuts, [])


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


def _filled(cut: str, lags: int, ahead: int, rolling: bool = True) -> dict:
    # A padded block with values wherever it has a day: its target rows
    # (a daily row, and a 7-day row when `rolling`), then two covariate
    # rows.
    block = _target_block(cut, lags, ahead)
    if not rolling:
        block["source"] = "daily"
    have = np.array([bool(d) for d in block["times"]])
    targets = 2 if rolling else 1
    context = np.full((targets + 2, len(have)), np.nan, dtype=np.float32)
    context[:, have] = 1.0
    return block | {
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
        "n_targets": targets,
    }


def _day_of(block: dict, j: int) -> dt.date:
    return dt.date.fromisoformat(block["times"][j])


def test_the_validation_span_is_what_its_targets_depend_on():
    val = [
        _target_block("2021-12-01", lags=41, ahead=28),
        _target_block("2021-12-03", lags=47, ahead=28),
    ]
    # From the first 7-day sum's window to the last target.
    first = min(rt.target_days(b)[0] for b in val)
    last = max(rt.target_days(b)[1] for b in val)
    assert rt.validation_span(val) == (first, last)
    assert rt.validation_span([]) is None


def test_masked_cells_are_exactly_the_targets_that_reach_the_span():
    block = _filled("2021-09-20", lags=41, ahead=28)
    span = ("2021-10-01", "2021-10-10")
    out = rt.mask_targets(block, span)
    lo, hi = (dt.date.fromisoformat(d) for d in span)
    week = dt.timedelta(days=6)
    for j, day in enumerate(block["times"]):
        if j < ft.CONTEXT or not day:
            # Context and padding are as they were.
            np.testing.assert_array_equal(
                out["context"][:, j], block["context"][:, j]
            )
            continue
        d = _day_of(block, j)
        # The daily row on the span's days; the 7-day row on the days
        # whose window, d - 6 to d, meets the span.
        assert np.isnan(out["context"][0, j]) == (lo <= d <= hi)
        assert np.isnan(out["context"][1, j]) == (lo <= d <= hi + week)
        # Covariate rows, the inputs, are never masked.
        assert not np.isnan(out["context"][2:, j]).any()
    # Masked, not zeroed, and the block given is unchanged.
    assert not (out["context"] == 0).any()
    assert not np.isnan(block["context"][:2, ft.CONTEXT :][:, :69]).any()
    np.testing.assert_array_equal(
        out["future_covariates"], out["context"][:, ft.CONTEXT :]
    )
    assert out["masked_targets"] == int(
        np.isnan(out["context"][:2]).sum()
        - np.isnan(block["context"][:2]).sum()
    )
    assert out["masked_targets"] == 10 + 16


def test_a_daily_only_block_masks_only_the_span_s_days():
    block = _filled("2021-09-20", lags=41, ahead=28, rolling=False)
    out = rt.mask_targets(block, ("2021-10-01", "2021-10-10"))
    assert out["masked_targets"] == 10


def test_blocks_clear_of_the_span_are_unchanged():
    block = _filled("2021-06-01", lags=41, ahead=28)
    out = rt.mask_targets(block, ("2021-10-01", "2021-10-10"))
    np.testing.assert_array_equal(out["context"], block["context"])
    assert out["masked_targets"] == 0
    assert rt.mask_targets(block, None)["masked_targets"] == 0


def test_unmasked_training_targets_on_the_validation_span_are_refused():
    # Validation targets to 5 days after its date.
    val = [_filled("2021-12-03", lags=41, ahead=5)]
    span = rt.validation_span(val)
    near = _filled("2021-11-26", lags=41, ahead=28)
    with pytest.raises(ValueError, match="2021-11-26"):
        rt.check_masked([near], val)
    rt.check_masked([rt.mask_targets(near, span)], val)
    # A block clear of the span passes as it is.
    rt.check_masked([_filled("2021-06-01", lags=41, ahead=28)], val)
    # A 7-day cell after the span whose window reaches back into it is
    # refused, though its day's daily cell trains.
    leak = rt.mask_targets(near, span)
    after = dt.date.fromisoformat(span[1]) + dt.timedelta(days=3)
    j = near["times"].index(after.isoformat(), ft.CONTEXT)
    assert not np.isnan(leak["context"][0, j])
    leak["context"][1, j] = 1.0
    with pytest.raises(ValueError, match="2021-11-26"):
        rt.check_masked([leak], val)
