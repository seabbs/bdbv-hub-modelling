"""Training blocks for fine-tuning Chronos-2 on simulated outbreaks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import series_bias
from nowcastfoundation.finetune import (
    delay_quantile,
    final_counts,
    release_weekday,
    releases,
    simulations,
    training_block,
    weekly_cutoffs,
)
from nowcastfoundation.forecaster import hub_triangle
from nowcastutils.base import NATIONAL


def _counts() -> pd.DataFrame:
    """Two places' triangle: onsets 10-05 to 10-14, reported 0 to 9 days on."""
    rows = []
    for place, scale in (("A", 1), ("B", 2)):
        for onset in pd.date_range("2026-10-05", "2026-10-14"):
            for delay in (0, 3, 9):
                report = onset + pd.Timedelta(days=delay)
                rows.append((place, onset, report, scale))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def test_hub_triangle_takes_max_lag() -> None:
    rows = releases(_counts(), "weekly", ["2026-10-17", "2026-10-24"])
    tri = hub_triangle(rows, "weekly", (NATIONAL,), "2026-10-31", max_lag=2)
    assert tri.partial.shape == (1, 4, 2)
    assert tri.n_context == tri.last - 1


def test_releases_count_what_was_reported_by_each_cutoff() -> None:
    rows = releases(_counts(), "daily", ["2026-10-07", "2026-10-30"])
    first = rows.loc[
        (rows["vintage"] == "2026-10-07") & (rows["location"] == "A")
    ]
    # Onset 10-05 had its delay-0 report by 10-07, 10-07 its delay-0.
    assert first.set_index("onset_date")["observed"].to_dict() == {
        "2026-10-05": 1,
        "2026-10-06": 1,
        "2026-10-07": 1,
    }
    last = rows.loc[rows["vintage"] == "2026-10-30"]
    # The country is the sum of the places, every report in.
    country = last.loc[last["location"] == NATIONAL, "observed"]
    assert (country == 9).all()
    assert (rows["imputed"] == 0).all()


def test_weekly_releases_are_by_onset_week() -> None:
    rows = releases(_counts(), "weekly", ["2026-10-30"])
    a = rows.loc[rows["location"] == "A"].set_index("target_end_date")
    # Onsets 10-05 to 10-10 fall in the week ending Saturday 10-10.
    assert a["total"].to_dict() == {"2026-10-10": 18, "2026-10-17": 12}


def test_final_counts_line_up_with_the_grid() -> None:
    out = final_counts(
        _counts(), "daily", (NATIONAL, "A", "B"), ["2026-10-04", "2026-10-05"]
    )
    assert out.tolist() == [[0.0, 9.0], [0.0, 3.0], [0.0, 6.0]]


def test_cutoffs_fall_on_the_weekday() -> None:
    assert weekly_cutoffs("2026-10-05", "2026-10-22", 3) == [
        "2026-10-08",
        "2026-10-15",
        "2026-10-22",
    ]


def test_block_is_the_ragged_layout_with_rolling_truth_ahead() -> None:
    places = (NATIONAL, "A", "B")
    cutoffs = ["2026-10-07", "2026-10-09"]
    block = training_block(_counts(), "daily", places, cutoffs, max_lag=3)
    start, horizon = block["start"], block["horizon"]
    context = block["context"]
    assert block["n_targets"] == 3
    assert block["n_covariates"] == block["n_future_covariates"] == 9
    assert context.shape == (12, start + horizon)
    # Cut-off 10-09 with D = 3 gives context to 10-06 from onset 10-05.
    assert start == 2
    # The horizon runs to the Saturday four weeks after the cut-off's week.
    assert (
        horizon
        == (pd.Timestamp("2026-11-07") - pd.Timestamp("2026-10-07")).days + 1
    )
    # Targets past the context are the counts as reported T days on: T is
    # 9 days here, the longest delay, so every report is in. The last
    # report is on 10-23, so days after 10-14 are masked.
    assert block["truth_delay"] == 9
    assert context[0, start : start + 8].tolist() == [9.0] * 8
    assert np.isnan(context[:3, start + 8 :]).all()
    # Lag 0 of the country at 10-09 is the cut-off's same-day report.
    assert context[3, 4] == 3.0
    # Lag 0 at 10-08 is missing: no release had its cut-off on 10-08.
    assert np.isnan(context[3, 3])
    assert np.array_equal(
        block["future_covariates"], context[:, start:], equal_nan=True
    )


def test_releases_add_each_place_total_of_its_strata() -> None:
    counts = _counts()
    counts["location"] = counts["location"].map({"A": "P1-A1", "B": "P1-A2"})
    rows = releases(counts, "daily", ["2026-10-30"], totals=True)
    by = rows.groupby("location")["observed"].sum()
    # P1 is the sum of its two strata, and the country counts them once.
    assert by["P1"] == by["P1-A1"] + by["P1-A2"]
    assert by[NATIONAL] == by["P1"]


def test_three_level_block_has_country_place_and_strata() -> None:
    counts = _counts()
    counts["location"] = counts["location"].map({"A": "P1-A1", "B": "P1-A2"})
    cutoffs = weekly_cutoffs("2026-10-05", "2026-10-21", 2)
    places = (NATIONAL, "P1", "P1-A1", "P1-A2")
    # T of 2 days leaves steps ahead reported by the last report, 10-23.
    block = training_block(
        counts, "daily", places, cutoffs, max_lag=3, totals=True, truth_delay=2
    )
    assert block["n_targets"] == 4
    start = block["start"]
    target = block["context"][:4, start:]
    # The country and P1 are both the sum of the strata.
    np.testing.assert_array_equal(target[0], target[1])
    np.testing.assert_array_equal(target[1], target[2] + target[3])


def test_totals_sum_strata_by_place_and_by_age_exactly() -> None:
    counts = _counts()
    counts = pd.concat(
        [
            counts.assign(
                location=counts["location"].map({"A": "P1-A1", "B": "P1-A2"})
            ),
            counts.assign(
                location=counts["location"].map({"A": "P2-A1", "B": "P2-A2"})
            ),
        ]
    )
    rows = releases(counts, "daily", ["2026-10-09", "2026-10-30"], totals=True)
    wide = rows.pivot_table(
        index=["vintage", "onset_date"],
        columns="location",
        values="observed",
        aggfunc="sum",
        fill_value=0,
    )
    leaves = ["P1-A1", "P1-A2", "P2-A1", "P2-A2"]
    assert (wide[NATIONAL] == wide[leaves].sum(axis=1)).all()
    assert (wide["P1"] == wide["P1-A1"] + wide["P1-A2"]).all()
    assert (wide["A1"] == wide["P1-A1"] + wide["P2-A1"]).all()


def test_regions_of_places_total_their_places_exactly() -> None:
    counts = _counts()
    counts["location"] = counts["location"].map({"A": "R1-P01", "B": "R1-P02"})
    rows = releases(counts, "weekly", ["2026-10-30"], totals=True)
    wide = rows.pivot_table(
        index="target_end_date",
        columns="location",
        values="total",
        aggfunc="sum",
        fill_value=0,
    )
    assert (wide["R1"] == wide["R1-P01"] + wide["R1-P02"]).all()
    # A region's places are not age groups: no total by their second part.
    assert "P01" not in wide.columns


def test_block_of_places_with_no_release_rows_is_none() -> None:
    # Only place A had cases, so B has no release rows.
    counts = _counts().query("location == 'A'")
    cutoffs = ["2026-10-17", "2026-10-24"]
    assert training_block(counts, "daily", ("B",), cutoffs, max_lag=3) is None


@pytest.mark.parametrize("source", ["daily", "weekly", "daily+rolling7"])
def test_the_one_place_with_cases_is_its_country(source: str) -> None:
    # A system of places A and B where only A had cases: A is the country
    # and B is zero, in the context and the truth ahead.
    counts = _counts().query("location == 'A'")
    cutoffs = ["2026-10-07", "2026-10-14"]
    block = training_block(
        counts,
        source,
        (NATIONAL, "A", "B"),
        cutoffs,
        max_lag=1,
        truth_delay=2,
    )
    assert block is not None
    target = block["context"][:3]
    seen = np.isfinite(target[0])
    assert target[0, seen].sum() > 0
    np.testing.assert_array_equal(target[1, seen], target[0, seen])
    np.testing.assert_array_equal(target[2, seen], 0)


@pytest.mark.parametrize(
    ("leaves", "totals", "with_cases"),
    [
        # Places nested in regions: only R1-P01 had cases.
        (("R1-P01", "R1-P02"), ("R1",), {NATIONAL, "R1-P01", "R1"}),
        # A place by age: only P1-A1 had cases.
        (
            ("P1-A1", "P1-A2"),
            ("P1", "A1", "A2"),
            {NATIONAL, "P1-A1", "P1", "A1"},
        ),
    ],
)
def test_the_one_stratum_with_cases_and_its_totals_are_its_country(
    leaves: tuple[str, str], totals: tuple[str, ...], with_cases: set[str]
) -> None:
    counts = _counts().query("location == 'A'")
    counts = counts.assign(location=leaves[0])
    places = (NATIONAL, *totals, *leaves)
    block = training_block(
        counts,
        "daily",
        places,
        ["2026-10-07", "2026-10-14"],
        max_lag=1,
        totals=True,
        truth_delay=2,
    )
    assert block is not None
    target = block["context"][: len(places)]
    seen = np.isfinite(target[0])
    assert target[0, seen].sum() > 0
    for row, place in zip(target, places, strict=True):
        expected = target[0, seen] if place in with_cases else 0
        np.testing.assert_array_equal(row[seen], expected)


def test_one_place_system_country_block_is_as_its_counts() -> None:
    # A system of one place: its block is the country alone, the same
    # whether its counts are named after the place or the country.
    counts = _counts().query("location == 'A'")
    cutoffs = ["2026-10-07", "2026-10-14"]
    blocks = [
        training_block(
            frame, "daily", (NATIONAL,), cutoffs, max_lag=1, truth_delay=2
        )
        for frame in (counts, counts.assign(location=NATIONAL))
    ]
    assert blocks[0] is not None
    assert blocks[1] is not None
    np.testing.assert_array_equal(blocks[0]["context"], blocks[1]["context"])


def _longer_counts() -> pd.DataFrame:
    """One place, the country, onsets over five weeks, reported 0, 2 and
    5 days on."""
    rows = []
    for onset in pd.date_range("2026-09-01", "2026-10-05"):
        for delay, n in ((0, 1), (2, 2), (5, 4)):
            rows.append(("A", onset, onset + pd.Timedelta(days=delay), n))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def test_three_day_triangle_sums_daily_reports_by_each_release() -> None:
    from nowcastfoundation.finetune import aggregate_triangle

    counts = _longer_counts()
    cutoffs = ["2026-09-23", "2026-09-30"]
    rows = releases(counts, "daily", cutoffs)
    daily = hub_triangle(rows, "daily", (NATIONAL,), "2026-10-05", max_lag=6)
    three = aggregate_triangle(daily, 3, 2)
    ref = pd.to_datetime(counts["reference_date"])
    rep = pd.to_datetime(counts["report_date"])
    # Bins end on the latest cut-off and every 3 days either side of it.
    assert three.times[three.last] == "2026-09-30"
    for j, end in enumerate(three.times):
        e = pd.Timestamp(end)
        days = (ref > e - pd.Timedelta(days=3)) & (ref <= e)
        for k in range(2):
            release = e + pd.Timedelta(days=3 * k)
            got = three.partial[0, j, k]
            if release.date().isoformat() not in cutoffs:
                assert np.isnan(got)
                continue
            # Lag k: the release 3k days after the bin, for all its days.
            assert got == counts.loc[days & (rep <= release), "count"].sum()


def test_three_day_blocks_are_cut_like_daily_ones() -> None:
    counts = _longer_counts()
    cutoffs = ["2026-09-23", "2026-09-30"]
    block = training_block(counts, "3day", (NATIONAL,), cutoffs, max_lag=2)
    assert block["n_targets"] == 1
    assert block["n_covariates"] == 2
    target = block["context"][0]
    # Every full bin of three days holds 21 cases.
    assert target[block["start"] - 1] == 21.0


def test_three_day_block_with_no_whole_bin_by_its_cut_is_none() -> None:
    # Cases start the day before the cut-off: no 3-day bin ends there.
    counts = _longer_counts()
    cutoffs = ["2026-09-02"]
    assert (
        training_block(counts, "3day", (NATIONAL,), cutoffs, max_lag=2) is None
    )


def _two_places() -> pd.DataFrame:
    """Two places, onsets over five weeks, reported 0 and 3 days on."""
    rows = []
    for onset in pd.date_range("2026-09-01", "2026-10-05"):
        for place, n in (("A", 3), ("B", 5)):
            for delay in (0, 3):
                rows.append((place, onset, onset + pd.Timedelta(days=delay), n))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def test_a_parent_need_not_be_the_sum_of_its_children() -> None:
    from nowcastfoundation.finetune import country_counts

    counts = _two_places()
    rng = np.random.default_rng(1)
    same, total = country_counts(counts, "exact", rng)
    assert same.equals(counts)
    assert total.equals(counts)
    # Unallocated cases are in the country's count but in no place's.
    places, total = country_counts(counts, "unallocated", rng)
    assert total.equals(counts)
    assert 0 < places["count"].sum() < counts["count"].sum()


def test_unallocated_cases_thin_revisions_that_remove_reports() -> None:
    from nowcastfoundation.finetune import country_counts

    counts = _two_places()
    counts.loc[counts.index[::3], "count"] *= -1
    rng = np.random.default_rng(1)
    places, total = country_counts(counts, "unallocated", rng)
    assert total.equals(counts)
    removed = counts["count"] < 0
    assert (places.loc[removed, "count"] <= 0).all()
    assert (places["count"].abs() <= counts["count"].abs()).all()


def test_blocks_carry_a_parent_that_does_not_sum() -> None:
    counts = _two_places()
    cutoffs = ["2026-09-23", "2026-09-30"]
    places = (NATIONAL, "A", "B")
    exact = training_block(counts, "weekly", places, cutoffs, max_lag=2)
    loose = training_block(
        counts,
        "weekly",
        places,
        cutoffs,
        max_lag=2,
        parent="unallocated",
        rng=np.random.default_rng(1),
    )
    t = exact["start"] - 1
    assert exact["context"][0, t] == exact["context"][1:3, t].sum()
    assert loose["context"][0, t] > loose["context"][1:3, t].sum()


def test_a_late_country_keeps_its_late_reports_in_its_truth() -> None:
    counts = _two_places()
    country = counts.assign(
        report_date=pd.to_datetime(counts["report_date"]) + pd.Timedelta(days=9)
    )
    days = sorted(
        pd.to_datetime(counts["reference_date"])
        .dt.strftime("%Y-%m-%d")
        .unique()
    )
    truth = final_counts(counts, "daily", (NATIONAL,), days, False, country)
    assert truth.sum() == counts["count"].sum()


@pytest.mark.parametrize(
    ("source", "width"), [("daily+weekly", 7), ("daily+3day", 3)]
)
def test_a_mixed_block_adds_each_places_period_totals_on_daily_steps(
    source, width
) -> None:
    counts = _two_places()
    cutoffs = ["2026-09-23", "2026-09-30"]
    places = (NATIONAL, "A", "B")
    block = training_block(counts, source, places, cutoffs, max_lag=3)
    daily = training_block(counts, "daily", places, cutoffs, max_lag=3)
    n = len(places)
    # Daily counts, then one aggregate row per place, then daily lags.
    assert block["n_targets"] == 2 * n
    assert list(block["target_places"]) == [*range(n), *range(n)]
    # The series bias reads each place's later target row, its sums, as
    # its aggregate row (`agg_of`).
    roles = series_bias.row_roles(block["target_places"], 0)
    assert list(roles) == [series_bias.COUNT] * n + [series_bias.AGGREGATE] * n
    assert block["places"] == places
    assert block["n_covariates"] == daily["n_covariates"]
    x, d = block["context"], daily["context"]
    assert np.array_equal(x[:n], d[:n], equal_nan=True)
    assert np.array_equal(x[2 * n :], d[n:], equal_nan=True)
    agg = x[n : 2 * n]
    ends = np.flatnonzero(~np.isnan(agg[0]))
    # A value on each period's last day only, the period's total.
    assert len(ends) > 1
    assert set(np.diff(ends)) == {width}
    assert np.isnan(agg[:, ends[0] + 1 : ends[1]]).all()
    for e in ends:
        assert np.allclose(agg[:, e], d[:n, e - width + 1 : e + 1].sum(1))


def test_a_mixed_blocks_periods_can_end_on_any_day() -> None:
    from nowcastfoundation.finetune import period_totals

    times = [
        d.date().isoformat() for d in pd.date_range("2026-09-01", periods=30)
    ]
    days = np.ones((1, 30))
    for weekday in range(7):
        out = period_totals(days, times, "weekly", end=weekday)
        ends = [
            pd.Timestamp(times[e]).weekday()
            for e in np.flatnonzero(~np.isnan(out[0]))
        ]
        assert set(ends) == {weekday}
        assert np.nansum(out) == 7 * len(ends)
    offsets = set()
    for k in range(3):
        out = period_totals(days, times, "3day", end=k)
        ends = np.flatnonzero(~np.isnan(out[0]))
        assert set(np.diff(ends)) == {3}
        offsets.add(int(ends[0] % 3))
    assert offsets == {0, 1, 2}


def test_a_mixed_blocks_totals_in_the_context_are_the_releases_counts() -> None:
    # Late reports (20 days on) are past the release for recent onsets, so
    # the daily row's context is short of the truth there. The total row
    # must sum the same counts the daily row shows, not the truth.
    counts = _two_places()
    late = counts.assign(
        report_date=counts["report_date"] + pd.Timedelta(days=20)
    )
    counts = pd.concat([counts, late], ignore_index=True)
    cutoffs = ["2026-09-23", "2026-09-30"]
    places = (NATIONAL, "A", "B")
    block = training_block(counts, "daily+weekly", places, cutoffs, max_lag=3)
    n, start = len(places), block["start"]
    x = block["context"]
    daily, agg = x[:n], x[n : 2 * n]
    ends = [e for e in np.flatnonzero(~np.isnan(agg[0])) if e < start]
    assert ends
    for e in ends:
        assert np.allclose(agg[:, e], daily[:, e - 6 : e + 1].sum(1))
    # A cut past the last report has no step ahead reported $T$ days on.
    late = training_block(counts, "daily", places, ["2026-12-31"], max_lag=3)
    assert late is None


@pytest.mark.parametrize(
    ("source", "width"), [("daily+rolling7", 7), ("daily+rolling3", 3)]
)
def test_a_rolling_block_adds_each_places_rolling_sums_every_day(
    source, width
) -> None:
    counts = _two_places()
    cutoffs = ["2026-09-23", "2026-09-30"]
    places = (NATIONAL, "A", "B")
    block = training_block(counts, source, places, cutoffs, max_lag=3)
    daily = training_block(counts, "daily", places, cutoffs, max_lag=3)
    n = len(places)
    assert block["n_targets"] == 2 * n
    assert list(block["target_places"]) == [*range(n), *range(n)]
    # The series bias reads each place's later target row, its sums, as
    # its aggregate row (`agg_of`).
    roles = series_bias.row_roles(block["target_places"], 0)
    assert list(roles) == [series_bias.COUNT] * n + [series_bias.AGGREGATE] * n
    x, d = block["context"], daily["context"]
    assert np.array_equal(x[:n], d[:n], equal_nan=True)
    assert np.array_equal(x[2 * n :], d[n:], equal_nan=True)
    agg = x[n : 2 * n]
    # Every day from the first whole window has its window's sum, up to
    # the last day reported $T$ days on; later days are masked as the
    # daily rows are.
    assert np.isnan(agg[:, : width - 1]).all()
    known = np.isfinite(d[:n]).all(axis=0)
    assert np.array_equal(
        np.isfinite(agg).all(axis=0)[width - 1 :], known[width - 1 :]
    )
    assert known[block["start"] :].any()
    for e in np.flatnonzero(known)[np.flatnonzero(known) >= width - 1]:
        assert np.allclose(agg[:, e], d[:n, e - width + 1 : e + 1].sum(1))


def test_rolling_totals_sum_each_window_ending_on_each_day() -> None:
    from nowcastfoundation.forecaster import rolling_totals

    days = np.arange(10, dtype=float)[None, :]
    out = rolling_totals(days, 3)
    assert np.isnan(out[0, :2]).all()
    assert np.allclose(out[0, 2:], [3, 6, 9, 12, 15, 18, 21, 24])


def test_daily_releases_are_every_day_to_the_cut() -> None:
    from nowcastfoundation.finetune import release_days

    rng = np.random.default_rng(0)
    out = release_days("2026-09-01", "2026-09-30", "daily", rng)
    assert out == [
        d.date().isoformat() for d in pd.date_range("2026-09-01", "2026-09-30")
    ]


@pytest.mark.parametrize(("cadence", "every"), [("3day", 3), ("weekly", 7)])
def test_periodic_releases_step_back_from_the_cut(cadence, every) -> None:
    from nowcastfoundation.finetune import release_days

    rng = np.random.default_rng(0)
    out = release_days("2026-09-01", "2026-09-30", cadence, rng)
    assert out[-1] == "2026-09-30"
    gaps = np.diff(pd.to_datetime(out)).astype("timedelta64[D]").astype(int)
    assert set(gaps) == {every}
    assert pd.Timestamp(out[0]) - pd.Timestamp("2026-09-01") < pd.Timedelta(
        days=every
    )


@pytest.mark.parametrize("cadence", ["daily_gaps", "3day_gaps", "weekly_gaps"])
def test_releases_with_gaps_keep_the_cut_and_miss_some(cadence) -> None:
    from nowcastfoundation.finetune import GAP_SHARE, release_days

    base = cadence.removesuffix("_gaps")
    rng = np.random.default_rng(1)
    full = release_days("2025-01-01", "2026-09-30", base, rng)
    kept, n = 0, 0
    for seed in range(20):
        out = release_days(
            "2025-01-01", "2026-09-30", cadence, np.random.default_rng(seed)
        )
        assert out[-1] == "2026-09-30"
        assert set(out) <= set(full)
        kept += len(out) - 1
        n += len(full) - 1
    assert 1 - kept / n == pytest.approx(GAP_SHARE, abs=0.03)


def test_weekday_releases_skip_weekends_but_keep_the_cut() -> None:
    from nowcastfoundation.finetune import release_days

    rng = np.random.default_rng(0)
    out = release_days("2026-09-01", "2026-10-04", "weekdays", rng)
    # 2026-10-04 is a Sunday: the cut stays, the other weekends go.
    assert out[-1] == "2026-10-04"
    assert all(pd.Timestamp(d).weekday() < 5 for d in out[:-1])
    assert len(out) == 24 + 1


def test_an_unknown_cadence_is_refused() -> None:
    from nowcastfoundation.finetune import release_days

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="cadence"):
        release_days("2026-09-01", "2026-09-30", "hourly", rng)


def test_a_cut_before_the_first_day_is_refused() -> None:
    from nowcastfoundation.finetune import release_days

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="before"):
        release_days("2026-09-30", "2026-09-01", "daily_gaps", rng)


def test_daily_releases_fill_every_lag_cell_weekly_ones_one_in_seven() -> None:
    from nowcastfoundation.finetune import release_days

    counts = _two_places()
    places = (NATIONAL, "A", "B")
    rng = np.random.default_rng(0)
    fill = {}
    for cadence in ("daily", "weekly"):
        cuts = release_days("2026-09-01", "2026-09-30", cadence, rng)
        block = training_block(counts, "daily", places, cuts, max_lag=4)
        n, start = block["n_targets"], block["start"]
        # Lag d of day t needs a release on day t + d, all in the context.
        lags = block["context"][n:, 4:start]
        fill[cadence] = np.isfinite(lags).mean()
    assert fill["daily"] == 1
    assert fill["weekly"] == pytest.approx(1 / 7, abs=0.05)


def _releases_by_loop(counts: pd.DataFrame, cutoffs) -> pd.DataFrame:
    """The release rows as summed one cut-off at a time (before r6)."""
    frames = []
    for cutoff in cutoffs:
        seen = counts.loc[counts["report_date"] <= pd.Timestamp(cutoff)]
        rows = seen.groupby(["location", "reference_date"], as_index=False)[
            "count"
        ].sum()
        rows.insert(0, "vintage", cutoff)
        rows.insert(1, "cutoff", cutoff)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("source", ["daily", "weekly"])
def test_releases_match_summing_each_cut_off_alone(source) -> None:
    from nowcastfoundation.finetune import _release_rows

    rng = np.random.default_rng(3)
    n = 400
    counts = pd.DataFrame(
        {
            "location": rng.choice(["A", "B", "C"], n),
            "reference_date": pd.Timestamp("2026-09-01")
            + pd.to_timedelta(rng.integers(0, 30, n), "D"),
            "count": rng.integers(0, 5, n),
        }
    )
    counts["report_date"] = counts["reference_date"] + pd.to_timedelta(
        rng.integers(0, 20, n), "D"
    )
    days = pd.date_range("2026-08-30", "2026-10-25")
    cutoffs = [
        d.date().isoformat() for d in days[:: 1 if source == "daily" else 7]
    ]
    got = _release_rows(counts, cutoffs)
    want = _releases_by_loop(counts, cutoffs)
    pd.testing.assert_frame_equal(
        got.reset_index(drop=True), want, check_dtype=False
    )


def test_non_summing_parents_draw_from_named_distributions() -> None:
    from nowcastfoundation.finetune import draw_named

    rng = np.random.default_rng(0)
    share = [
        draw_named(
            {"dist": "beta", "a": 3, "b": 14, "lower": 0, "upper": 1}, rng
        )
        for _ in range(4000)
    ]
    assert np.mean(share) == pytest.approx(3 / 17, abs=0.01)
    assert min(share) > 0
    assert max(share) < 1
    lag = [
        draw_named({"dist": "lognormal", "median": 7, "sdlog": 0.4}, rng)
        for _ in range(4000)
    ]
    assert np.median(lag) == pytest.approx(7, rel=0.05)
    assert (
        draw_named({"dist": "uniform", "lower": 0.05, "upper": 0.3}, rng) < 0.3
    )
    # A beta on its support, lower to upper.
    on = draw_named(
        {"dist": "beta", "a": 2, "b": 2, "lower": 3, "upper": 5}, rng
    )
    assert 3 < on < 5
    with pytest.raises(ValueError, match="gamma"):
        draw_named({"dist": "gamma"}, rng)


def test_unallocated_thinning_keeps_each_cumulative_within_the_country() -> (
    None
):
    # A place's kept count, cumulated by report date, never goes negative
    # nor above the country's: removals take back only kept reports.
    from nowcastfoundation.finetune import country_counts

    rows = []
    for k, onset in enumerate(pd.date_range("2026-09-01", periods=200)):
        onset_rows = [(1, 0), (-1, 1)] if k % 2 else [(2, 0), (-2, 2), (3, 4)]
        for n, delay in onset_rows:
            report = onset + pd.Timedelta(days=delay)
            rows.append(("A", onset, report, n))
    counts = pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )
    places, total = country_counts(
        counts, "unallocated", np.random.default_rng(1)
    )
    assert total.equals(counts)
    keys = ["location", "reference_date"]
    kept = places.sort_values("report_date").groupby(keys)["count"].cumsum()
    full = counts.sort_values("report_date").groupby(keys)["count"].cumsum()
    assert (kept >= 0).all()
    assert (kept <= full.loc[kept.index]).all()


def test_an_outbreak_s_simulation_drops_its_draw() -> None:
    outbreaks = pd.Series(["31000-4-2", "31000-4", "7-12-1"])
    assert simulations(outbreaks).tolist() == ["31000-4", "31000-4", "7-12"]


def test_releases_fall_wednesday_to_saturday() -> None:
    rng = np.random.default_rng(1)
    days = {release_weekday(rng) for _ in range(200)}
    assert days == {2, 3, 4, 5}


def test_a_delay_quantile_is_the_first_delay_reaching_the_share() -> None:
    by_delay = pd.Series([50.0, 30.0, 20.0], index=[3, 0, 9])
    assert delay_quantile(by_delay, 0.3) == 0
    assert delay_quantile(by_delay, 0.5) == 3
    assert delay_quantile(by_delay, 0.8) == 3
    assert delay_quantile(by_delay, 0.99) == 9
    assert np.isnan(delay_quantile(by_delay * 0, 0.5))


def test_a_country_is_its_places_sum_or_has_unallocated_cases() -> None:
    # No data report a country later than its places, so a country is
    # their exact sum or holds cases with no place, and nothing else.
    from nowcastfoundation.finetune import PARENTS, country_counts

    counts = _two_places()
    for parent in PARENTS:
        rng = np.random.default_rng(1)
        places, country = country_counts(counts, parent, rng)
        # Reported on the same days as its places, never later.
        assert places["report_date"].equals(country["report_date"])
        if parent == "exact":
            assert places.equals(country)
        else:
            assert places["count"].sum() < country["count"].sum()
    with pytest.raises(ValueError, match="late_parent"):
        country_counts(counts, "late_parent", np.random.default_rng(1))
