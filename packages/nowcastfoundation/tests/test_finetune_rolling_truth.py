"""Training targets are the rolling truth the evaluations score against.

Each step's target is its count as reported $T$ days after the step ends,
with $T$ each simulation's 98% reporting delay, the validation-loss scoring's.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import finetune
from nowcastfoundation.finetune import (
    releases,
    rolling_counts,
    training_block,
    truth_delay_days,
)
from nowcastutils.base import NATIONAL


def _late() -> pd.DataFrame:
    """Two places, onsets 10-05 to 10-14, reported 0, 3 and 9 days on.

    A reports one case at each delay, B two, so a day's count is 2 for A
    and 4 for B by 5 days on, and 3 and 6 once every report is in.
    """
    rows = []
    for place, scale in (("A", 1), ("B", 2)):
        for onset in pd.date_range("2026-10-05", "2026-10-14"):
            for delay in (0, 3, 9):
                report = onset + pd.Timedelta(days=delay)
                rows.append((place, onset, report, scale))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def _days(first: str, n: int) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(first, periods=n)]


def test_a_step_counts_what_was_reported_t_days_after_it_ends() -> None:
    rows = releases(_late(), "daily", ["2026-10-10", "2026-10-30"])
    got = rolling_counts(rows, "daily", (NATIONAL, "A", "B"), ["2026-10-05"], 5)
    # The release on or before 10-10 holds the reports at 0 and 3 days.
    assert got.tolist() == [[6.0], [2.0], [4.0]]


def test_the_first_release_after_is_taken_when_asked() -> None:
    rows = releases(_late(), "daily", ["2026-10-08", "2026-10-30"])
    places = (NATIONAL,)
    before = rolling_counts(rows, "daily", places, ["2026-10-05"], 4)
    after = rolling_counts(
        rows, "daily", places, ["2026-10-05"], 4, first_after=True
    )
    assert before.tolist() == [[6.0]]
    assert after.tolist() == [[9.0]]


def test_a_step_with_no_release_that_late_is_missing() -> None:
    rows = releases(_late(), "daily", ["2026-10-10"])
    got = rolling_counts(rows, "daily", (NATIONAL,), ["2026-10-09"], 5)
    assert np.isnan(got).all()


def test_a_window_sums_its_days_as_reported_t_days_after_its_last() -> None:
    rows = releases(_late(), "daily", ["2026-10-16", "2026-10-30"])
    got = rolling_counts(rows, "daily", ("A",), ["2026-10-11"], 5, window=7)
    # Days 10-05 to 10-11 by 10-16: 10-05 to 10-07 have their 9-day
    # report (3 each), 10-08 to 10-11 not yet (2 each).
    assert got.tolist() == [[3 * 3 + 4 * 2.0]]


def test_the_truth_delay_is_the_scored_98pc_reporting_delay() -> None:
    # Delays of 0, 3 and 9 days, a third each: 98% are in by 9 days.
    assert truth_delay_days(_late()) == 9
    assert truth_delay_days(_late(), 0.5) == 3


def _block(source: str, truth_delay: int | None) -> dict:
    return training_block(
        _late(),
        source,
        (NATIONAL, "A", "B"),
        ["2026-10-07", "2026-10-09"],
        max_lag=3,
        truth_delay=truth_delay,
    )


def test_daily_targets_are_the_counts_reported_t_days_on() -> None:
    block = _block("daily", 5)
    start, x = block["start"], block["context"]
    # Onset days 10-07 to 10-14 are the horizon's first 8 steps: by 5
    # days on each has its 0- and 3-day reports, not its 9-day one.
    assert x[0, start : start + 8].tolist() == [6.0] * 8
    assert x[1, start : start + 8].tolist() == [2.0] * 8
    # 10-15 to 10-18 have no cases by 5 days on.
    assert np.all(x[:3, start + 8 : start + 12] == 0.0)
    assert block["truth_delay"] == 5


def test_targets_due_after_the_last_report_are_masked() -> None:
    block = _block("daily", 5)
    start, x = block["start"], block["context"]
    # The last report is on 10-23, so a day after 10-18 is not reported
    # 5 days on in the simulation: its target is missing, not its final
    # count, as the validation-loss scoring leaves it out.
    days = _days("2026-10-07", x.shape[1] - start)
    late = np.array([d > "2026-10-18" for d in days])
    assert late.any()
    assert np.isnan(x[:3, start:][:, late]).all()
    assert np.isfinite(x[:3, start:][:, ~late]).all()


def test_aggregate_targets_due_after_the_last_report_are_masked() -> None:
    block = _block("daily+rolling7", 5)
    start, x = block["start"], block["context"]
    days = _days("2026-10-07", x.shape[1] - start)
    late = np.array([d > "2026-10-18" for d in days])
    assert np.isnan(x[3:6, start:][:, late]).all()


def test_a_block_with_every_target_masked_is_skipped() -> None:
    # Cut on the last report with T past it: nothing ahead is known.
    block = training_block(
        _late(),
        "daily",
        (NATIONAL, "A", "B"),
        ["2026-10-23"],
        max_lag=3,
        ahead_weeks=0,
        truth_delay=30,
    )
    assert block is None


def test_targets_take_the_shared_truth_rule(monkeypatch) -> None:
    import nowcastutils.truth as shared

    calls = []
    real = shared.truth_release

    def spy(*args, **kwargs):
        calls.append(kwargs.get("first_after", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(shared, "truth_release", spy)
    _block("daily", 5)
    assert calls == [False]


def test_a_week_is_reported_t_days_after_its_saturday() -> None:
    rows = releases(_late(), "weekly", ["2026-10-15", "2026-10-30"])
    got = rolling_counts(rows, "weekly", ("A",), ["2026-10-10"], 5)
    # Week to 10-10 by 10-15: onsets 10-05 and 10-06 have all three
    # reports (3 each in A), 10-07 to 10-10 two (2 each).
    assert got.tolist() == [[3 + 3 + 4 * 2.0]]


def _weeks() -> pd.DataFrame:
    """Two places, onsets over five weeks, reported 0, 3 and 9 days on."""
    rows = []
    for onset in pd.date_range("2026-09-01", "2026-10-05"):
        for place, n in (("A", 3), ("B", 5)):
            for delay in (0, 3, 9):
                rows.append((place, onset, onset + pd.Timedelta(days=delay), n))
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def test_weekly_targets_are_reported_t_days_after_each_week() -> None:
    counts = _weeks()
    places = (NATIONAL, "A", "B")
    block = training_block(
        counts,
        "weekly",
        places,
        ["2026-09-16", "2026-09-23", "2026-09-30"],
        max_lag=2,
        truth_delay=5,
    )
    start, x = block["start"], block["context"]
    # Steps are the weeks ending on Saturdays from 09-05.
    weeks = [
        d.strftime("%Y-%m-%d")
        for d in pd.date_range("2026-09-05", periods=x.shape[1], freq="7D")
    ][start:]
    # Weeks due after the last report, 10-14, are masked.
    due = sorted(
        (pd.Timestamp(w) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        for w in weeks
        if pd.Timestamp(w) + pd.Timedelta(days=5) <= pd.Timestamp("2026-10-14")
    )
    rows = releases(counts, "weekly", due)
    want = rolling_counts(rows, "weekly", places, weeks, 5)
    np.testing.assert_allclose(x[:3, start:], want)
    final = rolling_counts(
        releases(counts, "weekly", ["2027-06-30"]),
        "weekly",
        places,
        weeks,
        90,
        first_after=True,
    )
    assert (want < final).any()


def test_the_default_truth_delay_is_the_simulations_own() -> None:
    block = _block("daily", None)
    assert block["truth_delay"] == truth_delay_days(_late())


@pytest.mark.parametrize("source", ["daily+rolling7", "daily+weekly"])
def test_aggregate_rows_ahead_are_window_sums_reported_t_days_on(
    source,
) -> None:
    block = _block(source, 5)
    start, x = block["start"], block["context"]
    n = 3
    sums = x[n : 2 * n, start:]
    days = _days("2026-10-05", x.shape[1])[start:]
    rows = releases(
        _late(),
        "daily",
        sorted(
            {
                (pd.Timestamp(d) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
                for d in days
            }
        ),
    )
    window = 7
    want = rolling_counts(rows, "daily", (NATIONAL, "A", "B"), days, 5, window)
    have = np.isfinite(sums)
    assert have.any()
    np.testing.assert_allclose(sums[have], want[have])


def test_simulated_targets_go_through_the_shared_rule(monkeypatch) -> None:
    calls = []
    real = finetune.rolling_counts

    def spy(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(finetune, "rolling_counts", spy)
    _block("daily+rolling7", 5)
    assert calls == ["daily", "daily"]


class _Run:
    """A model laid out on fixed releases, as `realtasks.truth_of` reads."""

    def __init__(self, rows: pd.DataFrame, source: str) -> None:
        self.rows, self.source = rows, source

    def for_task(self, _task):
        return self

    def _rows(self, _task):
        return self.rows, (NATIONAL, "A", "B"), ["2026-10-24"]


def test_real_data_targets_are_reported_their_studys_delay_on(
    monkeypatch,
) -> None:
    from nowcastfoundation.finetune import realtasks

    calls = []
    real = finetune.rolling_counts

    def spy(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(finetune, "rolling_counts", spy)
    rows = releases(_late(), "daily", _days("2026-10-05", 26))
    truth = realtasks.truth_of(_Run(rows, "daily"), None, "2026-10-25", 5)
    assert calls == ["daily", "daily"]
    got = truth.rows(("A", "B"), ["2026-10-05", "2026-10-14"])
    # By 5 days on each day has its 0- and 3-day reports only.
    assert got.tolist() == [[2.0, 2.0], [4.0, 4.0]]
    sums = truth.rows(("A",), ["2026-10-11"], sums=True)
    assert sums.tolist() == [[3 * 3 + 4 * 2.0]]
    # No release is 5 days after the last day.
    assert np.isnan(truth.rows(("A",), ["2026-10-29"])).all()


def test_real_data_truth_can_take_the_first_release_after() -> None:
    from nowcastfoundation.finetune import realtasks

    rows = releases(_late(), "daily", ["2026-10-08", "2026-10-30"])
    late = realtasks.truth_of(
        _Run(rows, "daily"), None, "2026-10-25", 4, first_after=True
    )
    assert late.rows(("A",), ["2026-10-05"]).tolist() == [[3.0]]
