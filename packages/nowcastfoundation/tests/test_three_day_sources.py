"""The deployed forecaster's 3-day blocks are the training blocks' own.

A `3day` source lays out 3-day steps, and daily blocks can have a row per
place of its 3-day rolling sums (`rolling3`) or 3-day totals (`3day`),
each built by the builders training uses (`finetune.BINNED`,
`finetune.ROLLING`, `finetune.MIXED`).
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import finetune, forecaster
from nowcastfoundation.forecaster import FoundationModel, layout_block
from nowcastutils.dates import epiweek_end

PLACES = ("A", "B")


def _counts(days: int = 70) -> pd.DataFrame:
    """Daily onsets at two places, reported over a week, rising slowly."""
    rows = []
    first = pd.Timestamp("2026-08-01")
    for t in range(days):
        ref = first + pd.Timedelta(days=t)
        for k, place in enumerate(PLACES):
            for lag, n in ((0, 3 + t // 7), (2, 2 + k), (6, 1)):
                rows.append(
                    {
                        "location": place,
                        "reference_date": ref.date().isoformat(),
                        "report_date": (ref + pd.Timedelta(days=lag))
                        .date()
                        .isoformat(),
                        "count": n,
                    }
                )
    return pd.DataFrame(rows)


CUTOFFS = [
    (pd.Timestamp("2026-08-01") + pd.Timedelta(days=d)).date().isoformat()
    for d in range(1, 45)
]


def _end() -> str:
    cut = dt.date.fromisoformat(CUTOFFS[-1])
    ahead = dt.timedelta(weeks=finetune.AHEAD_WEEKS)
    return (epiweek_end(cut) + ahead).isoformat()


def _rows() -> pd.DataFrame:
    return finetune.releases(_counts(), "daily", CUTOFFS)


def test_the_forecaster_takes_three_day_steps_and_rows():
    assert "3day" in forecaster.SOURCES
    assert set(forecaster.PERIODS["daily"]) == {"rolling7", "rolling3", "3day"}
    # The daily source's default row is still the 7-day rolling sums.
    assert FoundationModel("x", "daily", "ragged").period == "rolling7"
    for row in ("rolling3", "3day"):
        model = FoundationModel("x", "daily", "ragged", aggregate=row)
        assert model.period == row
    assert FoundationModel("x", "3day", "ragged").period is None


def test_an_aggregate_row_the_source_has_not_is_refused():
    with pytest.raises(ValueError, match="aggregate"):
        FoundationModel("x", "weekly", "ragged", aggregate="rolling3")
    # A source read from each task takes any row, for its daily blocks.
    model = FoundationModel(
        "x", forecaster.FROM_DATA, "ragged", aggregate="rolling3"
    )
    assert model.aggregate == "rolling3"
    with pytest.raises(ValueError, match="aggregate"):
        FoundationModel("x", forecaster.FROM_DATA, "ragged", aggregate="bogus")


def test_baselinenowcast_keeps_the_7_day_rows():
    with pytest.raises(ValueError, match="7-day"):
        FoundationModel(
            "x", "daily", "complete", baselinenowcast=True, aggregate="rolling3"
        )


def test_three_day_steps_are_the_training_blocks_bins():
    block = finetune.training_block(_counts(), "3day", PLACES, CUTOFFS)
    assert block is not None
    model = FoundationModel("x", "3day", "ragged")
    tri = model._triangle(_rows(), PLACES, _end())
    lags = int(tri.partial.shape[2])
    assert block["n_covariates"] == len(PLACES) * lags
    start = block["start"]
    assert tri.n_context == start
    group = layout_block(tri, "ragged", PLACES, start)
    np.testing.assert_array_equal(
        group["target"], block["context"][: len(PLACES), :start]
    )
    # Each step is three days, the last ending on the cut-off.
    steps = np.diff(pd.to_datetime(tri.times)).astype("timedelta64[D]")
    assert (steps == np.timedelta64(3, "D")).all()
    assert tri.times[tri.last] == CUTOFFS[-1]


@pytest.mark.parametrize(
    ("source", "row"),
    [("daily+rolling3", "rolling3"), ("daily+3day", "3day")],
)
def test_three_day_rows_are_the_training_blocks_rows(source, row):
    cut_end = (len(pd.date_range("2026-08-01", CUTOFFS[-1])) - 1) % 3
    block = finetune.training_block(
        _counts(), source, PLACES, CUTOFFS, period_end=cut_end
    )
    assert block is not None
    model = FoundationModel("x", "daily", "ragged", aggregate=row)
    tri = model._triangle(_rows(), PLACES, _end())
    start = block["start"]
    assert tri.n_context == start
    period = model._period(tri)
    assert period is not None
    group = layout_block(tri, "ragged", PLACES, start, period)
    want = block["context"][: 2 * len(PLACES), :start]
    np.testing.assert_array_equal(np.isnan(group["target"]), np.isnan(want))
    np.testing.assert_array_equal(
        np.nan_to_num(group["target"]), np.nan_to_num(want)
    )


def test_three_day_totals_end_on_the_cut_off_and_every_third_day():
    model = FoundationModel("x", "daily", "ragged", aggregate="3day")
    tri = model._triangle(_rows(), PLACES, _end())
    period = model._period(tri)
    assert period is not None
    ends = np.flatnonzero(period.ends)
    assert tri.last in ends
    assert (np.diff(ends) == 3).all()
    e = tri.last
    np.testing.assert_array_equal(
        period.totals[:, e], tri.final[:, e - 2 : e + 1].sum(axis=1)
    )
