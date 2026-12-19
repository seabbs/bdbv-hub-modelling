"""The deployed forecaster's 3-day blocks are the training blocks' own.

A `3day` source lays out 3-day steps, built by the builder training uses
(`finetune.BINNED`).
"""

import datetime as dt

import numpy as np
import pandas as pd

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


def test_the_forecaster_takes_three_day_steps():
    assert "3day" in forecaster.SOURCES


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
