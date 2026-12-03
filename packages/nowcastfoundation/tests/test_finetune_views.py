"""A view of a training block is laid out as a forecast lays out its views.

A forecast over the block limit slices each view from the triangle of the
whole block (`FoundationModel`, `_sub`), so a release with rows for any of
the block's places has a lag cell for every place of a view. The outbreak is
simulation 33300-0008 to 15 March 2026; place P04's first onset is on
5 February and its first report on 10 February.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import releases, training_block
from nowcastfoundation.forecaster import _sub, hub_triangle, layout_block
from nowcastutils.base import NATIONAL

DATA = Path(__file__).parent / "data" / "subtree-view-33300-0008.csv.gz"
CUT = "2026-02-20"
END = "2026-03-21"


def _counts() -> pd.DataFrame:
    return pd.read_csv(DATA).drop(columns=["outbreak", "timestep"])


def _system(counts: pd.DataFrame) -> tuple[str, ...]:
    leaves = sorted(counts["location"].unique())
    groups = sorted({p.split("-")[0] for p in leaves})
    return (NATIONAL, *groups, *leaves)


def _days(counts: pd.DataFrame) -> list[str]:
    first = counts["reference_date"].min()
    return [d.date().isoformat() for d in pd.date_range(first, CUT)]


def _lags(block: dict) -> np.ndarray:
    """A block's lag series in the context, as `[series, steps]`."""
    t = block["n_targets"]
    return block["context"][t : t + block["n_covariates"], : block["start"]]


def test_a_views_lag_cells_are_the_whole_blocks_as_a_forecast_reads_them() -> (
    None
):
    counts = _counts()
    system = _system(counts)
    view = ("P04", *(p for p in system if p.startswith("P04-")))
    days = _days(counts)
    whole = training_block(
        counts, "daily", system, days, totals=True, truth_delay=14
    )
    part = training_block(
        counts,
        "daily",
        view,
        days,
        totals=True,
        truth_delay=14,
        system=system,
    )
    assert whole is not None
    assert part is not None
    lags = whole["n_covariates"] // len(system)
    rows = releases(counts, "daily", days, totals=True)
    tri = hub_triangle(rows, "daily", system, END, max_lag=lags)
    start = tri.n_context
    group = layout_block(_sub(tri, system, view), "ragged", view, start)
    expected = np.stack(list(group["past_covariates"].values()))
    assert part["start"] == whole["start"] == start
    np.testing.assert_array_equal(_lags(part), expected.astype(np.float32))
