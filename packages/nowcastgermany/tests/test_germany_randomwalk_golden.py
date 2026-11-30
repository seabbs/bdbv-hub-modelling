"""randomwalknowcast's German 7-day sums, pinned at the task's seed.

The daily counts' forecast walks a week at a time from each weekday's
own anchor. The 7-day sums, the hub's target, do not use that path, so
their quantiles by place and day stay as pinned: the rolling task of a
Wednesday nowcast date (`_rolling`, sums after the cut-off walked in
daily steps) and the same task's Saturdays alone (`forecast`'s weekly
path, as the hub weeks are made).
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastbaselines.randomwalk import RandomWalkNowcast
from nowcastgermany.data import nowcast_tasks, read_triangle
from nowcastutils.base import ForecastTask

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "germany"
    / "germany_covid19_hosp.csv.gz"
)
GOLDEN = Path(__file__).parent / "fixtures" / "randomwalknowcast-7day.csv"
DATE = "2021-10-13"
"""A Wednesday nowcast date."""
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


def _tasks() -> dict[str, ForecastTask]:
    triangle = read_triangle(FIXTURE)
    task = nowcast_tasks(triangle, DATE, 100, 1, horizons=range(-10, 22))[0]
    ends = pd.to_datetime(list(task.target_end_dates))
    saturdays = tuple(d.date().isoformat() for d in ends if d.weekday() == 5)
    return {
        "rolling": task,
        "weeks": dataclasses.replace(task, target_end_dates=saturdays),
    }


def quantiles() -> pd.DataFrame:
    """Each task's quantiles by place and day, as pinned."""
    out = []
    for name, task in _tasks().items():
        draws = RandomWalkNowcast().forecast(task)
        q = (
            draws.groupby(["location", "target_end_date"])["value"]
            .quantile(np.asarray(LEVELS))
            .rename("value")
            .reset_index()
            .rename(columns={"level_2": "quantile"})
        )
        q["target_end_date"] = q["target_end_date"].astype(str)
        q.insert(0, "task", name)
        out.append(q)
    keys = ["task", "location", "target_end_date", "quantile"]
    return pd.concat(out).sort_values(keys).reset_index(drop=True)


def test_seven_day_sums_are_unchanged() -> None:
    got = quantiles()
    if os.environ.get("WRITE_GOLDEN"):
        # Rewrite the pin only on purpose, from the code it pins.
        GOLDEN.parent.mkdir(exist_ok=True)
        got.to_csv(GOLDEN, index=False)
        pytest.skip("golden written")
    want = pd.read_csv(GOLDEN, dtype={"target_end_date": str})
    pd.testing.assert_frame_equal(got, want, check_exact=False, rtol=1e-9)
