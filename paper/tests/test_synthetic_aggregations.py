"""The held-out simulations forecast and scored under each aggregation.

Each aggregation is a release cadence, the data the models take and the
target scored, as the deployed forecaster takes them
(`paperdata.synthetic_runner.AGGREGATIONS`).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd
from nowcastutils.base import NATIONAL
from test_synthetic_runner import _Constant, _counts

from paperdata import synthetic_runner as synthetic


@dataclass
class _Daily(_Constant):
    """A constant model with its own daily quantiles."""

    def daily_quantiles(self, task, levels):
        return pd.DataFrame(
            [
                (loc, day, q, self.value + q)
                for loc in (NATIONAL, *task.locations)
                for day in task.target_end_dates
                for q in levels
            ],
            columns=["location", "date", "quantile", "value"],
        )


def test_the_aggregations_are_those_the_forecaster_takes():
    assert set(synthetic.AGGREGATIONS) == {
        "weekly",
        "weekly_counts",
        "weekly_daily_releases",
        "7day",
        "daily",
    }
    assert synthetic.DEFAULT_AGGREGATION == "weekly"


def test_daily_releases_are_every_day_up_to_the_origin():
    counts = _counts(("P01", "P02"))
    weekly = synthetic.outbreak_tasks(counts, "9-0001", 2, 10)
    daily = synthetic.outbreak_tasks(
        counts, "9-0001", 2, 10, aggregation="weekly_daily_releases"
    )
    assert [t.vintage for t in daily] == [t.vintage for t in weekly]
    task = daily[0]
    vintages = sorted(set(task.daily_history["vintage"]))
    steps = np.diff(pd.to_datetime(vintages)).astype("timedelta64[D]")
    assert (steps == np.timedelta64(1, "D")).all()
    assert vintages[-1] == task.vintage
    assert task.target_end_dates == weekly[0].target_end_dates


def test_weekly_counts_leave_the_daily_data_to_the_walks_snapshots():
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    chronos = FoundationModel("foundation_zeroshot", FROM_DATA, "ragged")
    assert synthetic.aggregation_model(chronos, "weekly_counts").source == (
        "weekly"
    )
    assert synthetic.aggregation_model(chronos, "weekly").source == FROM_DATA


def test_rolling_sums_and_daily_counts_end_on_every_day():
    counts = _counts(("P01", "P02"))
    task = synthetic.outbreak_tasks(counts, "9-0001", 1, 10, aggregation="7day")
    ends = pd.to_datetime(list(task[0].target_end_dates))
    assert (np.diff(ends) == np.timedelta64(1, "D")).all()
    weekly = synthetic.outbreak_tasks(counts, "9-0001", 1, 10)[0]
    assert ends.max() == pd.Timestamp(weekly.target_end_dates[-1])
    assert ends.min() == pd.Timestamp(
        weekly.target_end_dates[0]
    ) - pd.Timedelta(days=6)


def test_each_aggregation_is_scored_on_its_own_truth():
    counts = _counts(("P01", "P02"), weeks=20)
    day = synthetic.truth_table(counts, "daily").set_index(
        ["location", "target_end_date"]
    )["truth"]
    week = synthetic.truth_table(counts, "7day").set_index(
        ["location", "target_end_date"]
    )["truth"]
    # A full day has 6 onsets a place, a full 7 days 42.
    assert day[("P01", "2026-03-04")] == 6
    assert week[("P01", "2026-03-04")] == 42
    assert week[(NATIONAL, "2026-03-04")] == 84


def test_evaluate_labels_each_aggregations_target():
    counts = _counts(("P01", "P02"))
    out = synthetic.evaluate(
        counts, [_Constant("flat")], 1, 5, aggregation="7day"
    )
    assert set(out["target"]) == {"7day"}
    assert out["truth"].notna().all()
    default = synthetic.evaluate(counts, [_Constant("flat")], 1, 5)
    assert set(default["target"]) == {"weekly"}


def test_daily_counts_are_each_models_own_daily_quantiles():
    counts = _counts(("P01", "P02"))
    out = synthetic.evaluate(
        counts, [_Daily("daily"), _Constant("flat")], 1, 5, aggregation="daily"
    )
    assert set(out["model"]) == {"daily"}
    assert set(out["target"]) == {"daily"}
    assert out["sample_id"].isna().all()
    assert out["quantile_level"].notna().all()


def test_observations_give_each_aggregations_target():
    counts = _counts(("P01", "P02"))
    obs = synthetic.observation_table(
        counts, "9-0001", 2, aggregations=tuple(synthetic.AGGREGATIONS)
    )
    assert set(obs["target"]) == set(synthetic.AGGREGATIONS)
    end = str(counts["report_date"].max())
    final = obs.loc[(obs["as_of_date"] == end) & (obs["target"] == "7day")]
    truth = synthetic.truth_table(counts, "7day")
    label = synthetic.series_label("9-0001", "P01")
    got = final.loc[final["location"] == label].set_index("target_date")
    want = truth.loc[truth["location"] == "P01"].set_index("target_end_date")
    shared = got.index.intersection(want.index)
    assert len(shared) > 0
    np.testing.assert_array_equal(
        got.loc[shared, "value"], want.loc[shared, "truth"]
    )
    # The weekly aggregations share the weekly totals.
    weekly = obs.loc[obs["target"] == "weekly"].drop(columns="target")
    counts_only = obs.loc[obs["target"] == "weekly_counts"].drop(
        columns="target"
    )
    pd.testing.assert_frame_equal(
        weekly.reset_index(drop=True), counts_only.reset_index(drop=True)
    )
    assert dt.date.fromisoformat(end)


def test_the_further_outbreaks_are_spread_over_the_seeds():
    ids = [f"{seed}-{i:04d}-1" for seed in (1, 2, 3) for i in range(1, 21)]
    picked = synthetic.further_outbreaks(ids, 6)
    assert len(picked) == 6
    assert {p.split("-")[0] for p in picked} == {"1", "2", "3"}
    assert synthetic.further_outbreaks(ids[:4], 6) == ids[:4]


def test_places_of_age_groups_by_place_have_their_totals_everywhere():
    counts = _counts(("CD-01-A1", "CD-01-A2", "CD-02-A1"))
    settings = pd.DataFrame({"outbreak": ["9-0001"], "trajectory": ["flat"]})
    counts = counts.assign(outbreak="9-0001-1")
    place = synthetic.series_label("9-0001-1", "CD-01")
    factors = synthetic.factor_table(counts, settings)
    assert place in set(factors["location"])
    obs = synthetic.observation_table(
        counts, "9-0001-1", 2, aggregations=("weekly", "daily")
    )
    for target in ("weekly", "daily"):
        assert place in set(obs.loc[obs["target"] == target, "location"])
    truth = synthetic.truth_table(counts)
    assert "CD-01" in set(truth["location"])
