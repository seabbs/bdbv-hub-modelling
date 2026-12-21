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
import pytest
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
        "3day_steps",
        "3day_totals",
        "3day_rolling",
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


THREE_DAY = tuple(k for k, a in synthetic.AGGREGATIONS.items() if a.days == 3)


@pytest.mark.parametrize("aggregation", THREE_DAY)
def test_three_day_aggregations_have_daily_releases(aggregation):
    counts = _counts(("P01", "P02"))
    weekly = synthetic.outbreak_tasks(counts, "9-0001", 2, 10)
    tasks = synthetic.outbreak_tasks(
        counts, "9-0001", 2, 10, aggregation=aggregation
    )
    assert [t.vintage for t in tasks] == [t.vintage for t in weekly]
    vintages = sorted(set(tasks[0].daily_history["vintage"]))
    steps = np.diff(pd.to_datetime(vintages)).astype("timedelta64[D]")
    assert (steps == np.timedelta64(1, "D")).all()


@pytest.mark.parametrize("aggregation", ["3day_steps", "3day_totals"])
def test_three_day_totals_end_on_the_origin_and_every_third_day(aggregation):
    counts = _counts(("P01", "P02"))
    weekly = synthetic.outbreak_tasks(counts, "9-0001", 1, 10)[0]
    task = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 10, aggregation=aggregation
    )[0]
    ends = pd.to_datetime(list(task.target_end_dates))
    assert pd.Timestamp(task.vintage) in ends
    assert (np.diff(ends) == np.timedelta64(3, "D")).all()
    # They span the weekly targets' days.
    first = pd.Timestamp(weekly.target_end_dates[0]) - pd.Timedelta(days=6)
    last = pd.Timestamp(weekly.target_end_dates[-1])
    assert first <= ends.min() < first + pd.Timedelta(days=3)
    assert last - pd.Timedelta(days=3) < ends.max() <= last


def test_three_day_rolling_sums_end_on_every_day():
    counts = _counts(("P01", "P02"))
    task = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 10, aggregation="3day_rolling"
    )[0]
    seven = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 10, aggregation="7day"
    )[0]
    assert task.target_end_dates == seven.target_end_dates


@pytest.mark.parametrize("aggregation", THREE_DAY)
def test_three_day_targets_are_scored_on_three_day_sums(aggregation):
    counts = _counts(("P01", "P02"), weeks=20)
    truth = synthetic.truth_table(counts, aggregation).set_index(
        ["location", "target_end_date"]
    )["truth"]
    # A full day has 6 onsets a place, a full 3 days 18.
    assert truth[("P01", "2026-03-04")] == 18
    assert truth[(NATIONAL, "2026-03-04")] == 36


def test_observations_give_three_day_sums_as_reported():
    counts = _counts(("P01", "P02"))
    obs = synthetic.observation_table(
        counts, "9-0001", 2, aggregations=THREE_DAY
    )
    assert set(obs["target"]) == set(THREE_DAY)
    end = str(counts["report_date"].max())
    truth = synthetic.truth_table(counts, "3day_steps")
    label = synthetic.series_label("9-0001", "P01")
    want = truth.loc[truth["location"] == "P01"].set_index("target_end_date")
    for target in THREE_DAY:
        final = obs.loc[
            (obs["as_of_date"] == end)
            & (obs["target"] == target)
            & (obs["location"] == label)
        ].set_index("target_date")
        shared = final.index.intersection(want.index)
        assert len(shared) > 0
        np.testing.assert_array_equal(
            final.loc[shared, "value"], want.loc[shared, "truth"]
        )


def test_each_three_day_aggregation_gives_the_forecaster_its_windows():
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    chronos = FoundationModel("foundation_zeroshot", FROM_DATA, "ragged")
    steps = synthetic.aggregation_model(chronos, "3day_steps")
    assert (steps.source, steps.window_days) == ("3day", 7)
    # Daily counts: the head totals 3-day windows of the daily steps.
    for aggregation in ("3day_totals", "3day_rolling"):
        model = synthetic.aggregation_model(chronos, aggregation)
        assert (model.source, model.window_days) == (FROM_DATA, 3)
    # The other daily aggregations keep the model as it is.
    for aggregation in ("weekly_daily_releases", "7day", "daily"):
        assert synthetic.aggregation_model(chronos, aggregation) is chronos


def test_each_three_day_aggregation_gives_the_walk_three_day_sums():
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    walk = RandomWalkNowcast()
    assert walk.sum_days == 7
    for aggregation in THREE_DAY:
        assert synthetic.aggregation_model(walk, aggregation).sum_days == 3
    assert synthetic.aggregation_model(walk, "7day").sum_days == 7


@dataclass
class _Steps:
    """A sampler of each block's last context step, held flat ahead."""

    def __call__(self, groups, horizon, n, seed):
        del seed
        out = []
        for g in groups:
            last = np.nan_to_num(g["target"][:, -1])
            out.append(
                np.broadcast_to(last[None, :, None], (n, len(last), horizon))
            )
        return out


@pytest.fixture
def head(monkeypatch):
    """The head's window totals: each window's days at the last step."""
    from nowcastfoundation import forecaster

    seen: list = []

    def totals(_pipeline, groups, horizon, windows, levels):
        masks = np.asarray(windows, dtype=bool)
        seen.append((horizon, masks))
        out = []
        for g in groups:
            last = np.nan_to_num(np.atleast_2d(g["target"])[:, -1])
            total = last[:, None] * masks.sum(axis=1)[None, :]
            out.append(np.repeat(total[:, :, None], len(levels), axis=2))
        return out

    class _Head:
        quantiles = (0.1, 0.5, 0.9)

    monkeypatch.setattr(forecaster.backend3, "window_quantiles", totals)
    monkeypatch.setattr(forecaster, "_chronos", lambda *_: _Head())
    return seen


@pytest.mark.parametrize("aggregation", THREE_DAY)
def test_the_forecaster_forecasts_every_three_day_target(aggregation, head):
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    counts = _counts(("P01", "P02"))
    chronos = FoundationModel(
        "foundation_zeroshot", FROM_DATA, "ragged", sample=_Steps()
    )
    model = synthetic.aggregation_model(chronos, aggregation)
    out = synthetic.evaluate(counts, [model], 1, 5, aggregation=aggregation)
    assert set(out["target"]) == {aggregation}
    task = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 5, aggregation=aggregation
    )[0]
    assert set(out["target_date"]) == set(task.target_end_dates)
    assert np.isfinite(out["value"]).all()
    # A 3-day count of 6 onsets a day is near 18, well short of a week's.
    place = out.loc[out["location"] == synthetic.series_label("9-0001", "P01")]
    assert place["value"].median() == pytest.approx(18, rel=0.5)
    if aggregation == "3day_steps":
        # 3-day steps are the source's own: no head windows.
        assert head == []
        return
    # Daily counts: every target past the context is a head window of
    # its days past the context, at most 3 of them in a row.
    assert head
    for horizon, masks in head:
        assert masks.shape[1] == horizon
        assert (masks.sum(axis=1) >= 1).all()
        assert (masks.sum(axis=1) <= 3).all()
        for row in masks:
            days = np.flatnonzero(row)
            assert (np.diff(days) == 1).all()
            # A window wholly past the context has all 3 days.
            if days[0] > 0:
                assert len(days) == 3
        if aggregation == "3day_totals":
            # Non-overlapping windows.
            assert masks.sum(axis=0).max() == 1
        else:
            # A window ending on each day past the context.
            assert len(masks) == horizon
            ends = [np.flatnonzero(row)[-1] for row in masks]
            assert ends == list(range(horizon))


def test_the_walks_three_day_sums_are_sums_of_its_daily_draws():
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    counts = synthetic.hub_codes(_counts(("P01", "P02")))
    # Counts that change from day to day, so the walk has a spread.
    rng = np.random.default_rng(1)
    days = counts["reference_date"].unique()
    scale = dict(zip(days, rng.integers(1, 6, len(days)), strict=True))
    counts["count"] = counts["count"] * counts["reference_date"].map(scale)
    # Targets ending every day, so each 3-day sum has its days' draws.
    task = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 20, aggregation="daily"
    )[0]
    three = RandomWalkNowcast(sum_days=3).forecast(task)
    one = RandomWalkNowcast(sum_days=1).forecast(task)
    keys = ["location", "sample", "target_end_date"]
    one = one.sort_values(keys)
    one["sum3"] = one.groupby(["location", "sample"])["value"].transform(
        lambda v: v.rolling(3).sum()
    )
    got = one.merge(three, on=keys, suffixes=("", "_3")).dropna()
    assert len(got) > 0
    np.testing.assert_allclose(got["sum3"], got["value_3"])


@pytest.mark.parametrize("aggregation", THREE_DAY)
def test_the_copula_fit_has_earlier_three_day_blocks(aggregation):
    from nowcastfoundation import forecaster
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    counts = _counts(("P01", "P02"))
    task = synthetic.outbreak_tasks(
        counts, "9-0001", 1, 5, aggregation=aggregation
    )[0]
    collected: list = []
    chronos = FoundationModel(
        "foundation_zeroshot", FROM_DATA, "ragged", collect=collected
    )
    model = synthetic.aggregation_model(chronos, aggregation)
    with pytest.raises(forecaster._CollectedError):
        model.forecast(task)
    # The task's block, then the blocks at earlier releases.
    assert len(collected) > 1
    # A count row per place.
    for g, _ in collected:
        assert g["target"].shape[0] == len(g["places"])


class _Pipeline:
    """Chronos-3's quantiles from each group's own values; counts rows."""

    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)

    def __init__(self, identity: str | None = "fake") -> None:
        self.rows = 0
        if identity is not None:
            self.cache_identity = identity

    def predict_quantiles(
        self,
        inputs,
        prediction_length,
        quantile_levels,
        batch_size=256,  # noqa: ARG002
    ):
        import torch

        out = []
        for g in inputs:
            target = np.atleast_2d(g["target"])
            self.rows += target.shape[0]
            own = np.nan_to_num(target[:, -7:]).mean(axis=1) + 1.0
            own = own * (1 + 0.01 * np.arange(target.shape[0]))
            step = 1.0 + 0.1 * np.arange(prediction_length)
            z = np.asarray(quantile_levels) - 0.5
            q = own[:, None, None] * step[None, :, None] * (1 + z)[None, None]
            out.append(torch.tensor(q, dtype=torch.float32))
        return out, None


def _window_quantiles(pipeline, groups, horizon, windows, levels):
    """The aggregation head's window totals: each step's median, summed."""
    del pipeline, horizon
    masks = np.asarray(windows, dtype=float)
    z = np.asarray(levels) - 0.5
    out = []
    for g in groups:
        target = np.atleast_2d(g["target"])
        own = np.nan_to_num(target[:, -7:]).mean(axis=1) + 1.0
        total = own[:, None] * masks.sum(axis=1)[None, :]
        out.append(total[:, :, None] * (1 + z)[None, None])
    return out


def test_the_kept_quantiles_give_one_outbreak_s_forecasts_and_couplings(
    monkeypatch, tmp_path
):
    # Daily releases: each origin's coupling forecasts the same blocks at
    # the earlier releases. Kept, they give every forecast and copula
    # fit of predicting them each time; a rerun predicts none.
    pytest.importorskip("torch")
    from nowcastfoundation import forecaster
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    aggregation = "weekly_daily_releases"
    counts = _counts(("P01", "P02"))
    tasks = synthetic.outbreak_tasks(
        counts, "9-0001", 3, 20, aggregation=aggregation
    )

    def run(pipe):
        monkeypatch.setattr(forecaster, "_chronos", lambda *_: pipe)
        monkeypatch.setattr(
            forecaster.backend3, "window_quantiles", _window_quantiles
        )
        chronos = FoundationModel("foundation_zeroshot", FROM_DATA, "ragged")
        model = synthetic.aggregation_model(chronos, aggregation)
        fits = []
        for task in tasks:
            model.forecast(task)
            fits.append(model.copula_fit)
        table = synthetic.evaluate(
            counts, [model], 3, 20, aggregation=aggregation
        )
        return table, fits

    monkeypatch.delenv(forecaster.QUANTILE_CACHE_ENV, raising=False)
    forecaster.clear_quantiles()
    every = _Pipeline(identity=None)
    want, want_fits = run(every)
    assert not want.empty
    assert every.rows > 0

    monkeypatch.setenv(forecaster.QUANTILE_CACHE_ENV, str(tmp_path))
    kept = _Pipeline()
    got, got_fits = run(kept)
    assert 0 < kept.rows < every.rows
    assert got_fits == want_fits
    pd.testing.assert_frame_equal(got, want)

    forecaster.clear_quantiles()
    again = _Pipeline()
    rerun, rerun_fits = run(again)
    assert again.rows == 0
    assert rerun_fits == want_fits
    pd.testing.assert_frame_equal(rerun, want)
    forecaster.clear_quantiles()


def test_foundation_models_take_the_outbreaks_truth_delay():
    from nowcastfoundation.finetune import truth_delay_days
    from nowcastfoundation.forecaster import FROM_DATA, FoundationModel

    counts = _counts(("P01", "P02"))
    chronos = FoundationModel("foundation_zeroshot", FROM_DATA, "ragged")
    got = synthetic.outbreak_model(chronos, counts)
    assert got.truth_delay == truth_delay_days(counts)
    walk = _Constant("walk")
    assert synthetic.outbreak_model(walk, counts) is walk
