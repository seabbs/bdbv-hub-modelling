"""Fine-tuned Chronos-3 on daily releases: daily rows, weekly totals.

The weekly and daily fine-tuned models share one adapter. The weekly one
is a weekly-steps block of the weekly releases, as the zero-shot weekly
model. The daily one is a daily block of the daily releases, one count
row per place, its weeks read from the model's aggregation head; the
two sources are never mixed.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.models import get_model
from nowcastbdbv.backtest import make_tasks
from nowcasteval.backtest import BacktestConfig
from nowcastfoundation import forecaster as foundation
from nowcastfoundation import series_bias
from nowcastfoundation.backends import runtime
from nowcastfoundation.forecaster import (
    FoundationModel,
    HubTriangle,
    layout_block,
)
from nowcastutils.base import ForecastTask

# Two Saturdays, 2026-10-03 and 2026-10-10, in a fortnight of days.
DAYS = [
    str(pd.Timestamp("2026-09-27") + pd.Timedelta(days=i))[:10]
    for i in range(14)
]
PLACES = ["CD", "CD-NK"]


class _HeadPipeline:
    """A stand-in for the model whose weekly totals the head gives."""

    quantiles = (0.1, 0.5, 0.9)


@pytest.fixture(autouse=True)
def head(monkeypatch: pytest.MonkeyPatch) -> list:
    """Every head window's total at zero, each call recorded."""
    from nowcastfoundation.backends import chronos3 as b3

    seen: list = []

    def totals(_pipeline, groups, horizon, windows, levels):
        seen.append((groups, horizon, np.asarray(windows)))
        return [
            np.zeros(
                (np.atleast_2d(g["target"]).shape[0], len(windows), len(levels))
            )
            for g in groups
        ]

    monkeypatch.setattr(b3, "window_quantiles", totals)
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _HeadPipeline())
    return seen


def daily_tri(lags: int = 3) -> HubTriangle:
    final = np.arange(2 * 14, dtype=float).reshape(2, 14)
    partial = np.full((2, 14, lags), 0.5)
    return HubTriangle(DAYS, final, partial, last=13)


def test_a_block_without_periods_names_one_row_per_place():
    group = layout_block(daily_tri(), "ragged", PLACES, 10)
    assert group["target"].shape == (2, 10)
    assert list(group["target_places"]) == [0, 1]


def test_the_cadence_is_read_from_the_task(ft, task: ForecastTask):
    # One model: the daily releases when the task has them, else the
    # weekly releases alone.
    daily = ft.for_task(task)
    assert (ft.source, daily.source) == (foundation.FROM_DATA, "daily")
    weekly = ft.for_task(dataclasses.replace(task, daily_history=None))
    assert weekly.source == "weekly"
    assert weekly.checkpoint == ft.checkpoint


def test_a_complete_block_names_its_places_for_the_series_bias():
    # The fine-tuned baselinenowcast model runs the complete layout through the
    # series bias, which needs each target row's place and its parent.
    tri, start = daily_tri(), 10
    group = layout_block(tri, "complete", PLACES, start)
    assert group["places"] == PLACES
    place, parent, _ = runtime._group_rows(group)
    par = series_bias.parents_of(PLACES)
    assert list(place) == [0, 1]
    assert list(parent) == [par[0], par[1]]


def _ones_sampler(store: list):
    """Draws 1 on every row, keeping each group."""

    def sample(groups, horizon, n, _seed):
        out = []
        for g in groups:
            store.append(g)
            v = np.atleast_2d(g["target"]).shape[0]
            out.append(np.ones((n, v, horizon)))
        return out

    return sample


@pytest.fixture(scope="module")
def task(
    target: pd.DataFrame, delays: pd.DataFrame, daily: pd.DataFrame
) -> ForecastTask:
    rows = target.loc[target["vintage"] == "2026-10-24"]
    real = target.loc[target["kind"] == "real"]
    return make_tasks(
        rows, delays, BacktestConfig(seed=3), history=real, daily=daily
    )[0]


@pytest.fixture
def ft(fake_checkpoint):  # noqa: ARG001 (the fake release)
    return get_model("foundation")


def test_the_weekly_finetuned_model_uses_the_weekly_block_alone(
    task: ForecastTask, fake_checkpoint: str
) -> None:
    store: list = []
    weekly = dataclasses.replace(
        get_model("foundation"),
        source="weekly",
        sample=_ones_sampler(store),
    )
    assert weekly.checkpoint.hash == fake_checkpoint
    weekly.forecast(task)
    group = store[-1]
    assert np.atleast_2d(group["target"]).shape[0] == len(group["places"])
    n_lags = len(group["places"]) * weekly.lag_count(task)
    assert len(group["past_covariates"]) == n_lags


def test_one_forecast_gives_daily_draws_from_the_count_rows_too(
    ft: FoundationModel, task: ForecastTask
) -> None:
    store: list = []
    model = dataclasses.replace(ft, sample=_ones_sampler(store))
    weekly, daily = model.forecast_both(task)
    assert len(store) == 1  # one draw gives both
    pd.testing.assert_frame_equal(weekly, model.forecast(task))
    assert list(daily.columns) == ["location", "date", "sample", "value"]
    group = store[0]
    tri = foundation.hub_triangle(
        task.daily_history, "daily", group["places"], task.target_end_dates[-1]
    )
    future = set(tri.times[tri.n_context :])
    late = daily.loc[daily["date"].isin(future)]
    assert not late.empty
    # The count rows drew 1: daily values come from them as drawn.
    assert (late["value"] == 1.0).all()
    # Every day of the target weeks is there, for every place and sample.
    first = pd.Timestamp(task.target_end_dates[0]) - pd.Timedelta(days=6)
    days = pd.date_range(first, task.target_end_dates[-1]).strftime("%Y-%m-%d")
    assert set(daily["date"]) == set(days)
    assert len(daily) == len(days) * len(group["places"]) * task.n_samples


@pytest.mark.parametrize("source", ["daily", "weekly"])
def test_zero_shot_and_finetuned_get_the_same_block(
    ft: FoundationModel,  # noqa: ARG001 (the fake release)
    task: ForecastTask,
    source: str,
) -> None:
    # Only the weights differ: the same count rows and lag rows,
    # the zero-case places' lags included.
    blocks = []
    for name in ("foundation_zeroshot", "foundation"):
        store: list = []
        model = dataclasses.replace(
            get_model(name), source=source, sample=_ones_sampler(store)
        )
        model.forecast(task)
        blocks.append(store[-1])
    zero, tuned = blocks
    assert zero["places"] == tuned["places"]
    assert zero["target_places"] == tuned["target_places"]
    assert sorted(zero["past_covariates"]) == sorted(tuned["past_covariates"])
    np.testing.assert_array_equal(zero["target"], tuned["target"])


class _LevelPipeline:
    """Quantiles of each series and step: the step index plus the level."""

    quantiles = (0.1, 0.5, 0.9)

    def predict_quantiles(
        self, groups, prediction_length, quantile_levels, **_kw
    ):
        import torch

        out = []
        for g in groups:
            n_var = np.atleast_2d(g["target"]).shape[0]
            step = torch.arange(prediction_length, dtype=torch.float32)
            level = torch.tensor(quantile_levels, dtype=torch.float32)
            out.append((step[:, None] + level[None, :]).expand(n_var, -1, -1))
        return out, None


def test_the_pipeline_interpolates_to_the_hub_levels_itself(monkeypatch):
    # One path: the hub levels go to Chronos-3's predict_quantiles, which
    # interpolates between its own levels; we do not interpolate again.
    pytest.importorskip("torch")
    asked = []

    class Spy(_LevelPipeline):
        def predict_quantiles(
            self, groups, prediction_length, quantile_levels, **kw
        ):
            asked.append(list(quantile_levels))
            return super().predict_quantiles(
                groups, prediction_length, quantile_levels, **kw
            )

    monkeypatch.setattr(foundation, "_chronos", lambda *_: Spy())
    hub = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]
    group = {"target": np.zeros((2, 6))}
    out = foundation.native_sampler(np.array(hub))([group], 3, 1, 0)[0]
    assert asked == [hub]
    assert out.shape == (7, 2, 3)
    np.testing.assert_allclose(
        out[:, 0, :], np.arange(3)[None, :] + np.array(hub)[:, None]
    )
    assert "np.interp" not in Path(foundation.__file__).read_text()


def test_daily_counts_are_the_count_rows_native_quantiles(
    ft: FoundationModel, task: ForecastTask, monkeypatch
) -> None:
    # Path k of the native sampler is the quantile at level k: each day
    # past the context takes its count row's own quantile, from the same
    # block as the 7-day sums.
    store: list = []

    def native(levels, _checkpoint=None, _known=None):
        def sample(groups, horizon, n, _seed):
            assert n == len(levels)
            out = []
            for g in groups:
                store.append(g)
                v = np.atleast_2d(g["target"]).shape[0]
                paths = np.arange(1, n + 1, dtype=float)[:, None, None]
                out.append(np.broadcast_to(paths, (n, v, horizon)).copy())
            return out

        return sample

    monkeypatch.setattr(foundation, "native_sampler", native)
    levels = [0.1, 0.5, 0.9]
    out = ft.daily_quantiles(task, levels)
    assert out is not None
    assert list(out.columns) == ["location", "date", "quantile", "value"]
    group = store[0]
    tri = foundation.hub_triangle(
        task.daily_history, "daily", group["places"], task.target_end_dates[-1]
    )
    late = out.loc[out["date"].isin(set(tri.times[tri.n_context :]))]
    assert not late.empty
    want = late["quantile"].map({q: k + 1.0 for k, q in enumerate(levels)})
    np.testing.assert_array_equal(late["value"], want)
    # The complete layout's count rows are the daily counts themselves:
    # its daily quantiles are their own too, from the same prediction.
    store.clear()
    whole = get_model("foundation_zeroshot_complete").daily_quantiles(
        task, levels
    )
    assert whole is not None
    last = sorted(whole["date"].unique())[-7:]
    tail = whole.loc[whole["date"].isin(last)]
    assert not tail.empty
    want = tail["quantile"].map({q: k + 1.0 for k, q in enumerate(levels)})
    np.testing.assert_array_equal(tail["value"], want)
    # The weekly source has no daily counts: a task with weekly releases
    # only gives none.
    weekly_only = dataclasses.replace(task, daily_history=None)
    assert (
        get_model("foundation_zeroshot_complete").daily_quantiles(
            weekly_only, levels
        )
        is None
    )
