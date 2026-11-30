"""One random walk nowcast path for blocks of one day and of seven.

The daily counts (blocks of one day) and the hub weeks (blocks of seven)
run through the same code: the start rule, the pooled walk spread, the
observation model, the silent places and the walk all come from the same
functions. Only the block length differs, and with it the phases: a walk
step is a week, so blocks of one day walk each weekday from its own
anchor. A block after the start whose share reported is below
`Settings.start_share` is drawn from the walk, at either block length.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import nowcastbaselines.baselinenowcast.nowcast as nowcast_mod
import nowcastbaselines.randomwalk as rw
from nowcastbaselines.randomwalk import RandomWalkNowcast
from nowcastbaselines.walk import walk_variance
from nowcastgermany.data import nowcast_tasks, read_triangle
from nowcastutils.base import ForecastTask

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "germany"
    / "germany_covid19_hosp.csv.gz"
)
DATE = "2021-10-13"
"""A Wednesday nowcast date."""


@pytest.fixture(scope="module")
def task() -> ForecastTask:
    triangle = read_triangle(FIXTURE)
    return nowcast_tasks(triangle, DATE, 400, 1, horizons=range(-14, 22))[0]


def _weeks(task: ForecastTask) -> ForecastTask:
    ends = pd.to_datetime(list(task.target_end_dates))
    saturdays = tuple(d.date().isoformat() for d in ends if d.weekday() == 5)
    return dataclasses.replace(task, target_end_dates=saturdays)


SHARED = {
    rw: ("_start_weeks", "sample_count", "phase_walks", "silent_trajectories"),
    nowcast_mod: ("_walk_spreads", "introduction_rates", "silent_places"),
}
"""The functions both block lengths call, by module."""


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def spy(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            seen.append(name)
            return fn(*args, **kwargs)

        return wrapped

    for mod, names in SHARED.items():
        for name in names:
            monkeypatch.setattr(mod, name, spy(name, getattr(mod, name)))
    for name in ("_daily_steps", "_nowcast_steps", "_day_walks"):
        monkeypatch.setattr(rw, name, spy(name, getattr(rw, name)))
    return seen


def test_days_and_weeks_call_the_same_functions(
    task: ForecastTask, calls: list[str]
) -> None:
    # The daily counts and the hub weeks start, pool, observe, introduce
    # and walk through the same functions; the daily path has no walk in
    # days' steps of its own.
    RandomWalkNowcast().daily_quantiles(task, (0.5,))
    daily = set(calls)
    calls.clear()
    RandomWalkNowcast().forecast(_weeks(task))
    weekly = set(calls)
    shared = {n for names in SHARED.values() for n in names}
    assert shared <= daily, shared - daily
    assert shared <= weekly, shared - weekly
    assert not daily & {"_daily_steps", "_nowcast_steps", "_day_walks"}
    assert not hasattr(rw, "_weekday_sigma")


def _day_origin(task: ForecastTask) -> nowcast_mod.Origin:
    model = RandomWalkNowcast()
    model._start(task)
    return model._block_origin(task, 1, 5, True)


def test_the_daily_walk_spread_is_the_weekly_estimate_by_weekday(
    task: ForecastTask,
) -> None:
    # A place that uses its own spread has the weekly estimate's
    # variance: the changes over a week of each weekday's reported count,
    # over the `walk_weeks` weeks to its latest complete day, net of
    # their Poisson noise (`walk.walk_variance`).
    origin = _day_origin(task)
    own = np.flatnonzero(origin.sigma_source < len(origin.snap.locations))
    assert own.size
    weeks = origin.settings.walk_weeks
    for n in own:
        end = int(origin.start[n])
        y = origin.reported[n, max(end - 7 * weeks + 1, 0) : end + 1]
        logs = np.log1p(y)
        v = y / (1.0 + y) ** 2
        want = walk_variance(logs[7:] - logs[:-7], v[7:] + v[:-7])
        assert origin.sigma[n] ** 2 == pytest.approx(want, rel=1e-9), n


def test_daily_silent_places_count_the_weekly_windows(
    task: ForecastTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A place is silent with no case in the `walk_weeks` weeks to the
    # cut-off, and its introduction rate counts those weeks, whatever the
    # block length: blocks of one day count 7 blocks a week.
    seen: dict[str, int] = {}
    for name in ("silent_places", "introduction_rates"):
        fn = getattr(nowcast_mod, name)

        def spy(*args: Any, _fn: Any = fn, _name: str = name) -> Any:
            seen[_name] = int(args[-1])
            return _fn(*args)

        monkeypatch.setattr(nowcast_mod, name, spy)
    origin = _day_origin(task)
    weeks = origin.settings.walk_weeks
    assert seen == {"silent_places": 7 * weeks, "introduction_rates": 7 * weeks}


def _thin_cut_off(origin: nowcast_mod.Origin, row: int) -> nowcast_mod.Origin:
    """Give place `row` a cut-off block reported 0 at a share of 0.002."""
    cw = origin.snap.cut_week(origin.o)
    complete = origin.complete.copy()
    reported = origin.reported.copy()
    point = origin.point.copy()
    complete[row, cw] = 0.002
    reported[row, cw] = 0.0
    # baselinenowcast's fill of 0 reported at F = 0.002, (0 + 1 - F) / F.
    point[row, cw] = (1 - 0.002) / 0.002
    return dataclasses.replace(
        origin, complete=complete, reported=reported, point=point
    )


@pytest.mark.parametrize("period", [1, 7])
def test_a_barely_reported_cut_off_block_is_walked(
    task: ForecastTask, period: int
) -> None:
    # A cut-off block reported 0 at a share of 0.002 would be the chain
    # ladder's 499 with the observation model's spread. It fails the start
    # rule's share, so it is drawn from the walk from the start instead,
    # at either block length: its median stays near the start block's
    # and its spread near the block before's.
    model = RandomWalkNowcast()
    model._start(task)
    origin = model._block_origin(task, period, 5, True)
    row = list(origin.snap.locations).index("CD-BE")
    thin = _thin_cut_off(origin, row)
    values, _ = model.trajectories(thin, task, thin.point)
    cw = origin.snap.cut_week(origin.o)
    q = np.quantile(values[:, row, :], (0.5, 0.975), axis=0)
    anchor = cw - 7 // period
    assert q[0, cw] < 3 * q[0, anchor] + 5
    before = q[1, cw - 1] / max(q[0, cw - 1], 1.0)
    assert q[1, cw] / max(q[0, cw], 1.0) < 2 * before + 1


def test_daily_cut_off_day_spread_stays_near_the_day_before(
    task: ForecastTask,
) -> None:
    # The country sums the states by sample, so one barely reported
    # cut-off day must not lift it or give it a heavy tail at h = 0 or on
    # the cut-off weekday after.
    model = RandomWalkNowcast()
    model._start(task)
    origin = model._block_origin(task, 1, 5, True)
    row = list(origin.snap.locations).index("CD-BE")
    thin = _thin_cut_off(origin, row)
    values, _ = model.trajectories(thin, task, thin.point)
    cw = origin.snap.cut_week(origin.o)
    country = values.sum(axis=1)
    q = np.quantile(country, (0.5, 0.975), axis=0)
    ratio = q[1] / np.maximum(q[0], 1.0)
    for h in (0, 7, 14):
        assert ratio[cw + h] < 1.5 * ratio[cw - 1] + 0.5, h
        assert q[0, cw + h] < 1.5 * q[0, cw - 7] + 10, h
