"""The baselinenowcast variants: its nowcast, then Chronos-3."""

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from nowcastgermany.data import ALL_AGES, GERMANY

NOWCAST = "2021-11-22"
HORIZONS = tuple(range(-28, 29))


def _triangle(
    days: int = 200, delay: int = 40, weekday: float = 0.0
) -> pd.DataFrame:
    # Two states and Germany their sum, each day's count reported over
    # `delay` days with a geometric delay, as cumulative report rows.
    rng = np.random.default_rng(1)
    last = dt.date.fromisoformat(NOWCAST)
    share = 0.85 ** np.arange(delay + 1)
    share /= share.sum()
    rows = []
    totals: dict[tuple[str, str], int] = {}
    for state, level in (("DE-BB", 40.0), ("DE-BE", 90.0)):
        for i in range(days):
            day = last - dt.timedelta(days=days - 1 - i)
            # `weekday`: weekends report that share fewer cases, as
            # German hospitalisations by report date do.
            dip = 1 - weekday * (day.weekday() >= 5)
            final = rng.poisson(level * dip * (1 + 0.2 * np.sin(i / 9)))
            seen = np.cumsum(rng.multinomial(final, share))
            for d in range(delay + 1):
                report = day + dt.timedelta(days=d)
                if report > last:
                    break
                key = (day.isoformat(), report.isoformat())
                totals[key] = totals.get(key, 0) + int(seen[d])
                rows.append((day.isoformat(), state, report, int(seen[d])))
    out = [
        {
            "reference_date": r,
            "location": s,
            "age_group": ALL_AGES,
            "report_date": rep.isoformat(),
            "confirm": c,
        }
        for r, s, rep, c in rows
    ]
    out += [
        {
            "reference_date": r,
            "location": GERMANY,
            "age_group": ALL_AGES,
            "report_date": rep,
            "confirm": c,
        }
        for (r, rep), c in totals.items()
    ]
    return pd.DataFrame(out)


pytest.importorskip("jax")
pytestmark = pytest.mark.usefixtures("zero_head")


def _capture(store):
    def sample(groups, horizon, n, _seed):
        store.extend(groups)
        return [
            np.zeros((n, np.atleast_2d(g["target"]).shape[0], horizon))
            for g in groups
        ]

    return sample


@pytest.fixture(scope="module")
def task():
    from nowcastgermany.data import nowcast_tasks

    return nowcast_tasks(_triangle(), NOWCAST, 4, 7, horizons=HORIZONS)[0]


def test_both_baselinenowcast_variants_are_registered():
    from bdbvhub.models import get_model

    zero = get_model("foundation_zeroshot_baselinenowcast")
    assert (zero.layout, zero.source, zero.baselinenowcast) == (
        "complete",
        "data",
        True,
    )
    from nowcastutils.base import list_models

    assert "foundation_baselinenowcast" in {s.name for s in list_models()}


def test_the_context_is_the_median_nowcast_to_the_cut_off(task):
    # Chronos-3 sees each place's counts corrected by the median of
    # baselinenowcast's nowcast draws, up to and with the cut-off day, and
    # forecasts from the day after it.
    from bdbvhub.models import get_model
    from nowcastfoundation.forecaster import baselinenowcast_draws

    store: list = []
    model = dataclasses.replace(
        get_model("foundation_zeroshot_baselinenowcast"), sample=_capture(store)
    )
    model.forecast_both(task)
    group = store[-1]
    run = model.for_task(task)
    rows, places, weeks = run._rows(task)
    tri = run._triangle(rows, places, weeks[-1])
    _, draws = baselinenowcast_draws(tri, places, task, run.stream or run.name)
    target = np.atleast_2d(group["target"])
    # Count rows are the places in the block's order: the country first.
    place = next(iter(task.locations))
    row = 1 + list(task.locations).index(place)
    i = list(places).index(place)
    median = np.median(draws[:, i, :], axis=0)
    at = tri.times.index(str(task.cutoff)[:10])
    assert target[row, -1] == pytest.approx(median[at], rel=1e-5)
    assert target[row, -10] == pytest.approx(median[at - 9], rel=1e-5)
    # The context's last day is the cut-off, at least what is reported.
    reported = task.daily_history.loc[
        (task.daily_history["vintage"] == task.cutoff)
        & (task.daily_history["location"] == place)
    ].set_index("onset_date")["observed"]
    assert target[row, -1] >= reported.get(task.cutoff, 0.0)


@pytest.fixture(scope="module")
def many():
    from nowcastgermany.data import nowcast_tasks

    return nowcast_tasks(_triangle(), NOWCAST, 300, 7, horizons=HORIZONS)[0]


def test_the_nowcast_days_carry_the_walk_s_daily_draws(many):
    # Each sample's days to the cut-off are randomwalknowcast's draws of
    # blocks of one day, the one nowcast the 7-day sums come from too;
    # the country, not a task place, is its provinces' sum by sample.
    from bdbvhub.models import get_model
    from nowcastbaselines.randomwalk import RandomWalkNowcast
    from nowcastfoundation.forecaster import baselinenowcast_draws
    from nowcastutils.base import NATIONAL

    model = get_model("foundation_zeroshot_baselinenowcast")
    run = model.for_task(many)
    rows, places, weeks = run._rows(many)
    tri = run._triangle(rows, places, weeks[-1])
    _, draws = baselinenowcast_draws(tri, places, many, run.stream or run.name)
    days, walk = RandomWalkNowcast().daily_nowcast(many)
    cutoff = str(many.cutoff)[:10]
    assert days[-1] == cutoff
    at = tri.times.index(cutoff)
    for j, place in enumerate(many.locations):
        i = list(places).index(place)
        np.testing.assert_array_equal(
            draws[:, i, at], walk[:, j, days.index(cutoff)]
        )
    assert draws[:, list(places).index(place), at].std() > 0
    kids = [list(places).index(p) for p in many.locations]
    np.testing.assert_allclose(
        draws[:, list(places).index(NATIONAL), at],
        draws[:, kids, at].sum(axis=1),
    )
    # Reproducible from the task, and the same for either variant.
    _, again = baselinenowcast_draws(tri, places, many, "other")
    np.testing.assert_array_equal(draws, again)


def test_zones_keep_the_daily_port_behind_one_switch():
    from nowcastfoundation import forecaster

    assert forecaster.ZONE_NOWCAST == "baselinenowcast"
    assert forecaster.ZONE_NOWCASTS == ("baselinenowcast",)


def _sums_to_cut_off(model, task, labels, draws):
    # Each target to the cut-off is the walk nowcast's draw, rounded, and
    # the country the sum of its provinces by sample.
    from nowcastutils.base import NATIONAL

    weekly, _ = model.forecast_both(task)
    cutoff = str(task.cutoff)[:10]
    past = [w for w in task.target_end_dates if w <= cutoff]
    assert past
    want = np.maximum(np.round(draws), 0.0)
    for w in past:
        k = labels.index(w)
        for j, loc in enumerate([*task.locations, NATIONAL]):
            got = (
                weekly.loc[
                    (weekly["location"] == loc)
                    & (weekly["target_end_date"] == w)
                ]
                .sort_values("sample")["value"]
                .to_numpy()
            )
            if loc == NATIONAL:
                expect = want[:, :, k].sum(axis=1)
            else:
                expect = want[:, j, k]
            np.testing.assert_allclose(got, expect)
    k = labels.index(past[-1])
    assert want[:, :, k].std(axis=0).min() > 0


def test_the_7_day_sums_to_the_cut_off_are_the_walk_nowcast(many):
    # The 7-day sums to the cut-off are randomwalknowcast's 7-day nowcast
    # draws, and Chronos-3's context holds one count series a place.
    from bdbvhub.models import get_model
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    store: list = []
    model = dataclasses.replace(
        get_model("foundation_zeroshot_baselinenowcast"),
        sample=_capture(store),
    )
    days, draws = RandomWalkNowcast().rolling_nowcast(many)
    _sums_to_cut_off(model, many, days, draws)
    assert days[-1] == str(many.cutoff)[:10]
    target = np.atleast_2d(store[-1]["target"])
    assert target.shape[0] == 1 + len(many.locations)


def test_hub_week_targets_take_the_walk_weekly_nowcast():
    # A task of hub weeks takes the walk's nowcast of hub weeks.
    from bdbvhub.models import get_model
    from nowcastbaselines.randomwalk import RandomWalkNowcast
    from nowcastgermany.data import nowcast_tasks

    task = nowcast_tasks(_triangle(), NOWCAST, 200, 7, horizons=(-9, -2, 5))[0]
    model = dataclasses.replace(
        get_model("foundation_zeroshot_baselinenowcast"), sample=_capture([])
    )
    weeks, draws = RandomWalkNowcast().weekly_nowcast(task)
    _sums_to_cut_off(model, task, weeks, draws)


LEVELS = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)


SEEN: list = []


def _fake_native(levels, *_args, **_kwargs):
    # Chronos-3's native quantiles without Chronos-3: path k is level k
    # everywhere, so they are monotone in the level.
    def sample(groups, horizon, _n, _seed):
        SEEN.extend(groups)
        return [
            np.broadcast_to(
                np.asarray(levels, float)[:, None, None],
                (len(levels), np.atleast_2d(g["target"]).shape[0], horizon),
            ).copy()
            for g in groups
        ]

    return sample


def _monotone(table, key):
    ordered = table.sort_values([*key, "quantile"])
    steps = ordered.groupby(key)["value"].diff().dropna()
    return bool((steps >= -1e-9).all())


@pytest.fixture(scope="module")
def own_quantiles(many, module_zero_head):  # noqa: ARG001
    # The model's own quantiles, 7-day and daily, with a fake Chronos-3.
    from bdbvhub.models import get_model
    from nowcastfoundation import forecaster

    mp = pytest.MonkeyPatch()
    mp.setattr(forecaster, "native_sampler", _fake_native)
    try:
        model = get_model("foundation_zeroshot_baselinenowcast")
        weekly = model.quantiles(many, LEVELS)
        daily = model.daily_quantiles(many, LEVELS)
    finally:
        mp.undo()
    return model, weekly, daily


def test_own_quantiles_are_monotone_in_the_level(own_quantiles):
    # Every row, nowcast and forecast, is a quantile forecast: its values
    # do not fall as the level rises.
    _, weekly, daily = own_quantiles
    assert _monotone(weekly, ["location", "target_end_date"])
    assert _monotone(daily, ["location", "date"])


def test_own_7_day_nowcast_quantiles_are_the_walk_quantiles(
    many, own_quantiles
):
    # The 7-day sums to the cut-off are the sample quantiles of all the
    # walk's draws for the task (randomwalknowcast's nowcast), rounded as
    # its draws are, the country the sum of its provinces by sample.
    from nowcastbaselines.randomwalk import RandomWalkNowcast
    from nowcastutils.base import NATIONAL

    _, weekly, _ = own_quantiles
    days, draws = RandomWalkNowcast().rolling_nowcast(many)
    assert draws.shape[0] == many.n_samples
    want = np.maximum(np.round(draws), 0.0)
    cutoff = str(many.cutoff)[:10]
    past = [w for w in many.target_end_dates if w <= cutoff]
    assert past
    for w in past:
        k = days.index(w)
        for j, loc in enumerate([*many.locations, NATIONAL]):
            got = (
                weekly.loc[
                    (weekly["location"] == loc)
                    & (weekly["target_end_date"] == w)
                ]
                .sort_values("quantile")["value"]
                .to_numpy()
            )
            cell = (
                want[:, :, k].sum(axis=1) if loc == NATIONAL else want[:, j, k]
            )
            np.testing.assert_allclose(got, np.quantile(cell, LEVELS))


def test_own_daily_nowcast_quantiles_are_baselinenowcast_quantiles(
    many, own_quantiles
):
    # Each day to the cut-off is the sample quantile of all
    # baselinenowcast's draws for the task.
    from nowcastfoundation.forecaster import baselinenowcast_draws

    model, _, daily = own_quantiles
    run = model.for_task(many)
    rows, places, weeks = run._rows(many)
    tri = run._triangle(rows, places, weeks[-1])
    _, draws = baselinenowcast_draws(tri, places, many, run.stream or run.name)
    assert draws.shape[0] == many.n_samples
    cutoff = str(many.cutoff)[:10]
    past = daily.loc[daily["date"] <= cutoff]
    assert not past.empty
    for (place, day), cell in past.groupby(["location", "date"]):
        i, t = list(places).index(place), tri.times.index(day)
        want = np.quantile(draws[:, i, t], LEVELS)
        got = cell.sort_values("quantile")["value"].to_numpy()
        np.testing.assert_allclose(got, np.maximum(want, 0.0), rtol=1e-9)


def test_own_quantiles_forecast_on_the_median_of_all_draws(many, own_quantiles):
    # Chronos-3's context in the quantile pass is the one the draws see,
    # the median of all the task's nowcast draws, not of one per level, so
    # prefetched quantiles (`prefetch`, keyed by the context) are reused.
    from nowcastfoundation.forecaster import group_key

    model, _, _ = own_quantiles
    store: list = []
    dataclasses.replace(model, sample=_capture(store)).forecast_both(many)
    assert SEEN
    assert len(SEEN) % len(store) == 0
    for got, want in zip(SEEN[-len(store) :], store, strict=True):
        np.testing.assert_allclose(
            np.atleast_2d(got["target"]), np.atleast_2d(want["target"])
        )
        assert group_key(got, 7) == group_key(want, 7)


def test_a_triangle_of_zeros_leaves_baselinenowcast_unavailable():
    # With only zeros reported recently, randomwalknowcast's walk has no
    # spread: the model is unavailable for that task, so a backtest skips
    # it, rather than failing the run (a sparse simulation).
    from bdbvhub.models import get_model
    from nowcastgermany.data import nowcast_tasks
    from nowcastutils.base import ModelUnavailableError

    tri = _triangle()
    recent = tri["reference_date"] >= "2021-08-01"
    zeros = tri.assign(confirm=tri["confirm"].where(~recent, 0))
    task = nowcast_tasks(zeros, NOWCAST, 4, 7, horizons=HORIZONS)[0]
    model = dataclasses.replace(
        get_model("foundation_zeroshot_baselinenowcast"), sample=_capture([])
    )
    with pytest.raises(ModelUnavailableError, match="walk spread"):
        model.forecast_both(task)
