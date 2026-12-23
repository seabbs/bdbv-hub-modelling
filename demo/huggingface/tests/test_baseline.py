"""The simple model the demo is scored against."""

import io

import numpy as np
import pandas as pd
import pytest

import app
import baseline
import model
import triangle as tr


def opened(name):
    return tr.read(app.example(name), date=app.OPENING[name][-1])


@pytest.mark.parametrize("name", list(app.EXAMPLES.values()))
def test_it_covers_the_same_dates_places_and_quantiles(name):
    tri = opened(name)
    ahead = 2 if tri.step == "week" else 14
    out = baseline.forecast(tri, ahead)
    assert list(out.columns) == list(model.COLUMNS)
    assert set(out["location"]) == set(tri.places)
    assert sorted(out["quantile_level"].unique()) == list(model.LEVELS)
    freq = pd.Timedelta(days=7 if tri.step == "week" else 1)
    assert out["reference_date"].max() == tri.dates[-1] + ahead * freq
    assert (out.loc[out["steps_ahead"] == 0, "type"] == "nowcast").all()
    wide = out.pivot_table(
        index=["location", "reference_date"],
        columns="quantile_level",
        values="value",
    )
    assert (np.diff(wide.to_numpy(), axis=1) >= 0).all()


@pytest.mark.parametrize("name", ["simulated-daily", "simulated-weekly"])
def test_reports_after_the_nowcast_date_change_nothing(name):
    text, date = app.example(name), app.OPENING[name][0]
    rows = pd.read_csv(io.StringIO(text))
    later = rows["report_date"] > date
    assert later.any()
    rows.loc[later, "count"] = 3 * rows.loc[later, "count"] + 5
    ahead = 2 if name == "simulated-weekly" else 14
    seen, changed = (
        baseline.forecast(tr.read(t, date=date), ahead)
        for t in (text, rows.to_csv(index=False))
    )
    pd.testing.assert_frame_equal(seen, changed)


def test_weekly_counts_are_filled_in_for_their_delay():
    # Half of each week's cases come in its first week, the rest next, so
    # the last week's count is nowcast at about double.
    half = 200 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.4, 20)))
    ends = pd.date_range("2026-01-03", periods=20, freq="7D")
    rows = [
        f"{e.date()},{(e + pd.Timedelta(weeks=d)).date()},{half[i]:.0f}"
        for i, e in enumerate(ends)
        for d in (0, 1)
        if e + pd.Timedelta(weeks=d) <= ends[-1]
    ]
    tri = tr.read("\n".join(["reference_date,report_date,count", *rows]))
    out = baseline.forecast(tri, 1)
    now = out[(out["steps_ahead"] == 0) & (out["quantile_level"] == 0.5)]
    assert now["value"].item() == pytest.approx(2 * half[-1], rel=0.2)


def test_it_is_the_registered_random_walk_nowcast():
    # On daily data it is given only the triangle's own releases.
    from nowcastbaselines.randomwalk import RandomWalkNowcast
    from nowcastutils.base import ForecastTask
    from test_model import releases

    tri = opened("simulated-daily")
    history = releases(tri).assign(location="XX-01")
    cut = str(tri.dates[-1].date())
    days = pd.date_range(tri.dates[-1], periods=15)
    task = ForecastTask(
        vintage=cut,
        reference_date=tri.dates[-1].date(),
        kind="real",
        cutoff=cut,
        target=history.iloc[:0],
        delays=None,
        locations=("XX-01",),
        target_end_dates=tuple(str(d.date()) for d in days),
        n_samples=baseline.DRAWS,
        daily_history=history,
    )
    want = RandomWalkNowcast().daily_quantiles(task, model.LEVELS)
    want = want[want["location"] == "XX-01"]["value"]
    ours = baseline.forecast(tri, 14)
    ours = ours[ours["steps_ahead"] >= 0]["value"]
    np.testing.assert_allclose(ours, want)


def test_data_it_cannot_forecast_give_none():
    rows = [f"2026-01-{d:02d},2026-01-{d:02d},0" for d in range(1, 12)]
    rows.append("2026-01-11,2026-01-12,1")
    tri = tr.read("\n".join(["reference_date,report_date,count", *rows]))
    out = baseline.forecast(tri, 14)
    assert out is None or len(out)
