"""The nowcast and forecast: the block given to the model and its output."""

import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import app
import model
import triangle as tr


def simulated(n=60, places=("A", "B"), seed=1):
    """A daily triangle of steady counts with a three-day median delay."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n)
    rows = [
        (days[t].date(), days[t + d].date(), rng.poisson(30 * 0.75**d), p)
        for p in places
        for t in range(n)
        for d in range(20)
        if t + d < n
    ]
    head = ["reference_date", "report_date", "count", "location"]
    return tr.read(pd.DataFrame(rows, columns=head).to_csv(index=False))


def slow_reports(n, n_places, lags):
    """A triangle whose reports come in evenly over `lags` days."""
    t, d = np.indices((n, n))
    total = np.minimum(d + 1, lags) * 10.0
    partial = np.where(t + d < n, total, np.nan)
    reported = np.minimum(np.arange(n, 0, -1), lags) * 10.0
    return tr.Triangle(
        "day",
        [f"Place {i}" for i in range(n_places)],
        pd.date_range("2025-01-01", periods=n),
        np.tile(reported, (n_places, 1)),
        np.tile(partial, (n_places, 1, 1)),
        [],
    )


def fake_predict(seen):
    def predict(_, groups, horizon, levels):
        seen.append((groups[0], horizon))
        rows = len(groups[0]["target"])
        steps = np.arange(horizon)[None, :, None]
        return [np.broadcast_to(steps + levels, (rows, horizon, len(levels)))]

    return predict


@pytest.fixture
def seen(monkeypatch):
    calls = []
    monkeypatch.setattr(model, "pipeline", lambda size: size)
    monkeypatch.setattr(model, "_predict", fake_predict(calls))
    return calls


def test_the_block_holds_settled_counts_as_context_and_lags_as_covariates(
    seen,
):
    tri = simulated()
    out = model.forecast(tri, ahead=7, size="tiny")
    ((block, horizon),) = seen
    lags = len(block["past_covariates"]) // 2
    start = block["target"].shape[1]
    # The first forecast step is the first still filling in.
    assert start == len(tri.dates) - lags
    assert horizon == lags + 7
    np.testing.assert_array_equal(block["target"], tri.reported[:, :start])
    assert out["reference_date"].min() == tri.dates[start]
    assert out["reference_date"].max() == tri.dates[-1] + pd.Timedelta(days=7)


def test_place_names_never_reach_the_model(seen):
    # A name such as DE or CD-NK would be read as part of a hierarchy.
    model.forecast(simulated(places=("DE", "DE-BY")), ahead=1, size="tiny")
    assert seen[0][0]["places"] == ["P1", "P2"]


@pytest.mark.usefixtures("seen")
def test_rows_say_nowcast_up_to_the_last_report_and_forecast_after():
    tri = simulated()
    out = model.forecast(tri, ahead=7, size="tiny")
    assert list(out.columns) == list(model.COLUMNS)
    last = out[out["reference_date"] == tri.dates[-1]]
    assert set(last["type"]) == {"nowcast"}
    assert set(out.loc[out["steps_ahead"] > 0, "type"]) == {"forecast"}
    assert set(out["location"]) == {"A", "B"}
    assert sorted(out["quantile_level"].unique()) == list(model.LEVELS)


def test_a_longest_delay_sets_the_lags_and_the_dates_nowcast(seen):
    tri = simulated()
    out = model.forecast(tri, ahead=7, size="tiny", delay=14)
    ((block, horizon),) = seen
    assert len(block["past_covariates"]) == 2 * 14
    assert block["target"].shape[1] == len(tri.dates) - 14
    assert horizon == 14 + 7
    assert out["steps_ahead"].min() == -13


@pytest.mark.usefixtures("seen")
def test_a_longest_delay_the_model_cannot_take_says_what_it_can():
    tri = simulated()
    # Two settled dates are left at the longest.
    model.forecast(tri, ahead=1, size="tiny", delay=58)
    for delay in (0, 59, 200):
        with pytest.raises(tr.SettingError, match="from 1 to 58 days"):
            model.forecast(tri, ahead=1, size="tiny", delay=delay)
    long = slow_reports(200, 1, 5)
    with pytest.raises(tr.SettingError, match="from 1 to 126 days"):
        model.forecast(long, ahead=1, size="tiny", delay=127)
    many = slow_reports(200, 10, 5)
    with pytest.raises(tr.SettingError, match="from 1 to 49 days"):
        model.forecast(many, ahead=1, size="tiny", delay=50)


@pytest.mark.parametrize(
    "name", ["simulated-daily", "simulated-weekly", "german-hospitalisations"]
)
@pytest.mark.parametrize("cumulative", [False, True])
def test_no_later_report_reaches_the_model(name, cumulative, seen):
    text = app.example(name, app.TOTAL if cumulative else app.NEW)
    date = app.DATES[name]
    head, *rows = text.splitlines()
    changed = [
        r
        if r.split(",")[1] <= date
        else ",".join([*r.split(",")[:2], "7", *r.split(",")[3:]])
        for r in rows
    ]
    assert changed != rows
    gone = [r for r in rows if r.split(",")[1] <= date]
    for kept in (rows, changed, gone):
        tri = tr.read("\n".join([head, *kept]), cumulative, date)
        model.forecast(tri, ahead=14, size="tiny")
    (first, horizon), *others = seen
    for block, h in others:
        assert h == horizon
        np.testing.assert_array_equal(block["target"], first["target"])
        for part in ("past_covariates", "future_covariates"):
            for key, row in first[part].items():
                np.testing.assert_array_equal(block[part][key], row)


def test_the_weeks_ahead_are_those_trained_on():
    from nowcastfoundation import finetune

    assert finetune.AHEAD_WEEKS == model.MAX_WEEKS


@pytest.mark.usefixtures("seen")
def test_the_size_limit_is_stated(monkeypatch):
    monkeypatch.setattr(model, "MAX_SERIES", 5)
    with pytest.raises(tr.InputError, match="at most 5"):
        model.forecast(simulated(), ahead=1, size="tiny")


def test_the_model_does_not_average_with_the_negated_series(monkeypatch):
    # Averaging in the forecast of the negated series lowers the medians.
    from types import SimpleNamespace

    from nowcastfoundation import checkpoints
    from nowcastfoundation.backends.chronos3 import InferenceOptions

    upstream = InferenceOptions(context_upsampling=False)
    assert upstream.symmetric_averaging
    loaded = SimpleNamespace(options=upstream)
    monkeypatch.setattr(
        checkpoints, "load", lambda size: SimpleNamespace(checkpoint=size)
    )
    monkeypatch.setattr(checkpoints, "_pipeline", lambda _: loaded)
    ours = model.pipeline.__wrapped__("tiny").options
    assert ours == InferenceOptions(
        context_upsampling=False, symmetric_averaging=False
    )


def test_the_checkpoints_are_pinned_to_commits():
    for pin in model.CHECKPOINTS.values():
        assert len(pin.revision) == 40


@pytest.mark.slow
@pytest.mark.parametrize("size", list(model.CHECKPOINTS))
def test_a_nowcast_on_the_cpu_fills_in_the_truncated_days(size):
    tri = simulated()
    out = model.forecast(tri, ahead=7, size=size)
    wide = out.pivot(
        index=["location", "reference_date"],
        columns="quantile_level",
        values="value",
    )
    assert np.isfinite(wide.to_numpy()).all()
    assert (np.diff(wide.to_numpy(), axis=1) >= 0).all()
    today = wide.xs(tri.dates[-1], level="reference_date")
    # About 120 cases a day settle, of which 30 are in on the day.
    assert (today[0.5] > 60).all()
    assert (today[0.5] < 240).all()


@pytest.mark.slow
def test_the_learned_biases_are_given_each_row_s_place():
    from nowcastfoundation import series_bias

    loaded = model.pipeline("tiny").model
    assert series_bias.has_bias(loaded)
    given = []
    real = series_bias.assigned

    def record(m, rows):
        given.append(rows)
        return real(m, rows)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(series_bias, "assigned", record)
        model.forecast(simulated(), ahead=1, size="tiny")
    (rows,) = given
    assert set(rows[0]) == {0, 1}


@pytest.mark.slow
def test_the_largest_input_fits_a_free_space():
    lags = model.MAX_SERIES // tr.MAX_PLACES - 1
    tri = slow_reports(tr.MAX_STEPS, tr.MAX_PLACES, lags)
    model.forecast(tri, ahead=28, size="mini")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 2**30 if sys.platform == "darwin" else 2**20
    assert peak < 12


def releases(tri):
    """The hub's release rows of a triangle: each release's totals so far."""
    day = "target_end_date" if tri.step == "week" else "onset_date"
    rows = []
    n = len(tri.dates)
    for r in range(n):
        for t in range(r + 1):
            for i in range(len(tri.places)):
                count = tri.partial[i, t, r - t]
                if np.isnan(count):
                    continue
                rows.append(
                    {
                        "vintage": str(tri.dates[r].date()),
                        "cutoff": str(tri.dates[r].date()),
                        "location": f"P{i + 1}",
                        day: str(tri.dates[t].date()),
                        "total": count,
                        "observed": count,
                        "imputed": 0.0,
                    }
                )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name", ["simulated-daily", "simulated-weekly"])
def test_the_block_is_the_one_the_hub_model_builds(name, seen):
    from nowcastfoundation import forecaster as fc

    folder = Path(model.__file__).parent / "examples"
    tri = tr.read(
        (folder / f"{name}.csv").read_text(), date=app.DATES[name]
    )
    ahead = 3
    model.forecast(tri, ahead=ahead, size="tiny")
    ((block, _),) = seen
    source = "weekly" if tri.step == "week" else "daily"
    width = pd.Timedelta(days=7 if tri.step == "week" else 1)
    end = str((tri.dates[-1] + ahead * width).date())
    codes = [f"P{i + 1}" for i in range(len(tri.places))]
    hub = fc.FoundationModel(
        name="demo", layout="ragged", source=source
    )._triangle(releases(tri), codes, end)
    want = fc.layout_block(hub, "ragged", codes, hub.n_context)
    np.testing.assert_array_equal(block["target"], want["target"])
    for part in ("past_covariates", "future_covariates"):
        assert list(block[part]) == list(want[part])
        for key, row in want[part].items():
            np.testing.assert_array_equal(block[part][key], row)


@pytest.mark.slow
@pytest.mark.parametrize("size", list(model.CHECKPOINTS))
def test_the_quantiles_are_the_hub_model_s_own(size):
    from nowcastutils.base import ForecastTask

    from nowcastfoundation import forecaster as fc

    folder = Path(model.__file__).parent / "examples"
    tri = tr.read(
        (folder / "simulated-weekly.csv").read_text(),
        date=app.DATES["simulated-weekly"],
    )
    ahead = 2
    ours = model.forecast(tri, ahead, size)
    history = releases(tri).assign(location="CD")
    last = tri.dates[-1]
    ends = pd.date_range(
        ours["reference_date"].min(),
        periods=ours["steps_ahead"].nunique(),
        freq="7D",
    )
    cutoff = str(last.date())
    task = ForecastTask(
        vintage=cutoff,
        reference_date=last.date(),
        kind="real",
        cutoff=cutoff,
        target=history[history["vintage"] == cutoff],
        delays=None,
        locations=(),
        target_end_dates=tuple(str(d.date()) for d in ends),
        target_history=history,
    )
    pin = model.CHECKPOINTS[size]
    full = fc.FoundationModel(
        name="foundation",
        source="weekly",
        layout="ragged",
        checkpoint=fc.hub_checkpoint(pin.repo, pin.revision),
        coupling=False,
    ).quantiles(task, model.LEVELS)
    want = full.sort_values(["target_end_date", "quantile"])["value"]
    np.testing.assert_array_equal(ours["value"], want)
