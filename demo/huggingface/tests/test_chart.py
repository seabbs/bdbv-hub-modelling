"""The plot of the counts with each nowcast and forecast over them."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from test_model import simulated

import chart
import model
import score


def table_of(tri, back=9, ahead=7):
    dates = pd.date_range(tri.dates[-1 - back], periods=back + 1 + ahead)
    return pd.DataFrame(
        [
            (p, d, "nowcast" if s <= 0 else "forecast", s, q, 5 + 10 * q)
            for p in tri.places
            for s, d in enumerate(dates, start=-back)
            for q in model.LEVELS
        ],
        columns=list(model.COLUMNS),
    )


@pytest.fixture
def tri():
    return replace(simulated(), settles=8)


def named(figure, name):
    return [t for t in figure.data if t.name == name]


def test_one_date_has_both_intervals_and_several_have_one(tri):
    one = chart.draw([tri], [table_of(tri)])
    assert named(one, "nowcast 50%")
    earlier = replace(
        tri,
        dates=tri.dates[:-14],
        reported=tri.reported[:, :-14],
        cutoff=tri.dates[-15],
    )
    both = chart.draw([earlier, tri], [table_of(earlier), table_of(tri)])
    assert not named(both, "nowcast 50%")
    # Each date of each place has its own.
    assert len(named(both, "nowcast 90%")) == 4
    lines = {pd.Timestamp(s.x0) for s in both.layout.shapes}
    assert lines == {earlier.dates[-1], tri.dates[-1]}


def test_final_counts_are_drawn_once_whatever_the_dates(tri):
    days = pd.date_range(tri.dates[0], periods=80)
    final = pd.DataFrame(90.0, index=days, columns=tri.places)
    final.iloc[60] = np.nan
    tris = [replace(tri, final=final)] * 3
    figure = chart.draw(tris, [table_of(tri)] * 3)
    drawn = named(figure, "Final count")
    assert len(drawn) == len(tri.places)
    assert days[60] not in pd.DatetimeIndex(drawn[0].x)
    assert drawn[0].x[-1] == table_of(tri)["reference_date"].max()


def test_each_panel_has_its_place_and_its_own_scale(tri):
    counts = tri.reported.copy()
    counts[1] *= 50
    tri = replace(tri, reported=counts)
    figure = chart.draw([tri], [table_of(tri)])
    assert figure.layout.title.text is None
    assert [a.text for a in figure.layout.annotations] == tri.places
    tops = [a.range[1] for a in figure.select_yaxes()]
    assert tops[1] > 10 * tops[0]


def test_panels_go_in_a_grid_and_one_under_another_on_a_phone():
    assert chart.grid(1) == (1, 1)
    assert chart.grid(3) == (1, 3)
    assert chart.grid(4) == (2, 2)
    assert chart.grid(10) == (3, 4)
    assert chart.grid(10, narrow=True) == (10, 1)


def test_the_nowcast_and_forecast_meet_at_the_nowcast_date(tri):
    figure = chart.draw([tri], [table_of(tri)])
    now = named(figure, "nowcast median")[0]
    ahead = named(figure, "forecast median")[0]
    assert now.x[-1] == ahead.x[0] == tri.dates[-1]
    # Only the dates not settled on the nowcast date are nowcast.
    assert now.x[0] == tri.dates[-8]


def test_hovering_says_which_nowcast_date_a_line_is_from(tri):
    figure = chart.draw([tri, tri], [table_of(tri)] * 2)
    said = named(figure, "nowcast median")[0].customdata[-1]
    assert said.startswith("Nowcast from 1 Mar 2026: 10 (90% interval")


def test_another_model_is_drawn_only_when_asked(tri):
    table = table_of(tri)
    name = chart.OTHERS["simple"][0]
    assert not named(chart.draw([tri], [table]), name)
    figure = chart.draw([tri], [table], {"simple": [table]})
    assert len(named(figure, name)) == 2
    assert name in chart.key(True, ["simple"])
    assert name not in chart.key(True)


def test_the_two_models_are_drawn_in_colours_of_their_own(tri):
    table = table_of(tri)
    alone = chart.draw([tri], [table], main="base")
    line = named(alone, "before: nowcast median")[0].line
    assert (line.color, line.dash) == (chart.BEFORE, "dot")
    assert named(alone, "before: nowcast 50%")
    assert named(alone, "before: forecast 90%")
    assert not named(alone, "nowcast median")
    both = chart.draw([tri], [table], {"base": [table]})
    assert named(both, "nowcast median")[0].line.color == chart.NOWCAST
    assert named(both, "before: nowcast 90%")
    assert score.NAMES["base"] in chart.key(True, ["base"])
    assert score.NAMES["base"] in chart.key(True, main="base")


def test_the_model_given_complete_counts_has_a_style_of_its_own(tri):
    table = table_of(tri)
    late = table[table["steps_ahead"] >= -2]
    figure = chart.draw([tri], [table], {"complete": [late], "base": [table]})
    line = named(figure, "complete: nowcast median")[0]
    assert (line.line.color, line.line.dash) == (chart.COMPLETE, "dashdot")
    # Only the dates it forecasts, not those it took as complete.
    assert list(line.x) == list(tri.dates[-3:])
    assert named(figure, "complete: forecast 90%")
    names = [t.name for t in figure.data if "median" in t.name]
    tags = ("complete: ", "before: ", "")
    first = [names.index(f"{tag}nowcast median") for tag in tags]
    assert first == sorted(first)
    alone = chart.draw([tri], [late], main="complete")
    assert named(alone, "complete: nowcast 50%")
    assert not named(alone, "nowcast median")
    assert score.NAMES["complete"] in chart.key(True, main="complete")


def test_counts_are_drawn_before_a_run(tri):
    figure = chart.draw([tri], [None])
    assert named(figure, "Reported by 1 Mar 2026")
    assert not named(figure, "nowcast median")


def test_weekly_ticks_fall_on_the_weeks(tri):
    weeks = pd.date_range("2026-01-03", periods=60, freq="7D")
    tri = replace(tri, step="week", dates=weeks, cutoff=weeks[-1])
    axis = chart.draw([tri], [None]).layout.xaxis
    assert pd.Timestamp(axis.tick0) in weeks
    assert axis.dtick % (7 * 86_400_000) == 0
