"""The plot of the counts so far, the nowcast and the forecast."""

import numpy as np
import pandas as pd
import pytest
from test_model import simulated

import chart
import model


@pytest.fixture
def drawn():
    tri = simulated()
    n = len(tri.dates)
    dates = pd.date_range(tri.dates[-10], periods=17)
    table = pd.DataFrame(
        [
            (p, d, "nowcast" if s <= 0 else "forecast", s, q, 5 + 10 * q)
            for p in tri.places
            for s, d in enumerate(dates, start=-9)
            for q in model.LEVELS
        ],
        columns=list(model.COLUMNS),
    )
    assert table["steps_ahead"].min() == -9
    assert n == 60
    return tri, table, chart.draw(tri, table)


def test_the_key_names_each_thing_once(drawn):
    _, _, figure = drawn
    names = [t.name for t in figure.data if t.showlegend]
    assert len(names) == len(set(names)) == 8
    assert {"Nowcast, 50% interval", "Forecast, 90% interval"} <= set(names)


def test_no_title_and_the_places_name_the_panels(drawn):
    tri, _, figure = drawn
    assert figure.layout.title.text is None
    assert not figure.layout.annotations
    for place, axis in zip(tri.places, figure.select_yaxes(), strict=True):
        assert place in axis.title.text


def test_the_forecast_is_drawn_below_the_count_so_far_when_it_is(drawn):
    # Reports can be withdrawn, so nothing holds the bands at the count.
    tri, _, figure = drawn
    band = next(t for t in figure.data if t.name == "Nowcast, 90% interval")
    assert np.nanmin(band.y) == pytest.approx(5.5)
    assert tri.reported[0, -10] > 5.5


def test_hovering_a_date_gives_its_own_count_and_intervals(drawn):
    tri, _, figure = drawn
    hover = next(t for t in figure.data if t.customdata is not None)
    said = dict(zip(pd.DatetimeIndex(hover.x), hover.customdata, strict=True))
    last = tri.dates[-1]
    assert f"Reported so far: {tri.reported[0, -1]:,.0f}" in said[last]
    assert "Nowcast: 10" in said[last]
    assert "Reported" not in said[last + pd.Timedelta(days=1)]
    assert "Nowcast" not in said[tri.dates[-11]]


def test_the_nowcast_and_forecast_meet(drawn):
    tri, _, figure = drawn
    median = {t.name: t for t in figure.data if "median" in (t.name or "")}
    last = tri.dates[-1]
    assert pd.Timestamp(median["Nowcast, median"].x[-1]) == last
    assert pd.Timestamp(median["Forecast, median"].x[0]) == last


def test_the_final_counts_are_drawn_over_the_nowcast_and_forecast(drawn):
    from dataclasses import replace

    tri, table, _ = drawn
    dates = pd.date_range(tri.dates[-12], periods=60)
    final = pd.DataFrame(900.0, index=dates, columns=tri.places)
    final.iloc[4] = np.nan
    figure = chart.draw(replace(tri, final=final), table)
    (key,) = [
        t for t in figure.data if t.name == "Final count" and t.showlegend
    ]
    # The nowcast and forecast dates that have settled, and no others.
    assert pd.Timestamp(key.x[0]) == tri.dates[-10]
    assert pd.Timestamp(key.x[-1]) == table["reference_date"].max()
    assert dates[4] not in pd.DatetimeIndex(key.x)
    assert figure.layout.yaxis.range[1] > 900
    hover = next(t for t in figure.data if t.customdata is not None)
    assert "Final count: 900" in hover.customdata[-1]
