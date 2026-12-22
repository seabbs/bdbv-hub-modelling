"""How a run did against the final counts."""

import numpy as np
import pandas as pd
import pytest

import model
import score
import triangle as tr


def triangle(final, cutoff="2026-03-10", latest="2026-04-30", settles=21):
    dates = pd.date_range("2026-03-01", periods=10)
    zero = np.arange(10.0)[None, :]
    index = pd.date_range("2026-03-07", periods=len(final or []))
    return tr.Triangle(
        "day",
        ["All"],
        dates,
        zero,
        np.zeros((1, 10, 10)),
        [],
        pd.Timestamp(cutoff),
        pd.Timestamp(latest),
        None if final is None else pd.DataFrame({"All": final}, index=index),
        settles,
    )


def quantiles():
    """Three nowcast dates from 8 March and two ahead, median 10."""
    width = {0.05: -8, 0.1: -6, 0.25: -2, 0.5: 0, 0.75: 2, 0.9: 6, 0.95: 8}
    return pd.DataFrame(
        [
            ("All", d, "nowcast" if s <= 0 else "forecast", s, q, 10.0 + w)
            for s, d in enumerate(
                pd.date_range("2026-03-08", periods=5), start=-2
            )
            for q, w in width.items()
        ],
        columns=list(model.COLUMNS),
    )


def test_the_nowcast_and_forecast_are_counted_apart():
    # 7 to 12 March; the 7th is not nowcast and the 12th is a forecast.
    said = score.verdict(triangle([99, 11, 17, 30, 5, 12]), quantiles())
    nowcast, forecast = (x for x in said.split("\n") if x.startswith("- "))
    assert "**Nowcast.** Of 3 final counts, 2 (67%)" in nowcast
    assert "1 (33%) inside the 50%" in nowcast
    # Errors 1, 7 and 20; the counts so far were 7, 8 and 9.
    assert "off by 9.3 on average" in nowcast
    assert "11.3 for the counts reported so far" in nowcast
    assert "**Forecast.** Of 2 final counts, 2 (100%)" in forecast
    assert "so far" not in forecast
    assert "within 21 days" in said
    assert "98%" in said
    assert "not an overall measure" in said


def test_a_date_not_settled_is_left_out():
    said = score.verdict(triangle([99, 11, np.nan]), quantiles())
    assert "**Nowcast.** Of 1 final count, 1 (100%)" in said
    assert "**Forecast.** None" in said


@pytest.mark.parametrize(
    ("tri", "words"),
    [
        (triangle(None, latest="2026-03-10"), "earlier nowcast date"),
        (triangle(None, settles=None), "too short"),
        (triangle([]), "earlier nowcast date"),
    ],
)
def test_unknown_final_counts_are_said_to_be(tri, words):
    said = score.verdict(tri, quantiles())
    assert "not known yet" in said
    assert words in said
