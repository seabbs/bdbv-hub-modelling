"""The simple model the forecasts are scored against.

`randomwalknowcast`, the reference of the repository's own evaluation: a
nowcast by the reporting delays so far, then a random walk on the log
scale. It is given the triangle the model is given and nothing else.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from nowcastbaselines import randomwalk
from nowcastutils.base import ForecastTask

from triangle import Triangle

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
"""Quantile levels, as `model.LEVELS`."""

DRAWS = 1000
"""Draws the quantiles are taken from, as the German evaluation's."""

ROOT = "XX"
"""How the locations' codes start. The model adds their total; it is
dropped."""

log = logging.getLogger(__name__)

# Compiling for a new number of dates takes seconds, so more sizes are kept
# than its own four: enough for every example at once.
randomwalk._KEPT_SIZES = 24

# It logs its fallbacks at each run, with codes and dates of the data.
logging.getLogger("nowcastbaselines").setLevel(logging.ERROR)


def _releases(tri: Triangle, codes: np.ndarray, dates: pd.DatetimeIndex):
    """Return the count of each place and day at each release.

    The model works in days, so a week's count is spread evenly over its
    days: each is then reported at the week's own delay.
    """
    place, t, d = np.nonzero(~np.isnan(tri.partial))
    release = dates.strftime("%Y-%m-%d").to_numpy()[t + d]
    days = 7 if tri.step == "week" else 1
    count = tri.partial[place, t, d] / days
    parts = [
        pd.DataFrame(
            {
                "vintage": release,
                "cutoff": release,
                "location": codes[place],
                "onset_date": (dates - pd.Timedelta(days=k)).strftime(
                    "%Y-%m-%d"
                )[t],
                "observed": count,
                "imputed": 0.0,
            }
        )
        for k in range(days)
    ]
    return pd.concat(parts, ignore_index=True)


def task(tri: Triangle, ahead: int) -> tuple[ForecastTask, pd.Timedelta]:
    """Return a triangle as the repository's task, to forecast every date.

    Its weeks end on a Saturday, so weekly dates are moved to one, by the
    time also returned.
    """
    weekly = tri.step == "week"
    freq = pd.Timedelta(days=7 if weekly else 1)
    shift = (5 - tri.dates[-1].day_of_week) % 7 if weekly else 0
    moved = pd.Timedelta(days=shift)
    dates = tri.dates + moved
    whole = pd.date_range(dates[0], periods=len(dates) + ahead, freq=freq)
    codes = np.array([f"{ROOT}-{i + 1:02d}" for i in range(len(tri.places))])
    history = _releases(tri, codes, dates)
    cut = str(dates[-1].date())
    made = ForecastTask(
        vintage=cut,
        reference_date=dates[-1].date(),
        kind="real",
        cutoff=cut,
        target=history.iloc[:0],
        delays=None,
        locations=tuple(codes),
        target_end_dates=tuple(str(d.date()) for d in whole),
        n_samples=DRAWS,
        daily_history=history,
    )
    return made, moved


def forecast(tri: Triangle, ahead: int) -> pd.DataFrame | None:
    """Nowcast and forecast every date of a triangle, None if it cannot.

    Parameters
    ----------
    tri : triangle.Triangle
        The triangle.
    ahead : int
        Days or weeks to forecast past the last.

    Returns
    -------
    pandas.DataFrame or None
        As `model.forecast`, from the triangle's first date.
    """
    weekly = tri.step == "week"
    freq = pd.Timedelta(days=7 if weekly else 1)
    given, moved = task(tri, ahead)
    codes = given.locations
    try:
        out = _quantiles(given, weekly)
    except Exception as err:
        # Its text can hold the data.
        log.warning("the simple model could not run: %s", type(err).__name__)
        return None
    out = out[out["location"].isin(codes)]
    names = dict(zip(codes, tri.places, strict=True))
    out["location"] = out["location"].map(names)
    out["reference_date"] = pd.to_datetime(out["reference_date"]) - moved
    steps = (out["reference_date"] - tri.dates[-1]) // freq
    out["steps_ahead"] = steps
    out["type"] = np.where(steps > 0, "forecast", "nowcast")
    order = ["location", "reference_date", "quantile_level"]
    out = out.sort_values(order, ignore_index=True)
    return out[
        [
            "location",
            "reference_date",
            "type",
            "steps_ahead",
            "quantile_level",
            "value",
        ]
    ]


def _quantiles(task: ForecastTask, weekly: bool) -> pd.DataFrame:
    """Return the model's quantiles of each target date and place."""
    walk = randomwalk.RandomWalkNowcast()
    if weekly:
        draws = walk.forecast(task)
        out = (
            draws.groupby(["location", "target_end_date"])["value"]
            .quantile(np.array(LEVELS))
            .rename("value")
            .reset_index()
        )
        names = {"target_end_date": "reference_date"}
        names["level_2"] = "quantile_level"
    else:
        out = walk.daily_quantiles(task, LEVELS)
        names = {"date": "reference_date", "quantile": "quantile_level"}
    return out.rename(columns=names)
