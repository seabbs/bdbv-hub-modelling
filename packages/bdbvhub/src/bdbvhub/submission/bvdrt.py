# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""BVDOutbreakSize's Rt as the hub's `wk R_t` target (`seabbs-bvdrt`).

[BVDOutbreakSize](https://github.com/epiforecasts/BVDOutbreakSize)
publishes, in each `results-<run>` release of its `main` branch, daily
Rt quantiles for the country and each province (`province_timeseries.csv`,
rows with `series` `rt`). `release_rt` reads them in long form:
`location` (the hub code), `date`, `output_type_id` (the quantile level)
and `value`.

`bvd_rt_table` turns such a table into `wk R_t` rows for a round. A week
takes Rt on its last day, the Saturday `target_end_date`, as a quantile
of a daily posterior is not a weekly one. Only the weeks the task takes up
to the reference week (`rt_end_dates`), the places it takes and the days
the table has are written. A place and week are written only with every
quantile level the hub requires, never filled in from the others.
The release has levels 0.05, 0.25, 0.5, 0.75 and 0.95 only, so it gives
no rows until it has the hub's 23.

The file holds only `wk R_t` rows, under its own model id, as the hub
takes one file per model and round.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Final

import pandas as pd

from bdbvhub.submission.hub import (
    RT_TARGET,
    TEAM_ABBR,
    model_id,
    rt_end_dates,
    rt_table,
)

__all__ = [
    "BVD_RT_AREAS",
    "MODEL_ABBR",
    "MODEL_ID",
    "RELEASE_LEVELS",
    "RT_SERIES_FILE",
    "bvd_rt_table",
    "release_rt",
    "rt_task",
]

MODEL_ABBR: Final = "bvdrt"
"""The hub model abbreviation of this track."""

MODEL_ID: Final = model_id(MODEL_ABBR, TEAM_ABBR)
"""The hub model id of this track."""

RT_SERIES_FILE: Final = "province_timeseries.csv"
"""The release asset with the daily Rt of the country and provinces."""

BVD_RT_AREAS: Final[dict[str, str]] = {
    "National": "CD",
    "Ituri": "CD-IT",
    "Nord-Kivu": "CD-NK",
    "Haut-Uele": "CD-HU",
    "Sud-Kivu": "CD-SK",
    "Tshopo": "CD-TO",
    "Bas-Uele": "CD-BU",
    "Sud-Ubangi": "CD-SU",
    "Nord-Ubangi": "CD-NU",
}
"""The areas of `RT_SERIES_FILE` and their hub codes."""

RELEASE_LEVELS: Final[dict[str, float]] = {
    "lower_90": 0.05,
    "lower_50": 0.25,
    "median": 0.5,
    "upper_50": 0.75,
    "upper_90": 0.95,
}
"""The quantile level of each Rt column of `RT_SERIES_FILE`."""


def release_rt(path: Path | str) -> pd.DataFrame:
    """Read a cached release's daily Rt quantiles in long form.

    Parameters
    ----------
    path : pathlib.Path or str
        The release's directory, with `RT_SERIES_FILE`.

    Returns
    -------
    pandas.DataFrame
        `location`, `date` (ISO string), `output_type_id` and `value`,
        for the areas in `BVD_RT_AREAS`. Other series and areas are left
        out.
    """
    table = pd.read_csv(Path(path) / RT_SERIES_FILE, dtype={"date": str})
    rt = table.loc[(table["series"] == "rt") & table["area"].isin(BVD_RT_AREAS)]
    long = rt.melt(
        id_vars=["area", "date"],
        value_vars=list(RELEASE_LEVELS),
        var_name="column",
        value_name="value",
    ).dropna(subset=["value"])
    return pd.DataFrame(
        {
            "location": long["area"].map(BVD_RT_AREAS),
            "date": long["date"],
            "output_type_id": long["column"].map(RELEASE_LEVELS),
            "value": long["value"].astype(float),
        }
    ).reset_index(drop=True)


def rt_task(
    tasks_json: Path | str, reference_date: str
) -> tuple[frozenset[str], tuple[float, ...]]:
    """Return the places and required quantile levels of the Rt task.

    Parameters
    ----------
    tasks_json : pathlib.Path or str
        The hub's `hub-config/tasks.json`.
    reference_date : str
        The round.

    Returns
    -------
    tuple
        The locations the round's `wk R_t` task takes, and its required
        quantile levels, sorted; both empty if the round has no such task.
    """
    config = json.loads(Path(tasks_json).read_text())
    places: set[str] = set()
    levels: set[float] = set()
    for rnd in config["rounds"]:
        for task in rnd["model_tasks"]:
            ids = task["task_ids"]
            if RT_TARGET not in _options(ids.get("target", {})):
                continue
            if reference_date not in _options(ids.get("reference_date", {})):
                continue
            places.update(_options(ids.get("location", {})))
            spec = task["output_type"].get("quantile", {})
            required = spec.get("output_type_id", {}).get("required") or []
            levels.update(float(q) for q in required)
    return frozenset(places), tuple(sorted(levels))


def _options(spec: dict[str, list[str] | None]) -> list[str]:
    return [*(spec.get("required") or []), *(spec.get("optional") or [])]


def bvd_rt_table(
    rt: pd.DataFrame,
    tasks_json: Path | str,
    reference_date: str,
    forecast_date: str | dt.date | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return daily Rt quantiles as the round's `wk R_t` rows.

    Parameters
    ----------
    rt : pandas.DataFrame
        `location`, `date`, `output_type_id` and `value`, as from
        `release_rt`.
    tasks_json : pathlib.Path or str
        The hub's `hub-config/tasks.json`.
    reference_date : str
        The round.
    forecast_date : str or datetime.date, optional
        As in `bdbvhub.submission.hub.to_hub_table`.

    Returns
    -------
    tuple
        The rows (`bdbvhub.submission.hub.rt_table`), and notes on what
        was left out and why.

    Raises
    ------
    ValueError
        If a place and week's values decrease as the level rises.
    """
    weeks = rt_end_dates(tasks_json, reference_date)
    places, levels = rt_task(tasks_json, reference_date)
    notes: list[str] = []
    data = rt.assign(
        date=rt["date"].astype(str),
        output_type_id=rt["output_type_id"].astype(float),
    )
    outside = sorted(set(data["location"]) - places)
    if outside:
        notes.append(f"places the task does not take: {outside}")
    data = data.loc[data["location"].isin(places)]
    data = data.loc[data["date"].isin(weeks)]
    keep = []
    missing: set[float] = set()
    short = 0
    for (loc, week), group in data.groupby(["location", "date"]):
        have = set(group["output_type_id"])
        lacking = set(levels) - have
        if lacking:
            missing |= lacking
            short += 1
            continue
        cells = group.loc[group["output_type_id"].isin(levels)]
        values = cells.sort_values("output_type_id")["value"]
        if (values.diff().dropna() < 0).any():
            raise ValueError(
                f"Rt quantiles decrease with the level at {loc} {week}."
            )
        keep.append(cells)
    if missing:
        notes.append(
            f"{short} place-weeks left out for lack of the hub's levels "
            + ", ".join(f"{q:g}" for q in sorted(missing))
        )
    if not keep:
        return rt_table(_empty(), reference_date, weeks, forecast_date), notes
    rows = pd.concat(keep).rename(columns={"date": "target_end_date"})
    return rt_table(rows, reference_date, weeks, forecast_date), notes


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "location": pd.Series(dtype=str),
            "target_end_date": pd.Series(dtype=str),
            "output_type_id": pd.Series(dtype=float),
            "value": pd.Series(dtype=float),
        }
    )
