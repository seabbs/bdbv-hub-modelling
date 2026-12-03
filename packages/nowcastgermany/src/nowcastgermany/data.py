# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The German COVID-19 hospitalisation nowcasting hub data as forecast tasks.

The German hub (Wolffram et al. 2023) collected nowcasts of the 7-day
hospitalisation incidence by Meldedatum, the date a case was reported
positive, for Germany, its 16 federal states and six age groups.
Its reporting triangle gives each Meldedatum's count as first reported, the
change reported on each of the next 80 days, and the changes after that in
one column.
`hub_triangle` turns it into one row per Meldedatum, place and report date
with the count reported by then, the layout of epinowcast's
`germany_covid19_hosp`, which `read_triangle` reads.

`nowcast_tasks` makes the tasks of one nowcast date in the
`ForecastTask` form, so every registered model runs on them unchanged.
`joint_task` makes the one task Chronos-2 forecasts it from.

- Each report date up to the nowcast date is a release with that date as
  its cut-off, and the Meldedatum is the onset date.
- Germany is the country. In `nowcast_tasks` the states are provinces in
  one task and the age groups provinces in another, each summing to
  Germany (`place_code`): each task is a tree.
- `joint_task` holds Germany, the states and the national age groups as
  its places, and each state's age groups as zones of their state, so
  Chronos-2 forecasts every series of a nowcast date in one block, cut
  into views only over the block limit
  (`nowcastfoundation.forecaster.block_views`). Its places are two
  breakdowns of Germany, so they are not a tree, and Germany is its own
  series.
- The hub's targets are the 7-day sums ending on every day from the
  nowcast date to 28 days before it, and the days after it to forecast
  (`HORIZONS`). A nowcast date's tasks have all of them as target
  dates, so every sum comes from one forecast with one context end.
  Dates are real: the nowcast date is the cut-off, whatever its
  weekday, and every model forecasts every target date.

`hub_forecasts` moves the forecasts back and names the places as the hub
does, and `hub_target` gives the 7-day sums as each report date gives
them, the truth they are scored on.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from nowcastutils.base import NATIONAL, ForecastTask
from nowcastutils.dates import as_date, epiweek_end

__all__ = [
    "AGE_GROUPS",
    "ALL_AGES",
    "GERMANY",
    "HORIZONS",
    "PLACE_NAMES",
    "STATES",
    "hub_forecasts",
    "hub_target",
    "hub_triangle",
    "is_joint",
    "joint_task",
    "level",
    "nowcast_tasks",
    "place_code",
    "read_triangle",
    "within_delay",
]

GERMANY: Final = "DE"
"""The hub's code for Germany."""

ALL_AGES: Final = "00+"
"""The hub's age group of all ages."""

AGE_GROUPS: Final = ("00-04", "05-14", "15-34", "35-59", "60-79", "80+")
"""The hub's age groups, for Germany only."""

STATES: Final = {
    "DE-BB": "Brandenburg",
    "DE-BE": "Berlin",
    "DE-BW": "Baden-Württemberg",
    "DE-BY": "Bavaria",
    "DE-HB": "Bremen",
    "DE-HE": "Hesse",
    "DE-HH": "Hamburg",
    "DE-MV": "Mecklenburg-Vorpommern",
    "DE-NI": "Lower Saxony",
    "DE-NW": "North Rhine-Westphalia",
    "DE-RP": "Rhineland-Palatinate",
    "DE-SH": "Schleswig-Holstein",
    "DE-SL": "Saarland",
    "DE-SN": "Saxony",
    "DE-ST": "Saxony-Anhalt",
    "DE-TH": "Thuringia",
}
"""The hub's codes of the federal states and their names."""

PLACE_NAMES: Final = {
    GERMANY: "Germany",
    **STATES,
    **{a: f"Age {a}" for a in AGE_GROUPS},
}
"""Names of the places the benchmark scores, by `hub_forecasts` place."""

HORIZONS: Final = tuple(range(0, -29, -1))
"""Days from the nowcast date to the end of each 7-day sum forecast: the
hub's 29 targets, `"<h> day ahead inc hosp"`."""

_DAILY = ["vintage", "location", "onset_date", "observed", "imputed", "cutoff"]


def place_code(location: str, age_group: str = ALL_AGES) -> str:
    """Return the location code a hub place has in the tasks.

    Parameters
    ----------
    location : str
        The hub's location, `DE` or a state such as `DE-BY`.
    age_group : str
        The hub's age group. Only Germany has age groups other than
        `ALL_AGES`.

    Returns
    -------
    str
        `CD` for Germany, `CD-<state>` for a state, `CD-A<i>` for
        Germany's i-th of `AGE_GROUPS` and `CD-<state>-A<i>` for a
        state's, a zone of the state.
    """
    state = location.removeprefix(f"{GERMANY}-")
    if age_group != ALL_AGES:
        age = f"A{AGE_GROUPS.index(age_group)}"
        if location == GERMANY:
            return f"{NATIONAL}-{age}"
        return f"{NATIONAL}-{state}-{age}"
    if location == GERMANY:
        return NATIONAL
    return f"{NATIONAL}-{state}"


def _place(code: str) -> str:
    """Return the place, as in `PLACE_NAMES`, of a task location code.

    A state's age group, which the hub does not score, is
    `<state> <age group>`.
    """
    if code == NATIONAL:
        return GERMANY
    parts = code.split("-")[1:]
    if parts[-1].startswith("A"):
        age = AGE_GROUPS[int(parts[-1][1:])]
        return age if len(parts) == 1 else f"{GERMANY}-{parts[0]} {age}"
    return f"{GERMANY}-{parts[0]}"


def _is_state_age(code: str) -> bool:
    """Return whether a task location code is a state's age group."""
    return code.count("-") >= 2


def level(place: str) -> str:
    """Return the paper's level of a place.

    Parameters
    ----------
    place : str
        A place in `PLACE_NAMES`.

    Returns
    -------
    str
        `national` for Germany, `age` for an age group and `states` for a
        state.
    """
    if place == GERMANY:
        return "national"
    return "age" if place in AGE_GROUPS else "states"


def hub_changes(wide: pd.DataFrame) -> pd.DataFrame:
    """Return the hub's wide triangle as one change per reported delay.

    The changes after 80 days are at 81 days, as epinowcast's
    `germany_covid19_hosp` puts them. A missing change is a report date
    after the file was made, so it has no row.

    Parameters
    ----------
    wide : pandas.DataFrame
        The hub's `COVID-19_hospitalizations.csv`: columns `date`,
        `location`, `age_group`, `value_0d` to `value_80d` and
        `value_>80d`.

    Returns
    -------
    pandas.DataFrame
        `date`, `location`, `age_group`, `delay` (days) and `change`.
    """
    changes = [c for c in wide.columns if c.startswith("value_")]
    long = wide.melt(
        id_vars=["date", "location", "age_group"],
        value_vars=changes,
        var_name="delay",
        value_name="change",
    ).dropna(subset=["change"])
    long["delay"] = long["delay"].map({c: i for i, c in enumerate(changes)})
    return long


def hub_triangle(path: Path | str) -> pd.DataFrame:
    """Read the hub's reporting triangle as counts by report date.

    The changes, cumulated, of `hub_changes`.

    Parameters
    ----------
    path : pathlib.Path or str
        The hub's `COVID-19_hospitalizations.csv`.

    Returns
    -------
    pandas.DataFrame
        As `read_triangle`.
    """
    long = hub_changes(pd.read_csv(path)).sort_values(
        ["location", "age_group", "date", "delay"]
    )
    long["confirm"] = (
        long.groupby(["location", "age_group", "date"])["change"]
        .cumsum()
        .astype("int64")
    )
    report = pd.to_datetime(long["date"]) + pd.to_timedelta(
        long["delay"], unit="D"
    )
    out = pd.DataFrame(
        {
            "reference_date": long["date"],
            "location": long["location"],
            "age_group": long["age_group"],
            "confirm": long["confirm"],
            "report_date": report.dt.date.astype(str),
        }
    )
    return out.reset_index(drop=True)


def within_delay(triangle: pd.DataFrame, days: int) -> pd.DataFrame:
    """Return the counts reported at most `days` days after their Meldedatum.

    A count's latest row is then its count `days` days on: the 40-day
    truth's count of a sum's last day
    (`packages/nowcastgermany/config/germany.toml`, `[truth]`).

    Parameters
    ----------
    triangle : pandas.DataFrame
        As `read_triangle`.
    days : int
        The longest delay kept, in days.

    Returns
    -------
    pandas.DataFrame
        The rows of `triangle` reported within `days` days.
    """
    delay = pd.to_datetime(triangle["report_date"]) - pd.to_datetime(
        triangle["reference_date"]
    )
    return triangle.loc[delay <= pd.Timedelta(days=days)].reset_index(drop=True)


def read_triangle(path: Path | str) -> pd.DataFrame:
    """Read counts by Meldedatum and report date, as epinowcast lays them out.

    Parameters
    ----------
    path : pathlib.Path or str
        A CSV with the columns below, such as the test fixture taken from
        epinowcast's `germany_covid19_hosp`.

    Returns
    -------
    pandas.DataFrame
        Columns `reference_date` (the Meldedatum), `location`,
        `age_group`, `confirm` (the count reported by the report date) and
        `report_date`, dates as ISO strings.
    """
    text = ("reference_date", "location", "age_group", "report_date")
    return pd.read_csv(
        path, dtype={**dict.fromkeys(text, "str"), "confirm": "int64"}
    )


def nowcast_tasks(
    triangle: pd.DataFrame,
    nowcast_date: str,
    n_samples: int,
    seed: int,
    horizons: Sequence[int] = HORIZONS,
    max_delay: int | None = None,
) -> list[ForecastTask]:
    """Return the states and the age groups task of a nowcast date.

    Parameters
    ----------
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date (`read_triangle`).
    nowcast_date : str
        The nowcast date, ISO format. Report dates after it are left out.
    n_samples : int
        Samples per forecast.
    seed : int
        Seed of the tasks' random numbers.
    horizons : sequence of int
        Days from the nowcast date to the end of each 7-day sum, the
        hub's (`HORIZONS`) by default. Days after it are forecasts.
    max_delay : int, optional
        The study's longest delay $D$ in days, the truth's
        (`GermanyConfig.truth_delay`), set as each task's `max_delay`.
        Chronos-2 then has lags 0 to $D$ (`FoundationModel.for_task`),
        as BDBV's tasks fix theirs. None leaves the lags to the data.

    Returns
    -------
    list of ForecastTask
        The task of the states in the triangle, then that of the age
        groups, each with Germany as the country. The reference date and
        cut-off are the nowcast date, and the target dates are every
        horizon's day, so one forecast gives every 7-day sum.
    """
    # The hub has age groups for every state; these tasks keep Germany's.
    daily, weekly, days = _releases(triangle, nowcast_date, horizons)
    present = set(daily["location"].unique())
    groups = (
        tuple(place_code(s) for s in STATES if place_code(s) in present),
        tuple(
            place_code(GERMANY, a)
            for a in AGE_GROUPS
            if place_code(GERMANY, a) in present
        ),
    )
    tasks = []
    for places in groups:
        keep = {NATIONAL, *places}
        tasks.append(
            _task(
                daily.loc[daily["location"].isin(keep)],
                weekly.loc[weekly["location"].isin(keep)],
                nowcast_date,
                places,
                days,
                (n_samples, seed, max_delay),
            )
        )
    return tasks


def joint_task(
    triangle: pd.DataFrame,
    nowcast_date: str,
    n_samples: int,
    seed: int,
    horizons: Sequence[int] = HORIZONS,
    max_delay: int | None = None,
) -> ForecastTask:
    """Return the one task of a nowcast date that Chronos-2 forecasts.

    Its places are the states and Germany's age groups, with Germany as
    the country, and its zones each state's age groups: every series of
    the hub's triangle in one block. The states and the age groups each
    sum to Germany, so the places are not a tree, and Germany is its own
    series, forecast once. Only the models that forecast every place as
    its own series (Chronos-2) take it; the others take `nowcast_tasks`.
    The parameters are those of `nowcast_tasks`.

    Returns
    -------
    ForecastTask
        As a task of `nowcast_tasks`, with the states then the age groups
        as `locations`, and the states' age groups as `zone_codes`, with
        their releases in `zone_daily_history` and `zone_history`.
    """
    daily, weekly, days = _releases(
        triangle, nowcast_date, horizons, every_age=True
    )
    present = set(daily["location"].unique())
    places = tuple(
        c
        for c in (
            *(place_code(s) for s in STATES),
            *(place_code(GERMANY, a) for a in AGE_GROUPS),
        )
        if c in present
    )
    zones = tuple(
        c
        for s in STATES
        for a in AGE_GROUPS
        if (c := place_code(s, a)) in present
    )
    in_daily = daily["location"].isin(set(zones))
    in_weekly = weekly["location"].isin(set(zones))
    task = _task(
        daily.loc[~in_daily],
        weekly.loc[~in_weekly],
        nowcast_date,
        places,
        days,
        (n_samples, seed, max_delay),
    )
    return replace(
        task,
        zone_codes=zones,
        zone_daily_history=daily.loc[in_daily].reset_index(drop=True),
        zone_history=weekly.loc[in_weekly].reset_index(drop=True),
    )


def is_joint(task: ForecastTask) -> bool:
    """Return whether `task` holds both the states and the age groups."""
    codes = set(task.locations)
    states = {place_code(s) for s in STATES}
    ages = {place_code(GERMANY, a) for a in AGE_GROUPS}
    return bool(codes & states) and bool(codes & ages)


def _releases(
    triangle: pd.DataFrame,
    nowcast_date: str,
    horizons: Sequence[int],
    every_age: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """Return a nowcast date's daily and weekly releases and target dates.

    Of the age groups, only Germany's are kept, unless `every_age`.
    """
    rows = triangle.loc[triangle["report_date"] <= nowcast_date]
    if not every_age:
        rows = rows.loc[
            (rows["age_group"] == ALL_AGES) | (rows["location"] == GERMANY)
        ]
    rows = _carried(rows)
    rows = rows.loc[rows["confirm"] != 0]
    vintage = rows["report_date"]
    daily = pd.DataFrame(
        {
            "vintage": vintage,
            "location": _place_codes(rows["location"], rows["age_group"]),
            "onset_date": rows["reference_date"],
            "observed": rows["confirm"],
            "imputed": 0,
            "cutoff": vintage,
        }
    )[_DAILY]
    ref = as_date(nowcast_date)
    days = tuple(
        (ref + dt.timedelta(days=h)).isoformat() for h in sorted(horizons)
    )
    return daily, _weekly(daily), days


def _task(
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    nowcast_date: str,
    places: tuple[str, ...],
    days: tuple[str, ...],
    draws: tuple[int, int, int | None],
) -> ForecastTask:
    """Return the task of `places` from a nowcast date's releases.

    `draws` is the task's samples, seed and `max_delay`.
    """
    n_samples, seed, max_delay = draws
    ref = as_date(nowcast_date).isoformat()
    history = weekly.reset_index(drop=True)
    return ForecastTask(
        vintage=ref,
        reference_date=as_date(nowcast_date),
        kind="real",
        cutoff=ref,
        target=history.loc[history["vintage"] == ref].reset_index(drop=True),
        delays=None,
        locations=places,
        target_end_dates=days,
        n_samples=n_samples,
        seed=seed,
        target_history=history,
        daily_history=daily.reset_index(drop=True),
        max_delay=max_delay,
    )


def _place_codes(locations: pd.Series, ages: pd.Series) -> np.ndarray:
    """Return `place_code` of each row, each distinct pair once."""
    loc, locs = pd.factorize(locations)
    age, ages_ = pd.factorize(ages)
    pair = loc * len(ages_) + age
    codes, unique = pd.factorize(pair)
    locs_, ages_l = list(locs), list(ages_)
    names = [
        place_code(locs_[p // len(ages_l)], ages_l[p % len(ages_l)])
        for p in unique
    ]
    return np.array(names)[codes]


def _carried(rows: pd.DataFrame) -> pd.DataFrame:
    """Carry each Meldedatum's last count to every later report date.

    The triangle has no row for a Meldedatum after its last change column,
    81 days on, so without this a release would drop the older dates.
    """
    keys = ["location", "age_group", "reference_date"]
    reports = pd.DataFrame(
        {"report_date": sorted(rows["report_date"].unique())}
    )
    last = rows.sort_values("report_date").drop_duplicates(keys, keep="last")
    later = last.rename(columns={"report_date": "last"}).merge(
        reports, how="cross"
    )
    later = later.loc[later["report_date"] > later["last"]]
    return pd.concat([rows, later[rows.columns]], ignore_index=True)


def _weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Sum each release's daily counts to hub weeks, as the target table."""
    codes, unique = pd.factorize(daily["onset_date"])
    ends = np.array([epiweek_end(d).isoformat() for d in unique])[codes]
    out = (
        daily.assign(target_end_date=ends)
        .groupby(["vintage", "location", "target_end_date"], as_index=False)[
            ["observed", "imputed"]
        ]
        .sum()
    )
    out["total"] = out["observed"] + out["imputed"]
    out["cutoff"] = out["vintage"]
    codes, unique = pd.factorize(out["location"])
    names = [_place(c) for c in unique]
    out["location_name"] = np.array([PLACE_NAMES.get(n, n) for n in names])[
        codes
    ]
    out.insert(0, "kind", "real")
    return out[
        [
            "kind",
            "vintage",
            "location",
            "location_name",
            "target_end_date",
            "observed",
            "imputed",
            "total",
            "cutoff",
        ]
    ]


def hub_forecasts(
    samples: pd.DataFrame, task: ForecastTask, nowcast_date: str
) -> pd.DataFrame:
    """Return one task's forecasts on the hub's dates and places.

    Germany is taken from the states task or the joint task
    (`joint_task`), and left out of the age groups task. The states' age
    groups, which the hub does not score, are left out.

    Parameters
    ----------
    samples : pandas.DataFrame
        `run_forecasts` output for `task` alone.
    task : ForecastTask
        A task of `nowcast_tasks`.
    nowcast_date : str
        Its nowcast date.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `location` (the place, as in `PLACE_NAMES`),
        `forecast_date`, `target_end_date`, `horizon` (days, as
        `HORIZONS`), `sample` and `value`.
    """
    ages = any(_place(c) in AGE_GROUPS for c in task.locations)
    rows = samples.loc[samples["as_of"].isna()]
    rows = rows.loc[~rows["location"].map(_is_state_age).astype(bool)]
    if ages and not is_joint(task):
        rows = rows.loc[rows["location"] != NATIONAL]
    end = pd.to_datetime(rows["target_end_date"])
    return pd.DataFrame(
        {
            "model": rows["model"].to_numpy(),
            "location": [_place(c) for c in rows["location"]],
            "forecast_date": nowcast_date,
            "target_end_date": end.dt.date.astype(str).to_numpy(),
            "horizon": (end - pd.Timestamp(nowcast_date)).dt.days.to_numpy(),
            "sample": rows["sample"].to_numpy(),
            "value": rows["value"].to_numpy(),
        }
    )


def hub_target(
    triangle: pd.DataFrame, ends: Sequence[str], days: int = 7
) -> pd.DataFrame:
    """Return 7-day sums as each report date gives them, as a target table.

    With `days=1`, each day's count as each report date gives it.

    Parameters
    ----------
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date (`read_triangle`).
    ends : sequence of str
        Last days of the 7-day sums.
    days : int
        Days each sum spans: 7 for the hub's target, 1 for daily counts.

    Returns
    -------
    pandas.DataFrame
        One row per place in `PLACE_NAMES`, end and report date from the
        end on: `kind` (`real`), `vintage` and `cutoff` (the report date),
        `location` (the place), `target_end_date` (the end) and `total`.
    """
    places = triangle["location"].where(
        triangle["age_group"] == ALL_AGES, triangle["age_group"]
    )
    keep = places.isin(set(PLACE_NAMES)) & (
        (triangle["age_group"] == ALL_AGES) | (triangle["location"] == GERMANY)
    )
    first = (as_date(min(ends)) - dt.timedelta(days=days - 1)).isoformat()
    rows = triangle.loc[keep & (triangle["reference_date"] >= first)]
    reports = sorted(set(rows["report_date"]) | set(ends))
    every = pd.date_range(first, max(ends), freq="D").date.astype(str)
    frames = []
    for place, own in rows.groupby(places.loc[rows.index]):
        # Count of each Meldedatum (row) by each report date (column).
        counts = (
            own.pivot_table(
                index="reference_date",
                columns="report_date",
                values="confirm",
                aggfunc="last",
            )
            .reindex(index=every, columns=reports)
            .ffill(axis=1)
            .fillna(0.0)
        )
        sums = counts.rolling(days).sum()
        for end in ends:
            total = sums.loc[end]
            total = total.loc[total.index >= end]
            frames.append(
                pd.DataFrame(
                    {
                        "kind": "real",
                        "vintage": total.index,
                        "cutoff": total.index,
                        "location": place,
                        "target_end_date": end,
                        "total": total.to_numpy(),
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)
