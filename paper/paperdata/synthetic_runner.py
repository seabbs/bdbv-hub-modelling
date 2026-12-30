# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The held-out synthetic evaluation of the paper.

The held-out outbreaks are simulations of the paper's synthetic grid
(`synthetic.grid`) with seeds the fine-tune never saw. Each outbreak is
released weekly, on one weekday from Wednesday to Saturday drawn by the
outbreak, as for the training
blocks (`nowcastfoundation.finetune.chronos`). A release's vintage is its
cut-off.

`origin_cutoffs` picks `n` origins per outbreak, spread evenly over the
releases from the `MIN_RELEASES`-th to the last whose forecast weeks are
final in the simulation. `outbreak_tasks` builds a `ForecastTask` at
each origin, holding the weekly and daily releases up to it. The
reference date is the Saturday ending the cut-off's week, and the
forecast weeks are `HORIZONS` weeks from it: four nowcast weeks, the
cut-off's week and three forecast weeks. The table gives each horizon in
days from the origin, as `paper/schema.md` asks. The tasks set no
`max_delay`, so each model keeps its own release lag $D$: the foundation
models take theirs from each block's data
(`nowcastfoundation.forecaster.lag_count`), as the fine-tune's blocks do,
and their lag series stop at the outbreak's truth delay $T$
(`outbreak_model`).

The truth is the final simulated count of each place and week, with the
country the sum of the places. `evaluate` runs the models and returns
one long table of their samples, `quantile_level` empty.

Each outbreak is forecast under the default aggregation and, for the
further ones, as the runner is asked (`AGGREGATIONS`): the release
cadence, the data the models take and the target scored, each as the
deployed forecaster takes them. Every aggregation has the same origins.
Its rows carry the aggregation as `target`; daily counts are each
model's own daily quantiles (`daily_quantiles`), as the German study
scores them, so a model without them has none. The 3-day aggregations
are those the fine-tune trains on: 3-day steps, and daily counts with
3-day totals or 3-day rolling sums.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from nowcastbaselines.randomwalk import RandomWalk, RandomWalkNowcast
from nowcasteval.backtest import run_forecasts
from nowcasteval.scoring import QUANTILE_LEVELS
from nowcastfoundation.finetune import (
    longest_delay_weeks,
    release_weekday,
    releases,
    simulations,
    truth_delay_days,
    truth_delay_defined,
    weekly_cutoffs,
)
from nowcastfoundation.forecaster import FoundationModel
from nowcastutils.base import (
    NATIONAL,
    ForecastModel,
    ForecastTask,
    ModelUnavailableError,
    get_model,
)
from nowcastutils.dates import epiweek_end
from nowcastutils.hierarchy import is_zone
from nowcastutils.hierarchy import parent as parent_of

__all__ = [
    "AGGREGATIONS",
    "COLUMNS",
    "DEFAULT_AGGREGATION",
    "FACTORS",
    "FURTHER_MODELS",
    "HORIZONS",
    "HORIZON_WEEKS",
    "MIN_RELEASES",
    "MODELS",
    "OBSERVATION_COLUMNS",
    "Aggregation",
    "aggregation_model",
    "delay_quantile",
    "evaluate",
    "factor_table",
    "first_draws",
    "further_outbreaks",
    "hub_codes",
    "longest_delay_weeks",
    "model_task",
    "models_by_name",
    "observation_table",
    "origin_cutoffs",
    "outbreak_model",
    "outbreak_tasks",
    "release_cutoffs",
    "sample_table",
    "series_label",
    "truth_table",
]

log = logging.getLogger(__name__)

MODELS: Final = (
    "randomwalknowcast",
    "randomwalk",
    "foundation_zeroshot_complete",
    "foundation_zeroshot",
    "foundation",
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
)
"""The baseline, the random walk, zero-shot Chronos-3 on complete data and
on the ragged releases, the fine-tuned ragged model, and the
baselinenowcast sensitivity: zero-shot and fine-tuned Chronos-3 on the
baseline's point nowcast. The same Chronos-3 models as the German and
Ebola studies."""

MIN_RELEASES: Final = 6
"""Releases up to the first origin: two weeks of context past the
weekly models' four-week $D$."""

HORIZON_WEEKS: Final = 5
"""Weeks from an origin to past its last forecast week: the rest of the
cut-off's week and three more, with a week to spare. An origin is at
least this plus the outbreak's longest delay before its last report."""

HORIZONS: Final = tuple(range(-4, 4))
"""Forecast weeks from the reference date."""

ORIGINS: Final = 4
"""Origins per outbreak, spread evenly over its releases."""

DRAW: Final = 1
"""The observation draw of each simulation scored."""


@dataclass(frozen=True)
class Aggregation:
    """One way the held-out outbreaks are given to the models and scored.

    Attributes
    ----------
    releases : str
        `weekly` (on the outbreak's weekday) or `daily` releases.
    data : str
        `daily`, `weekly` or `3day` counts, the data the models take (the
        foundation models' source).
    ends : str
        `weekly`, targets ending on Saturdays, `daily`, ending every day
        (rolling sums, or daily counts with `quantiles`), or `3day`,
        ending on the origin and every third day either side.
    quantiles : bool
        Whether the targets are daily counts, each model's own daily
        quantiles at `QUANTILE_LEVELS`.
    days : int
        Days each target sums: 7 for weekly totals and 7-day sums, 3 for
        3-day ones, 1 for daily counts.
    """

    releases: str
    data: str
    ends: str
    quantiles: bool = False
    days: int = 7


AGGREGATIONS: Final[dict[str, Aggregation]] = {
    "weekly": Aggregation("weekly", "daily", "weekly"),
    "weekly_counts": Aggregation("weekly", "weekly", "weekly"),
    "weekly_daily_releases": Aggregation("daily", "daily", "weekly"),
    "7day": Aggregation("daily", "daily", "daily"),
    "daily": Aggregation("daily", "daily", "daily", quantiles=True, days=1),
    "3day_steps": Aggregation("daily", "3day", "3day", days=3),
    "3day_totals": Aggregation("daily", "daily", "3day", days=3),
    "3day_rolling": Aggregation("daily", "daily", "daily", days=3),
}
"""The aggregations the deployed forecaster takes, by the `target` their
rows carry: weekly totals from daily counts released weekly (the Ebola
hub's data, the default), from weekly counts released weekly and from
daily counts released daily; from daily releases, 7-day rolling sums
ending each day and daily counts (the German hub's targets); and from
daily releases, 3-day totals from 3-day steps and from daily counts, and
3-day rolling sums ending each day (the training's 3-day blocks)."""

DEFAULT_AGGREGATION: Final = "weekly"
"""The aggregation every outbreak is scored on."""

FURTHER_MODELS: Final = (
    "randomwalknowcast",
    "foundation_zeroshot_complete",
    "foundation_zeroshot",
    "foundation",
)
"""The models the further aggregations run by default: the main text's."""

COLUMNS: Final = (
    "study",
    "model",
    "location",
    "target",
    "origin_date",
    "target_date",
    "horizon",
    "quantile_level",
    "sample_id",
    "value",
    "truth",
)
"""The long table's columns (`paper/schema.md`)."""

FACTORS: Final = (
    "window",
    "gt_family",
    "incubation_family",
    "trajectory",
    "rt_change",
    "delay_family",
    "delay_form",
    "delay_change",
    "delay_jitter",
    "reporting",
    "report_days",
    "report_dow",
    "reference_dow",
    "delay_dow",
    "observation",
    "strata",
    "spread",
    "place_rt",
    "regions",
    "seeding",
    "mixing",
    "imports",
    "shocks",
    "delay_places",
    "obs_strata",
    "strata_link",
    "observation_strata",
    "reporting_strata",
    "report_cap",
    "report_stop",
    "revisions",
    "delay_strata_noise",
    "delay_change_strata",
    "delay_change_switch",
    "delay_counts",
    "bursts",
    "withdrawals",
    "correction_release",
    "one_offs",
    "problem_spread",
    "quality_change",
    "quality_change_strata",
    "ascertainment_change",
    "ascertainment_change_strata",
    "ascertainment_change_switch",
    "ascertainment_counts",
    "incubation_change",
    "incubation_change_strata",
    "incubation_change_switch",
    "n_places",
    "n_ages",
    "max_delay",
    "delay_mean",
    "delay_cv",
    "sqrt_phi",
    "target_size",
    "weeks",
    "cases",
)
"""The held-out grid's design factors (the settings files' columns) and
other settings that scores are broken down by, as `factor_table` gives
them."""

OBSERVATION_COLUMNS: Final = (
    "study",
    "location",
    "target",
    "target_date",
    "as_of_date",
    "value",
)
"""The observations table's columns (`paper/schema.md`)."""


def series_label(outbreak: str, place: str) -> str:
    """Return the `location` of a place of an outbreak, unique over them."""
    return f"{outbreak}_{place}"


def release_cutoffs(counts: pd.DataFrame, outbreak: str) -> list[str]:
    """Return an outbreak's weekly release cut-offs to its last report.

    Releases fall on one weekday from Wednesday to Saturday, drawn from
    the outbreak's id, as the hub's do.

    Parameters
    ----------
    counts : pandas.DataFrame
        The outbreak's triangle, as `finetune.releases` reads it.
    outbreak : str
        Its id.

    Returns
    -------
    list of str
        The cut-offs, ISO format.
    """
    rng = np.random.default_rng(zlib.crc32(outbreak.encode()))
    return weekly_cutoffs(
        str(counts["report_date"].min()),
        str(counts["report_date"].max()),
        release_weekday(rng),
    )


def origin_cutoffs(
    counts: pd.DataFrame, outbreak: str, n_origins: int
) -> tuple[list[str], list[str]]:
    """Return an outbreak's weekly cut-offs and its origins among them.

    Parameters
    ----------
    counts : pandas.DataFrame
        The outbreak's triangle.
    outbreak : str
        Its id.
    n_origins : int
        Origins wanted. Fewer are returned if fewer releases qualify.

    Returns
    -------
    tuple of list of str
        The release cut-offs up to the last origin, and the origins.
    """
    end = pd.Timestamp(counts["report_date"].max()).date()
    weeks = longest_delay_weeks(counts) + HORIZON_WEEKS
    last = (end - dt.timedelta(weeks=weeks)).isoformat()
    cutoffs = [c for c in release_cutoffs(counts, outbreak) if c <= last]
    if len(cutoffs) < MIN_RELEASES:
        return cutoffs, []
    at = np.linspace(MIN_RELEASES - 1, len(cutoffs) - 1, n_origins)
    picks = sorted({round(i) for i in at})
    return cutoffs, [cutoffs[i] for i in picks]


def _daily_cutoffs(counts: pd.DataFrame, last: str) -> list[str]:
    """Return a release every day from the first report to `last`."""
    first = pd.Timestamp(counts["report_date"].min())
    return list(pd.date_range(first, last, freq="D").strftime("%Y-%m-%d"))


def _target_ends(origin: str, ref: dt.date, ends: str) -> tuple[str, ...]:
    """Return the target end dates: Saturdays, or the days they span.

    Every day, or with 3-day ends the origin and every third day either
    side.
    """
    weeks = [ref + dt.timedelta(weeks=h) for h in HORIZONS]
    if ends == "weekly":
        return tuple(w.isoformat() for w in weeks)
    days = pd.date_range(weeks[0] - dt.timedelta(days=6), weeks[-1])
    if ends == "3day":
        days = days[(days - pd.Timestamp(origin)).days % 3 == 0]
    return tuple(days.strftime("%Y-%m-%d"))


def outbreak_tasks(
    counts: pd.DataFrame,
    outbreak: str,
    n_origins: int,
    n_samples: int = 200,
    seed: int = 1,
    aggregation: str = DEFAULT_AGGREGATION,
) -> list[ForecastTask]:
    """Return a task at each origin of one outbreak.

    Parameters
    ----------
    counts : pandas.DataFrame
        The outbreak's triangle.
    outbreak : str
        Its id.
    n_origins : int
        Origins wanted (`origin_cutoffs`).
    n_samples : int
        Sample trajectories per forecast.
    seed : int
        Seed of the tasks.
    aggregation : str
        A key of `AGGREGATIONS`: daily releases give a release every day
        to the last origin, at the same origins, and daily ends a target
        every day the weekly targets span.

    Returns
    -------
    list of ForecastTask
        One per origin. A single place is the country, with no provinces.
    """
    agg = AGGREGATIONS[aggregation]
    cutoffs, origins = origin_cutoffs(counts, outbreak, n_origins)
    if not origins:
        return []
    if agg.releases == "daily":
        cutoffs = _daily_cutoffs(counts, origins[-1])
    weekly = _with_parents(_releases(counts, "weekly", cutoffs), ["total"])
    daily = _with_parents(
        _releases(counts, "daily", cutoffs), ["observed", "imputed"]
    )
    weekly.insert(0, "kind", "simulated")
    daily.insert(0, "kind", "simulated")
    strata = sorted(set(counts["location"]))
    provinces = tuple(strata) if len(strata) > 1 else ()
    tasks = []
    for origin in origins:
        ref = epiweek_end(origin)
        target = weekly.loc[weekly["vintage"] == origin]
        tasks.append(
            ForecastTask(
                vintage=origin,
                reference_date=ref,
                kind="simulated",
                cutoff=origin,
                target=target.reset_index(drop=True),
                delays=None,
                locations=provinces,
                target_end_dates=_target_ends(origin, ref, agg.ends),
                n_samples=n_samples,
                seed=seed,
                target_history=weekly.loc[
                    weekly["vintage"] <= origin
                ].reset_index(drop=True),
                daily_history=daily.loc[daily["vintage"] <= origin].reset_index(
                    drop=True
                ),
            )
        )
    return tasks


def hub_codes(counts: pd.DataFrame) -> pd.DataFrame:
    """Return an outbreak with its strata in the hub's location codes.

    The random walks read a stratum's parent from its code
    (`data.hierarchy.parent`): a province `CD-XX` sits in the
    country `CD` and a zone `CD-XX-NN` in its province. So place `P01`
    becomes `CD-01`, age group `A1` in one place `CD-A1`, and age group
    `A1` of place `P01` `CD-01-A1`, whose parent is `CD-01`.

    Parameters
    ----------
    counts : pandas.DataFrame
        One or more outbreaks' triangles, as the simulator writes them.

    Returns
    -------
    pandas.DataFrame
        The same rows with `location` recoded.
    """
    codes = (
        counts["location"]
        .astype(str)
        .str.replace(r"^P(\d+)-A(\d+)$", r"CD-\1-A\2", regex=True)
        .str.replace(r"^P(\d+)$", r"CD-\1", regex=True)
        .str.replace(r"^A(\d+)$", r"CD-A\1", regex=True)
    )
    return counts.assign(location=codes)


def _releases(
    counts: pd.DataFrame, source: str, cutoffs: Sequence[str]
) -> pd.DataFrame:
    """Return `finetune.releases` of an outbreak, one place as the country.

    An outbreak with one stratum has the country's rows only, as its
    tasks forecast the country alone (`outbreak_tasks`).
    """
    places = counts["location"].to_numpy()
    if len(places) and (places == places[0]).all():
        counts = counts.assign(location=NATIONAL)
    return releases(counts, source, cutoffs)


def _with_parents(rows: pd.DataFrame, values: list[str]) -> pd.DataFrame:
    """Add each missing parent below the country as the sum of its strata.

    Age groups by place have their place as parent, which the simulator
    does not report on its own, so its rows are the sum over its ages.
    """
    parent = rows["location"].map(parent_of)
    missing = ~parent.isin(set(rows["location"]) | {NATIONAL, None})
    if not missing.any():
        return rows
    keys = [c for c in rows.columns if c not in (*values, "location")]
    sums = (
        rows.loc[missing]
        .assign(location=parent[missing])
        .groupby([*keys, "location"], as_index=False)[values]
        .sum()
    )
    return pd.concat([rows, sums[list(rows.columns)]], ignore_index=True)


def _daily_values(
    counts: pd.DataFrame, vintages: Sequence[str], target: str
) -> pd.DataFrame:
    """Return each day's count, or sum (`Aggregation.days`), as reported.

    Each release's sums of the days of `target` ending on each day.

    Days with no case reported yet are zeros, from the first onset to the
    release's cut-off.

    Returns
    -------
    pandas.DataFrame
        `vintage`, `location`, `target_end_date` and `value`.
    """
    # Each place of age groups by place has its total, as the tasks do.
    rows = _with_parents(
        _releases(counts, "daily", list(vintages)), ["observed", "imputed"]
    )
    first = pd.Timestamp(counts["reference_date"].min())
    out = []
    for (vintage, place), one in rows.groupby(["vintage", "location"]):
        days = pd.date_range(first, str(vintage), freq="D")
        series = (
            one.set_index(pd.to_datetime(one["onset_date"]))["observed"]
            .reindex(days, fill_value=0)
            .astype(float)
        )
        width = AGGREGATIONS[target].days
        if width > 1:
            series = series.rolling(width, min_periods=1).sum()
        out.append(
            pd.DataFrame(
                {
                    "vintage": vintage,
                    "location": place,
                    "target_end_date": days.strftime("%Y-%m-%d"),
                    "value": series.to_numpy(),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def truth_table(
    counts: pd.DataFrame, target: str = DEFAULT_AGGREGATION
) -> pd.DataFrame:
    """Return the final count of each place and target of an outbreak.

    Parameters
    ----------
    counts : pandas.DataFrame
        The outbreak's triangle.
    target : str
        A key of `AGGREGATIONS`: weekly totals, or with other ends each
        day's count (`daily`) or sum of its days (`Aggregation.days`).

    Returns
    -------
    pandas.DataFrame
        `location`, `target_end_date` and `truth`, the country included.
    """
    last = str(pd.Timestamp(counts["report_date"].max()).date())
    if AGGREGATIONS[target].ends != "weekly":
        rows = _daily_values(counts, [last], target)
        return rows.rename(columns={"value": "truth"})[
            ["location", "target_end_date", "truth"]
        ]
    # Each place of age groups by place has its total, as the tasks do.
    rows = _with_parents(_releases(counts, "weekly", [last]), ["total"])
    return rows.rename(columns={"total": "truth"})[
        ["location", "target_end_date", "truth"]
    ]


def sample_table(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    outbreak: str,
    target: str = DEFAULT_AGGREGATION,
) -> pd.DataFrame:
    """Return the long sample table of one outbreak's forecasts.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Output of `backtest.run_forecasts`.
    truth : pandas.DataFrame
        Output of `truth_table`. Weeks it lacks have no cases.
    outbreak : str
        The outbreak's id, which labels its places.
    target : str
        The aggregation, its `target`.

    Returns
    -------
    pandas.DataFrame
        Columns `COLUMNS`. Rows with a `quantile` column in place of
        `sample` are quantile forecasts.
    """
    form = "quantile" if "quantile" in forecasts else "sample"
    keep = ["model", "vintage", "location", "target_end_date", form]
    if "as_of" in forecasts:
        forecasts = forecasts.loc[forecasts["as_of"].isna()]
    out = forecasts.loc[:, [*keep, "value"]]
    if form == "sample":
        out = out.rename(columns={"sample": "sample_id"})
        out["quantile_level"] = np.nan
    else:
        out = out.rename(columns={"quantile": "quantile_level"})
        out["sample_id"] = pd.array([pd.NA] * len(out), dtype="Int64")
    out["target"] = target
    out = out.merge(truth, on=["location", "target_end_date"], how="left")
    out["truth"] = out["truth"].fillna(0.0)
    out["location"] = [series_label(outbreak, p) for p in out["location"]]
    out.insert(0, "study", "synthetic")
    out = out.rename(
        columns={"vintage": "origin_date", "target_end_date": "target_date"}
    )
    out["horizon"] = (
        pd.to_datetime(out["target_date"]) - pd.to_datetime(out["origin_date"])
    ).dt.days
    return out[list(COLUMNS)]


def observation_table(
    counts: pd.DataFrame,
    outbreak: str,
    n_origins: int,
    aggregations: Sequence[str] = (DEFAULT_AGGREGATION,),
) -> pd.DataFrame:
    """Return the weekly counts as of each release, and the final counts.

    The releases run to the last report, so `paperfigs.truth.rolling_truth`
    finds the count reported D days after each target.

    Parameters
    ----------
    counts : pandas.DataFrame
        One outbreak's triangle.
    outbreak : str
        Its id.
    n_origins : int
        As `origin_cutoffs`. An outbreak with no origin has no rows.
    aggregations : sequence of str
        Keys of `AGGREGATIONS`, each the `target` of its rows. Every
        aggregation's truth is read from the same weekly releases: the
        weekly totals for weekly ends, and each day's count or sum of its
        days for other ends, over the weeks a release's truth can need
        (`longest_delay_weeks` and `HORIZON_WEEKS` before it).

    Returns
    -------
    pandas.DataFrame
        `paper/schema.md`'s observations: `study`, `location`,
        `target_date`, `as_of_date` and `value`. The last `as_of_date` is
        the simulation's last report, which gives the truth.
    """
    _, origins = origin_cutoffs(counts, outbreak, n_origins)
    if not origins:
        return pd.DataFrame(columns=list(OBSERVATION_COLUMNS))
    end = str(pd.Timestamp(counts["report_date"].max()).date())
    cutoffs = release_cutoffs(counts, outbreak)
    rows = _with_parents(
        _releases(counts, "weekly", sorted({*cutoffs, end})), ["total"]
    )
    # Weeks with no case reported yet are zeros, from the first week to
    # the week of each release's cut-off.
    first = pd.Timestamp(rows["target_end_date"].min())
    places = sorted(set(rows["location"]))
    full = [
        (vintage, place, week.strftime("%Y-%m-%d"))
        for vintage in sorted(set(rows["vintage"]))
        for place in places
        for week in pd.date_range(first, epiweek_end(vintage), freq="7D")
    ]
    keys = ["vintage", "location", "target_end_date"]
    rows = (
        rows.set_index(keys)["total"]
        .reindex(pd.MultiIndex.from_tuples(full, names=keys), fill_value=0)
        .reset_index()
    )
    weekly = pd.DataFrame(
        {
            "study": "synthetic",
            "location": [series_label(outbreak, p) for p in rows["location"]],
            "target_date": rows["target_end_date"],
            "as_of_date": rows["vintage"],
            "value": rows["total"].astype(float),
        }
    )
    vintages = sorted({*cutoffs, end})
    span = dt.timedelta(weeks=longest_delay_weeks(counts) + HORIZON_WEEKS + 1)
    parts = []
    for name in aggregations:
        if AGGREGATIONS[name].ends == "weekly":
            parts.append(weekly.assign(target=name))
            continue
        days = _daily_values(counts, vintages, name)
        recent = pd.to_datetime(days["target_end_date"]) >= (
            pd.to_datetime(days["vintage"]) - span
        )
        days = days.loc[recent]
        parts.append(
            pd.DataFrame(
                {
                    "study": "synthetic",
                    "location": [
                        series_label(outbreak, p) for p in days["location"]
                    ],
                    "target": name,
                    "target_date": days["target_end_date"],
                    "as_of_date": days["vintage"],
                    "value": days["value"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)[list(OBSERVATION_COLUMNS)]


def model_task(model: ForecastModel, task: ForecastTask) -> ForecastTask:
    """Return the task as a model takes it.

    The random walk models forecast the task's provinces, so a
    single-place outbreak, which has none, gives them the country. Age
    groups by place are zones, so the walks also take their places,
    whose sum by sample is the country (`add_national`).
    """
    if not isinstance(model, RandomWalk):
        return task
    if not task.locations:
        return dataclasses.replace(task, locations=(NATIONAL,))
    places = sorted({parent_of(c) for c in task.locations if is_zone(c)})
    return dataclasses.replace(task, locations=(*places, *task.locations))


def models_by_name(
    names: Sequence[str],
) -> tuple[list[ForecastModel], list[str]]:
    """Build the registered models among `names`.

    Returns
    -------
    tuple
        The models, and the names that are not registered.
    """
    models, skipped = [], []
    for name in names:
        try:
            models.append(get_model(name))
        except KeyError:
            skipped.append(name)
    return models, skipped


def further_outbreaks(ids: Sequence[str], n: int) -> list[str]:
    """Return `n` of the outbreaks, evenly spread over them and their seeds.

    The outbreaks forecast under each further aggregation; all of them
    if there are no more than `n`.
    """
    ordered = sorted(ids)
    if len(ordered) <= n:
        return ordered
    at = np.linspace(0, len(ordered) - 1, n)
    return [ordered[i] for i in sorted({round(i) for i in at})]


def aggregation_model(model: ForecastModel, aggregation: str) -> ForecastModel:
    """Return the model as it takes an aggregation's data.

    With weekly counts or 3-day steps, a foundation model takes them as
    its source (`weekly` or `3day`); the walks keep the daily releases as
    their snapshots, which they need. With daily counts, its aggregation
    head totals windows of the aggregation's days ending on each target
    (`window_days`); daily counts are its own daily quantiles. The random
    walk nowcast sums the aggregation's days (`sum_days`).
    """
    agg = AGGREGATIONS[aggregation]
    if isinstance(model, FoundationModel):
        if agg.data != "daily":
            return dataclasses.replace(model, source=agg.data)
        if agg.quantiles or agg.days == model.window_days:
            return model
        return dataclasses.replace(model, window_days=agg.days)
    if isinstance(model, RandomWalkNowcast) and agg.days > 1:
        return dataclasses.replace(model, sum_days=agg.days)
    return model


def outbreak_model(model: ForecastModel, counts: pd.DataFrame) -> ForecastModel:
    """Return the model with the outbreak's truth delay $T$, if it takes one.

    A foundation model's lag series past $T$, the outbreak's 98%
    reporting delay (`truth_delay_days`), repeat each step's count $T$
    days on, as its training blocks lay them out
    (`nowcastfoundation.forecaster.stop_lags`). Other models, and an
    outbreak with no truth delay, are unchanged.
    """
    if not isinstance(model, FoundationModel) or not truth_delay_defined(
        counts
    ):
        return model
    return dataclasses.replace(model, truth_delay=truth_delay_days(counts))


def _daily_quantiles(
    model: ForecastModel, tasks: Sequence[ForecastTask]
) -> pd.DataFrame:
    """Return a model's own daily count quantiles of each task, if any."""
    own = getattr(model, "daily_quantiles", None)
    if own is None:
        return pd.DataFrame()
    frames = []
    for task in tasks:
        try:
            got = own(task, tuple(QUANTILE_LEVELS))
        except ModelUnavailableError as err:
            log.warning("%s skipped %s: %s", model.name, task.vintage, err)
            continue
        if got is None or got.empty:
            continue
        frames.append(
            got.rename(columns={"date": "target_end_date"}).assign(
                model=model.name, vintage=task.vintage
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def evaluate(
    counts: pd.DataFrame,
    models: Sequence[ForecastModel],
    n_origins: int,
    n_samples: int = 200,
    seed: int = 1,
    aggregation: str = DEFAULT_AGGREGATION,
) -> pd.DataFrame:
    """Forecast one outbreak at each origin and return the long table.

    A model that raises `ModelUnavailableError` has no rows for that
    task. Any other error, such as a fine-tuned checkpoint that cannot be
    fetched, stops the run.

    Parameters
    ----------
    counts : pandas.DataFrame
        One outbreak's triangle, with its `outbreak` column.
    models : sequence of ForecastModel
        The models.
    n_origins, n_samples, seed, aggregation
        As `outbreak_tasks`.

    Returns
    -------
    pandas.DataFrame
        Columns `COLUMNS`, `target` the aggregation.
    """
    outbreak = str(counts["outbreak"].iloc[0])
    agg = AGGREGATIONS[aggregation]
    tasks = outbreak_tasks(
        counts, outbreak, n_origins, n_samples, seed, aggregation
    )
    frames = []
    for model in models:
        mine = outbreak_model(aggregation_model(model, aggregation), counts)
        own = [model_task(mine, t) for t in tasks]
        if agg.quantiles:
            frames.append(_daily_quantiles(mine, own))
        else:
            frames.append(run_forecasts([mine], own))
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=list(COLUMNS))
    forecasts = pd.concat(frames, ignore_index=True)
    return sample_table(
        forecasts, truth_table(counts, aggregation), outbreak, aggregation
    )


def factor_table(counts: pd.DataFrame, settings: pd.DataFrame) -> pd.DataFrame:
    """Return each series of one outbreak with its outbreak's settings.

    Every outbreak has the same aggregation, release schedule rule and
    $D$, so only the simulation settings vary.

    Parameters
    ----------
    counts : pandas.DataFrame
        One outbreak's triangle, with its `outbreak` column.
    settings : pandas.DataFrame
        The simulator's `settings-*.csv` rows, one per outbreak.

    Returns
    -------
    pandas.DataFrame
        `location` (`series_label`), then the `FACTORS` in `settings`, raw,
        and `delay_q98`, the outbreak's 98% reporting delay in days
        (`delay_quantile`), the $D$ of its rolling truth.
    """
    outbreak = str(counts["outbreak"].iloc[0])
    places = sorted(set(truth_table(counts)["location"]))
    factors = [f for f in FACTORS if f in settings]
    mine = settings["outbreak"] == simulations(counts["outbreak"]).iloc[0]
    row = settings.loc[mine, factors].iloc[0]
    out = pd.DataFrame(
        {"location": [series_label(outbreak, p) for p in places]}
    )
    for f in factors:
        out[f] = row[f]
    out["delay_q98"] = truth_delay_days(counts)
    return out


def delay_quantile(counts: pd.DataFrame, q: float) -> int:
    """Return a quantile of an outbreak's reporting delay, in whole days.

    The delay is from onset to report over every simulated case, counting
    only onsets at least its longest delay (`longest_delay_weeks`) before
    the last report, so every delay of theirs is seen. At 0.98 it is the
    truth delay $T$ the training blocks' targets take too
    (`nowcastfoundation.finetune.truth_delay_days`).

    Parameters
    ----------
    counts : pandas.DataFrame
        One outbreak's triangle.
    q : float
        The quantile, in (0, 1].

    Returns
    -------
    int
        The fewest days by which at least `q` of the cases are reported.
    """
    return truth_delay_days(counts, q)


def first_draws(counts: pd.DataFrame, draw: int = 1) -> pd.DataFrame:
    """Return one draw of each simulation, so outbreaks are independent.

    The draws of a simulation share its parameters and differ only in
    their observations.

    Parameters
    ----------
    counts : pandas.DataFrame
        Triangles of outbreaks `<seed>-<index>-<draw>`.
    draw : int
        The draw kept.

    Returns
    -------
    pandas.DataFrame
        The rows of that draw.
    """
    parts = counts["outbreak"].astype(str).str.split("-")
    keep = (parts.str.len() == 3) & (parts.str[2] == str(draw))
    return counts.loc[keep].reset_index(drop=True)


def simulation_files(
    sim_dir: Path, seeds: Sequence[int]
) -> tuple[list[Path], list[Path]]:
    """Return the simulator's counts and settings files of `seeds`.

    A simulation folder may hold other seeds, such as a round's training
    batches beside its held-out ones; only `seeds` are read.

    Raises
    ------
    FileNotFoundError
        If a seed's counts or settings file is missing.
    """
    sim_dir = Path(sim_dir)
    counts = [sim_dir / f"counts-{s}.csv.gz" for s in seeds]
    settings = [sim_dir / f"settings-{s}.csv" for s in seeds]
    absent = [p.name for p in [*counts, *settings] if not p.exists()]
    if absent:
        raise FileNotFoundError(
            f"No simulations in {sim_dir}: {', '.join(absent)}."
        )
    return counts, settings
