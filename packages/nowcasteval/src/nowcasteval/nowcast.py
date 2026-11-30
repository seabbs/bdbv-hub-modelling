# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Backtest of every model on the real releases.

Every real release with a later release is an origin.
The random walk models forecast from the releases up to the origin only
(`nowcastbaselines.randomwalk`).
Stored forecasts of other models, such as the renewal models and hub
teams, are scored with them.
Weeks back $k$ count from the week holding the origin's cut-off, so
forecast weeks have $k < 0$.
Two targets are scored.

**Reported.** The count each later release $o'$ shows, for every week
of the forecast that $o'$ reports.
`randomwalk` is scored on its samples as they are, with no delay.
Every other model forecasts the final count $X$ of a week and is mapped
to what $o'$ shows through its own modelled delay, the share
$\pi$ of a day's final count reported by each age (`delay_curves`,
`week_shares`).
Of the count $X - R_o$ outstanding at the origin, with $R_o$ the count
reported there, $o'$ reports a draw from
$\text{Binomial}(X - R_o, q)$, with
$q = (\pi_{o'} - \pi_o) / (1 - \pi_o)$ (`draw_reported`).
A model with no modelled delay, such as a hub team, is scored on
complete weeks only.

**Complete weeks.** The count the latest release shows for the weeks it
reports in full, decided from the releases alone and never from a
model (`complete_weeks`).
By default a week is complete when it is at least `COMPLETE_WEEKS` weeks
old at the latest release and grew by less than `COMPLETE_GROWTH`
between the last two releases.
With a truth delay $D$, each week's truth is instead its count in the
first release whose cut-off is at least $D$ days after the week ends
(`rolling_truth`), and weeks no release has reached yet are not scored.
The backtest takes $D$ from its config, or estimates it as the age by
which `TRUTH_LEVEL` of the national count is reported
(`reporting_delay`, `resolve_truth_delay`).

A model that cannot forecast from an origin, such as a nowcast with no
pair of releases within the delay window, is listed with no forecasts
there.
A model with no snapshots stops the run.

Scores are CRPS, log CRPS, coverage and bias
(`nowcasteval.scoring`)
and every table counts its forecasts, $n$.
The energy score is scored from the same drawn samples, one per origin,
release, target and scale.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, Self

import numpy as np
import pandas as pd

import nowcastutils.truth as shared_truth
from nowcasteval.scoring import (
    SCORE_COLUMNS,
    energy_scores,
    pairwise_skill,
    relative_skill,
    score_forecasts,
)
from nowcastutils.base import (
    NATIONAL,
    ForecastModel,
    ForecastTask,
    MissingSnapshots,
    ModelUnavailableError,
    add_national,
    get_model,
)
from nowcastutils.dates import as_date, epiweek_end
from nowcastutils.files import write_csv
from nowcastutils.hierarchy import province_of
from nowcastutils.releases import (
    TRUTH_LEVEL,
    cumulative_first_release,
    release_cutoff,
)

__all__ = [
    "COMPLETE_GROWTH",
    "COMPLETE_WEEKS",
    "RANDOM_WALK",
    "SUMMARY_LEVELS",
    "TRUTH_LEVEL",
    "ForecastParts",
    "ReleaseBacktest",
    "ReleaseForecasts",
    "complete_weeks",
    "delay_curves",
    "draw_reported",
    "forecast_releases",
    "model_origin_rows",
    "relative_crps",
    "relative_energy",
    "release_backtest",
    "reported_samples",
    "reporting_delay",
    "resolve_truth_delay",
    "rolling_truth",
    "score_releases",
    "stack_parts",
    "summarise",
    "truth_from_vintage",
    "truth_sensitivity",
    "truth_skip",
    "week_shares",
    "weeks_back_from_cutoff",
]

if TYPE_CHECKING:
    from nowcasteval.backtest import BacktestConfig

log = logging.getLogger(__name__)

RANDOM_WALK = "randomwalk"
"""The model scored on its samples as they are, with no delay."""

COMPLETE_WEEKS = 4
"""Weeks a week must be old at the latest release to count as complete.

About the age by which 95% of the national count is reported (28 days on
the hub's releases to 2026-11-22, `truth_sensitivity`). The rule's result
hardly depends on it: from 3 to 6 weeks, with `COMPLETE_GROWTH` from 1%
to 5%, 2.8% to 3.7% of the place-weeks an earlier release calls complete
differ from the latest release by more than 2%, and 1.0% to 1.1% by more
than 10%."""

COMPLETE_GROWTH = 0.02
"""Most a complete week may grow between the last two releases.

The size of revision taken as final: a week still growing by more is not
yet reported in full. See `COMPLETE_WEEKS` for how little the choice
moves the result."""

SUMMARY_LEVELS: Final = (0.05, 0.25, 0.5, 0.75, 0.95)
"""Quantile levels of the nowcast summaries, as columns `q5` to `q95`."""
_KEYS = (
    "model",
    "origin",
    "target",
    "truth_vintage",
    "location",
    "target_end_date",
)


@dataclass(frozen=True)
class ReleaseBacktest:
    """The result of `release_backtest`.

    Attributes
    ----------
    scores : pandas.DataFrame
        One row per scored forecast: the keys, `weeks_back`, `truth`,
        `complete_at_latest` and the scores.
    quantiles : pandas.DataFrame
        The 5, 25, 50, 75 and 95% quantiles of every forecast, with the
        count reported at the origin and the truth where there is one.
    energy : pandas.DataFrame
        `energy_scores` by `origin`, `target`, `truth_vintage` and
        `scale`, on the cells every model of the origin forecasts.
    origins : pandas.DataFrame
        One row per origin and model: `status`, `reason` and the number
        of forecasts scored on each target.
    fits : pandas.DataFrame
        Each model's fit summaries from `ForecastModel.fit_diagnostics`.
    """

    scores: pd.DataFrame
    quantiles: pd.DataFrame
    energy: pd.DataFrame
    origins: pd.DataFrame
    fits: pd.DataFrame


def delay_curves(summary: pd.DataFrame, places: Sequence[str]) -> pd.DataFrame:
    """Return a model's share of a day's final count reported by age.

    Each place takes the model's delay at that place, and a zone with none
    its province's. A place with neither, such as a province never seeded,
    takes the model's common delay: its shared delay (location `"shared"`),
    as in the renewal model, or the pooled delay (`"pooled"`) that fits
    from before province delays store for every place. The country takes
    none and is the sum of its provinces.

    Parameters
    ----------
    summary : pandas.DataFrame
        The model's delay summary (`delay_summary`), with `location`,
        `x` (age in days), `quantity` and `q50`. The rows with quantity
        `reported_share` are used.
    places : sequence of str
        The places to map.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `age` and `share`, for the places the model
        has a delay for.
    """
    rows = summary.loc[summary["quantity"] == "reported_share"]
    rows = rows.rename(columns={"x": "age", "q50": "share"})
    by_place = {str(loc): grp for loc, grp in rows.groupby("location")}
    common = next((k for k in ("pooled", "shared") if k in by_place), None)
    frames = []
    for place in places:
        if place in by_place:
            key = place
        elif province_of(place) in by_place:
            key = province_of(place)
        elif place != NATIONAL and common is not None:
            key = common
        else:
            continue
        frames.append(by_place[key].assign(location=place))
    out = pd.concat(frames, ignore_index=True) if frames else rows.iloc[:0]
    return out.astype({"age": int})[["location", "age", "share"]]


def week_shares(
    curves: pd.DataFrame, cutoff: dt.date, weeks: Sequence[str]
) -> pd.DataFrame:
    r"""Return the share of each week's final count reported by a cut-off.

    Day $t$ is $a = c - t$ days old at cut-off $c$, with share $\pi(a)$
    from the place's curve, its last value past the curve's ages, and
    $\pi = 0$ for days after the cut-off.
    A week's share is the mean over its seven days.

    Parameters
    ----------
    curves : pandas.DataFrame
        `delay_curves` output.
    cutoff : datetime.date
        The cut-off of the release.
    weeks : sequence of str
        Hub week ends.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `target_end_date` and `share`, for every
        place in `curves`.
    """
    ends = [as_date(w) for w in weeks]
    age = np.array([[(cutoff - e).days + d for d in range(7)] for e in ends])
    frames = []
    for loc, grp in curves.groupby("location"):
        c = grp.sort_values("age")
        pi = np.where(
            age >= 0,
            np.interp(age, c["age"].to_numpy(), c["share"].to_numpy()),
            0.0,
        )
        frames.append(
            pd.DataFrame(
                {
                    "location": loc,
                    "target_end_date": list(weeks),
                    "share": pi.mean(axis=1),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def draw_reported(
    samples: pd.DataFrame,
    reported: pd.DataFrame,
    now: pd.DataFrame,
    then: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    r"""Draw the count a later release reports from samples of the final count.

    Of the count $X - R_o$ outstanding at the origin, with $R_o$ the count
    reported there, the later release $o'$ reports a binomial draw with
    probability $q = (\pi_{o'} - \pi_o) / (1 - \pi_o)$, the share it is
    expected to report. Each sample becomes
    $R_o + \text{Binomial}(X - R_o, q)$, with the sign carried when
    $X < R_o$. A week fully reported at the origin has $q = 1$.

    Parameters
    ----------
    samples : pandas.DataFrame
        Columns `location`, `target_end_date`, `sample` and `value`.
    reported : pandas.DataFrame
        Columns `location`, `target_end_date` and `reported`, the counts
        at the origin. Weeks not in it have 0 reported.
    now, then : pandas.DataFrame
        `week_shares` at the origin's cut-off and the later one's.
    rng : numpy.random.Generator
        Random numbers.

    Returns
    -------
    pandas.DataFrame
        The samples of the places and weeks in `now`, drawn.
    """
    keys = ["location", "target_end_date"]
    share = now.merge(then, on=keys, suffixes=("_o", "_l"))
    rows = samples.merge(share, on=keys).merge(reported, on=keys, how="left")
    pi_o, pi_l = rows.pop("share_o"), rows.pop("share_l")
    q = np.divide(
        pi_l - pi_o, 1.0 - pi_o, out=np.ones(len(rows)), where=pi_o < 1.0
    ).clip(0.0, 1.0)
    r = rows.pop("reported").fillna(0.0)
    left = np.round(rows["value"] - r).astype(np.int64)
    rows["value"] = r + np.sign(left) * rng.binomial(np.abs(left), q)
    return rows


def complete_weeks(
    target: pd.DataFrame,
    daily: pd.DataFrame,
    vintage: str,
    rule: str = "growth",
    weeks: int = COMPLETE_WEEKS,
    growth: float = COMPLETE_GROWTH,
) -> pd.DataFrame:
    """Say which weeks a release reports in full, from the releases alone.

    Parameters
    ----------
    target : pandas.DataFrame
        The tidy target table, with every real release.
    daily : pandas.DataFrame
        Daily onsets by release, for the release's cut-off.
    vintage : str
        The release.
    rule : str
        `"growth"`: at least `weeks` old and grew by less than `growth`
        since the release before. `"age"`: at least `weeks` old.
    weeks : int
        Weeks back from the week holding the release's cut-off.
    growth : float
        Most a complete week may grow, as a share of its earlier count.
        A week at 0 in both releases has grown by 0.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `target_end_date`, `age` (weeks back),
        `growth` and `complete`.

    Raises
    ------
    ValueError
        If `rule` is not `"growth"` or `"age"`.
    """
    if rule not in ("growth", "age"):
        raise ValueError(f"Unknown rule {rule!r}: use 'growth' or 'age'.")
    real = target.loc[target["kind"] == "real"]
    releases = sorted(str(v) for v in real["vintage"].unique())
    before = [v for v in releases if v < vintage]
    rows = truth_from_vintage(real, vintage).rename(columns={"truth": "now"})
    if before:
        prev = truth_from_vintage(real, before[-1]).rename(
            columns={"truth": "then"}
        )
        rows = rows.merge(prev, on=["location", "target_end_date"], how="left")
    else:
        rows["then"] = np.nan
    up = rows["now"] - rows["then"]
    rows["growth"] = np.where(
        rows["then"] > 0,
        up / rows["then"].where(rows["then"] > 0, 1.0),
        np.where(up > 0, np.inf, 0.0),
    )
    rows.loc[rows["then"].isna(), "growth"] = np.nan
    rows["age"] = weeks_back_from_cutoff(
        daily, vintage, rows["target_end_date"]
    )
    old = rows["age"] >= weeks
    if rule == "growth":
        old &= rows["growth"].fillna(np.inf) < growth
    rows["complete"] = old
    return rows[
        ["location", "target_end_date", "age", "growth", "complete"]
    ].reset_index(drop=True)


def weeks_back_from_cutoff(
    daily: pd.DataFrame, vintage: str, weeks: pd.Series
) -> pd.Series:
    """Return weeks back from the week holding a release's cut-off.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily onsets by release.
    vintage : str
        The release.
    weeks : pandas.Series
        Hub week ends.

    Returns
    -------
    pandas.Series
        Whole weeks, below 0 for weeks after the cut-off week.
    """
    here = pd.Timestamp(epiweek_end(release_cutoff(daily, vintage)))
    back = (here - pd.to_datetime(weeks.reset_index(drop=True))).dt.days // 7
    return back.astype(int).set_axis(weeks.index)


def reported_samples(
    samples: pd.DataFrame,
    summary: pd.DataFrame | None,
    model: str,
    origin: str,
    later: Sequence[str],
    daily: pd.DataFrame,
    reported: pd.DataFrame,
    rng: np.random.Generator,
) -> dict[str, pd.DataFrame]:
    """Return a model's samples of what each later release shows.

    `randomwalk`'s samples are returned as they are, with no delay.
    Another model's places are mapped by its delay (`delay_curves`,
    `draw_reported`), a place it has no delay for is returned as it is,
    and the country is the sum of the provinces.
    A model with no delay summary, such as a hub team, has none.

    Parameters
    ----------
    samples : pandas.DataFrame
        The model's final-count samples, with `location`,
        `target_end_date`, `sample` and `value`.
    summary : pandas.DataFrame or None
        The model's delay summary at the origin.
    model : str
        The model's name.
    origin : str
        The origin release.
    later : sequence of str
        The later releases.
    daily : pandas.DataFrame
        Daily onsets by release, for the cut-offs.
    reported : pandas.DataFrame
        Columns `location`, `target_end_date` and `reported`, the counts
        at the origin.
    rng : numpy.random.Generator
        Random numbers.

    Returns
    -------
    dict of str to pandas.DataFrame
        Samples by later release.
    """
    if model == RANDOM_WALK:
        return dict.fromkeys(later, samples)
    if summary is None:
        return {}
    places = samples.loc[samples["location"] != NATIONAL]
    curves = delay_curves(summary, sorted(set(places["location"])))
    mapped = places["location"].isin(set(curves["location"]))
    whole = NATIONAL in set(samples["location"])
    if not mapped.any():
        kept = add_national(places) if whole else places
        return dict.fromkeys(later, kept)
    weeks = sorted(set(samples["target_end_date"]))
    now = week_shares(curves, release_cutoff(daily, origin), weeks)
    out = {}
    for o2 in later:
        then = week_shares(curves, release_cutoff(daily, o2), weeks)
        drawn = draw_reported(places.loc[mapped], reported, now, then, rng)
        both = pd.concat([drawn, places.loc[~mapped]], ignore_index=True)
        out[o2] = add_national(both) if whole else both
    return out


def _label(
    samples: pd.DataFrame,
    model: str,
    origin: str,
    target: str,
    truth_vintage: str,
    daily: pd.DataFrame,
) -> pd.DataFrame:
    out = samples.copy()
    out["model"] = model
    out["origin"] = origin
    out["target"] = target
    out["truth_vintage"] = truth_vintage
    out["weeks_back"] = weeks_back_from_cutoff(
        daily, origin, out["target_end_date"]
    )
    return out


def truth_from_vintage(target: pd.DataFrame, vintage: str) -> pd.DataFrame:
    """Return one vintage's totals as a truth table.

    Parameters
    ----------
    target : pandas.DataFrame
        Target rows.
    vintage : str
        The vintage to use as truth.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `target_end_date` and `truth`.
    """
    rows = target.loc[target["vintage"] == vintage]
    return rows[["location", "target_end_date", "total"]].rename(
        columns={"total": "truth"}
    )


def rolling_truth(target: pd.DataFrame, delay: int) -> pd.DataFrame:
    """Return each week's count in the first release `delay` days after it.

    Parameters
    ----------
    target : pandas.DataFrame
        Target rows of every release, with `vintage`, `cutoff`,
        `location`, `target_end_date` and `total`.
    delay : int
        $D$, the days from the end of a week to the cut-off of the release
        that gives its truth.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `target_end_date`, `truth` and
        `truth_vintage`, the release used. Weeks with no release $D$ days
        after them have no row.
    """
    keys = ["location", "target_end_date"]
    rows = target.sort_values(["cutoff", "vintage"], ignore_index=True)
    group = rows.groupby(keys, sort=False).ngroup().to_numpy()
    weeks = rows.assign(group=group).drop_duplicates(keys)
    due = pd.to_datetime(weeks["target_end_date"]) + pd.Timedelta(days=delay)
    # The first release on or after the week's end plus $D$, as every
    # truth at $T$ is taken (`nowcastutils.truth`).
    pick = shared_truth.truth_release(
        pd.to_datetime(rows["cutoff"]).to_numpy(),
        due.to_numpy(),
        first_after=True,
        release_group=group,
        target_group=weeks["group"].to_numpy(),
    )
    # In release order, as the truth has always been listed.
    first = rows.iloc[np.sort(pick[pick >= 0])]
    out = first.rename(columns={"total": "truth", "vintage": "truth_vintage"})
    return out[
        ["location", "target_end_date", "truth", "truth_vintage"]
    ].reset_index(drop=True)


def reporting_delay(
    target: pd.DataFrame,
    level: float = TRUTH_LEVEL,
    skip: Collection[str] = (),
    location: str = NATIONAL,
) -> int | None:
    """Return the age in days by which `level` of a place's count is reported.

    Each earlier release's count of a week is set against the latest
    release's count of that week, at the week's age in the release: the
    days from the week's end to the release, rounded up to whole weeks.
    The counts are pooled over releases at each age.

    Parameters
    ----------
    target : pandas.DataFrame
        Target rows of every release, with `vintage`, `location`,
        `target_end_date` and `total`.
    level : float
        The share of the latest count to reach.
    skip : collection of str
        Releases left out, as revisions rather than reporting delays.
    location : str
        The place, by default the country.

    Returns
    -------
    int or None
        The first age, in days, whose pooled share reaches `level`, or
        None if none does.
    """
    rows = target.loc[target["location"] == location]
    vintages = pd.to_datetime(rows["vintage"])
    weeks = pd.to_datetime(rows["target_end_date"])
    last = vintages == vintages.max()
    final = pd.Series(rows.loc[last, "total"].to_numpy(), weeks.loc[last])
    early = ~last & ~rows["vintage"].astype(str).isin(skip)
    days = (vintages - weeks).dt.days.loc[early]
    pooled = (
        pd.DataFrame(
            {
                "age": np.ceil(days / 7).astype(int),
                "reported": rows.loc[early, "total"],
                "final": weeks.loc[early].map(final),
            }
        )
        .dropna(subset=["final"])
        .groupby("age")[["reported", "final"]]
        .sum()
    )
    share = pooled["reported"] / pooled["final"].where(pooled["final"] > 0)
    reached = share.index[share >= level]
    return int(reached.min()) * 7 if len(reached) else None


def truth_sensitivity(
    target: pd.DataFrame,
    daily: pd.DataFrame,
    levels: Sequence[float] = (0.9, 0.95, 0.98, 0.99),
    weeks: Sequence[int] = (3, 4, 5, 6),
    growths: Sequence[float] = (0.01, 0.02, 0.05),
    skip: Collection[str] = (),
) -> dict[str, pd.DataFrame]:
    """Return how the truth-final constants move what is scored.

    Two checks on the releases alone, with no model:

    - `delays`: the truth delay $D$ (`reporting_delay`) at each `level`,
      the share of the national count reported by that age; missing
      where no age reaches it.
    - `complete`: for each `weeks` and `growth` of the `"growth"` rule
      (`complete_weeks`), the weeks each earlier release calls complete
      against the latest release: the share of place-weeks called
      complete (`complete`) and, of those, the share whose latest count
      differs from that release's by more than 2% (`revised_2pct`) and
      10% (`revised_10pct`) of the latest. `releases` is how many
      releases were checked (every one before the latest).

    Parameters
    ----------
    target : pandas.DataFrame
        The tidy target table, with every real release.
    daily : pandas.DataFrame
        Daily onsets by release.
    levels : sequence of float
        Shares of the national count, each in (0, 1].
    weeks, growths : sequence
        The rule's ages and growth limits checked.
    skip : collection of str
        Releases left out of the delay, as `reporting_delay` takes them.

    Returns
    -------
    dict of str to pandas.DataFrame
        `delays` (`level`, `truth_delay`) and `complete` (`weeks`,
        `growth`, `releases`, `complete`, `revised_2pct`,
        `revised_10pct`).

    Raises
    ------
    ValueError
        If a level is not above 0.
    """
    if any(lv <= 0 for lv in levels):
        raise ValueError(f"Each level must be above 0: {list(levels)}.")
    real = target.loc[target["kind"] == "real"]
    delays = pd.DataFrame(
        {
            "level": list(levels),
            "truth_delay": [
                reporting_delay(real, lv, skip) if lv <= 1 else None
                for lv in levels
            ],
        }
    )
    delays["truth_delay"] = delays["truth_delay"].astype("Float64")
    releases = sorted(real["vintage"].astype(str).unique())
    keys = ["location", "target_end_date"]

    def counts(v: str) -> pd.Series:
        rows = real.loc[real["vintage"].astype(str) == v]
        return rows.assign(
            target_end_date=rows["target_end_date"].astype(str)
        ).set_index(keys)["total"]

    latest = counts(releases[-1])
    out = []
    for w in weeks:
        for g in growths:
            called = 0
            seen = 0
            change: list[float] = []
            for v in releases[:-1]:
                done = complete_weeks(target, daily, v, "growth", w, g)
                done = done.assign(
                    target_end_date=done["target_end_date"].astype(str)
                )
                seen += len(done)
                idx = done.loc[done["complete"]].set_index(keys).index
                now = counts(v)
                idx = idx.intersection(now.index).intersection(latest.index)
                called += len(idx)
                diff = (latest.loc[idx] - now.loc[idx]).abs()
                change += list(diff / latest.loc[idx].clip(lower=1))
            rev = np.asarray(change, dtype=float)
            out.append(
                {
                    "weeks": w,
                    "growth": g,
                    "releases": len(releases) - 1,
                    "complete": called / seen if seen else np.nan,
                    "revised_2pct": float(np.mean(rev > 0.02))
                    if rev.size
                    else np.nan,
                    "revised_10pct": float(np.mean(rev > 0.1))
                    if rev.size
                    else np.nan,
                }
            )
    return {"delays": delays, "complete": pd.DataFrame(out)}


def truth_skip(target: pd.DataFrame, config: BacktestConfig) -> tuple[str, ...]:
    """Return the releases the truth delay leaves out.

    A cumulative first release under the config's `max_delay`
    (`nowcastutils.releases.cumulative_first_release`) is left out, as
    its old weeks were revised rather than late.

    Parameters
    ----------
    target : pandas.DataFrame
        Real target rows, with `vintage` and `cutoff`.
    config : BacktestConfig
        Gives `max_delay`.

    Returns
    -------
    tuple of str
        The release, or none.
    """
    first = cumulative_first_release(target, config.max_delay)
    return () if first is None else (first,)


def resolve_truth_delay(config: BacktestConfig, target: pd.DataFrame) -> int:
    """Return the backtest's truth delay $D$, in days.

    Parameters
    ----------
    config : BacktestConfig
        Gives a fixed `truth_delay`, or `truth_level` to estimate it with
        (`reporting_delay`), less a cumulative first release under
        `max_delay` (`truth_skip`).
    target : pandas.DataFrame
        The tidy target table.

    Returns
    -------
    int
        The fixed delay, or the estimated one.

    Raises
    ------
    ValueError
        If the national count never reaches `truth_level`.
    """
    if config.truth_delay is not None:
        return config.truth_delay
    real = target.loc[target["kind"] == "real"]
    delay = reporting_delay(real, config.truth_level, truth_skip(real, config))
    if delay is None:
        raise ValueError(
            f"No age has {config.truth_level:.0%} of the national count "
            "reported: set truth_delay, or a lower truth_level, in the "
            "backtest config."
        )
    return delay


def release_backtest(
    tasks: Sequence[ForecastTask],
    daily: pd.DataFrame,
    target: pd.DataFrame,
    models: Sequence[str | ForecastModel] = ("randomwalk", "randomwalknowcast"),
    stored: pd.DataFrame | None = None,
    delays: pd.DataFrame | None = None,
    complete_rule: str = "growth",
    complete_after: int = COMPLETE_WEEKS,
    compare: Collection[str] | None = None,
    truth_delay: int | None = None,
) -> ReleaseBacktest:
    """Forecast from every real release and score every model.

    Parameters
    ----------
    tasks : sequence of ForecastTask
        One real task per release, with its release snapshots.
    daily : pandas.DataFrame
        Daily onsets by release, with every release.
    target : pandas.DataFrame
        The tidy target table.
    models : sequence of str or ForecastModel
        Registered model names, or models, to run.
    stored : pandas.DataFrame, optional
        Final-count samples of other models with columns `model`,
        `vintage`, `location`, `target_end_date`, `sample` and `value`.
    delays : pandas.DataFrame, optional
        The stored models' delay summaries, with `model` and `vintage`
        (`delay_summary`). A stored model with none is scored on complete
        weeks only.
    complete_rule, complete_after : str, int
        The `rule` and `weeks` of `complete_weeks`.
    compare : collection of str, optional
        Models the energy score compares, on the cells they all forecast.
        All models if None. Other models get no energy score.
    truth_delay : int, optional
        $D$: score the complete target on each week's count in the first
        release $D$ days after it (`rolling_truth`) rather than on the
        complete weeks of the latest release.

    Returns
    -------
    ReleaseBacktest
        Scores, quantiles, the origin listing and the fit summaries.

    Raises
    ------
    MissingSnapshots
        If a task has no release snapshots.
    ValueError
        If two models give identical samples for a task.

    Examples
    --------
    Score stored forecasts against the counts later releases reported.

    >>> from nowcasteval.nowcast import (
    ...     relative_crps, release_backtest
    ... )
    >>> result = release_backtest(
    ...     [task], daily, target, models=(), stored=forecasts
    ... )
    >>> scores = result.scores.query("target == 'reported'")
    >>> relative_crps(scores)
    """
    run = forecast_releases(tasks, target, models)
    return score_releases(
        tasks,
        daily,
        target,
        run,
        stored=stored,
        delays=delays,
        complete_rule=complete_rule,
        complete_after=complete_after,
        compare=compare,
        truth_delay=truth_delay,
    )


def stack_parts(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Stack a run's tables, or return an empty one with `model` and `origin`.

    Parameters
    ----------
    frames : sequence of pandas.DataFrame
        Tables of one kind from each origin or part.

    Returns
    -------
    pandas.DataFrame
        The stacked rows.
    """
    if not frames:
        return pd.DataFrame(columns=["model", "origin"])
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True)
class ForecastParts:
    """Tables of a forecast run, written one file each and stacked by `read`.

    A subclass lists its tables, in field order, in `_NAMES` and names
    their files with `_FILE`, a format string taking the table's name.
    """

    _NAMES: ClassVar[tuple[str, ...]] = ()
    _FILE: ClassVar[str] = "{}.csv.gz"

    def write(self, out: Path | str) -> None:
        """Write each table to `out`, as named by `_FILE`."""
        Path(out).mkdir(parents=True, exist_ok=True)
        for name in self._NAMES:
            write_csv(getattr(self, name), Path(out) / self._FILE.format(name))

    @classmethod
    def read(cls, parts: Sequence[Path | str]) -> Self:
        """Stack the tables `write` wrote to each part, in order."""
        tables = {}
        for name in cls._NAMES:
            frames = []
            for part in parts:
                try:
                    frame = pd.read_csv(
                        Path(part) / cls._FILE.format(name),
                        dtype={"origin": str, "vintage": str},
                        keep_default_na=False,
                        na_values=[""],
                    )
                except pd.errors.EmptyDataError:
                    continue
                frames.append(frame)
            # A part with no rows (a block every model skips) adds none.
            frames = [f for f in frames if len(f)] or frames[:1]
            tables[name] = stack_parts(frames)
        return cls(**tables)


@dataclass(frozen=True)
class ReleaseForecasts(ForecastParts):
    """The forecasts `release_backtest` scores, made apart from scoring.

    Each table has `model` and `origin`, so the forecasts of models run
    apart can be stacked (`read`) and scored together
    (`score_releases`).

    Attributes
    ----------
    runs : pandas.DataFrame
        One row per origin and model run, in the order run: `status`
        (`"forecast"` or `"no forecast"`) and `reason`.
    samples : pandas.DataFrame
        Final-count samples with the national total: `location`,
        `target_end_date`, `sample` and `value`.
    delays : pandas.DataFrame
        Each model's delay summary at each origin, if it has one.
    fits : pandas.DataFrame
        Each model's fit summaries (`ForecastModel.fit_diagnostics`).
    """

    runs: pd.DataFrame
    samples: pd.DataFrame
    delays: pd.DataFrame
    fits: pd.DataFrame

    _NAMES = ("runs", "samples", "delays", "fits")
    _FILE = "release-{}.csv.gz"


def forecast_releases(
    tasks: Sequence[ForecastTask],
    target: pd.DataFrame,
    models: Sequence[str | ForecastModel] = ("randomwalk", "randomwalknowcast"),
) -> ReleaseForecasts:
    """Forecast from every real release with a later one, without scoring.

    The forecasting half of `release_backtest`: `score_releases` scores
    the result, alone or stacked with other models' (`ReleaseForecasts`).

    Parameters
    ----------
    tasks : sequence of ForecastTask
        One real task per release, with its release snapshots.
    target : pandas.DataFrame
        The tidy target table, for the releases.
    models : sequence of str or ForecastModel
        Registered model names, or models, to run.

    Returns
    -------
    ReleaseForecasts
        The forecasts, delay summaries and fit summaries.

    Raises
    ------
    MissingSnapshots
        If a task has no release snapshots.
    """
    real = target.loc[target["kind"] == "real"]
    releases = sorted(str(v) for v in real["vintage"].unique())
    built = [get_model(m) if isinstance(m, str) else m for m in models]
    runs: list[dict[str, object]] = []
    samples, delays, fit_rows = [], [], []
    for task in sorted(tasks, key=lambda t: t.vintage):
        later = [v for v in releases if v > task.vintage]
        if task.kind != "real" or not later:
            continue
        if task.daily_history is None or task.daily_history.empty:
            raise MissingSnapshots(
                f"Release backtest needs daily release snapshots, and the "
                f"task for {task.vintage} has none."
            )
        for model in built:
            try:
                drawn = model.forecast(task)
            except ModelUnavailableError as err:
                log.warning("%s has no forecast at %s: %s", model.name,
                            task.vintage, err)  # fmt: skip
                runs.append(
                    {
                        "origin": task.vintage,
                        "model": model.name,
                        "status": "no forecast",
                        "reason": str(err),
                    }
                )
                continue
            runs.append(
                {
                    "origin": task.vintage,
                    "model": model.name,
                    "status": "forecast",
                    "reason": "",
                }
            )
            samples.append(
                add_national(drawn).assign(
                    model=model.name, origin=task.vintage
                )
            )
            summary = getattr(model, "delay_summary", None)
            if summary is not None:
                delays.append(summary.assign(origin=task.vintage))
            fits = pd.DataFrame(getattr(model, "fit_diagnostics", []))
            fits.insert(0, "model", model.name)
            fits.insert(1, "origin", task.vintage)
            fit_rows.append(fits)

    return ReleaseForecasts(
        pd.DataFrame(runs, columns=["origin", "model", "status", "reason"]),
        stack_parts(samples),
        stack_parts(delays),
        stack_parts(fit_rows),
    )


def score_releases(
    tasks: Sequence[ForecastTask],
    daily: pd.DataFrame,
    target: pd.DataFrame,
    run: ReleaseForecasts,
    stored: pd.DataFrame | None = None,
    delays: pd.DataFrame | None = None,
    complete_rule: str = "growth",
    complete_after: int = COMPLETE_WEEKS,
    compare: Collection[str] | None = None,
    truth_delay: int | None = None,
) -> ReleaseBacktest:
    """Score the forecasts of `forecast_releases` and of stored models.

    The scoring half of `release_backtest`, which it equals given the
    same tasks and models. Models are taken at each origin in the order
    they were run, then the stored models. A model the run has no
    forecast from at an origin is listed so there, never scored from
    stored samples.

    Parameters
    ----------
    tasks : sequence of ForecastTask
        As for `release_backtest`.
    daily, target : pandas.DataFrame
        As for `release_backtest`.
    run : ReleaseForecasts
        The run models' forecasts.
    stored, delays : pandas.DataFrame, optional
        As for `release_backtest`.
    complete_rule, complete_after : str, int
        As for `release_backtest`.
    compare : collection of str, optional
        As for `release_backtest`.
    truth_delay : int, optional
        As for `release_backtest`.

    Returns
    -------
    ReleaseBacktest
        As `release_backtest`.
    """
    real = target.loc[target["kind"] == "real"]
    releases = sorted(str(v) for v in real["vintage"].unique())
    latest = releases[-1]
    cols = ["location", "target_end_date", "sample", "value"]
    kept = pd.DataFrame(columns=["model", "vintage", *cols])
    kept = kept if stored is None else stored
    runs = run.runs.astype({"origin": str})
    samples = (
        run.samples.astype({"origin": str})
        if len(run.samples)
        else (run.samples)
    )
    frames: list[pd.DataFrame] = []
    origin_rows: list[dict[str, object]] = []
    fit_rows: list[pd.DataFrame] = []
    for task in sorted(tasks, key=lambda t: t.vintage):
        later = [v for v in releases if v > task.vintage]
        if task.kind != "real" or not later:
            continue
        here = kept.loc[kept["vintage"].astype(str) == task.vintage]
        # A model its run has no forecast from here is not scored from
        # stored samples, which may come from other data.
        none = runs.loc[
            (runs["origin"] == task.vintage)
            & (runs["status"] == "no forecast"),
            "model",
        ]
        here = here.loc[~here["model"].isin(set(none))]
        forecasts: dict[str, pd.DataFrame] = {}
        summaries: dict[str, pd.DataFrame | None] = {}
        for row in runs.loc[runs["origin"] == task.vintage].itertuples():
            name: str = str(row.model)
            if row.status == "no forecast":
                origin_rows.append(
                    {
                        "origin": task.vintage,
                        "model": name,
                        "status": "no forecast",
                        "reason": str(row.reason),
                    }
                )
                continue
            mine = (samples["model"] == name) & (
                samples["origin"] == task.vintage
            )
            forecasts[name] = (
                samples.loc[mine]
                .drop(columns=["model", "origin"])
                .reset_index(drop=True)
            )
            summaries[name] = model_origin_rows(run.delays, name, task.vintage)
            fit_rows.append(_fit_part(run.fits, name, task.vintage))
        _check_distinct(forecasts, task.vintage)
        learnt = (
            pd.DataFrame(columns=["model", "vintage"])
            if delays is None
            else delays.loc[delays["vintage"].astype(str) == task.vintage]
        )
        for key, grp in here.groupby("model"):
            forecasts[str(key)] = grp[cols]
            have = learnt.loc[learnt["model"] == key]
            summaries[str(key)] = None if have.empty else have
        reported = truth_from_vintage(real, task.vintage).rename(
            columns={"truth": "reported"}
        )
        # Each model draws from its own stream, so its scores do not depend
        # on which other models run.
        rngs = {name: task.rng(name) for name in forecasts}
        for name, drawn in forecasts.items():
            frames += [
                _label(by, name, task.vintage, "reported", o2, daily)
                for o2, by in reported_samples(
                    drawn, summaries[name], name, task.vintage, later,
                    daily, reported, rngs[name],
                ).items()
            ]  # fmt: skip
            frames.append(
                _label(drawn, name, task.vintage, "complete", latest, daily)
            )
        origin_rows += [
            {
                "origin": task.vintage,
                "model": name,
                "status": "scored",
                "reason": "",
            }
            for name in forecasts
        ]
    done = complete_weeks(
        target, daily, latest, rule=complete_rule, weeks=complete_after
    )
    complete = (
        truth_from_vintage(real, latest)
        .assign(truth_vintage=latest)
        .merge(
            done.loc[done["complete"], ["location", "target_end_date"]],
            on=["location", "target_end_date"],
        )
        if truth_delay is None
        else rolling_truth(real, truth_delay)
    )
    if truth_delay is not None:
        # Each complete week is labelled with the release giving its truth,
        # and weeks with none yet are dropped, quantiles included.
        frames = [_relabel(f, complete) for f in frames]
    return _score(frames, origin_rows, fit_rows, real, done, complete, compare)


def _relabel(frame: pd.DataFrame, complete: pd.DataFrame) -> pd.DataFrame:
    """Give a complete-target frame each week's truth release, or drop it."""
    if frame.empty or frame["target"].iloc[0] != "complete":
        return frame
    keys = ["location", "target_end_date"]
    return frame.drop(columns="truth_vintage").merge(
        complete[[*keys, "truth_vintage"]], on=keys
    )


def model_origin_rows(
    table: pd.DataFrame, model: str, origin: str
) -> pd.DataFrame | None:
    """Return a run model's rows at an origin, without `origin`, or None.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows of every model and origin, such as a run's delay summaries.
    model : str
        The model.
    origin : str
        The origin, compared as text.

    Returns
    -------
    pandas.DataFrame or None
        None if the table or the model's rows at the origin are empty.
    """
    if table.empty or "origin" not in table:
        return None
    mine = table.loc[
        (table["model"] == model) & (table["origin"].astype(str) == origin)
    ]
    if mine.empty:
        return None
    return mine.drop(columns="origin").reset_index(drop=True)


def _fit_part(table: pd.DataFrame, model: str, origin: str) -> pd.DataFrame:
    """Return a run model's fit summaries at an origin."""
    if table.empty:
        return pd.DataFrame(columns=["model", "origin"])
    mine = (table["model"] == model) & (table["origin"].astype(str) == origin)
    return table.loc[mine].dropna(axis=1, how="all").reset_index(drop=True)


def _check_distinct(forecasts: dict[str, pd.DataFrame], vintage: str) -> None:
    """Stop if two models give identical samples."""
    seen: dict[str, np.ndarray] = {}
    for name, samples in forecasts.items():
        values = samples["value"].to_numpy()
        for other, prior in seen.items():
            if np.array_equal(prior, values):
                raise ValueError(
                    f"{name} and {other} gave identical samples from {vintage}."
                )
        seen[name] = values


def _score(
    frames: list[pd.DataFrame],
    origin_rows: list[dict[str, object]],
    fit_rows: list[pd.DataFrame],
    real: pd.DataFrame,
    done: pd.DataFrame,
    complete: pd.DataFrame,
    compare: Collection[str] | None,
) -> ReleaseBacktest:
    fits = (
        pd.concat(fit_rows, ignore_index=True) if fit_rows else pd.DataFrame()
    )
    origins = pd.DataFrame(
        origin_rows, columns=["origin", "model", "status", "reason"]
    )
    if not frames:
        empty = pd.DataFrame()
        return ReleaseBacktest(empty, empty, empty, origins, fits)
    samples = pd.concat(frames, ignore_index=True)
    scored, energy = [], []
    for (tgt, truth_v), grp in samples.groupby(["target", "truth_vintage"]):
        truth = truth_from_vintage(real, str(truth_v))
        if tgt == "complete":
            # Each week's truth, and the release it is from.
            truth = complete
            grp = grp.drop(columns="truth_vintage").merge(
                complete[["location", "target_end_date", "truth_vintage"]],
                on=["location", "target_end_date"],
            )
            if grp.empty:
                # No week has a release D days after it yet.
                continue
        s = score_forecasts(
            grp.assign(horizon=grp["weeks_back"]), truth, keys=_KEYS
        )
        s["weeks_back"] = s.pop("horizon")
        scored.append(s)
        pool = grp if compare is None else grp[grp["model"].isin(compare)]
        energy.append(energy_scores(pool, truth, unit=_KEYS[1:4]))
    scores = pd.concat(scored, ignore_index=True)
    flags = done.rename(columns={"complete": "complete_at_latest"})
    scores = scores.merge(
        flags[["location", "target_end_date", "complete_at_latest"]],
        on=["location", "target_end_date"],
        how="left",
    )
    counts = (
        scores.groupby(["model", "origin", "target"])
        .size()
        .unstack("target", fill_value=0)
        .reindex(columns=["reported", "complete"], fill_value=0)
        .add_prefix("n_")
        .reset_index()
    )
    origins = origins.merge(counts, on=["model", "origin"], how="left")
    origins[["n_reported", "n_complete"]] = (
        origins[["n_reported", "n_complete"]].fillna(0).astype(int)
    )
    return ReleaseBacktest(
        scores,
        _quantiles(samples, real),
        pd.concat(energy, ignore_index=True),
        origins,
        fits,
    )


def _quantiles(samples: pd.DataFrame, real: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of every forecast, with the count at the origin and truth."""
    grp = samples.groupby([*_KEYS, "weeks_back"])["value"]
    q = grp.quantile(np.array(SUMMARY_LEVELS)).unstack()
    q.columns = [f"q{int(100 * p)}" for p in SUMMARY_LEVELS]
    q = q.reset_index()
    at = {
        role: pd.concat(
            [
                truth_from_vintage(real, str(v)).assign(**{col: str(v)})
                for v in sorted(set(q[col]))
            ]
        ).rename(columns={"truth": role})
        for role, col in (("reported", "origin"), ("truth", "truth_vintage"))
    }
    q = q.merge(
        at["reported"], on=["origin", "location", "target_end_date"], how="left"
    )
    return q.merge(
        at["truth"],
        on=["truth_vintage", "location", "target_end_date"],
        how="left",
    )


def summarise(
    scores: pd.DataFrame, by: Sequence[str] = ("target", "model")
) -> pd.DataFrame:
    """Average scores over forecasts, with the number of forecasts.

    Parameters
    ----------
    scores : pandas.DataFrame
        `ReleaseBacktest.scores`.
    by : sequence of str
        Columns to group by.

    Returns
    -------
    pandas.DataFrame
        The group columns, `n` and the mean CRPS, coverage of the 50% and
        90% intervals and bias.
    """
    cols = ["crps", "coverage_50", "coverage_90", "bias"]
    assert set(cols) <= set(SCORE_COLUMNS)
    grp = scores.groupby(list(by))
    out = grp[cols].mean()
    out.insert(0, "n", grp.size())
    return out.reset_index()


def relative_crps(
    scores: pd.DataFrame,
    by: Sequence[str] = ("target",),
    baseline: str = "randomwalk",
) -> pd.DataFrame:
    """Return each model's pairwise relative CRPS and its own mean scores.

    The relative CRPS and log CRPS are `nowcasteval.scoring.pairwise_skill`
    scaled to the baseline, so models that forecast different cells (a
    stored model that missed origins) compare fairly. The means are over
    each model's own forecasts.

    Parameters
    ----------
    scores : pandas.DataFrame
        `ReleaseBacktest.scores`.
    by : sequence of str
        Columns of a cell other than `model`.
    baseline : str
        The model the relative scores are scaled to.

    Returns
    -------
    pandas.DataFrame
        One row per cell and model: `n` (its forecasts), `crps`,
        `base_crps` (the baseline's mean CRPS in the cell), `rel_crps`,
        `rel_log_crps` (pairwise; missing for a model that shares no
        forecast with any other), the coverage of the 50% and 90%
        intervals and the mean `bias`.
    """
    by = list(by)
    match = ("target", "origin", "truth_vintage", "location", "target_end_date")
    rel = pairwise_skill(
        scores,
        baseline,
        by=by,
        metrics=("crps", "log_crps"),
        match_on=match,
        rounds="origin",
    )
    cols = ["crps", "coverage_50", "coverage_90", "bias"]
    means = scores.groupby([*by, "model"])[cols].mean().reset_index()
    base = means.loc[means["model"] == baseline, [*by, "crps"]]
    base = base.rename(columns={"crps": "base_crps"})
    out = rel.merge(means, on=[*by, "model"])
    out = (
        (
            out.merge(base, on=by, how="left")
            if by
            else out.assign(
                base_crps=base["base_crps"].iloc[0] if len(base) else np.nan
            )
        )
        .rename(
            columns={
                "relative_crps": "rel_crps",
                "relative_log_crps": "rel_log_crps",
            }
        )
        .sort_values([*by, "model"])
    )
    order = [
        "n",
        "crps",
        "base_crps",
        "rel_crps",
        "rel_log_crps",
        "coverage_50",
        "coverage_90",
        "bias",
    ]
    return out[[*by, "model", *order]].reset_index(drop=True)


def relative_energy(
    energy: pd.DataFrame,
    by: Sequence[str] = ("target", "scale"),
    baseline: str = "randomwalk",
) -> pd.DataFrame:
    """Divide each model's mean energy score by the baseline's.

    Parameters
    ----------
    energy : pandas.DataFrame
        `ReleaseBacktest.energy`.
    by : sequence of str
        Columns of a cell other than `model`. Origins and releases are
        matched within it.
    baseline : str
        The model to divide by.

    Returns
    -------
    pandas.DataFrame
        One row per cell and model, over the origins and releases the
        baseline also has: `n_energy`, `rel_energy` and `rel_log_energy`.
    """
    rel = relative_skill(
        energy,
        baseline,
        by=by,
        metrics=("energy", "log_energy"),
        match_on=("origin", "truth_vintage"),
    )
    return rel.rename(
        columns={
            "n": "n_energy",
            "relative_energy": "rel_energy",
            "relative_log_energy": "rel_log_energy",
        }
    )
