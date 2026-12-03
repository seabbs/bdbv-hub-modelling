# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Training blocks for fine-tuning Chronos-2 on simulated outbreaks.

The simulator (nowcastfoundation.simulator) simulates the outbreaks'
reporting triangles with the joint PyRenew model. See the Foundation
models methods page for the training data.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import pandas as pd

import nowcastutils.truth as shared_truth
from nowcastfoundation import forecaster
from nowcastfoundation.forecaster import (
    HubTriangle,
    hub_triangle,
    layout_block,
    rolling_totals,
)
from nowcastutils.base import NATIONAL
from nowcastutils.dates import as_date, epiweek_end
from nowcastutils.releases import TRUTH_LEVEL

__all__ = [
    "AHEAD_WEEKS",
    "CADENCE_DAYS",
    "GAP_SHARE",
    "ROLLING",
    "final_counts",
    "longest_delay_weeks",
    "release_days",
    "releases",
    "rolling_counts",
    "training_block",
    "truth_delay_days",
    "truth_delay_defined",
    "weekly_cutoffs",
]

AHEAD_WEEKS: Final = 4
"""Weeks after the cut-off's week to the last week forecast, as for a
forecast's last horizon."""


def releases(
    counts: pd.DataFrame,
    source: str,
    cutoffs: Sequence[str],
    totals: bool = False,
    country: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return the hub target of each release of a simulated outbreak.

    A release with cut-off $c$ counts every case reported by $c$. The
    country is the sum of the places. Each place in `counts` also has its
    own rows. With `totals`, a place `P` whose strata are `P-<stratum>`
    also has its own total, as a province has the total of its zones, and
    an age group `A<k>` has its total across places. Every total is summed
    from the same counts, by onset and report date.

    Parameters
    ----------
    counts : pandas.DataFrame
        One outbreak's reporting triangle: `location`, `reference_date`
        (onset day or week), `report_date` and `count`.
    source : str
        `"weekly"` (rows by onset week) or `"daily"` (by onset day).
    cutoffs : sequence of str
        The releases' cut-offs, ISO format.
    totals : bool
        Add each place's total of its strata.
    country : pandas.DataFrame, optional
        The counts the country is summed from, as `counts`, when it is not
        the sum of the places (`country_counts`).

    Returns
    -------
    pandas.DataFrame
        Rows `hub_triangle` reads: `vintage`, `cutoff`, `location`, and
        `target_end_date` and `total` (weekly) or `onset_date`, `observed`
        and `imputed` (daily).
    """
    counts = counts.assign(
        reference_date=_timestamps(counts["reference_date"]),
        report_date=_timestamps(counts["report_date"]),
    )
    if country is not None:
        country = country.assign(
            reference_date=_timestamps(country["reference_date"]),
            report_date=_timestamps(country["report_date"]),
        )
    country = (counts if country is None else country).assign(location=NATIONAL)
    counts = counts.loc[counts["location"] != NATIONAL]
    frames = [country, counts]
    if totals:
        # Each distinct location is parsed once, not each row.
        codes, names = pd.factorize(counts["location"])
        split = [str(name).split("-") for name in names]
        nested = np.array([len(p) > 1 for p in split], dtype=bool)[codes]
        place = np.array([p[0] for p in split], dtype=object)[codes]
        frames.append(counts.loc[nested].assign(location=place[nested]))
        # Strata that are age groups also total across places.
        ages = np.array(
            [
                len(p) > 1 and re.fullmatch(r"A\d+", p[1]) is not None
                for p in split
            ],
            dtype=bool,
        )[codes]
        age = np.array(
            [p[1] if len(p) > 1 else "" for p in split], dtype=object
        )
        frames.append(counts.loc[ages].assign(location=age[codes][ages]))
    counts = pd.concat(frames, ignore_index=True)
    if source == "weekly":
        days = counts["reference_date"].dt.day_of_week
        counts["reference_date"] += pd.to_timedelta((5 - days) % 7, unit="D")
    out = _release_rows(counts, cutoffs)
    # Each distinct date is formatted once.
    codes, dates = pd.factorize(out["reference_date"])
    out["reference_date"] = pd.Series(
        pd.DatetimeIndex(dates).strftime("%Y-%m-%d").to_numpy()[codes],
        index=out.index,
    )
    if source == "weekly":
        return out.rename(
            columns={"reference_date": "target_end_date", "count": "total"}
        )
    out["imputed"] = 0
    return out.rename(
        columns={"reference_date": "onset_date", "count": "observed"}
    )


def _timestamps(dates: pd.Series) -> pd.Series:
    """Return dates as timestamps, each distinct date parsed once."""
    codes, unique = pd.factorize(dates)
    return pd.Series(
        pd.to_datetime(unique).to_numpy()[codes], index=dates.index
    )


def _release_rows(counts: pd.DataFrame, cutoffs: Sequence[str]) -> pd.DataFrame:
    """Return each cut-off's count by place and reference date.

    A place and reference date is in a cut-off's rows once any of its
    reports is by then, with the sum of those reports. Each one's
    cumulative count is read at each cut-off by a binary search, so the
    cost grows with the rows plus the cells, not their product, as daily
    releases need.

    Parameters
    ----------
    counts : pandas.DataFrame
        `location`, `reference_date`, `report_date` (timestamps) and
        `count`.
    cutoffs : sequence of str
        Cut-offs, ISO format.

    Returns
    -------
    pandas.DataFrame
        `vintage`, `cutoff`, `location`, `reference_date` and `count`,
        by cut-off and then by place and reference date.
    """
    place, places = pd.factorize(counts["location"], sort=True)
    onset, onsets = pd.factorize(counts["reference_date"].to_numpy(), sort=True)
    report = counts["report_date"].to_numpy().astype("datetime64[D]")
    report = report.astype(np.int64)
    order = np.lexsort((report, onset, place))
    place, onset, report = place[order], onset[order], report[order]
    count = counts["count"].to_numpy()[order]
    # The reports of a place, reference date and day, summed.
    new = np.ones(len(order), dtype=bool)
    new[1:] = (
        (place[1:] != place[:-1])
        | (onset[1:] != onset[:-1])
        | (report[1:] != report[:-1])
    )
    starts = np.flatnonzero(new)
    count = np.add.reduceat(count, starts)
    place, onset, day = place[starts], onset[starts], report[starts]
    # Each place and reference date is a cell; its count accumulates
    # over its report days.
    first = np.ones(len(starts), dtype=bool)
    first[1:] = (place[1:] != place[:-1]) | (onset[1:] != onset[:-1])
    cell = np.cumsum(first) - 1
    if np.issubdtype(count.dtype, np.integer):
        total = np.cumsum(count)
        before = np.concatenate([[0], total[np.flatnonzero(first)[1:] - 1]])
        cumulative = total - before[cell]
    else:
        cumulative = pd.Series(count).groupby(cell).cumsum().to_numpy()
    cells = pd.DataFrame(
        {
            "location": places.to_numpy()[place[first]],
            "reference_date": onsets[onset[first]],
        }
    )
    span = int(day.max() - day.min()) + 2
    # One sorted key per report: its cell, then its day.
    key = cell * span + (day - day.min())
    ids = np.arange(len(cells))
    picked, which, values = [], [], []
    for i, cutoff in enumerate(cutoffs):
        at = np.datetime64(cutoff, "D").astype(int) - day.min()
        at = np.clip(at, -1, span - 1)
        last = np.searchsorted(key, ids * span + at, side="right") - 1
        seen = np.flatnonzero((last >= 0) & (cell[np.maximum(last, 0)] == ids))
        picked.append(seen)
        which.append(np.full(len(seen), i))
        values.append(cumulative[last[seen]])
    # One frame of every cut-off's rows, from index arrays.
    at_cell = np.concatenate(picked)
    label = pd.Series(list(cutoffs)).to_numpy()[np.concatenate(which)]
    return pd.DataFrame(
        {
            "vintage": label,
            "cutoff": label,
            "location": cells["location"].to_numpy()[at_cell],
            "reference_date": cells["reference_date"].to_numpy()[at_cell],
            "count": np.concatenate(values),
        }
    )


def final_counts(
    counts: pd.DataFrame,
    source: str,
    places: Sequence[str],
    times: Sequence[str],
    totals: bool = False,
    country: pd.DataFrame | None = None,
) -> np.ndarray:
    """Return each place's count of each step with every report in.

    Parameters
    ----------
    counts : pandas.DataFrame
        As `releases`.
    source : str
        `"weekly"` or `"daily"`.
    places : sequence of str
        Places, the country first if there are several.
    times : sequence of str
        Steps of the grid.
    totals : bool
        As `releases`.
    country : pandas.DataFrame, optional
        As `releases`.

    Returns
    -------
    numpy.ndarray
        `[L, T]`.
    """
    reported = pd.to_datetime(counts["report_date"])
    if country is not None:
        reported = pd.concat([reported, pd.to_datetime(country["report_date"])])
    last = str(reported.max().date())
    rows = releases(counts, source, [last], totals, country)
    tri = hub_triangle(rows, source, places, times[-1], max_lag=1)
    at = {t: i for i, t in enumerate(tri.times)}
    out = np.zeros((len(places), len(times)))
    for j, t in enumerate(times):
        if t in at:
            out[:, j] = tri.final[:, at[t]]
    return out


def rolling_counts(
    rows: pd.DataFrame,
    source: str,
    places: Sequence[str],
    times: Sequence[str],
    delay_days: int,
    window: int = 1,
    first_after: bool = False,
) -> np.ndarray:
    """Return each step's count as reported `delay_days` after it ends.

    The rolling truth every evaluation scores against, and the target
    every training block, simulated or real, trains on. A step's count
    is read from the latest release whose cut-off is on or before the
    step's end plus $T$ (`delay_days`), or with `first_after` the first
    release on or after it. A step is missing when no release is that
    late. With `window`, a step is the sum of the `window` steps ending
    on it, each as that one release reports it, as a 7-day sum's truth
    is.

    Parameters
    ----------
    rows : pandas.DataFrame
        Releases as `hub_triangle` reads them: `vintage`, `cutoff`,
        `location`, and `target_end_date` and `total` (weekly) or
        `onset_date`, `observed` and `imputed` (daily).
    source : str
        `"weekly"` (steps are weeks, named by their last day) or
        `"daily"`.
    places : sequence of str
        Places, the rows of the result.
    times : sequence of str
        The steps, ISO format, each named by its last day.
    delay_days : int
        $T$, the days after a step ends that its count is read.
    window : int
        Steps summed into each step's count.
    first_after : bool
        Read the first release on or after the step's end plus $T$.

    Returns
    -------
    numpy.ndarray
        `[L, T]`, zero where a release has no row of a place and step.
    """
    width = 7 if source == "weekly" else 1
    time_col = "target_end_date" if source == "weekly" else "onset_date"
    out = np.full((len(places), len(times)), np.nan)
    if not len(times) or rows.empty:
        return out
    # Every release, in order of cut-off and then vintage, as the release
    # backtest's rolling truth orders them.
    ordered = (
        rows[["cutoff", "vintage"]]
        .astype(str)
        .drop_duplicates()
        .sort_values(["cutoff", "vintage"])
    )
    cut = ordered["cutoff"].to_numpy().astype("datetime64[D]").astype(int)
    index_of = {v: i for i, v in enumerate(ordered["vintage"])}
    ends = np.array(times, dtype="datetime64[D]").astype(int)
    # The release each step's truth is read from, masked (-1) where no
    # release is that late: the rule every truth at $T$ takes.
    pick = shared_truth.truth_release(
        cut, ends + int(delay_days), first_after=first_after
    )
    known = pick >= 0
    out[:, known] = 0.0
    mine = rows.loc[rows["location"].isin(places)]
    if mine.empty:
        return out
    release = mine["vintage"].astype(str).map(index_of).to_numpy(dtype=int)
    order = np.argsort(release, kind="stable")
    bounds = np.searchsorted(release[order], np.arange(len(cut) + 1))
    value = (
        mine["total"]
        if source == "weekly"
        else mine["observed"] + mine["imputed"]
    ).to_numpy(dtype=float)[order]
    day = (
        pd.to_datetime(mine[time_col]).to_numpy().astype("datetime64[D]")
    ).astype(int)[order]
    place_of = {p: i for i, p in enumerate(places)}
    place = mine["location"].map(place_of).to_numpy(dtype=int)[order]
    first = ends - width * window + 1
    for r in np.unique(pick[known]):
        lo, hi = bounds[r], bounds[r + 1]
        for j in np.flatnonzero(known & (pick == r)):
            inside = (day[lo:hi] >= first[j]) & (day[lo:hi] <= ends[j])
            out[:, j] = np.bincount(
                place[lo:hi][inside],
                value[lo:hi][inside],
                minlength=len(places),
            )
    return out


def truth_delay_days(counts: pd.DataFrame, level: float = TRUTH_LEVEL) -> int:
    """Return a simulation's truth delay $T$, its `level` reporting delay.

    The fewest days from onset to report by which `level` (98%,
    `nowcastutils.releases.TRUTH_LEVEL`) of its cases are reported, over
    every case with an onset at least its longest delay
    (`longest_delay_weeks`) before the last report, so every delay of
    theirs is seen. The held-out scoring takes each simulation's truth
    this many days after each target, and training blocks take their
    targets the same way (`training_block`).

    Parameters
    ----------
    counts : pandas.DataFrame
        One simulation's triangle, as `releases`.
    level : float
        The share of cases, in (0, 1].

    Returns
    -------
    int
        $T$, in days.
    """
    return int(delay_quantile(_seen_by_delay(counts), level))


def truth_delay_defined(counts: pd.DataFrame) -> bool:
    """Return whether a simulation has a truth delay (`truth_delay_days`).

    It has none when no case has its onset its longest delay before the
    last report, as in a simulation of a few days with one case.
    """
    return bool(_seen_by_delay(counts).sum() > 0)


def _seen_by_delay(counts: pd.DataFrame) -> pd.Series:
    """Return the count at each delay of the cases whose delays are seen."""
    ref = pd.to_datetime(counts["reference_date"])
    rep = pd.to_datetime(counts["report_date"])
    longest = pd.Timedelta(weeks=longest_delay_weeks(counts))
    seen = ref <= rep.max() - longest
    delay = (rep - ref).dt.days[seen]
    return counts.loc[seen, "count"].groupby(delay).sum()


def longest_delay_weeks(counts: pd.DataFrame) -> int:
    """Return a simulation's longest reporting delay in whole weeks.

    The longest delay seen, rounded up to weeks.
    """
    delay = (
        pd.to_datetime(counts["report_date"])
        - pd.to_datetime(counts["reference_date"])
    ).dt.days.max()
    return -(-int(delay) // 7)


BINNED: Final = {"3day": 3}
"""Training-only sources summed from the daily triangle, by days per
step."""


def bin_ends(tri: HubTriangle, k: int) -> list[int]:
    """Return the last day of each `k`-day bin of a daily triangle.

    Bins end on the day of the latest release's cut-off and every `k` days
    either side of it, and only whole bins are kept.
    """
    first = tri.last % k
    if first < k - 1:
        first += k
    return list(range(first, len(tri.times), k))


def _sum_bins(x: np.ndarray, ends: list[int], k: int) -> np.ndarray:
    """Return `x` `[L, T]` summed over each `k`-day bin ending in `ends`."""
    return np.stack([x[:, e - k + 1 : e + 1].sum(axis=1) for e in ends], 1)


def aggregate_triangle(tri: HubTriangle, k: int, lags: int) -> HubTriangle:
    """Return a daily triangle in steps of `k` days, with `lags` lags.

    A bin's count at lag $d$ is the release $kd$ days after its last day,
    summed over its days: day $e - i$ of a bin ending on day $e$ is at
    daily lag $kd + i$ in that release. It is missing where no release
    had its cut-off then.

    Parameters
    ----------
    tri : HubTriangle
        A daily triangle with at least `k * lags` daily lags.
    k : int
        Days per step.
    lags : int
        Lags of the result.

    Returns
    -------
    HubTriangle
    """
    ends = bin_ends(tri, k)
    partial = np.stack(
        [
            np.stack(
                [
                    sum(tri.partial[:, e - i, k * d + i] for i in range(k))
                    for d in range(lags)
                ],
                axis=-1,
            )
            for e in ends
        ],
        axis=1,
    )
    return HubTriangle(
        times=[tri.times[e] for e in ends],
        final=_sum_bins(tri.final, ends, k),
        partial=partial,
        last=ends.index(tri.last),
    )


MIXED: Final = {"daily+weekly": "weekly", "daily+3day": "3day"}
"""Training-only sources on daily steps with each place's period totals:
the period of each, weekly or 3-day."""


def period_totals(
    days: np.ndarray,
    times: Sequence[str],
    period: str,
    end: int | None = None,
) -> np.ndarray:
    """Return each place's period totals on its periods' last days.

    `days` is `[L, T]` daily counts on the days `times`. A weekly period
    ends on weekday `end` (Monday 0), by default a Saturday (an epiweek's
    end), and a 3-day one on the days whose index is `end` modulo 3, by
    default every third day back from the last (`bin_ends`'s anchor).
    Only whole periods count; every other day is missing.

    Parameters
    ----------
    days : numpy.ndarray
        Daily counts, `[L, T]`.
    times : sequence of str
        The days, ISO format.
    period : str
        `"weekly"` or `"3day"`.
    end : int, optional
        The weekday or day offset periods end on.

    Returns
    -------
    numpy.ndarray
        `[L, T]`, the period totals on period-end days, NaN elsewhere.
    """
    k = 7 if period == "weekly" else BINNED[period]
    n = len(times)
    if period == "weekly":
        weekday = 5 if end is None else end
        ends = [
            e
            for e, t in enumerate(times)
            if dt.date.fromisoformat(t).weekday() == weekday
        ]
    else:
        ends = list(range((n - 1) % k if end is None else end % k, n, k))
    out = np.full(days.shape, np.nan)
    for e in ends:
        if e - k + 1 >= 0:
            out[:, e] = days[:, e - k + 1 : e + 1].sum(axis=1)
    return out


ROLLING: Final = {"daily+rolling7": 7, "daily+rolling3": 3}
"""Training-only sources on daily steps with each place's rolling sums:
the days each sums, a value on every day, as the German target's 7-day
sums are."""


CADENCE_DAYS: Final = {"daily": 1, "3day": 3, "weekly": 7}
"""Days between releases of each regular cadence."""

GAP_SHARE: Final = 0.2
"""Share of releases a `_gaps` cadence misses, all but the cut's."""


def release_days(
    first: str, cut: str, cadence: str, rng: np.random.Generator
) -> list[str]:
    """Return the release cut-offs of a block, the last on its cut.

    Regular cadences (`CADENCE_DAYS`) step back from `cut` to `first`:
    daily releases are every day, as Germany's; weekly ones every seventh,
    as the BDBV hub's. A `<cadence>_gaps` cadence misses each release but
    the cut's with chance `GAP_SHARE`, drawn with `rng`. `weekdays` is
    daily releases with none on Saturday or Sunday, but the cut's.

    Parameters
    ----------
    first, cut : str
        The first day a release may fall on, and the block's cut, ISO.
    cadence : str
        `daily`, `3day`, `weekly`, each with `_gaps`, or `weekdays`.
    rng : numpy.random.Generator
        Draws the gaps; unused by the other cadences.

    Returns
    -------
    list of str
        Release cut-offs in order, ISO format.

    Raises
    ------
    ValueError
        If the cadence is none of these, or `cut` is before `first`.
    """
    base = cadence.removesuffix("_gaps")
    gaps = base != cadence
    if cadence == "weekdays":
        base = "daily"
    if base not in CADENCE_DAYS:
        raise ValueError(f"unknown release cadence {cadence!r}")
    step = dt.timedelta(days=CADENCE_DAYS[base])
    start, day = as_date(first), as_date(cut)
    if day < start:
        raise ValueError(f"cut {cut} is before the first day {first}")
    out = []
    while day >= start:
        out.append(day)
        day -= step
    out.reverse()
    if cadence == "weekdays":
        out = [d for d in out[:-1] if d.weekday() < 5] + out[-1:]
    if gaps:
        miss = rng.random(len(out) - 1) < GAP_SHARE
        out = [d for d, m in zip(out[:-1], miss, strict=True) if not m]
        out.append(as_date(cut))
    return [d.isoformat() for d in out]


PARENTS: Final = ("exact", "unallocated")
"""How a block's country relates to its places (`country_counts`)."""


PARENT_DRAWS: Final = {
    "unallocated_share": {"dist": "uniform", "lower": 0.05, "upper": 0.3},
}
"""The draw of a parent that does not sum (`country_counts`): the share
of cases with no place. A grid file's `aggregation` gives its own
(`finetune.chronos.PARENTS`)."""


def draw_named(spec: dict[str, Any], rng: np.random.Generator) -> float:
    """Draw one value from a named distribution, as a grid file names it.

    `spec` is `{"dist": ..., <parameters>}`: `uniform` (`lower`, `upper`),
    `beta` (`a`, `b`, on its support `lower` to `upper`, 0 to 1 by
    default) or `lognormal` (`median`, `sdlog`).

    Raises
    ------
    ValueError
        For any other distribution.
    """
    dist = spec["dist"]
    if dist == "uniform":
        return float(rng.uniform(spec["lower"], spec["upper"]))
    if dist == "beta":
        lower, upper = spec.get("lower", 0.0), spec.get("upper", 1.0)
        return float(lower + (upper - lower) * rng.beta(spec["a"], spec["b"]))
    if dist == "lognormal":
        return float(rng.lognormal(np.log(spec["median"]), spec["sdlog"]))
    raise ValueError(f"no named distribution {dist!r}")


def thin_reports(
    counts: pd.DataFrame, keep: float, rng: np.random.Generator
) -> np.ndarray:
    """Return each row's count with cases kept with probability `keep`.

    Each place and onset is thinned in report order. A report adds
    Binomial(n, keep) kept cases. A revision removing n cases (a negative
    row) removes them at random from the cases reported so far, so it
    takes Hypergeometric(kept, not kept, n) kept ones. A place's kept
    count, cumulated by report date, so stays between zero and its full
    count, which the country keeps whole.
    """
    n = counts["count"].to_numpy(dtype=int)
    kept: np.ndarray = rng.binomial(np.maximum(n, 0), keep)
    keys = ["location", "reference_date"]
    removes = counts.groupby(keys)["count"].transform("min").to_numpy() < 0
    if not removes.any():
        return kept
    # Within a report date, additions come before removals.
    rows = counts[removes].assign(_n=n[removes], _i=np.flatnonzero(removes))
    rows = rows.sort_values(
        [*keys, "report_date", "_n"], ascending=[True, True, True, False]
    )
    for _, group in rows.groupby(keys, sort=False):
        have = got = 0
        for i, d in zip(group["_i"], group["_n"], strict=True):
            if d >= 0:
                have += d
                got += kept[i]
                continue
            take = min(-d, have)
            out = rng.hypergeometric(got, have - got, take) if take else 0
            kept[i] = -out
            have -= take
            got -= out
    return kept


def country_counts(
    counts: pd.DataFrame,
    parent: str,
    rng: np.random.Generator,
    draws: dict[str, dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the counts the places and the country are made from.

    `exact`: both the outbreak's, so the country is the sum of its places.
    `unallocated`: a share of cases (`draws["unallocated_share"]`) has no
    place, so it is in the country's count only, as cases of unknown
    province or age. `draws` defaults to `PARENT_DRAWS`.

    Raises
    ------
    ValueError
        If `parent` is none of `PARENTS`.
    """
    draws = PARENT_DRAWS if draws is None else draws
    if parent == "exact":
        return counts, counts
    if parent == "unallocated":
        keep = 1 - draw_named(draws["unallocated_share"], rng)
        return counts.assign(count=thin_reports(counts, keep, rng)), counts
    raise ValueError(f"parent {parent!r} is none of {PARENTS}")


def training_block(
    counts: pd.DataFrame,
    source: str,
    places: Sequence[str],
    cutoffs: Sequence[str],
    max_lag: int | None = None,
    ahead_weeks: int = AHEAD_WEEKS,
    totals: bool = False,
    parent: str = "exact",
    rng: np.random.Generator | None = None,
    period_end: int | None = None,
    parent_draws: dict[str, dict[str, Any]] | None = None,
    lag_scale: float = 1.0,
    truth_delay: int | None = None,
    system: Sequence[str] | None = None,
) -> dict[str, Any] | None:
    """Return one training block, cut at the last of `cutoffs`.

    The block is the ragged layout's group of series at the cut-off, from
    `hub_triangle` and the layout's block, with the target extended over
    the horizon by the rolling truth (`rolling_counts`): each step's
    count as reported $T$ days after it ends, as the evaluations score
    it. A step summing several days (a 3-day bin, a period total or a
    rolling sum) is its days as reported $T$ days after its last.

    Parameters
    ----------
    counts : pandas.DataFrame
        As `releases`. Every onset step up to the horizon's end must be
        complete in it.
    source : str
        `"weekly"` or `"daily"`.
    places : sequence of str
        The places of the block, the country first if there are several.
    cutoffs : sequence of str
        Cut-offs of the releases up to the cut, ISO format, at the
        block's release cadence (`release_days`).
    max_lag : int, optional
        Release lag $D$ in the source's steps. By default the rule
        forecasts use (`nowcastfoundation.forecaster.lag_count`), read
        from the block's own releases up to the cut: the largest of its
        places' truncation-aware 98% delays, at most the history before
        the cut-off. A binned source takes it in whole bins.
    ahead_weeks : int
        Weeks after the cut-off's week to the last step.
    totals : bool
        As `releases`, so `places` may hold a place's total and its strata.
    parent : str
        How the country relates to its places (`country_counts`), drawn
        with `rng`.
    rng : numpy.random.Generator, optional
        Draws the `parent` cases; a fixed seed by default.
    parent_draws : dict, optional
        The non-summing parent's draws (`country_counts`).
    lag_scale : float
        Multiplies the rule's lag count (default 1), before the history
        caps it: the release layer's lag-count jitter.
    period_end : int, optional
        For a source with period totals (`MIXED`), the day its periods
        end on (`period_totals`). Sources with rolling sums (`ROLLING`)
        have a sum on every day instead.
    truth_delay : int, optional
        $T$ in days. By default the held-out scoring's rule on `counts`
        (`truth_delay_days`); a real-data block takes its study's.
    system : sequence of str, optional
        For a view of a larger block, the block's places, `places` among
        them. The releases, steps and lag count are the block's, and the
        view takes its places' rows, as a forecast slices its views from
        the block's triangle. By default `places`.

    Returns
    -------
    dict
        Chronos-2's prepared input: `context` `[V, S + H]`, the targets
        first and then the lag series, `future_covariates` `[V, H]`,
        `n_targets`, `n_covariates` and `n_future_covariates`, the
        `start` $S$ and `horizon` $H$, `nowcast`, the steps of the
        horizon up to and including the cut-off's, and `truth_delay`
        $T$. None if no release up
        to the cut has a row for any of `places`, as for strata with no
        cases, for a binned source, if no whole bin ends at the cut-off,
        or if every step ahead is due after the simulation's last report.
    """
    cut = cutoffs[-1]
    end = epiweek_end(cut) + dt.timedelta(weeks=ahead_weeks)
    if truth_delay is None:
        truth_delay = truth_delay_days(counts)
    # The simulation's last report: a step due after it is masked, as the
    # held-out scoring leaves it out.
    last_report = pd.Timestamp(counts["report_date"].max()).date()

    def truth(on: str, times: Sequence[str], k: int = 1) -> np.ndarray:
        """Return `times`, `k` steps each, as reported $T$ days after."""
        assert truth_delay is not None
        due = sorted(
            {
                (as_date(t) + dt.timedelta(days=truth_delay)).isoformat()
                for t in times
                if as_date(t) + dt.timedelta(days=truth_delay) <= last_report
            }
        )
        if not due:
            return np.full((len(places), len(times)), np.nan)
        rows = releases(counts, on, due, totals, country)
        return rolling_counts(rows, on, places, times, truth_delay, k)

    counts, country = country_counts(
        counts, parent, rng or np.random.default_rng(0), parent_draws
    )
    period = MIXED.get(source)
    window = ROLLING.get(source)
    # Daily-based sources lay out the daily releases, so only those are
    # summed.
    on_days = period is not None or window is not None or source in BINNED
    rows = releases(
        counts, "daily" if on_days else source, cutoffs, totals, country
    )
    if not rows["location"].isin(places).any():
        return None
    laid = list(places if system is None else system)
    missing = set(places) - set(laid)
    if missing:
        raise ValueError(f"places {sorted(missing)} are not in the system")

    def view(tri: HubTriangle) -> HubTriangle:
        """Return the rows of `places` of a triangle of `laid`."""
        at = [laid.index(p) for p in places]
        return dataclasses.replace(
            tri, final=tri.final[at], partial=tri.partial[at]
        )

    if max_lag is None:
        # The rule a forecast uses, on the releases up to the cut.
        lag_source = "daily" if on_days else source
        full = hub_triangle(
            rows,
            lag_source,
            laid,
            end.isoformat(),
            all_lags=True,
        )
        lag_steps = forecaster.lag_count(full, lag_source)
        # A jittered block (the release layer's `lag_jitter`) scales it,
        # rounded and at least 1; the history caps it below.
        lag_steps = max(1, round(lag_steps * lag_scale))
        k = BINNED.get(source, 1)
        # In the block's steps, capped by its history in those steps, as
        # `lag_count` caps it in days: two bins of context.
        bins_last = (full.last + 1) // k - 1
        max_lag = max(1, min(-(-lag_steps // k), bins_last - 1))
    if period is not None or window is not None:
        tri = view(
            hub_triangle(rows, "daily", laid, end.isoformat(), max_lag=max_lag)
        )
        ahead = truth("daily", tri.times[tri.n_context :])
    elif source in BINNED:
        k = BINNED[source]
        daily = view(
            hub_triangle(
                rows, "daily", laid, end.isoformat(), max_lag=k * max_lag
            )
        )
        if daily.last < k - 1:
            return None
        tri = aggregate_triangle(daily, k, max_lag)
        ahead = truth("daily", tri.times[tri.n_context :], k)
    else:
        tri = view(
            hub_triangle(rows, source, laid, end.isoformat(), max_lag=max_lag)
        )
        ahead = truth(source, tri.times[tri.n_context :])
    start = tri.n_context
    horizon = len(tri.times) - start
    group = layout_block(tri, "ragged", places, start)
    names = list(group["past_covariates"])
    lagged = np.stack(
        [
            np.concatenate(
                [group["past_covariates"][n], group["future_covariates"][n]]
            )
            for n in names
        ]
    )
    target = np.concatenate([group["target"], ahead], axis=1)
    target_places = list(range(len(places)))
    if window is not None or period is not None:
        # One row a place of its rolling sums (`ROLLING`) or its period
        # totals (`MIXED`), after the daily counts; Chronos-2 scores a
        # period row only where it has a value. In the context they sum
        # the release's counts, as inference does. Ahead, each is its days
        # as reported $T$ days after its last, as a 7-day sum's truth is.
        if window is not None:
            sums, k = rolling_totals(target, window), window
        else:
            assert period is not None
            sums = period_totals(target, tri.times, period, period_end)
            k = 7 if period == "weekly" else BINNED[period]
        late = truth("daily", tri.times[start:], k)
        sums[:, start:] = np.where(np.isfinite(sums[:, start:]), late, np.nan)
        target = np.concatenate([target, sums])
        target_places += target_places
    if not np.isfinite(target[:, start:]).any():
        # Every step ahead is due after the simulation's last report.
        return None
    context = np.concatenate([target, lagged]).astype(np.float32)
    return {
        "context": context,
        "future_covariates": context[:, start:].copy(),
        "n_targets": len(target_places),
        "n_covariates": len(names),
        "n_future_covariates": len(names),
        "start": start,
        "horizon": horizon,
        "nowcast": tri.last - start + 1,
        "places": tuple(places),
        "target_places": target_places,
        "truth_delay": truth_delay,
    }


def simulations(outbreaks: pd.Series) -> pd.Series:
    """Return the simulation `<seed>-<index>` of each outbreak.

    The simulator names outbreaks `<seed>-<index>-<draw>`; the settings
    have one row per simulation.
    """
    parts = outbreaks.astype(str).str.split("-")
    return parts.str[0] + "-" + parts.str[1]


def delay_quantile(by_delay: pd.Series, q: float) -> float:
    """Return the first delay by which a share `q` of the count is reported.

    Parameters
    ----------
    by_delay : pandas.Series
        The count reported at each delay, indexed by delay.
    q : float
        The share, in (0, 1].

    Returns
    -------
    float
        The delay, or NaN when nothing is reported.
    """
    total = by_delay.sum()
    if total <= 0:
        return np.nan
    share = by_delay.sort_index().cumsum() / total
    return float(share.index[int(np.argmax(share.to_numpy() >= q - 1e-9))])


def weekly_cutoffs(first: str, last: str, weekday: int) -> list[str]:
    """Return weekly cut-offs on a weekday (Monday 0) from `first` to `last`.

    Parameters
    ----------
    first, last : str
        The range, ISO format.
    weekday : int
        Day of the week of each cut-off.

    Returns
    -------
    list of str
    """
    day = as_date(first)
    day += dt.timedelta(days=(weekday - day.weekday()) % 7)
    out = []
    while day <= as_date(last):
        out.append(day.isoformat())
        day += dt.timedelta(days=7)
    return out


def release_weekday(rng: np.random.Generator) -> int:
    """Draw a release weekday (Monday 0), Wednesday to Saturday as the hub's.

    Training blocks and the paper's synthetic releases both draw theirs
    here.
    """
    return int(rng.integers(2, 6))
