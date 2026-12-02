# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Model inputs from the tidy tables of a task.

- `vintage_from_tables` builds the model's `Vintage` for one data vintage.
- `imputation_pmf` cuts the data provider's imputation delay to the model.
- `gravity_kernel` gives the importation kernel (`components.mixing`)
  from the task's places.
- `bvd_rows` and `bvd_inputs` turn BVDOutbreakSize estimates into the
  inputs of the BVD term.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from nowcastutils.dates import epiweek_end
from nowcastutils.releases import release_cutoff

from ..bvd import MODEL_ROW_COLUMNS, rt_series, series_rows
from ..components.mixing import distance_kernel, great_circle_km
from .model import (
    MAIN,
    ModelConfig,
    Vintage,
    incubation_period,
    seed_lead,
)

NATIONAL = "CD"
"""Location code of the whole country."""
START_COUNT = 5
"""The week grid starts one week before national weekly onsets first
reach this count. Earlier weeks are returned as observed."""


def imputation_pmf(pmf: np.ndarray, dmax: int) -> np.ndarray:
    """Return the data provider's imputation delay on days 0 to `dmax`.

    Truncated at `dmax` and renormalised, or padded with zeros.

    Parameters
    ----------
    pmf : numpy.ndarray
        The daily pmf of the delay the provider subtracts from the
        report date to impute a missing onset date
        (`ForecastTask.imputation_delay`).
    dmax : int
        Longest delay kept.

    Returns
    -------
    numpy.ndarray
        The pmf on days 0 to `dmax`, summing to one.

    Raises
    ------
    ValueError
        If the pmf has no mass on days 0 to `dmax`.
    """
    out = np.zeros(dmax + 1)
    kept = np.asarray(pmf, dtype=float)[: dmax + 1]
    out[: kept.size] = kept
    total = out.sum()
    if not total > 0:
        raise ValueError(f"The imputation delay has no mass on 0 to {dmax}.")
    return np.asarray(out / total, dtype=float)


def gravity_kernel(
    locations: tuple[str, ...],
    table: pd.DataFrame,
    decay_km: float = 300.0,
    receivers: tuple[str, ...] = (),
) -> np.ndarray:
    r"""Gravity kernel between places, rows receive.

    $K_{pq} \propto N_p \exp(-D_{pq} / \text{decay})$ for $p \ne q$,
    normalised per origin $q$ (`components.mixing.distance_kernel`), with
    populations $N$ and great-circle distances $D$ between the centres,
    both from `table`.

    Parameters
    ----------
    locations : tuple of str
        Place codes.
    table : pandas.DataFrame
        Locations with `population`, `latitude` and `longitude` columns
        (`ForecastTask.places`).
    decay_km : float, default 300.0
        Distance scale of the decay.
    receivers : tuple of str
        More places the kernel is normalised over but does not list, so
        an origin's columns sum to its share sent to `locations`.

    Returns
    -------
    numpy.ndarray
        `(len(locations), len(locations))`, zero diagonal. Columns
        (origins) sum to one without `receivers`.

    Raises
    ------
    ValueError
        If a place has no centre or population, or the kernel is not
        finite.
    """
    every = (*locations, *receivers)
    rows = table.set_index("location").reindex(list(every))
    missing = rows.index[rows["population"].isna()].tolist()
    if missing:
        raise ValueError(f"Missing population for {missing}.")
    dist = great_circle_km(
        rows["latitude"].to_numpy(float), rows["longitude"].to_numpy(float)
    )
    kernel = distance_kernel(
        dist, decay_km, "origin", weights=rows["population"].to_numpy(float)
    )
    n = len(locations)
    return kernel[:n, :n]


BVD_PROVINCES = {
    "ituri": "CD-IT",
    "nord_kivu": "CD-NK",
    "haut_uele": "CD-HU",
    "sud_kivu": "CD-SK",
    "tshopo": "CD-TO",
    "bas_uele": "CD-BU",
    "sud_ubangi": "CD-SU",
    "nord_ubangi": "CD-NU",
}
"""BVDOutbreakSize patch keys to hub province codes."""
BVD_TAU_MIN = 0.05
r"""Floor on the SD of a BVD patch's deviation from the national log Rt.

The deviation SD is $\sqrt{\sigma_k^2 - \sigma_{CD}^2}$, from the
release's patch and national SDs. That is 0 or negative when a patch's
interval is no wider than the national one, and `RtPseudoObservation`
needs a positive SD. The floor keeps it positive and is set well below
the deviations it does not touch. In the BVDOutbreakSize releases cached
on 2026-11-24 (3151 to 3505) it never binds for the 8 provinces (smallest
deviation SD 0.13, median 0.23 to 0.27). It binds for 4 to 15 of the
about 50 zones per release (median 0.21 to 0.27), where the subtraction
gives 0. On the log scale 0.05 is about 5% in Rt, before the SD
inflation (`ModelConfig.bvd_sd_inflation`) widens it. It is set by that
judgement and is not tuned on scores.
"""
Z90 = 1.6448536
"""Standard normal 95% quantile, to turn a 90% interval into an SD."""


def bvd_rows(
    estimates: pd.DataFrame,
    timeseries: pd.DataFrame,
    draws: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Tidy BVDOutbreakSize summaries of one release into model rows.

    Reads `province_estimates.csv`, `province_timeseries.csv` and,
    optionally, `posterior_draws.csv`. The country and each patch take
    one row per day of the time series up to `as_of`
    (`nowcastrenewal.bvd.series_rows`), each patch with the national
    series of that day as its reference, so the deviation uses one
    table. A patch with no series of its own keeps one row at `as_of`,
    from its estimate. Without a national series every group has one
    row at `as_of`, and the national row uses the draws when given
    (mean and SD of log `R_T`). Pooled patches (`pooled = 1`) share one
    row and list their members.

    Parameters
    ----------
    estimates : pandas.DataFrame
        `province_estimates.csv`.
    timeseries : pandas.DataFrame
        `province_timeseries.csv`.
    draws : pandas.DataFrame, optional
        `posterior_draws.csv`.

    Returns
    -------
    pandas.DataFrame
        Columns `group`, `members`, `as_of`, `date`, `log_mean`,
        `log_sd`, `ref_log_mean`, `ref_log_sd`.

    Raises
    ------
    ValueError
        On an unknown BVD patch key.
    """
    as_of = str(estimates["as_of"].iloc[0])
    nat = timeseries.loc[
        (timeseries["area"] == "National")
        & (timeseries["date"] == as_of)
        & (timeseries["series"] == "rt")
    ].iloc[0]
    ref_mean = float(np.log(nat["median"]))
    ref_sd = float(np.log(nat["upper_90"] / nat["lower_90"]) / (2 * Z90))
    if draws is not None:
        log_rt = np.log(draws["R_T"].to_numpy(float))
        nat_mean, nat_sd = float(log_rt.mean()), float(log_rt.std(ddof=1))
    else:
        nat_mean, nat_sd = ref_mean, ref_sd
    rows = [("national", "", as_of, as_of, nat_mean, nat_sd, nat_mean, nat_sd)]
    unknown = set(estimates["province"]) - set(BVD_PROVINCES)
    if unknown:
        raises = sorted(unknown)
        raise ValueError(f"Unknown BVD patch keys {raises}.")
    by_patch = estimates.groupby("patch", sort=False)
    for patch, g in by_patch:
        members = ";".join(BVD_PROVINCES[k] for k in g["province"])
        row = g.iloc[0]
        rows.append(
            (
                str(patch),
                members,
                as_of,
                as_of,
                float(np.log(row["R_T_median"])),
                float(np.log(row["R_T_upper"] / row["R_T_lower"]) / (2 * Z90)),
                ref_mean,
                ref_sd,
            )
        )
    out = pd.DataFrame(rows, columns=list(MODEL_ROW_COLUMNS))
    return series_rows(out, rt_series(timeseries, as_of))


def bvd_inputs(
    rows: pd.DataFrame,
    names: list[str],
    start: dt.date,
    masked: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Map tidy BVD rows onto the modelled provinces and weeks.

    Each row is a summary on its `date` (`as_of` for rows with no
    `date`). Rows are grouped by group and by week of the model axis,
    and the log-scale values and SDs of the days in a week are averaged,
    so each group has one term per week of BVDOutbreakSize's Rt series.
    Days before `start` are dropped. Groups with no modelled member are
    dropped. Leaving a province out drops the national term and its
    patch, since both carry its data.

    Parameters
    ----------
    rows : pandas.DataFrame
        Rows from `bvd_rows`.
    names : list of str
        Modelled province codes, in model order.
    start : datetime.date
        First day of the model axis.
    masked : tuple of str
        Provinces left out of the fit.

    Returns
    -------
    dict or None
        `weeks`, `groups`, `values`, `scales` and `kinds` for
        `RtPseudoObservation`, one entry per group and week, or None if
        nothing is left.
    """
    dates = rows["date"] if "date" in rows else rows["as_of"]
    days = (pd.to_datetime(dates) - pd.Timestamp(start)).dt.days
    terms: dict[tuple[str, str, int], list[tuple[float, float]]] = {}
    for row, day in zip(rows.to_dict("records"), days, strict=True):
        if day < 0:
            continue
        log_mean, log_sd = float(row["log_mean"]), float(row["log_sd"])
        if row["group"] == "national":
            if masked:
                continue
            value, scale = log_mean, log_sd
        else:
            codes = str(row["members"]).split(";")
            if set(codes) & set(masked):
                continue
            ref_mean, ref_sd = (
                float(row["ref_log_mean"]),
                float(row["ref_log_sd"]),
            )
            value = log_mean - ref_mean
            scale = float(np.sqrt(max(log_sd**2 - ref_sd**2, BVD_TAU_MIN**2)))
        key = (str(row["group"]), str(row["members"]), int(day) // 7)
        terms.setdefault(key, []).append((value, scale))
    weeks, groups, values, scales, kinds = [], [], [], [], []
    for (group, members, week), days_in in terms.items():
        if group == "national":
            member = np.ones(len(names), bool)
        else:
            member = np.array([p in members.split(";") for p in names])
        if member.any():
            mean = np.mean(np.asarray(days_in), axis=0)
            weeks.append(week)
            groups.append(member)
            values.append(float(mean[0]))
            scales.append(float(mean[1]))
            kinds.append(0 if group == "national" else 1)
    if not groups:
        return None
    return {
        "weeks": np.array(weeks, dtype=int),
        "groups": np.array(groups),
        "values": np.array(values),
        "scales": np.array(scales),
        "kinds": np.array(kinds),
    }


@dataclass(frozen=True)
class WeekTables:
    """One vintage's weekly onsets by place on the model's week grid.

    The grid starts one week before national weekly onsets first reach
    `START_COUNT` and ends with the week holding the vintage's cut-off,
    its latest onset day (`nowcastutils.releases.release_cutoff`).
    """

    wide: pd.DataFrame
    """Weekly `observed`, `imputed` and `total` onsets by place."""
    first: dt.date
    """End of the first grid week."""
    cutoff: int
    """Days from the model start to the cut-off."""
    weeks: list[str]
    """Week end dates of the grid."""

    @property
    def start(self) -> dt.date:
        """First day of the model axis."""
        return self.first - dt.timedelta(days=6)

    @classmethod
    def from_target(
        cls, target: pd.DataFrame, vintage: str, places: tuple[str, ...]
    ) -> WeekTables:
        """Return the grid of `places` at `vintage` from target rows."""
        rows = target.loc[
            (target["vintage"] == vintage) & target["location"].isin(places)
        ]
        wide = rows.pivot_table(
            index="target_end_date",
            columns="location",
            values=["observed", "imputed", "total"],
            aggfunc="sum",
        ).fillna(0)
        totals = cast(pd.DataFrame, wide["total"])
        national = totals.reindex(columns=list(places)).fillna(0).sum(axis=1)
        counts = national.to_numpy()
        threshold = min(START_COUNT, counts.max())
        big = int(np.argmax(counts >= threshold))
        first = epiweek_end(
            pd.Timestamp(national.index[max(0, big - 1)]).date()
        )
        start = first - dt.timedelta(days=6)
        cutoff = (release_cutoff(target, vintage) - start).days
        weeks = [
            (first + dt.timedelta(weeks=i)).isoformat()
            for i in range(cutoff // 7 + 1)
        ]
        return cls(wide, first, cutoff, weeks)

    def values(self, column: str, places: tuple[str, ...]) -> np.ndarray:
        """Return one column as weeks by `places`, zero where missing."""
        out = cast(pd.DataFrame, self.wide[column]).reindex(
            index=self.weeks, columns=list(places)
        )
        return out.fillna(0).to_numpy(dtype=float)

    def delay_counts(
        self,
        delays: pd.DataFrame | None,
        places: list[str],
        config: ModelConfig,
        masked: tuple[str, ...],
        *,
        every: bool,
    ) -> np.ndarray:
        """Count delays by grid week, place and delay day.

        One table per place in `places`, or one for a national fit.
        Known onsets count every case, so negative delays go to 0 and
        delays past `dmax` to `dmax`, the last cell of the hazard pmf,
        rather than leaving the delay counts short of the known stream.
        With `every`, rows of any place are kept, as for a fit to the
        whole country. Rows of `masked` places are left out.
        """
        n_places = 1 if config.national else len(places)
        counts = np.zeros((len(self.weeks), n_places, config.dmax + 1))
        if delays is None or not len(delays):
            return counts
        keep = delays.loc[
            (
                delays["location"].ne("")
                if every
                else delays["location"].isin(places)
            )
            & ~delays["location"].isin(masked)
        ]
        week = np.array(
            [
                (pd.Timestamp(w).date() - self.first).days // 7
                for w in keep["onset_week"]
            ],
            dtype=int,
        )
        ok = (week >= 0) & (week < len(self.weeks))
        delay = np.clip(keep["delay"].to_numpy(), 0, config.dmax)
        place = (
            np.zeros(len(keep), dtype=int)
            if config.national
            else keep["location"].map(places.index).to_numpy(dtype=int)
        )
        np.add.at(counts, (week[ok], place[ok], delay[ok]), 1)
        return counts

    def onsets(
        self, places: tuple[str, ...], table: pd.DataFrame, config: ModelConfig
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Return the onsets and populations of the modelled places.

        Returns
        -------
        tuple
            Known and imputed onsets (summed for a national fit), their
            total by place, the populations and the modelled names.
        """
        known = self.values("observed", places)
        imputed = self.values("imputed", places)
        totals = known + imputed
        pops = table.set_index("location").loc[list(places), "population"]
        names = list(places)
        if config.national:
            known = known.sum(axis=1, keepdims=True)
            imputed = imputed.sum(axis=1, keepdims=True)
            pops = pd.Series([pops.sum()])
            names = [places[0] if len(places) == 1 else NATIONAL]
        return known, imputed, totals, pops.to_numpy(dtype=float), names


def vintage_from_tables(
    target: pd.DataFrame,
    delays: pd.DataFrame | None,
    vintage: str,
    locations: tuple[str, ...],
    table: pd.DataFrame,
    config: ModelConfig = MAIN,
    horizon_weeks: int = 3,
    masked: tuple[str, ...] = (),
    bvd: pd.DataFrame | None = None,
    release_pairs: dict[str, np.ndarray] | None = None,
    *,
    imputation_delay: np.ndarray,
) -> Vintage:
    """Build a `Vintage` from the target and delay rows of one vintage.

    Every province in `locations` is modelled, those with no case yet
    from a near-zero start with importation only. The week grid
    starts one week before national weekly onsets first reach
    `START_COUNT` and ends with the week holding the vintage's cut-off,
    its latest onset day (`nowcastutils.releases.release_cutoff`).

    Parameters
    ----------
    target : pandas.DataFrame
        Rows as in `nowcastbdbv.data.tidy.load_target`, with `cutoff`.
    delays : pandas.DataFrame or None
        Delay rows (`location`, `onset_week`, `delay`) at this vintage.
    vintage : str
        The `as_of` date.
    locations : tuple of str
        Provinces.
    table : pandas.DataFrame
        Locations with `population`, `latitude` and `longitude`
        (`ForecastTask.places`).
    config : ModelConfig
        Model configuration.
    horizon_weeks : int
        Forecast weeks after the vintage week.
    masked : tuple of str
        Provinces whose likelihood is switched off (leave one out). They
        stay in the latent process and their delays are left out.
    bvd : pandas.DataFrame, optional
        BVDOutbreakSize rows from `bvd_rows` for the release chosen for
        this vintage (`ForecastTask.auxiliary["bvd"]`).
    release_pairs : dict, optional
        Rows of each earlier delay file and how many the file before it
        had (`nowcastutils.releases.release_pairs`).
    imputation_delay : numpy.ndarray
        The daily pmf of the delay the data provider subtracts to impute
        a missing onset (`ForecastTask.imputation_delay`).

    Returns
    -------
    Vintage
        Model inputs.
    """
    active = tuple(locations)
    grid = WeekTables.from_target(target, vintage, active)
    start = grid.start
    counts = grid.delay_counts(
        delays, list(active), config, masked, every=active == (NATIONAL,)
    )
    known, imputed, totals, pops, names = grid.onsets(active, table, config)
    kernel = None if len(names) == 1 else gravity_kernel(active, table)
    return Vintage(
        start_date=start,
        cutoff=grid.cutoff,
        known=known,
        imputed=imputed,
        delay_counts=counts,
        hub_delay_pmf=imputation_pmf(imputation_delay, config.dmax),
        populations=pops,
        kernel=kernel,
        horizon_weeks=horizon_weeks,
        names=names,
        fit_mask=np.array([p not in masked for p in names]),
        bvd=None
        if bvd is None or config.national
        else bvd_inputs(bvd, names, start, masked),
        seed_days=None if config.national else _seed_days(totals),
        release_pairs=release_pairs,
    )


def _seed_days(totals: np.ndarray) -> np.ndarray:
    """Day each province's seeding starts, from its weekly case totals.

    Provinces with cases in the first data week start at day 0. Later
    provinces start `seed_lead` days before their first case week, since
    infections precede onsets by the incubation period. Provinces with no
    case are never seeded (`inf`), so their infections come only from
    importation.
    """
    first = 7.0 * np.argmax(totals > 0, axis=0)
    first[~(totals > 0).any(axis=0)] = np.inf
    return np.where(first > 0, first - seed_lead(incubation_period()), 0.0)
