# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A simulation's reported counts from its expected onsets.

`reporting_model` is the reporting step as one numpyro model: the
expected reports (`expectation.ReportingExpectation`), then for each
observation draw the counts (`observation.ObservedReports`), any
over-reporting bursts (`revisions.OverReportingBursts`) and the
revisions (`revisions.Revisions`): reports filed under a nearby day
(`revisions`) and over-reporting withdrawn over a segment of the series
(`withdrawals`, `revisions.withdrawal_rates`). `report_simulation`
samples it forward and returns the counts in the simulator's long
format, with the values the step adds.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pandas as pd
from jax.typing import ArrayLike
from numpyro import handlers

from ..components.parameters import Parameters
from ..components.registry import (
    Fixed,
    ModelParts,
    ModelPartsBuilder,
    Registry,
)
from ..components.strata import REPORTING_STRATA
from ..components.temporal import sample_change
from ..latent.parameters import span_weeks
from .delays import delay_family
from .effects import ReferenceFrame, weekday_profile
from .expectation import ReportingExpectation
from .observation import OBSERVATION, nb1_scale
from .parameters import reporting_delay_parameters
from .quality import (
    ReportingQuality,
    burst_days,
    following,
    reporting_quality,
)
from .revisions import (
    OverReportingBursts,
    Revisions,
    one_offs,
    withdrawal_rates,
)

__all__ = [
    "BURSTS",
    "COUNT_COLUMNS",
    "REPORTING",
    "REPORTING_SLOTS",
    "START",
    "report_simulation",
    "reporting_frame",
    "reporting_model",
    "tabulate",
]

COUNT_COLUMNS = ("draw", "location", "reference_date", "report_date", "count")
"""The counts' columns: one row per non-zero increment."""

START = dt.date(2026, 1, 3)
"""The reporting frame's first date before a simulation's offset."""


def reporting_frame(
    values: Mapping[str, Any],
    n_days: int,
    places: Sequence[str],
    ages: Sequence[str],
    days: int | None = None,
) -> ReferenceFrame:
    """Return a simulation's reporting frame: its strata and dates.

    Parameters
    ----------
    values : mapping
        The values (`offset`).
    n_days : int
        Days of the frame.
    places, ages : sequence of str
        Each stratum's place (`P01`, ...) and age group (`A1`, ...).
    days : int, optional
        Dates the frame's arrays run over, at least `n_days`; `n_days`
        if None. Later dates pad them to a shared shape.

    Returns
    -------
    ReferenceFrame
        From `START` plus the offset.
    """
    first = np.datetime64(START) + int(values["offset"])
    return ReferenceFrame(
        dates=first + np.arange(n_days if days is None else days),
        place=np.array([int(p[1:]) - 1 for p in places]),
        age=np.array([int(a[1:]) - 1 for a in ages]),
        n_days=n_days,
    )


def reporting_model(
    frame: ReferenceFrame,
    design: Mapping[str, Any],
    values: Mapping[str, Any],
    onsets: ArrayLike,
    draws: int = 1,
    parts: ModelParts | None = None,
    *,
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the reporting step as a numpyro model.

    Parameters
    ----------
    frame : ReferenceFrame
        The triangle's strata and dates.
    design, values : mapping
        The simulation's design and values.
    onsets : array_like
        Expected onsets over the triangle's days, by strata; floored at
        1e-8, and 0 on the frame's padded days.
    draws : int
        Observation draws: sites `"draw_{k}::reports::counts"`, with
        bursts `"draw_{k}::bursts::errors"` and, with revisions,
        `"draw_{k}::revisions::counts"`.
    parts : ModelParts, optional
        The parts, by slot (`REPORTING_SLOTS`); `REPORTING` if None.
    grid : Mapping
        The grid, whose distributions the parts sample their parameters
        from (`components.parameters`).

    Returns
    -------
    dict
        `values` with the reporting parts' parameters, as sampled.
    """
    sim = REPORTING if parts is None else parts
    sim.require(REPORTING_SLOTS)
    D = int(values["max_delay"])
    x = jnp.asarray(onsets, dtype=float)
    x = jnp.pad(x, ((0, len(frame.dates) - x.shape[0]), (0, 0)))
    log_lambda = jnp.log(jnp.maximum(x, 1e-8)).T
    expected = sim.component(
        "expectation",
        design,
        "expected",
        values,
        grid=grid,
        frame=frame,
        design=design,
        max_delay=D,
    )
    v = dict(expected.values)
    log_expected = expected(log_lambda=log_lambda)
    observed = sim.component(
        "observation",
        design,
        "reports",
        v,
        grid=grid,
        design=design,
        onsets=onsets,
        max_delay=D,
    )
    v.update(observed.values)
    quality = None
    if revising(design) or design.get("bursts", "none") != "none":
        quality = sim.component(
            "quality",
            design,
            "quality",
            v,
            grid=grid,
            design=design,
            frame=frame,
        )
    if quality is not None:
        v.update(quality.values)
    bursts = sim.component(
        "bursts",
        design,
        "bursts",
        v,
        grid=grid,
        frame=frame,
        quality=quality,
    )
    if bursts is not None:
        v.update(bursts.values)
    # The revisions' parameters are the simulation's, so they are sampled
    # once, outside the observation draws.
    revisions = sim.component(
        "revisions",
        design,
        "revisions",
        v,
        grid=grid,
        design=design,
        frame=frame,
        reports=expected.reports,
        quality=quality,
    )
    if revisions is not None:
        v.update(revisions.values)
    for k in range(draws):
        with handlers.scope(prefix=f"draw_{k}", divider="::"):
            counts = observed(log_expected=log_expected)
            extra = (
                None
                if bursts is None
                else bursts(counts=counts, log_expected=log_expected)
            )
            if revisions is not None:
                revisions(counts=counts, bursts=extra)
            else:
                reported = counts if extra is None else counts + extra
                numpyro.deterministic("reported", reported)
    return v


def revising(design: Mapping[str, Any]) -> bool:
    """Whether reports are revised: any of the three factors."""
    return bool(
        design["revisions"] == "yes"
        or design.get("withdrawals", "none") == "some"
        or design.get("one_offs", "none") == "yes"
    )


def _location(place: str, age: str, multi_place: bool, multi_age: bool) -> str:
    if multi_place and multi_age:
        return f"{place}-{age}"
    return age if multi_age else place


def report_simulation(
    design: Mapping[str, Any],
    values: Mapping[str, Any],
    onsets: ArrayLike,
    places: Sequence[str],
    ages: Sequence[str],
    seed: int,
    draws: int = 1,
    *,
    grid: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Report one simulation's expected onsets.

    Parameters
    ----------
    design, values : mapping
        The simulation's design and values (with the latent step's
        additions).
    onsets : array_like
        Expected onsets, days of the reporting frame by strata, in the
        strata's order (places, then ages within each place).
    places, ages : sequence of str
        Each stratum's place (`P01`, ...) and age group (`A1`, ...).
    seed : int
        The step's seed for this simulation.
    draws : int
        Observation draws.
    grid : Mapping
        The grid, whose distributions the reporting parts sample their
        parameters from.

    Returns
    -------
    tuple
        The counts (`COUNT_COLUMNS`) and the values the step adds:
        `stratum_location`, `low_start_days`, `lambda_hat`, `sum_p2` and
        `sqrt_phi_obs`.
    """
    x = np.asarray(onsets, dtype=float)
    T = x.shape[0]
    frame = reporting_frame(values, T, places, ages)
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=int(seed)),
    ):
        v = reporting_model(frame, design, values, x, draws, grid=grid)
    return tabulate(tr, design, v, x, places, ages, draws)


def tabulate(
    trace: Mapping[str, Any],
    design: Mapping[str, Any],
    values: Mapping[str, Any],
    onsets: np.ndarray,
    places: Sequence[str],
    ages: Sequence[str],
    draws: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a traced reporting model's counts and added values.

    Parameters
    ----------
    trace : mapping
        A trace of `reporting_model` (on its own or in a larger model).
    design, values : mapping
        The simulation's design and values.
    onsets : numpy.ndarray
        The expected onsets it reported, days by strata.
    places, ages : sequence of str
        Each stratum's place and age group.
    draws : int
        Observation draws.

    Returns
    -------
    tuple
        As `report_simulation`.
    """
    tr = trace
    x = np.asarray(onsets, dtype=float)
    T = x.shape[0]
    multi_place = int(design["n_places"]) > 1
    multi_age = int(design["n_ages"]) > 1
    location = [
        _location(p, a, multi_place, multi_age)
        for p, a in zip(places, ages, strict=True)
    ]
    dates = np.datetime64(START) + int(values["offset"]) + np.arange(T)
    D = int(values["max_delay"])
    frames = []
    for k in range(draws):
        if revising(design):
            revised = tr[f"draw_{k}::revisions::counts"]["value"]
            dense = np.asarray(revised)[:, :T, :T]
            g, t, r = np.nonzero(np.round(dense))
            count = np.round(dense[g, t, r])
        else:
            tri = np.asarray(tr[f"draw_{k}::reported"]["value"])[:, :T]
            g, t, d = np.nonzero(tri)
            r = t + d
            keep = r <= T - 1
            g, t, r = g[keep], t[keep], r[keep]
            count = tri[g, t, d[keep]]
        frames.append(
            pd.DataFrame(
                {
                    "draw": k + 1,
                    "location": np.asarray(location)[g],
                    "reference_date": dates[t].astype(str),
                    "report_date": dates[r].astype(str),
                    "count": count.astype(int),
                }
            )
        )
    counts = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(COUNT_COLUMNS))
    )
    total = x.sum(axis=1)
    low = int(np.argmax(total >= 1)) if np.any(total >= 1) else T
    lam, s2, scale = nb1_scale(x, delay_family(design), values, D)
    family = np.atleast_1d(values["obs_family"])
    # A Poisson simulation has no dispersion: NaN.
    sqrt_phi = np.atleast_1d(
        np.asarray(values.get("obs_sqrt_phi", np.nan), dtype=float)
    )
    sqrt_phi_obs = np.where(family == "negbin1d", sqrt_phi * scale, np.nan)
    additions = {
        "stratum_location": location,
        "low_start_days": low,
        "lambda_hat": lam,
        "sum_p2": s2,
        "sqrt_phi_obs": sqrt_phi_obs.tolist(),
    }
    return counts.loc[:, list(COUNT_COLUMNS)], additions


def reporting_expectation(
    name: str,
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    frame: ReferenceFrame,
    design: Mapping[str, Any],
    max_delay: int,
) -> ReportingExpectation:
    """Build the log expected reports, sampling their parameters.

    The weekday effects' sds (`reference_dow_sd`, `dow_sd`) and, for a
    structured weekday pattern, each part's size (the profiles
    `reference_dow_profile` and `report_dow_profile`,
    `effects.weekday_profile`); each shock's place and size (`shock_at`,
    `shock_mult`); the delay's noise (`delay_jitter_sd`,
    `delay_strata_sd`, `delay_strata_jitter_sd`, `noise_days`), its cap
    and stop (`report_cap_days`, `report_stop_at`), its and
    ascertainment's change over time (`components.temporal.
    sample_change`) and their links to the counts (`delay_counts_slope`,
    `delay_counts_sd`, `asc_counts_slope`, `asc_counts_sd`): pyrenew
    `DistributionalVariable`s from grid.yaml.
    """
    p = Parameters(grid)
    v: dict[str, Any] = dict(values)
    v["reference_dow_sd"] = p("reference_dow_sd")
    v["dow_sd"] = p("dow_sd")
    for kind in ("reference", "report"):
        parts = v.get(f"{kind}_dow_parts")
        if parts:
            sizes = p(
                "weekday_pattern_size", len(parts), site=f"{kind}_dow_sizes"
            )
            v[f"{kind}_dow_profile"] = p.record(
                f"{kind}_dow_profile", weekday_profile(parts, sizes).tolist()
            )
    n_shocks = len(np.atleast_1d(v.get("shock_places") or []))
    v["shock_at"] = p("shock_at", n_shocks).tolist()
    v["shock_mult"] = p("shock_mult", n_shocks).tolist()
    for key in (
        "delay_jitter_sd",
        "report_cap_days",
        "report_stop_at",
        "delay_strata_sd",
        "delay_strata_jitter_sd",
        "noise_days",
    ):
        v[key] = p(key)
    span = span_weeks(grid, int(v["weeks"]))
    for process in ("delay", "ascertainment"):
        v.update(sample_change(p, process, design, v, span))
    v["delay_counts_slope"] = p("delay_counts_slope")
    v["delay_counts_sd"] = p("delay_counts_sd")
    v["asc_counts_slope"] = p(
        "ascertainment_counts_slope", site="asc_counts_slope"
    )
    v["asc_counts_sd"] = p("ascertainment_counts_sd", site="asc_counts_sd")
    return ReportingExpectation(name, frame, design, v, max_delay)


def no_bursts(
    name: str,  # noqa: ARG001 - an empty slot
    values: Mapping[str, Any],  # noqa: ARG001
    **context: Any,  # noqa: ARG001
) -> None:
    """Leave the bursts slot empty."""
    return


def over_reporting_bursts(
    name: str,
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    frame: ReferenceFrame,
    quality: ReportingQuality | None = None,
) -> OverReportingBursts | None:
    """Build the drawn bursts, sampling their places and sizes.

    Which strata burst, how often, for how many days and how long the
    excess stands are design-time draws; each burst's place and size
    (`burst_at`, `burst_mult`) are sampled. Where the reporting quality
    changes, a burst's place is where its draw (`burst_rank`, as
    `burst_at`) falls in its stratum's level (`quality.burst_days`). A
    burst that follows one in a linked place (`burst_source`) starts
    `burst_lag` days after it. None if no stratum bursts.
    """
    n = len(np.atleast_1d(values.get("burst_strata") or []))
    if not n:
        return None
    p = Parameters(grid)
    at = _problem_days(
        p,
        "burst",
        values["burst_strata"],
        values.get("burst_source") or [-1] * n,
        values.get("burst_lag") or [0] * n,
        frame,
        quality,
    )
    v = {
        "burst_at": at,
        "burst_mult": p("burst_mult", n).tolist(),
    }
    bursts = OverReportingBursts(
        name,
        frame,
        values["burst_strata"],
        v["burst_at"],
        values["burst_days"],
        v["burst_mult"],
        values["burst_keep"],
    )
    bursts.values = v
    return bursts


def _problem_days(
    p: Parameters,
    kind: str,
    strata: Any,
    source: Any,
    lag: Any,
    frame: ReferenceFrame,
    quality: ReportingQuality | None,
) -> list[float]:
    """Sample when each burst or one-off is, a share of the observed days.

    With reporting quality the draw is `<kind>_rank`, where in the
    stratum's level it falls (`burst_days`); those that follow another
    start after it (`following`).
    """
    n = len(strata)
    own = quality is None and all(s < 0 for s in source)
    key = f"{kind}_at"
    drawn = p(key, n, site=key if own else f"{kind}_rank")
    at: list[float] = drawn.tolist()
    if quality is not None:
        at = burst_days(quality.level, strata, drawn, frame.observed)
    if own:
        return at
    at = following(at, source, lag, frame.observed)
    p.record(key, at)
    return at


BURSTS: Registry[OverReportingBursts | None] = Registry(
    "bursts", {"none": no_bursts, "yes": over_reporting_bursts}, default="none"
)
"""The bursts of each level of the grid's `bursts` factor."""


def report_revisions(
    name: str,
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
    frame: ReferenceFrame,
    reports: ArrayLike | None,
    quality: ReportingQuality | None = None,
) -> Revisions | None:
    """Build the revisions, sampling their parameters; None if none.

    Two factors choose it: `revisions` (reports filed under a nearby day
    and moved back) and `withdrawals` (first reports withdrawn). Each
    stratum's withdrawn share, moved share and days kept
    (`withdraw_share`, `revise_move`, `revise_keep`; shared, pooled or
    independent as the design's `reporting_strata` level builds them,
    `components.strata`) and the withdrawal segment's
    place and span (`withdraw_at`, `withdraw_span`, one for all strata if
    they share their settings, else each its own) are sampled. With
    `correction_release` `cleans`, so is each clean's day (`clean_at`).
    With `one_offs`, so are each one-off correction's day and size
    (`one_off_at`, `one_off_size`).
    """
    if not revising(design):
        return None
    p = Parameters(grid)
    n_s = len(frame.place)
    rep = str(design["reporting_strata"])

    def strata(setting: str, probability: bool = False) -> list[float]:
        rv = REPORTING_STRATA.build(
            rep,
            setting,
            values,
            grid=grid,
            setting=setting,
            n=n_s,
            probability=probability,
        )
        return [float(e) for e in p.sample(rv)]

    v: dict[str, Any] = {
        "withdraw_share": strata("withdraw_share"),
        "revise_move": strata("revise_move", probability=True),
        "revise_keep": strata("revise_keep"),
    }
    n_seg = 1 if rep == "shared" else n_s
    for key in ("withdraw_at", "withdraw_span"):
        x = np.atleast_1d(p(key, n_seg, site=f"{key}_segment"))
        v[key] = p.record(key, np.broadcast_to(x, (n_s,)).tolist())
    over = np.zeros((len(frame.place), len(frame.dates)))
    if design.get("withdrawals", "none") == "some":
        over = withdrawal_rates(
            frame, v["withdraw_share"], v["withdraw_at"], v["withdraw_span"]
        )
    move = v["revise_move"] if design["revisions"] == "yes" else 0.0
    cleans = None
    n_cleans = int(values.get("n_cleans") or 0)
    if n_cleans:
        v["clean_at"] = p("clean_at", n_cleans).tolist()
        cleans = _clean_days(v["clean_at"], frame, reports)
    single = None
    places = values.get("one_off_places") or []
    if places:
        first = [int(np.argmax(frame.place == q)) + 1 for q in places]
        v["one_off_at"] = _problem_days(
            p,
            "one_off",
            first,
            values["one_off_source"],
            values["one_off_lag"],
            frame,
            quality,
        )
        v["one_off_size"] = p("one_off_size", len(places)).tolist()
        single = one_offs(
            frame,
            places,
            [int(np.round(a * frame.observed)) for a in v["one_off_at"]],
            values["one_off_back"],
            v["one_off_size"],
        )
    revisions = Revisions(
        name,
        over,
        move,
        v["revise_keep"],
        frame.observed,
        reports=reports,
        level=None if quality is None else quality.level,
        cleans=cleans,
        single=single,
    )
    revisions.values = v
    return revisions


def _clean_days(
    at: list[float], frame: ReferenceFrame, reports: ArrayLike | None
) -> np.ndarray:
    """Return 1 on each stratum's days of a clean, `(G, T)`.

    A clean is on the same day in every stratum, `at` of the way through
    the observed days, or the stratum's next report day.
    """
    G, T = len(frame.place), len(frame.dates)
    on = np.ones((G, T)) if reports is None else np.asarray(reports)
    out = np.zeros((G, T))
    for a in at:
        day = int(np.round(a * (frame.observed - 1)))
        for g in range(G):
            days = np.flatnonzero(on[g, day : frame.observed] > 0)
            if len(days):
                out[g, day + days[0]] = 1
    return out


REPORTING_SLOTS: Final = (
    "expectation",
    "observation",
    "quality",
    "bursts",
    "revisions",
)
"""The slots `reporting_model` asks its simulator for."""

REPORTING: ModelParts = (
    ModelPartsBuilder()
    .add("reporting_delay", Fixed(reporting_delay_parameters))
    .add("expectation", Fixed(reporting_expectation))
    .add("observation", OBSERVATION)
    .add("quality", Fixed(reporting_quality))
    .add("bursts", BURSTS)
    .add("revisions", Fixed(report_revisions))
    .build(("reporting_delay", *REPORTING_SLOTS))
)
"""The reporting side's parts, each sampling its own parameters from
grid.yaml as pyrenew `DistributionalVariable`s: the grid's `observation`
and `bursts` levels choose theirs; the others are fixed. `reporting_delay` is
the outbreak model's, run first, as it sets the frame's length."""
