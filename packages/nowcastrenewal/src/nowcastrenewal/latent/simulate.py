# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A simulated outbreak's latent side, assembled from the components.

`simulate_latent` builds the outbreak's PyRenew components from a
simulation's design and values (layers 1 and 2 of the grid) and samples
them: strata weights, R by stratum (`rt.PlaceRt`), the start
(`start.InitializeStrata`), mixing (the level the design draws, from
`mixing.MIXING`), imports, the renewal
(`infections.StratifiedInfections`) and the expected reference events
(`components.reference.ReferenceEvents`). It is a numpyro model: run it under
`numpyro.handlers.seed` for a draw, or `numpyro.handlers.substitute` to
replay given draws. `simulate_latent_batch` runs a batch, one key each.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro import handlers
from pyrenew.deterministic import DeterministicPMF, DeterministicVariable
from pyrenew.latent import InfectionInitializationProcess
from pyrenew.math import get_asymptotic_growth_rate

from ..components.parameters import Parameters
from ..components.pmfs import Delay, delay_pmf, generation_time_pmf
from ..components.reference import ReferenceEvents, varying_delayed_events
from ..components.registry import Fixed, ModelParts, ModelPartsBuilder
from ..components.renewal import DEPLETIONS, Shifts, Variants
from ..components.temporal import (
    SmoothKnots,
    own_pattern,
    pattern,
    shared_pattern,
)
from .imports import IMPORTS
from .infections import StratifiedInfections
from .mixing import MIXING
from .parameters import (
    ascertainment_parameters,
    generation_time_parameters,
    incubation_parameters,
    span_weeks,
    strata_parameters,
)
from .rt import KINDS, PlaceRt, RtPath, vector
from .start import InitializeStrata

__all__ = [
    "COLUMNS",
    "LATENT",
    "LATENT_SLOTS",
    "Latent",
    "round_up",
    "simulate_latent",
    "simulate_latent_batch",
]

COLUMNS = ("id", "day", "group", "infections", "onsets", "r", "reff")
"""The batch's long columns; group 0 is the whole outbreak, 1 to S the
strata in order."""


def _vector(values: Mapping[str, Any], name: str) -> np.ndarray:
    return vector(values.get(name))


@dataclass
class Latent:
    """A simulation's latent run.

    Attributes
    ----------
    onsets : numpy.ndarray
        Expected reference events (ascertained), days by strata.
    infections : numpy.ndarray
        Infections, days by strata, the generation time's span first.
    r, reff : numpy.ndarray
        Each stratum's R and effective R, NaN over the generation time's
        span, days by strata.
    path : pandas.DataFrame
        The whole outbreak by `day`: `infections`, `onsets`, and `r` and
        `reff` weighted by each day's infections (by population on days
        with none).
    stratum_population : numpy.ndarray
        Each stratum's population.
    attack : float
        Infections over the population of the strata with cases.
    n_gt : int
        Days in the generation time's span.
    settings : dict
        The simulation's structure and its parameters, as sampled, under
        the settings' names: the latent side's from `simulate_latent`,
        the whole simulation's from `simulation.outbreak.simulate_outbreak`.
    """

    onsets: np.ndarray
    infections: np.ndarray
    r: np.ndarray
    reff: np.ndarray
    path: pd.DataFrame
    stratum_population: np.ndarray
    attack: float
    n_gt: int
    settings: dict[str, Any] = field(default_factory=dict)


def simulate_latent(
    n: int,
    gt: np.ndarray,
    strata: pd.DataFrame,
    design: Mapping[str, Any],
    values: Mapping[str, Any],
    kinds: Sequence[str] = KINDS,
    incubation_cv: float = 0.5,
    depletion: str = "linear",
    days: int | None = None,
    lag_bucket: int = 1,
    parts: ModelParts | None = None,
    *,
    grid: Mapping[str, Any],
) -> Latent:
    """Sample a simulation's latent run (a numpyro model).

    Strata weights are log-normal, quiet places have none, and each
    place's population is split over its ages by their weights. Late
    places, imports and a trickle into every stratum with cases come in
    as imports.

    Parameters
    ----------
    n : int
        Days after the generation time's span.
    gt : numpy.ndarray
        Generation time pmf (`components.pmfs.generation_time_pmf`).
    strata : pandas.DataFrame
        The strata, with `place` (`P01`, ...), `age` (`A1`, ...) and
        `.group` (1-based), in epinowcast's group order.
    design : mapping
        The simulation's design.
    values : mapping
        The simulation's values (layers 1 and 2).
    kinds : sequence of str
        The path kinds an independent place draws from (the grid's
        trajectory levels).
    incubation_cv : float
        The infection-to-reference delay's coefficient of variation when
        `values` has no `incubation_cv` (with a gamma when `design` has no
        `incubation_family`).
    depletion : str
        `"linear"` or `"exponential"` (`components.renewal.DEPLETIONS`).
    days : int, optional
        Days after the generation time's span that the arrays run over,
        at least `n`; `n` if None. Series of near lengths padded to the
        same days share compiled shapes. Timings refer to `n`, the run is
        causal and its days-first draws keep their values, so the run
        cropped to `n` days is the same.
    lag_bucket : int
        The generation time and the incubation pmfs are padded with zeros
        to a multiple of this many days, and the generation time's span
        with days before it that have no infections. The run cropped to
        the span is the same.
    parts : ModelParts, optional
        The parts, by slot (`LATENT_SLOTS`); `LATENT` if None.
    grid : Mapping
        The grid, whose distributions the parts sample their parameters
        from (`components.parameters`).

    Returns
    -------
    Latent
        The run over `n` days.

    Raises
    ------
    ValueError
        If the generation time is longer than the series, `days` is less
        than `n`, an established epidemic is larger than its population,
        or `depletion` is unknown.
    """
    sim = LATENT if parts is None else parts
    sim.require(LATENT_SLOTS)
    if depletion not in DEPLETIONS:
        raise ValueError(f"depletion must be one of {tuple(DEPLETIONS)}")
    if n < 1:
        raise ValueError("the generation time is longer than the series")
    days = n if days is None else int(days)
    if days < n:
        raise ValueError("days must be at least n")
    v = dict(values)
    for slot in ("strata", "incubation", "ascertainment"):
        v.update(sim.component(slot, design, slot, v, grid=grid, design=design))
    n_places, n_ages = int(design["n_places"]), int(design["n_ages"])
    place_ids = [f"P{i:02d}" for i in range(1, n_places + 1)]
    age_ids = [f"A{i}" for i in range(1, n_ages + 1)]
    sd = float(v["stratum_sd"])
    z_place = numpyro.sample(
        "place_weight", dist.Normal(0.0, 1.0).expand([n_places])
    )
    place_weight = np.exp(sd * np.asarray(z_place))
    quiet = _vector(v, "quiet_places").astype(int)
    place_weight[quiet - 1] = 0
    z_age = numpyro.sample("age_weight", dist.Normal(0.0, 1.0).expand([n_ages]))
    age_weight = np.exp(sd / 2 * np.asarray(z_age))
    at_place = np.array([place_ids.index(p) for p in strata["place"]])
    at_age = np.array([age_ids.index(a) for a in strata["age"]])
    weight = place_weight[at_place] * age_weight[at_age]
    active = weight > 0
    rel = weight / weight[active].mean()
    population = (
        _vector(v, "population")[at_place]
        * (age_weight / age_weight.sum())[at_age]
    )
    late_ids = {f"P{int(i):02d}" for i in _vector(v, "late_places")}
    late = np.asarray(
        (design["seeding"] == "mid") & strata["place"].isin(late_ids),
        dtype=bool,
    )
    on = active & ~late
    n_gt = len(gt)
    extra = round_up(n_gt, lag_bucket) - n_gt
    early = design["window"] == "early"
    unit = (v["seed"] if early else v["level"]) * rel
    rt = sim.component(
        "rt", design, "rt", v, grid=grid, design=design, kinds=kinds, horizon=n
    )
    v.update(rt.values)
    path = rt.path
    # An outbreak that starts in the series grows into day 1 at the
    # growth of its R path's first day, so the renewal carries it on.
    growth = (
        float(get_asymptotic_growth_rate(np.exp(path.log_r(1, n)[0]), gt))
        if early
        else 1.0
    )
    start = sim.component(
        "start",
        design,
        "start",
        v,
        unit=np.where(on, unit, 0.0),
        n_init=n_gt + extra,
        early=early,
        active=n_gt,
        growth=growth,
    )
    # An established epidemic ran at its level before the span too: its
    # onsets take that history, about the level over the mean incubation.
    group = strata[".group"].to_numpy().astype(int) - 1
    history = (
        0.0
        if early
        else np.where(on, unit, 0.0) * _vector(v, "incubation_mean")[group]
    )
    if (np.asarray(start()).sum(axis=0) + history > population).any():
        raise ValueError("an established epidemic larger than its population")
    places = sorted(strata["place"].unique())
    place = strata["place"].map(places.index).to_numpy()
    age = strata["age"].to_numpy()
    mixing = sim.component(
        "mixing",
        design,
        "mixing",
        v,
        grid=grid,
        quiet=[int(q) - 1 for q in quiet],
        horizon=n,
    )
    imports = sim.component(
        "imports",
        design,
        "imports",
        v,
        grid=grid,
        spread=gt,
        late=late,
        horizon=n,
    )
    process = sim.component(
        "renewal",
        design,
        "latent",
        v,
        grid=grid,
        gen_int=np.pad(gt, (0, extra)),
        start=start,
        rt=rt,
        population=population,
        place=place,
        age=age,
        mixing=mixing,
        imports=imports,
        unit=unit,
        depletion=DEPLETIONS[depletion],
        horizon=n,
    )
    with handlers.trace() as tr:
        sample = process(n_days_post_init=days)
    infections = np.asarray(sample.all_subpops)
    r = np.asarray(tr["latent::r"]["value"])[:n]
    reff = np.asarray(tr["latent::reff"]["value"])[:n]
    # The drawn infection-to-reference family and CV; a design that does
    # not draw them takes a gamma with `incubation_cv`.
    family = design.get("incubation_family", "gamma")
    cv = float(v.get("incubation_cv", incubation_cv))
    events = sim.component(
        "reference",
        design,
        "reference",
        v,
        family=family,
        cv=cv,
        group=group,
        lag_bucket=lag_bucket,
    )
    # An established or endemic stratum ran at its level before the span
    # too, the span's padding included; an outbreak that starts in it had
    # no infections before.
    before = None if early else np.asarray(start())[-1]
    history = infections.copy()
    if before is not None:
        history[:extra] = before
    onsets = np.array(events(infections=history, before=before))
    # The infection-to-reference delay's log mean by infection day
    # (`incubation_change`); its first day's delay before the series.
    shift = incubation_change(design, v, n, place, at_age)
    if shift is not None:
        first = extra + n_gt
        day = np.clip(np.arange(len(history)) - first, 0, n - 1)
        means = _vector(v, "incubation_mean")[group]
        asc = _vector(v, "ascertainment")[group]
        for j in range(len(group)):
            pmfs = _varying_pmfs(family, means[j] * np.exp(shift[j, day]), cv)
            b = 0.0 if before is None else float(np.asarray(before)[j])
            onsets[:, j] = asc[j] * varying_delayed_events(
                history[:, j], pmfs, before=b
            )
    keep = slice(extra, extra + n_gt + n)
    latent = _latent(
        infections[keep],
        onsets[keep],
        r,
        reff,
        population,
        active,
        n_gt,
    )
    latent.settings = v
    return latent


def rt_change(
    design: Mapping[str, Any], v: Mapping[str, Any], n: int
) -> np.ndarray | None:
    """Return R's pattern on log R over the series' `n` days, or None.

    Its trend and smooth variation (`rt_change`,
    `components.temporal.pattern`); its steps are the renewal's shifts.
    """
    kinds = [
        k
        for k in str(design.get("rt_change", "static")).split("+")
        if k not in ("static", "steps")
    ]
    if not kinds:
        return None
    day = np.arange(n)
    return pattern(tuple(kinds), shared_pattern(v, "rt_"), day, last=n - 1)


def incubation_change(
    design: Mapping[str, Any],
    v: Mapping[str, Any],
    n: int,
    place: np.ndarray,
    age: np.ndarray,
) -> np.ndarray | None:
    """Return the shift on each stratum's log mean incubation by day.

    `(G, n)` for the infection-to-reference delay, or None if fixed.

    The shared menu (`incubation_change`) with the strata sharing it,
    related to it or following their own (`incubation_change_strata`),
    as ascertainment and the reporting delay
    (`reporting.structure.StructuredChange`).
    """
    from ..reporting.effects import ReferenceFrame, change_path
    from ..reporting.structure import StructuredChange

    kinds = tuple(
        k
        for k in str(design.get("incubation_change", "static")).split("+")
        if k != "static"
    )
    relation = str(design.get("incubation_change_strata", "shared"))
    G = len(place)
    if not kinds and (relation == "shared" or G == 1):
        return None
    frame = ReferenceFrame(
        np.arange(n).astype("datetime64[D]"),
        np.asarray(place, dtype=int),
        np.asarray(age, dtype=int) - int(np.min(age)),
    )
    shared = shared_pattern(v, "inc_")
    change = StructuredChange(
        "incubation::change",
        frame,
        shared=lambda sign: change_path(frame, kinds, shared, sign),
        own=[own_pattern(v, "inc_own_", g) for g in range(G)]
        if relation != "shared"
        else [],
        relation=relation,
        rho=float(v["inc_rho"]),
        switch=str(design.get("incubation_change_switch", "none")),
        switch_at=float(v["inc_switch_at"]),
        switch_days=float(v["inc_switch_days"]),
    )
    out = np.asarray(change(sign=1.0), dtype=float)
    return out if np.any(out) else None


def _varying_pmfs(family: str, means: np.ndarray, cv: float) -> np.ndarray:
    """Each day's delay pmf, means rounded to 1% on the log scale."""
    key = np.round(np.log(means) * 100).astype(int)
    cache = {
        k: np.asarray(
            delay_pmf(Delay.from_mean_cv(family, np.exp(k / 100), cv))
        )
        for k in np.unique(key)
    }
    width = max(len(p) for p in cache.values())
    rows = {k: np.pad(p, (0, width - len(p))) for k, p in cache.items()}
    return np.stack([rows[k] for k in key])


def round_up(n: int, bucket: int) -> int:
    """Return `n` rounded up to a multiple of `bucket`.

    Parameters
    ----------
    n : int
        A length.
    bucket : int
        The multiple.

    Returns
    -------
    int
        The padded length.
    """
    return -(-int(n) // bucket) * bucket


def _latent(
    infections: np.ndarray,
    onsets: np.ndarray,
    r: np.ndarray,
    reff: np.ndarray,
    population: np.ndarray,
    active: np.ndarray,
    n_gt: int,
) -> Latent:
    attack = float(infections[:, active].sum() / population[active].sum())
    inf = infections[n_gt:]
    total = inf.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = inf / total
    none = ~np.isfinite(w.sum(axis=1))
    w[none] = population / population.sum()
    pad = np.full(n_gt, np.nan)
    path = pd.DataFrame(
        {
            "day": np.arange(infections.shape[0]),
            "infections": infections.sum(axis=1),
            "onsets": onsets.sum(axis=1),
            "r": np.concatenate([pad, (r * w).sum(axis=1)]),
            "reff": np.concatenate([pad, (reff * w).sum(axis=1)]),
        }
    )
    pad2 = np.full((n_gt, infections.shape[1]), np.nan)
    return Latent(
        onsets=onsets,
        infections=infections,
        r=np.concatenate([pad2, r]),
        reff=np.concatenate([pad2, reff]),
        path=path,
        stratum_population=population,
        attack=attack,
        n_gt=n_gt,
    )


def _long(sim_id: str, latent: Latent) -> pd.DataFrame:
    days, k = latent.onsets.shape
    strata = pd.DataFrame(
        {
            "id": sim_id,
            "day": np.tile(np.arange(days), k),
            "group": np.repeat(np.arange(1, k + 1), days),
            "infections": latent.infections.T.ravel(),
            "onsets": latent.onsets.T.ravel(),
            "r": latent.r.T.ravel(),
            "reff": latent.reff.T.ravel(),
        }
    )
    whole = latent.path.assign(id=sim_id, group=0)
    return pd.concat([whole[list(COLUMNS)], strata], ignore_index=True)


def simulate_latent_batch(
    simulations: Sequence[Mapping[str, Any]],
    kinds: Sequence[str] = KINDS,
    incubation_cv: float = 0.5,
    depletion: str = "linear",
    *,
    grid: Mapping[str, Any],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Run the latent side of a batch of simulations.

    Parameters
    ----------
    simulations : sequence of mapping
        Each with `id`, `key` (an integer, the run's JAX key), `n_days`,
        `design`, `values` (its design-time structure, and any parameters
        to use as given: a `gt_mean` and `gt_cv` there are used, else
        they are sampled) and `strata` (records with `place`, `age` and
        `.group`).
    kinds : sequence of str
        The path kinds an independent place draws from.
    incubation_cv : float
        The infection-to-reference delay's coefficient of variation.
    depletion : str
        `"linear"` or `"exponential"`.
    grid : Mapping
        The grid, whose distributions the parts sample their parameters
        from.

    Returns
    -------
    tuple
        The latent paths, long (`COLUMNS`), and each simulation's `n_gt`,
        generation time pmf `gt`, `stratum_population`, `attack` and
        `error` (None, or why it has no run: any error in one simulation
        is recorded, as the R batch redraws on any error).
    """
    frames: list[pd.DataFrame] = []
    out: dict[str, dict[str, Any]] = {}
    for sim in simulations:
        sim_id = str(sim["id"])
        design, values = sim["design"], sim["values"]

        def run(
            design: Mapping[str, Any] = design,
            values: Mapping[str, Any] = values,
            sim: Mapping[str, Any] = sim,
        ) -> tuple[Latent, np.ndarray]:
            v = dict(values)
            if "gt_mean" not in v:
                v.update(
                    LATENT.component(
                        "generation_time",
                        design,
                        "generation_time",
                        v,
                        grid=grid,
                    )
                )
            gt = generation_time_pmf(
                Delay.from_mean_cv(
                    design["gt_family"], v["gt_mean"], v["gt_cv"]
                )
            )
            latent = simulate_latent(
                int(sim["n_days"]) - len(gt),
                gt,
                pd.DataFrame(sim["strata"]),
                design,
                v,
                kinds,
                incubation_cv,
                depletion,
                grid=grid,
            )
            return latent, gt

        try:
            with jax.enable_x64(True):
                latent, gt = handlers.seed(
                    run, jax.random.key(int(sim["key"]))
                )()
        except Exception as e:
            out[sim_id] = {
                "n_gt": None,
                "gt": None,
                "stratum_population": None,
                "attack": None,
                "error": str(e)
                if type(e) is ValueError
                else f"{type(e).__name__}: {e}",
            }
            continue
        frames.append(_long(sim_id, latent))
        out[sim_id] = {
            "n_gt": latent.n_gt,
            "gt": gt.tolist(),
            "stratum_population": latent.stratum_population.tolist(),
            "attack": latent.attack,
            "error": None,
        }
    long = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=list(COLUMNS))
    )
    return long, out


def start_process(
    name: str,
    values: Mapping[str, Any],  # noqa: ARG001 - it reads none
    *,
    unit: np.ndarray,
    n_init: int,
    early: bool,
    active: int,
    growth: float,
) -> InfectionInitializationProcess:
    """Build the start: each stratum's infections over the span."""
    return InfectionInitializationProcess(
        name,
        DeterministicVariable("start_unit", unit),
        InitializeStrata(n_init, early, active=active, growth=growth),
    )


def place_rt(
    name: str,
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
    kinds: Sequence[str],
    horizon: int,
) -> PlaceRt:
    """Build each stratum's log R, sampling its parameters.

    The R path's shape settings (`amplitude`, or a controlled path's
    `control_r`; `flat`, `peak`, `period` at least the grid's floor,
    `phase`, `wave_scale` for each drawn wave, `flip_days`,
    `control_days`), R's own pattern (`rt_trend` from `r_drift`, the
    smooth knots `rt_smooth` from `components.temporal.SmoothKnots`,
    `rt_smooth_phase`) and the places' deviations (`place_sd`,
    `place_rho`, `coupling`), all pyrenew `DistributionalVariable`s from
    grid.yaml. Every shape's settings are sampled, as an independent
    place draws its own shape.
    """
    p = Parameters(grid)
    v: dict[str, Any] = dict(values)
    raw = p("amplitude", site="amplitude_raw")
    v["control_r"] = p("control_r")
    controlled = v["path"] == "controlled"
    v["amplitude"] = p.record(
        "amplitude", float(np.log(v["control_r"])) if controlled else raw
    )
    v["flat"] = p("flat")
    v["peak"] = p("peak")
    floor = float(grid["floors"]["period_days"])
    v["period"] = p.record(
        "period", float(max(floor, p("period", site="period_raw")))
    )
    v["phase"] = p("phase")
    v["wave_scale"] = p("wave_scale", int(v["waves"]) + 1).tolist()
    v["flip_days"] = p("flip_days")
    v["control_days"] = p("control_days")
    rt = set(str(design["rt_change"]).split("+"))
    v["rt_trend"] = p.record(
        "rt_trend", float(np.log(p("r_drift"))) if "trend" in rt else 0.0
    )
    span = span_weeks(grid, int(v["weeks"]))
    v["rt_smooth"] = (
        p.sample(
            SmoothKnots.from_grid(
                "rt_smooth", v, grid=grid, sd_setting="rt_smooth_sd", n=span + 1
            )
        ).tolist()
        if "smooth" in rt
        else []
    )
    v["rt_smooth_phase"] = p("knot_phase", site="rt_smooth_phase")
    v["place_sd"] = p("place_sd")
    v["place_rho"] = p("place_rho")
    v["coupling"] = p("coupling")
    return PlaceRt(
        name,
        path=RtPath.from_values(v["path"], v),
        relation=design["place_rt"],
        kinds=kinds,
        values=v,
        noise_scale=float(v["gt_mean"]),
        place_sd=float(v["place_sd"]),
        place_rho=float(v["place_rho"]),
        place_region=_vector(v, "place_region").astype(int).tolist(),
        place_lags=_vector(v, "place_lags").astype(int).tolist(),
        change=rt_change(design, v, horizon),
        coupling=float(v["coupling"]),
        horizon=horizon,
    )


def stratified_renewal(
    name: str,
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    gen_int: np.ndarray,
    start: Any,
    rt: Any,
    population: np.ndarray,
    place: np.ndarray,
    age: np.ndarray,
    mixing: Any,
    imports: Any,
    unit: np.ndarray,
    depletion: Any,
    horizon: int,
) -> StratifiedInfections:
    """Build the renewal, sampling its shifts in R and its variants.

    Each shift's place, size and days (`shift_at`, `shift_size`,
    `shift_days`; how many, and whether each reacts or rises, are drawn
    at design time) and each variant's place, escape, R multiplier and
    days (`variant_at`, `escape`, `variant_r`, `variant_days`, as many as
    the drawn `n_variants`), from grid.yaml.
    """
    p = Parameters(grid)
    v: dict[str, Any] = dict(values)
    n_shifts = len(_vector(v, "shift_up"))
    n_variants = int(v.get("n_variants") or 0)
    v["shift_at"] = p("shift_at", n_shifts).tolist()
    v["shift_size"] = p("shift_size", n_shifts).tolist()
    v["shift_days"] = p("shift_days", n_shifts).tolist()
    v["variant_at"] = p("variant_at", n_variants).tolist()
    v["variant_escape"] = p(
        "escape", n_variants, site="variant_escape"
    ).tolist()
    v["variant_r"] = p("variant_r", n_variants).tolist()
    v["variant_days"] = p(
        "shift_days", n_variants, site="variant_days"
    ).tolist()
    return StratifiedInfections(
        name=name,
        gen_int_rv=DeterministicPMF("gt", gen_int),
        start_rv=start,
        log_rt_rv=rt,
        population=population,
        place=place,
        age=age,
        mixing_rv=mixing,
        imports_rv=imports,
        unit=unit,
        shifts=Shifts(
            at=_vector(v, "shift_at") * horizon,
            size=_vector(v, "shift_size"),
            days=_vector(v, "shift_days"),
            reactive=_vector(v, "shift_reactive"),
            up=_vector(v, "shift_up"),
        ),
        variants=Variants(
            at=_vector(v, "variant_at") * horizon,
            escape=_vector(v, "variant_escape"),
            multiplier=_vector(v, "variant_r"),
            days=_vector(v, "variant_days"),
        ),
        depletion=depletion,
    )


def reference_events(
    name: str,
    values: Mapping[str, Any],
    *,
    family: str,
    cv: float,
    group: np.ndarray,
    lag_bucket: int,
) -> ReferenceEvents:
    """Build the expected reference events: incubation and ascertainment.

    Each stratum's infection-to-reference delay has its drawn mean and
    `cv`; the pmfs are padded with zeros to a multiple of `lag_bucket`.
    """
    v = values
    incubation = [
        delay_pmf(Delay.from_mean_cv(family, m, cv))
        for m in _vector(v, "incubation_mean")[group]
    ]
    width = round_up(max(len(p) for p in incubation), lag_bucket)
    return ReferenceEvents(
        name,
        delay_rvs=[
            DeterministicPMF(f"incubation_{j}", np.pad(p, (0, width - len(p))))
            for j, p in enumerate(incubation)
        ],
        ascertainment_rv=DeterministicVariable(
            "ascertainment", _vector(v, "ascertainment")[group]
        ),
    )


LATENT_SLOTS: Final = (
    "strata",
    "incubation",
    "ascertainment",
    "rt",
    "start",
    "mixing",
    "imports",
    "renewal",
    "reference",
)
"""The slots `simulate_latent` asks its simulator for."""

LATENT: ModelParts = (
    ModelPartsBuilder()
    .add("generation_time", Fixed(generation_time_parameters))
    .add("strata", Fixed(strata_parameters))
    .add("incubation", Fixed(incubation_parameters))
    .add("ascertainment", Fixed(ascertainment_parameters))
    .add("rt", Fixed(place_rt))
    .add("start", Fixed(start_process))
    .add("mixing", MIXING)
    .add("imports", IMPORTS)
    .add("renewal", Fixed(stratified_renewal))
    .add("reference", Fixed(reference_events))
    .build(("generation_time", *LATENT_SLOTS))
)
"""The latent side's parts. The shared parameters come first, each a
block of pyrenew `DistributionalVariable`s from grid.yaml
(`latent.parameters`); then the parts, each sampling its own: the
grid's `mixing` and `imports` levels choose theirs, the others are
fixed. `generation_time` is the outbreak model's
(`simulation.outbreak`), which gives `simulate_latent` its pmf."""
