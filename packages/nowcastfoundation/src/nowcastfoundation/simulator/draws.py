# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Draw a simulation's design and values from the grid config.

Each setting, name, sampling distribution and share is read from the
grid file (`packages/nowcastfoundation/config/finetune/grid.yaml`).
A design holds the categorical settings and the structure they imply; the
values hold every continuous setting, by layer.
Vectors are lists, and place indices count from 1 as in R, so a design and
its values pass to the joint model and the settings files as they are.

Every draw takes a numpy `Generator`; `generator(seed, *keys)` gives one
keyed by the batch's seed and the simulation's place in it, so one
simulation's draws do not depend on the others'.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml
from scipy import stats

from nowcastrenewal.components.temporal import COMPONENTS, PREFIX, ar_knots

__all__ = [
    "RISING_PATH",
    "WEEK",
    "delay_q99",
    "draw_cell",
    "draw_count",
    "draw_design",
    "draw_setting",
    "draw_share",
    "draw_strata",
    "draw_values",
    "generator",
    "max_delay_for",
    "read_grid",
    "stratum_values",
    "temporal_shares",
    "triangle_cells",
]

Grid = Mapping[str, Any]

WEEK = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
"""The weekdays, in the order of `report_weekdays`."""

RISING_PATH = {
    "controlled": "growth",
    "growth": "growth",
    "decline": "growth",
    "flat": "rise_fall_gradual",
    "rise_fall_sharp": "rise_fall_sharp",
    "rise_fall_gradual": "rise_fall_gradual",
    "fall_rise": "rise_fall_sharp",
    "oscillating": "oscillating",
    "multi_wave": "multi_wave",
}
"""The rising shape an early outbreak not brought under control follows:
its drawn trajectory if it rises or oscillates around R = 1, else that
trajectory's rising counterpart."""


def read_grid(path: str | Path) -> dict[str, Any]:
    """Read a grid config file (YAML).

    As `packages/nowcastfoundation/config/finetune/grid.yaml`.
    """
    grid: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    return grid


def generator(seed: int, *keys: int) -> np.random.Generator:
    """Return a numpy Generator keyed by a seed and integer keys."""
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def draw_cell(grid: Grid, rng: np.random.Generator) -> dict[str, str]:
    """Draw each factor's level from its categorical distribution."""
    out = {}
    for name, levels in grid["factors"].items():
        w = np.asarray(list(levels.values()), dtype=float)
        out[name] = list(levels)[rng.choice(len(w), p=w / w.sum())]
    return out


def draw_setting(
    grid: Grid, name: str, rng: np.random.Generator, n: int | None = None
) -> Any:
    """Draw a setting from its named sampling distribution.

    `lognormal` takes its median and sdlog, `normal` its mean and sd,
    `halfnormal` its scale, `gamma` its mean and sd, `beta` its shapes on
    its support `lower` to `upper`, and `uniform` its range.
    None is truncated.
    One draw (a float) if `n` is `None`, else an array of `n`.
    """
    d = grid["distributions"].get(name)
    if d is None:
        raise KeyError(f"no sampling distribution for {name}")
    size = 1 if n is None else n
    match d["dist"]:
        case "lognormal":
            x = rng.lognormal(np.log(d["median"]), d["sdlog"], size)
        case "normal":
            x = rng.normal(d["mean"], d["sd"], size)
        case "halfnormal":
            x = np.abs(rng.normal(0.0, d["scale"], size))
        case "gamma":
            shape = (d["mean"] / d["sd"]) ** 2
            x = rng.gamma(shape, d["sd"] ** 2 / d["mean"], size)
        case "beta":
            x = d["lower"] + (d["upper"] - d["lower"]) * rng.beta(
                d["a"], d["b"], size
            )
        case "uniform":
            x = rng.uniform(d["lower"], d["upper"], size)
        case other:
            raise ValueError(f"unknown distribution {other}")
    return float(x[0]) if n is None else x


def draw_count(
    grid: Grid, name: str, rng: np.random.Generator, n: int | None = None
) -> Any:
    """Draw a count: its base plus a Poisson with the grid's mean.

    A count with a `size` is its base plus a negative binomial with that
    mean and size, whose variance is mean + mean^2 / size.
    """
    k = grid["counts"].get(name)
    if k is None:
        raise KeyError(f"no count for {name}")
    m = 1 if n is None else n
    if "size" in k:
        size = float(k["size"])
        extra = rng.negative_binomial(size, size / (size + k["mean"]), m)
    else:
        extra = rng.poisson(k["mean"], m)
    x = int(k["base"]) + extra
    return int(x[0]) if n is None else x.astype(int)


def draw_share(
    grid: Grid, name: str, rng: np.random.Generator, n: int | None = None
) -> Any:
    """Draw a Bernoulli choice with the grid's share."""
    p = grid["shares"].get(name)
    if p is None:
        raise KeyError(f"no share for {name}")
    x = rng.random(1 if n is None else n) < p
    return bool(x[0]) if n is None else x


def triangle_cells(strata: int, weeks: int, max_delay: int) -> int:
    """Return a simulation's reporting-triangle cells.

    Strata by longest delay by days, the days being the series, the
    longest delay and a four-week horizon.
    """
    return strata * max_delay * 7 * (weeks + max_delay // 7 + 4)


def draw_strata(
    grid: Grid, cell: Mapping[str, str], rng: np.random.Generator
) -> tuple[int, int]:
    """Draw a system's places and ages from the grid's counts."""
    match cell["strata"]:
        case "single":
            return 1, 1
        case "places":
            even = cell["spread"] != "concentrated"
            name = "places_even" if even else "places_concentrated"
            return draw_count(grid, name, rng), 1
        case "ages":
            return 1, draw_count(grid, "ages", rng)
        case "places_ages":
            places = draw_count(grid, "places_by_ages", rng)
            return places, draw_count(grid, "ages_by_places", rng)
        case other:
            raise ValueError(f"unknown strata {other}")


def draw_design(
    grid: Grid, rng: np.random.Generator, weeks: int | None = None
) -> dict[str, Any]:
    """Draw a simulation's design: its categorical settings and structure.

    Parameters
    ----------
    grid : Mapping
        A grid (`read_grid`).
    rng : numpy.random.Generator
        The simulation's generator.
    weeks : int, optional
        Fix the series length (pilots); drawn if `None`.

    Returns
    -------
    dict
        The factors' levels, `weeks`, `n_places`, `n_ages` and
        `report_weekdays` (`"all"` or weekdays joined by ";").

    Raises
    ------
    RuntimeError
        If no strata draw in 1,000 fits the budget.
    """
    cell = draw_cell(grid, rng)
    if weeks is None:
        weeks = max(
            int(grid["floors"]["weeks"]),
            int(np.round(draw_setting(grid, "weeks", rng))),
        )
    # The strata, drawn again until the whole system fits the simulator's
    # memory and the trainer's block.
    for _ in range(1000):
        n_places, n_ages = draw_strata(grid, cell, rng)
        shortest = min(grid["max_delay_days"])
        cells = triangle_cells(n_places * n_ages, weeks, shortest)
        fits = cells <= grid["max_triangle_cells"]
        if fits:
            break
    else:
        raise RuntimeError("no strata draw fits the budget")
    if cell["strata_link"] == "independent":
        # Each independent stratum is a simulation of its own, so at most
        # `max_independent` strata; concentrated outbreaks keep their many
        # places, of which only the active ones are simulated.
        m = grid["max_independent"]
        if cell["strata"] == "places" and cell["spread"] != "concentrated":
            n_places = min(n_places, m)
        if cell["strata"] == "ages":
            n_ages = min(n_ages, m)
        if cell["strata"] == "places_ages":
            n_places = 2
            n_ages = min(n_ages, m // 2)
    match cell["report_days"]:
        case "daily":
            report = "all"
        case "weekdays":
            report = ";".join(WEEK[:5])
        case "fixed_days":
            k = int(rng.choice([2, 3]))
            report = ";".join(
                WEEK[i] for i in sorted(rng.choice(5, k, replace=False))
            )
        case "weekly":
            report = WEEK[int(rng.integers(7))]
        case other:
            raise ValueError(f"unknown report_days {other}")
    # How each process changes over time (`temporal`), drawn last so the
    # draws above are unchanged.
    for process in PROCESSES:
        cell[DESIGN_KEY[process]] = draw_combination(grid, process, rng)
    if cell["window"] == "endemic":
        # An endemic outbreak always varies smoothly around R = 1, its
        # walk, and has no trend.
        kinds = set(cell["rt_change"].split("+")) - {"static", "trend"}
        cell["rt_change"] = combination(grid, "rt", kinds | {"smooth"})
    return {
        **cell,
        "weeks": weeks,
        "n_places": int(n_places),
        "n_ages": int(n_ages),
        "report_weekdays": report,
    }


PROCESSES: Final = ("rt", "ascertainment", "incubation", "delay")
"""The processes that change over time by the shared menu
(`components.temporal`)."""

DESIGN_KEY: Final = {
    "rt": "rt_change",
    "ascertainment": "ascertainment_change",
    "incubation": "incubation_change",
    "delay": "delay_change",
}
"""Each process's design key: its components joined by `+`, or
`"static"`."""


def _menu(grid: Grid, process: str) -> list[str]:
    """Return a process's components in menu order, shared then own."""
    chance = grid["temporal"][process]["chance"]
    return [k for k in COMPONENTS if k in chance] + [
        k for k in chance if k not in COMPONENTS
    ]


def combination(grid: Grid, process: str, kinds: Any) -> str:
    """Name a set of components in menu order, `"static"` if empty."""
    on = [k for k in _menu(grid, process) if k in set(kinds)]
    return "+".join(on) if on else "static"


def draw_combination(grid: Grid, process: str, rng: np.random.Generator) -> str:
    """Draw a process's components, each on with its chance."""
    chance = grid["temporal"][process]["chance"]
    menu = _menu(grid, process)
    on = rng.random(len(menu)) < np.asarray([chance[k] for k in menu])
    picked = [k for k, o in zip(menu, on, strict=True) if o]
    return combination(grid, process, picked)


def temporal_shares(grid: Grid, process: str) -> dict[str, float]:
    """Return the share of each combination of a process's components.

    Each component is on independently with its chance, so the shares of
    the combinations, `"static"` (none on) included, sum to one.

    Parameters
    ----------
    grid : Mapping
        A grid (`read_grid`).
    process : str
        One of `PROCESSES`.

    Returns
    -------
    dict
        Share by combination (`combination`).
    """
    chance = grid["temporal"][process]["chance"]
    menu = _menu(grid, process)
    out: dict[str, float] = {}
    for mask in range(2 ** len(menu)):
        on = [k for i, k in enumerate(menu) if mask >> i & 1]
        p = float(
            np.prod([chance[k] if k in on else 1 - chance[k] for k in menu])
        )
        out[combination(grid, process, on)] = p
    return out


def stratum_values(
    grid: Grid,
    structure: str,
    n: int,
    name: str,
    rng: np.random.Generator,
    probability: bool = False,
) -> list[float]:
    """Return per-stratum values of setting `name` for `n` strata.

    As `structure` says: shared (one value), pooled (the shared value
    times LogNormal(0, tau), tau half-normal; on the logit scale for a
    `probability`, and on the logit scale of its support for any other
    beta, so it stays within it) or independent (each its own draw).
    """
    match structure:
        case "shared":
            return [draw_setting(grid, name, rng)] * n
        case "pooled":
            shared = draw_setting(grid, name, rng)
            tau = draw_setting(grid, "pool_tau", rng)
            dev = tau * draw_setting(grid, "pool_z", rng, n)
            d = grid["distributions"][name]
            if probability:
                x = stats.logistic.cdf(stats.logistic.ppf(shared) + dev)
            elif d["dist"] == "beta":
                lo, hi = d["lower"], d["upper"]
                z = stats.logistic.ppf((shared - lo) / (hi - lo))
                x = lo + (hi - lo) * stats.logistic.cdf(z + dev)
            else:
                x = shared * np.exp(dev)
            return [float(e) for e in np.atleast_1d(x)]
        case "independent":
            return [float(e) for e in draw_setting(grid, name, rng, n)]
        case other:
            raise ValueError(f"unknown strata structure {other}")


def delay_q99(family: str, v: Mapping[str, Any]) -> float:
    """Return the delay's 99th centile.

    With no parametric delay (`"none"`), the delay is geometric with the
    drawn mean, counted in failures as R's `qgeom`.
    """
    match family:
        case "lognormal":
            sdlog, median = v["delay_sdlog"], v["delay_median"]
            return float(stats.lognorm.ppf(0.99, sdlog, scale=median))
        case "gamma":
            shape = 1 / v["delay_cv"] ** 2
            return float(
                stats.gamma.ppf(0.99, shape, scale=v["delay_mean"] / shape)
            )
        case "exponential":
            return float(stats.expon.ppf(0.99, scale=v["delay_mean"]))
        case "none":
            hazard = 1 / (1 + v["delay_mean"])
            return float(stats.geom.ppf(0.99, hazard) - 1)
        case other:
            raise ValueError(f"unknown delay family {other}")


def max_delay_for(q99: float, options: Sequence[int]) -> int:
    """Return the longest delay in days.

    The first of `options` (the grid's `max_delay_days`) at or above the
    delay's 99th centile, else the last.
    """
    for days in options[:-1]:
        if days >= q99:
            return int(days)
    return int(options[-1])


def _sample(rng: np.random.Generator, x: Sequence[int], k: int) -> list[int]:
    """Draw `k` of `x` without replacement, in the order drawn."""
    return [int(x[i]) for i in rng.choice(len(x), k, replace=False)]


WEEKDAY_PARTS: Final = (
    "weekend_dip",
    "monday_dip",
    "first_day_catch_up",
    "friday_surge",
    "quiet_day",
    "weekdays_high",
)
"""The parts a structured weekday pattern draws from (`weekday_pattern`)."""


def _after(low: Sequence[int]) -> int:
    """Return the first day after a run of low days, round the week."""
    if not low:
        return 0
    ends = [d for d in low if (d + 1) % 7 not in low]
    return (ends[0] + 1) % 7 if ends else 0


def weekday_pattern(grid: Grid, rng: np.random.Generator) -> np.ndarray:
    """Return a structured log weekday profile, Monday to Sunday, unit sd.

    Each of the grid's `weekday_patterns` parts is in with
    `weekday_pattern_part` (at least one), each with its own size from
    `weekday_pattern_size`: a weekend dip (Saturday, Sunday, both, Sunday
    and Monday, or Monday low), a Sunday and Monday dip, a catch-up on
    the first day after the low days read round the week (Monday without
    a dip), a Friday surge, one quiet day, or Monday to Friday above the
    weekend. The sum is centred and scaled to unit sd.

    Raises
    ------
    ValueError
        If the grid names a part not in `WEEKDAY_PARTS`.
    """
    names = list(grid["weekday_patterns"])
    unknown = set(names) - set(WEEKDAY_PARTS)
    if unknown:
        raise ValueError(f"unknown weekday pattern parts {sorted(unknown)}")
    share = float(grid["shares"]["weekday_pattern_part"])
    chosen: list[str] = []
    while not chosen:
        chosen = [n for n in names if rng.random() < share]
    p = np.zeros(7)
    low: list[int] = []
    for name in names:
        if name not in chosen:
            continue
        size = float(draw_setting(grid, "weekday_pattern_size", rng))
        if name == "weekend_dip":
            days = [[5], [6], [5, 6], [6, 0], [0]][int(rng.integers(5))]
            low = sorted(set(low) | set(days))
            p[days] -= size
        elif name == "monday_dip":
            low = sorted(set(low) | {6, 0})
            p[[6, 0]] -= size
        elif name == "first_day_catch_up":
            p[_after(low)] += size
        elif name == "friday_surge":
            p[4] += size
        elif name == "quiet_day":
            p[int(rng.integers(7))] -= size
        else:
            p[:5] += size / 2
            p[5:] -= size / 2
    if p.std() == 0:
        p = rng.standard_normal(7)
    return (p - p.mean()) / p.std()


def draw_values(
    grid: Grid, design: Mapping[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    """Draw the continuous settings of a simulation, by layer.

    Every continuous setting from its sampling distribution in the grid,
    counts as a base plus a Poisson, and choices as Bernoulli draws with
    the grid's shares.

    Parameters
    ----------
    grid : Mapping
        A grid (`read_grid`).
    design : Mapping
        A design (`draw_design`); an `offset` in it fixes the calendar
        weekday the series starts on (the strata of one outbreak share it).
    rng : numpy.random.Generator
        The simulation's generator.

    Returns
    -------
    dict
        The values, under the grid's names: scalars as numbers or
        text, vectors as lists, place indices from 1.
    """

    def ds(name: str, n: int | None = None) -> Any:
        return draw_setting(grid, name, rng, n)

    def dc(name: str, n: int | None = None) -> Any:
        return draw_count(grid, name, rng, n)

    def sh(name: str, n: int | None = None) -> Any:
        return draw_share(grid, name, rng, n)

    def vec(x: Any) -> list[Any]:
        out: list[Any] = np.asarray(x).tolist()
        return out

    floors, rates = grid["floors"], grid["rates"]
    n_p = int(design["n_places"])
    n_s = n_p * int(design["n_ages"])
    early = design["window"] == "early"
    endemic = design["window"] == "endemic"
    weeks = int(design["weeks"])
    offset = design.get("offset")
    v: dict[str, Any] = {
        "weeks": weeks,
        "offset": int(rng.integers(7)) if offset is None else int(offset),
    }

    # Layer 1: infections.
    active = min(n_p, dc("active_places"))
    concentrated = design["spread"] == "concentrated"
    v["quiet"] = 1 - active / n_p if concentrated else ds("quiet")
    v["coupling"] = ds("coupling")
    v["place_rho"] = ds("place_rho")
    v["place_sd"] = ds("place_sd")
    v["place_lags"] = [0, *vec(dc("place_lag_days", n_p - 1))]
    # Places in regions (`regions`): with four or more places, all in one
    # region or in 2 to the grid's most, of uneven sizes (each region a
    # place, the rest shared by a flat Dirichlet draw), as provinces are;
    # with fewer, one region. Under `nested` place R a region shares an R
    # deviation; under the other levels it shares only its total.
    several = n_p >= 4 and design["regions"] == "several"
    k = (
        int(rng.integers(2, min(grid["regions"], n_p // 2) + 1))
        if several
        else 1
    )
    sizes = 1 + rng.multinomial(n_p - k, rng.dirichlet(np.ones(k)))
    region = np.repeat(np.arange(1, k + 1), sizes)[rng.permutation(n_p)]
    v["n_regions"] = k
    v["place_region"] = vec(region)
    v["late_at"] = ds("late_at")
    v["late_days"] = dc("late_days")
    v["mixing_eps"] = ds("mixing_eps")
    v["mixing_order"] = vec(rng.permutation(n_p) + 1)
    v["mixing_x"] = vec(ds("mixing_xy", n_p))
    v["mixing_y"] = vec(ds("mixing_xy", n_p))
    v["mixing_range"] = ds("mixing_range")
    v["mixing_switch"] = "on" if sh("mixing_switch_on") else "off"
    v["mixing_switch_at"] = ds("mixing_switch_at")
    v["mixing_switch_days"] = dc("mixing_switch_days")
    v["import_rate"] = ds("import_rate")
    v["import_at"] = sorted(vec(ds("import_at", dc("import_pulses"))))
    v["import_size"] = ds("import_size")
    v["stratum_sd"] = ds(
        "stratum_sd_concentrated" if concentrated else "stratum_sd_even"
    )
    if early:
        controlled = sh("controlled")
        v["path"] = (
            "controlled" if controlled else RISING_PATH[design["trajectory"]]
        )
    elif endemic:
        # An endemic outbreak walks around R = 1 or oscillates around it.
        oscillating = design["trajectory"] == "oscillating"
        v["path"] = "oscillating" if oscillating else "endemic"
    else:
        v["path"] = design["trajectory"]
    v["gt_mean"] = ds("gt_mean")
    v["gt_cv"] = ds("gt_cv")
    v["amplitude"] = ds("amplitude")
    # A controlled path starts at its own R and settles towards 1.
    v["control_r"] = ds("control_r")
    if v["path"] == "controlled":
        v["amplitude"] = float(np.log(v["control_r"]))
    v["flat"] = ds("flat")
    v["peak"] = ds("peak")
    v["period"] = float(max(floors["period_days"], ds("period")))
    v["phase"] = ds("phase")
    v["waves"] = 2 + int(rng.poisson(rates["extra_waves"]))
    v["wave_scale"] = vec(ds("wave_scale", v["waves"] + 1))
    v["flip_days"] = ds("flip_days")
    # Weeks of the series, the longest delay possible and the horizon.
    span = weeks + max(grid["max_delay_days"]) // 7 + 6
    v["control_days"] = ds("control_days")
    # R's pattern over time (`rt_change`): its trend the slow fall
    # `r_drift`, its smooth variation over the series and the horizon;
    # its steps are the shifts below and it has no periodic term.
    rt = set(str(design["rt_change"]).split("+"))
    v["rt_trend"] = float(np.log(ds("r_drift"))) if "trend" in rt else 0.0
    v["rt_smooth"] = (
        ar_knots(rng, span + 1, ds("rt_smooth_sd"), ds("smooth_days"))
        if "smooth" in rt
        else []
    )
    v["rt_smooth_phase"] = ds("knot_phase")
    v["population"] = vec(
        ds("endemic_population" if endemic else "population", n_p)
    )
    v["seed"] = float(max(floors["seed"], ds("seed")))
    v["level"] = ds("endemic_level" if endemic else "level")
    v["trickle"] = ds("trickle")
    extra = float(grid["temporal"]["extra_steps"])
    n_shifts = 1 + int(rng.poisson(extra)) if "steps" in rt else 0
    v["shift_at"] = vec(ds("shift_at", n_shifts))
    v["shift_size"] = vec(ds("shift_size", n_shifts))
    v["shift_days"] = vec(ds("shift_days", n_shifts))
    v["shift_reactive"] = vec(sh("reactive", n_shifts))
    v["shift_up"] = vec(sh("shift_up", n_shifts))
    per_year = rates["variants_per_year"]
    n_variants = 0 if early else int(rng.poisson(per_year * weeks / 52))
    v["variant_at"] = vec(ds("variant_at", n_variants))
    v["variant_escape"] = vec(ds("escape", n_variants))
    v["variant_r"] = vec(ds("variant_r", n_variants))
    v["variant_days"] = vec(ds("shift_days", n_variants))
    # Places with no cases; the first has cases if every place would not.
    quiet = [int(i) + 1 for i in np.flatnonzero(rng.random(n_p) < v["quiet"])]
    if len(quiet) == n_p:
        quiet = [q for q in quiet if q != 1]
    v["quiet_places"] = quiet
    # Places seeded mid-outbreak: one to three places with cases after the
    # first, which starts at the outset.
    cases = [p for p in range(1, n_p + 1) if p not in quiet]
    later = cases[1:]
    v["late_places"] = (
        _sample(rng, later, min(len(later), dc("late_places"))) if later else []
    )

    # Layer 2: observation.
    obs = design["observation_strata"]
    v["ascertainment"] = stratum_values(
        grid, obs, n_s, "ascertainment", rng, probability=True
    )
    # Infection to reference: a shared mean times a place effect and an
    # age effect (strata are places, then ages), constant over time.
    n_a = int(design["n_ages"])
    v["incubation_cv"] = ds("incubation_cv")
    v["incubation_place_sd"] = ds("incubation_place_sd")
    v["incubation_age_sd"] = ds("incubation_age_sd")
    place = v["incubation_place_sd"] * ds("pool_z", n_p)
    age = v["incubation_age_sd"] * ds("pool_z", n_a)
    v["incubation_mean"] = vec(
        ds("incubation_mean") * np.exp(np.add.outer(place, age).ravel())
    )
    v["sqrt_phi"] = ds("sqrt_phi")
    v["obs_phi_sd"] = ds("obs_phi_sd")
    if design["obs_strata"] == "shared":
        v["obs_sqrt_phi"] = [v["sqrt_phi"]] * n_s
    else:
        z = ds("pool_z", n_s)
        v["obs_sqrt_phi"] = vec(v["sqrt_phi"] * np.exp(v["obs_phi_sd"] * z))
    v["obs_family"] = [design["observation"]] * n_s

    # Layer 3: reporting delays.
    v["delay_median"] = ds("delay_median")
    v["delay_sdlog"] = ds("delay_sdlog")
    v["delay_mean"] = ds("delay_mean")
    v["delay_cv"] = 1 / float(np.sqrt(ds("delay_shape")))
    v["delay_place_sd"] = ds("delay_place_sd")
    v["delay_age_sd"] = ds("delay_age_sd")
    v["hazard_walk_sd"] = ds("hazard_walk_sd")
    v["hazard_sd"] = ds("hazard_sd")
    parametric = design["delay_form"] != "non_parametric"
    family = design["delay_family"] if parametric else "none"
    v["delay_dow_sd"] = ds("delay_dow_sd")
    # The longest delay its 99th centile asks for, else the longest that
    # keeps the triangle within the simulator's memory.
    options = list(grid["max_delay_days"])
    wanted = max_delay_for(delay_q99(family, v), options)
    fit = [
        d
        for d in options
        if d <= wanted
        and triangle_cells(n_s, weeks, d) <= grid["max_triangle_cells"]
    ]
    v["max_delay"] = int(max(fit)) if fit else int(min(options))

    # Layer 4: the reporting system.
    v["reference_dow_sd"] = ds("reference_dow_sd")
    v["dow_sd"] = ds("dow_sd")
    if design["shocks"] == "none":
        places: list[int] = []
    else:
        places = _sample(rng, cases, min(len(cases), dc("shock_places")))
    per_place = dc("shocks_per_place", len(places))
    v["shock_places"] = [
        p for p, k in zip(places, per_place, strict=True) for _ in range(k)
    ]
    n_shocks = len(v["shock_places"])
    v["shock_at"] = vec(ds("shock_at", n_shocks))
    v["shock_weeks"] = vec(dc("shock_weeks", n_shocks))
    v["shock_mult"] = vec(ds("shock_mult", n_shocks))
    rep = design["reporting_strata"]
    # The share of first reports withdrawn (`withdrawals`), by stratum.
    v["withdraw_share"] = stratum_values(grid, rep, n_s, "withdraw_share", rng)
    v["revise_move"] = stratum_values(
        grid, rep, n_s, "revise_move", rng, probability=True
    )
    v["revise_keep"] = stratum_values(grid, rep, n_s, "revise_keep", rng)
    # Weekday effects with a structured pattern in a share of sims, else
    # free (drawn last, so the draws above are unchanged).
    if sh("weekday_pattern"):
        for kind in ("reference", "report"):
            v[f"{kind}_dow_profile"] = vec(weekday_pattern(grid, rng))
        v["weekday_noise"] = float(grid["weekday_noise"])
    # Noise over time on the delay (`delay_jitter`), drawn last so the draws
    # above are unchanged.
    v["delay_jitter_sd"] = ds("delay_jitter_sd")
    # Reporting cut-offs (`report_cap`, `report_stop`), drawn last so the
    # draws above are unchanged.
    v["report_cap_days"] = ds("report_cap_days")
    v["report_stop_at"] = ds("report_stop_at")
    # Noise on the delay's parameters by stratum (`delay_strata_noise`).
    v["delay_strata_sd"] = ds("delay_strata_sd")
    v["delay_strata_jitter_sd"] = ds("delay_strata_jitter_sd")
    # How the delay, ascertainment and the infection-to-reference delay
    # change over time (`temporal`): each one's shared pattern and each
    # stratum's own, and how its strata relate.
    for process in ("delay", "ascertainment", "incubation"):
        v.update(_temporal_values(grid, design, process, n_s, span, rng))
    # The delay by the stratum's expected counts (`delay_counts`): longer
    # when counts are high with `delay_counts_longer`, else shorter; one
    # sign for all strata unless each has its own slope.
    longer = draw_share(grid, "delay_counts_longer", rng, n_s)
    sign = np.where(longer, 1, -1)
    if design.get("delay_counts", "none") in ("none", "shared"):
        sign[:] = sign[0]
    v["delay_counts_sign"] = vec(sign)
    v["delay_counts_slope"] = ds("delay_counts_slope")
    v["delay_counts_sd"] = ds("delay_counts_sd")
    # Over-reporting bursts (`bursts`): a few, usually one, strata with
    # cases, each with one or more short bursts.
    n_a = int(design["n_ages"])
    with_cases = [s + 1 for s in range(n_s) if s // n_a + 1 in cases]
    if design.get("bursts", "none") == "none":
        burst: list[int] = []
    else:
        burst = _sample(
            rng, with_cases, min(len(with_cases), dc("burst_strata"))
        )
    per_stratum = dc("bursts_per_stratum", len(burst))
    v["burst_strata"] = [
        s for s, k in zip(burst, per_stratum, strict=True) for _ in range(k)
    ]
    n_bursts = len(v["burst_strata"])
    v["burst_at"] = vec(ds("burst_at", n_bursts))
    v["burst_days"] = vec(dc("burst_days", n_bursts))
    v["burst_mult"] = vec(ds("burst_mult", n_bursts))
    keep = int(grid["constants"]["burst_keep_max"])
    v["burst_keep"] = vec(np.minimum(dc("burst_keep_days", n_bursts), keep))
    # Ascertainment's link to the stratum's counts (`ascertainment_counts`):
    # lower at peaks with `ascertainment_counts_lower`, a sign per stratum
    # where each has its own slope.
    lower = draw_share(grid, "ascertainment_counts_lower", rng, n_s)
    asc_sign = np.where(lower, -1, 1)
    if design.get("ascertainment_counts", "none") in ("none", "shared"):
        asc_sign[:] = asc_sign[0]
    v["asc_counts_sign"] = [int(e) for e in asc_sign]
    v["asc_counts_slope"] = ds("ascertainment_counts_slope")
    v["asc_counts_sd"] = ds("ascertainment_counts_sd")
    # Drawn last, so the draws above are unchanged: the time scale of the
    # smooth noise by time (`noise_days`), and the segment of observed
    # days over which reports are withdrawn (`withdrawals`), one for all
    # strata unless each reports on its own.
    v["noise_days"] = ds("noise_days")
    n_seg = n_s if rep == "independent" else 1
    for name in ("withdraw_at", "withdraw_span"):
        x = np.atleast_1d(ds(name, n_seg))
        v[name] = vec(np.broadcast_to(x, (n_s,)))
    return v


SCALES: Final = {
    "delay": ("delay_trend", "delay_smooth_sd", "delay_step", "delay_periodic"),
    "ascertainment": (
        "ascertainment_trend",
        "ascertainment_smooth_sd",
        "ascertainment_step",
        "ascertainment_periodic",
    ),
    "incubation": (
        "incubation_trend",
        "incubation_smooth_sd",
        "incubation_step",
        "incubation_periodic",
    ),
}
"""Each process's scales: its trend, smooth sd, step and periodic size."""

RHO: Final = {
    "delay": ("delay_change_rho", "delay_switch_at", "delay_switch_days"),
    "ascertainment": ("asc_rho", "asc_switch_at", "asc_switch_days"),
    "incubation": ("inc_rho", "inc_switch_at", "inc_switch_days"),
}
"""The values naming related strata's shared share and their switch."""


def _pattern(
    grid: Grid,
    process: str,
    kinds: set[str],
    span: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Draw one pattern's values (`components.temporal.SETTINGS`).

    The trend's and steps' sizes have a random sign; the smooth knots
    (over `span` weeks) and the steps are drawn only when on.
    """

    def ds(name: str, n: int | None = None) -> Any:
        return draw_setting(grid, name, rng, n)

    def sign(n: int | None = None) -> Any:
        return np.where(rng.random(n) < 0.5, 1.0, -1.0)

    trend, smooth_sd, step, periodic = SCALES[process]
    v: dict[str, Any] = {"trend": float(sign() * ds(trend))}
    v["smooth"] = (
        ar_knots(rng, span + 1, ds(smooth_sd), ds("smooth_days"))
        if "smooth" in kinds
        else []
    )
    v["smooth_phase"] = ds("knot_phase")
    n = 1 + int(rng.poisson(grid["temporal"]["extra_steps"]))
    on = "steps" in kinds
    v["step_at"] = (
        [float(e) for e in np.atleast_1d(ds("step_at", n))] if on else []
    )
    v["step_size"] = (
        [float(e) for e in sign(n) * np.atleast_1d(ds(step, n))] if on else []
    )
    v["periodic"] = ds(periodic)
    floor = float(grid["floors"]["period_days"])
    v["period"] = float(max(floor, ds("period")))
    v["phase"] = ds("phase")
    if process == "delay":
        v["slow_at"] = ds("slow_at")
        v["slow_weeks"] = int(draw_count(grid, "slow_weeks", rng))
        v["slow_mult"] = ds("slow_mult")
    return v


def _temporal_values(
    grid: Grid,
    design: Mapping[str, Any],
    process: str,
    n_s: int,
    span: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Draw how a process changes over time, shared and by stratum.

    The shared pattern is of the design's components
    (`DESIGN_KEY[process]`). Strata related to it (`*_change_strata`)
    have their own patterns of the same components; independent strata
    draw their own components, each on with its chance. Each stratum's
    values are its own draws from the shared pattern's distributions,
    drawn only for strata that do not share it.
    """
    prefix = PREFIX[process]
    shared = str(design[DESIGN_KEY[process]])
    kinds = set(shared.split("+"))
    out = {
        f"{prefix}{k}": e
        for k, e in _pattern(grid, process, kinds, span, rng).items()
    }
    relation = str(design.get(f"{DESIGN_KEY[process]}_strata", "shared"))
    own_kinds = [
        draw_combination(grid, process, rng)
        if relation == "independent"
        else shared
        for _ in range(n_s)
    ]
    out[f"{prefix}own_change"] = own_kinds
    if relation != "shared" and n_s > 1:
        own = [
            _pattern(grid, process, set(k.split("+")), span, rng)
            for k in own_kinds
        ]
        for k in own[0]:
            out[f"{prefix}own_{k}"] = [o[k] for o in own]
    rho, at, days = RHO[process]
    out[rho] = draw_setting(grid, "delay_change_rho", rng)
    out[at] = draw_setting(grid, "delay_switch_at", rng)
    out[days] = draw_setting(grid, "delay_switch_days", rng)
    return out
