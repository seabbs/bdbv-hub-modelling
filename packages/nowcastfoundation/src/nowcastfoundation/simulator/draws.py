# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Draw a simulation's design and structure from the grid config.

Each setting, name, sampling distribution and share is read from the
grid file (`packages/nowcastfoundation/config/finetune/grid.yaml`).
A design holds the categorical settings and the structure they imply;
the structure (`draw_structure`) every other discrete draw, all made with
numpy before the model runs. Every continuous setting is a parameter of
the model instead, sampled as a numpyro site by the component that uses
it (`nowcastrenewal.components.parameters`).
Vectors are lists, and place indices count from 1 as in R, so a design and
its structure pass to the joint model and the settings files as they are.

Every draw takes a numpy `Generator`; `generator(seed, *keys)` gives one
keyed by the batch's seed and the simulation's place in it, so one
simulation's draws do not depend on the others'.
These design-time draws use numpy rather than JAX's keys, as the model's
parameters do, because they set the array shapes and which components run
_before_ JAX compiles the model. Both are keyed from the batch's seed, so
a simulation is reproduced by its seed alone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import yaml

from nowcastrenewal.components.temporal import COMPONENTS, PREFIX
from nowcastrenewal.reporting.delays import (
    delay_q99,
    max_delay_for,
    triangle_cells,
)
from nowcastrenewal.reporting.effects import WEEKDAY_PARTS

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
    "draw_structure",
    "generator",
    "max_delay_for",
    "pattern_structure",
    "read_grid",
    "temporal_shares",
    "triangle_cells",
    "weekday_parts",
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


PROCESSES: Final = ("rt", "ascertainment", "incubation", "delay", "quality")
"""The processes that change over time by the shared menu
(`components.temporal`)."""

DESIGN_KEY: Final = {
    "rt": "rt_change",
    "ascertainment": "ascertainment_change",
    "incubation": "incubation_change",
    "delay": "delay_change",
    "quality": "quality_change",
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


def _sample(rng: np.random.Generator, x: Sequence[int], k: int) -> list[int]:
    """Draw `k` of `x` without replacement, in the order drawn."""
    return [int(x[i]) for i in rng.choice(len(x), k, replace=False)]


SAME_REGION: Final = 3.0
"""How many times as likely a problem spreads to a place of its region."""


def _followers(
    grid: Grid,
    places: Sequence[int],
    cases: Sequence[int],
    region: Sequence[int],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Draw where problems spread: each one's source and its place.

    The first problem of each place spreads to one or more other places
    with cases, those of its region `SAME_REGION` times as likely.
    """
    out = []
    for place in dict.fromkeys(places):
        others = [p for p in cases if p != place]
        if not others:
            continue
        w = np.array(
            [
                SAME_REGION if region[p - 1] == region[place - 1] else 1.0
                for p in others
            ]
        )
        k = min(len(others), draw_count(grid, "spread_places", rng))
        to = rng.choice(len(others), k, replace=False, p=w / w.sum())
        out += [(list(places).index(place), int(others[i])) for i in to]
    return out


def weekday_parts(grid: Grid, rng: np.random.Generator) -> list[dict[str, Any]]:
    """Draw a structured weekday pattern's parts and their days.

    Each of the grid's `weekday_patterns` parts is in with
    `weekday_pattern_part` (at least one): a weekend dip (Saturday,
    Sunday, both, Sunday and Monday, or Monday low), a Sunday and Monday
    dip, a catch-up on the first day after the low days, a Friday surge,
    one quiet day, or Monday to Friday above the weekend. Their sizes are
    the model's (`reporting.effects.weekday_profile`).

    Returns
    -------
    list of dict
        Each part in the grid's order: its `part` and, for a weekend dip
        or a quiet day, the `days` drawn (0 Monday).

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
    out: list[dict[str, Any]] = []
    for name in names:
        if name not in chosen:
            continue
        part: dict[str, Any] = {"part": name}
        if name == "weekend_dip":
            part["days"] = [[5], [6], [5, 6], [6, 0], [0]][int(rng.integers(5))]
        elif name == "quiet_day":
            part["days"] = [int(rng.integers(7))]
        out.append(part)
    return out


def pattern_structure(
    grid: Grid, process: str, kinds: set[str], rng: np.random.Generator
) -> dict[str, Any]:
    """Draw one pattern's design-time structure.

    The trend's sign, each step's sign (one plus a Poisson of the grid's
    `extra_steps` of them, when steps are on) and, for the delay, a
    slowdown's weeks; the sizes and places are the model's
    (`components.temporal.sample_pattern`).
    """
    sign = 1.0 if rng.random() < 0.5 else -1.0
    n = 1 + int(rng.poisson(grid["temporal"]["extra_steps"]))
    signs = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    out: dict[str, Any] = {
        "trend_sign": sign,
        "step_sign": [float(e) for e in signs] if "steps" in kinds else [],
    }
    if process == "delay":
        out["slow_weeks"] = int(draw_count(grid, "slow_weeks", rng))
    return out


def _change_structure(
    grid: Grid,
    design: Mapping[str, Any],
    process: str,
    n_s: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Draw how a process changes over time, by its structure.

    The shared pattern's structure; each stratum's kinds (its own draw of
    components when strata are independent, else the shared kinds) and,
    when strata do not share the pattern, each one's own structure.
    """
    prefix = PREFIX[process]
    shared = str(design[DESIGN_KEY[process]])
    kinds = set(shared.split("+"))
    out: dict[str, Any] = {
        f"{prefix}pattern": pattern_structure(grid, process, kinds, rng)
    }
    relation = str(design.get(f"{DESIGN_KEY[process]}_strata", "shared"))
    own_kinds = [
        draw_combination(grid, process, rng)
        if relation == "independent"
        else shared
        for _ in range(n_s)
    ]
    out[f"{prefix}own_change"] = own_kinds
    out[f"{prefix}own_pattern"] = (
        [
            pattern_structure(grid, process, set(k.split("+")), rng)
            for k in own_kinds
        ]
        if relation != "shared" and n_s > 1
        else []
    )
    return out


def draw_structure(
    grid: Grid, design: Mapping[str, Any], rng: np.random.Generator
) -> dict[str, Any]:
    """Draw a simulation's design-time structure: every discrete draw.

    Everything that sets the structure of a simulation is drawn here,
    with numpy, before the model runs: counts, Bernoulli choices, signs,
    permutations, which places or strata are picked, the regions, the
    weekday parts and the R path's kind. So are the two continuous draws
    that exist only to draw some of those: the share of quiet places and
    the regions' sizes. Every other continuous setting is a parameter of
    the model, a numpyro site sampled by the component that uses it
    (`nowcastrenewal.components.parameters`).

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
        The structure, under the settings' names: scalars as numbers or
        text, vectors as lists, place and stratum indices from 1.
    """

    def dc(name: str, n: int | None = None) -> Any:
        return draw_count(grid, name, rng, n)

    def sh(name: str, n: int | None = None) -> Any:
        return draw_share(grid, name, rng, n)

    def vec(x: Any) -> list[Any]:
        out: list[Any] = np.asarray(x).tolist()
        return out

    rates = grid["rates"]
    n_p = int(design["n_places"])
    n_a = int(design["n_ages"])
    n_s = n_p * n_a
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
    v["quiet"] = (
        1 - active / n_p if concentrated else draw_setting(grid, "quiet", rng)
    )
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
    v["late_days"] = dc("late_days")
    v["mixing_order"] = vec(rng.permutation(n_p) + 1)
    v["mixing_switch"] = "on" if sh("mixing_switch_on") else "off"
    v["mixing_switch_days"] = dc("mixing_switch_days")
    v["import_pulses"] = dc("import_pulses")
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
    v["waves"] = 2 + int(rng.poisson(rates["extra_waves"]))
    # R's steps are its shifts: one plus a Poisson of them when on, each
    # reacting to effective R or not, and if not, up or down.
    rt = set(str(design["rt_change"]).split("+"))
    extra = float(grid["temporal"]["extra_steps"])
    n_shifts = 1 + int(rng.poisson(extra)) if "steps" in rt else 0
    v["shift_reactive"] = vec(sh("reactive", n_shifts))
    v["shift_up"] = vec(sh("shift_up", n_shifts))
    per_year = rates["variants_per_year"]
    v["n_variants"] = 0 if early else int(rng.poisson(per_year * weeks / 52))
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
    v["obs_family"] = [design["observation"]] * n_s
    # Layer 4: the reporting system.
    if design["shocks"] == "none":
        places: list[int] = []
    else:
        places = _sample(rng, cases, min(len(cases), dc("shock_places")))
    per_place = dc("shocks_per_place", len(places))
    v["shock_places"] = [
        p for p, k in zip(places, per_place, strict=True) for _ in range(k)
    ]
    v["shock_weeks"] = vec(dc("shock_weeks", len(v["shock_places"])))
    # Weekday effects with a structured pattern in a share of sims, else
    # free: the parts and their days (their sizes are the model's).
    if sh("weekday_pattern"):
        for kind in ("reference", "report"):
            v[f"{kind}_dow_parts"] = weekday_parts(grid, rng)
        v["weekday_noise"] = float(grid["weekday_noise"])
    # How the delay, ascertainment and the infection-to-reference delay
    # change over time (`temporal`): each one's structure.
    for process in ("delay", "ascertainment", "incubation"):
        v.update(_change_structure(grid, design, process, n_s, rng))
    # The delay by the stratum's expected counts (`delay_counts`): longer
    # when counts are high with `delay_counts_longer`, else shorter; one
    # sign for all strata unless each has its own slope.
    longer = draw_share(grid, "delay_counts_longer", rng, n_s)
    sign = np.where(longer, 1, -1)
    if design.get("delay_counts", "none") in ("none", "shared"):
        sign[:] = sign[0]
    v["delay_counts_sign"] = vec(sign)
    # Over-reporting bursts (`bursts`): a few, usually one, strata with
    # cases, each with one or more short bursts.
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
    v["burst_days"] = vec(dc("burst_days", n_bursts))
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
    # How the chance of a correction changes over time (`temporal`,
    # quality) and how many releases clean the data
    # (`correction_release`), last so the draws above are unchanged.
    v.update(_change_structure(grid, design, "quality", n_s, rng))
    cleans = design.get("correction_release", "own") == "cleans"
    v["n_cleans"] = int(dc("cleans")) if cleans else 0
    # One-off corrections (`one_offs`): a few, usually one, places with
    # cases, each with one or more.
    hit: list[int] = []
    if design.get("one_offs", "none") == "yes":
        hit = _sample(rng, cases, min(len(cases), dc("one_off_places")))
    per_place = dc("one_offs_per_place", len(hit))
    v["one_off_places"] = [
        p for p, k in zip(hit, per_place, strict=True) for _ in range(k)
    ]
    # Problems that spread (`problem_spread`): bursts and one-offs that
    # follow another in a linked place, in the same stratum by age.
    spread = design.get("problem_spread", "none") == "linked"
    region = v["place_region"]

    def spread_to(at: list[int]) -> tuple[list[int], list[int]]:
        found = _followers(grid, at, cases, region, rng) if spread else []
        return [s for s, _ in found], [p for _, p in found]

    first = [(s - 1) // n_a + 1 for s in v["burst_strata"]]
    source, to = spread_to(first)
    v["burst_strata"] += [
        (p - 1) * n_a + (v["burst_strata"][s] - 1) % n_a + 1
        for s, p in zip(source, to, strict=True)
    ]
    v["burst_days"] += vec(dc("burst_days", len(to)))
    v["burst_keep"] += vec(np.minimum(dc("burst_keep_days", len(to)), keep))
    v["burst_source"] = [-1] * n_bursts + source
    v["burst_lag"] = [0] * n_bursts + vec(dc("spread_days", len(to)))
    n_own = len(v["one_off_places"])
    source, to = spread_to(v["one_off_places"])
    v["one_off_places"] += to
    v["one_off_source"] = [-1] * n_own + source
    v["one_off_lag"] = [0] * n_own + vec(dc("spread_days", len(to)))
    v["one_off_back"] = vec(dc("one_off_back", n_own + len(to)))
    return v
