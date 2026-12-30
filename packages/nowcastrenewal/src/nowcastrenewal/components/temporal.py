# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""One menu of patterns over time for the simulator's processes.

Log R, ascertainment's log odds, the infection-to-reference delay's log
mean, the reporting delay's location and the log chance of a correction
(reporting quality) each change over time by the same components, on
independently, so a process is fixed (none on) or any combination of
them:

- `trend`: linear from 0 on the first day to its size on the last;
- `smooth`: an AR(1) on knots a week apart at a drawn phase
  (`ar_knots`), read linearly between them and through a Gaussian kernel
  of `smooth.WALK_DAYS` days (`knot_path`), so it moves a little every
  day and bends on no fixed weekday;
- `steps`: jumps of drawn sizes on drawn days;
- `periodic`: a sine of drawn amplitude, period and phase.

The scales and chances are each process's (the grid's `temporal`). For
a process with strata, `reporting.structure.StructuredChange` decides
whether they share its pattern, mix it with their own or follow their
own. A pattern's values are named with the process's prefix (`PREFIX`),
and a stratum's own with `{prefix}own_`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import numpyro
from jax import Array
from numpyro import handlers
from pyrenew.deterministic import DeterministicVariable
from pyrenew.latent import AR1
from pyrenew.metaclass import RandomVariable

from .parameters import grid_variable
from .smooth import RADIUS, WALK_DAYS, smooth_path

__all__ = [
    "COMPONENTS",
    "KNOT_BUCKET",
    "KNOT_DAYS",
    "PREFIX",
    "PROCESSES",
    "RHO",
    "SCALES",
    "SETTINGS",
    "SmoothKnots",
    "ar_knots",
    "knot_path",
    "own_pattern",
    "pattern",
    "sample_change",
    "sample_own_patterns",
    "sample_pattern",
    "shared_pattern",
]

COMPONENTS = ("trend", "smooth", "steps", "periodic")
"""The menu, in the order a combination is named (`"trend+steps"`)."""

PROCESSES = ("rt", "ascertainment", "incubation", "delay", "quality")
"""The processes that draw from the menu."""

PREFIX = {
    "rt": "rt_",
    "ascertainment": "asc_",
    "incubation": "inc_",
    "delay": "delay_",
    "quality": "qual_",
}
"""Each process's values' prefix."""

SETTINGS = (
    "trend",
    "smooth",
    "smooth_phase",
    "step_at",
    "step_size",
    "periodic",
    "period",
    "phase",
)
"""A pattern's values: the trend's size, the smooth knots and their
phase in days, each step's place (a share of the days) and size, and the
periodic term's amplitude, period in days and phase."""

KNOT_DAYS = 7
"""Days between the smooth component's knots."""


def ar_knots(
    rng: np.random.Generator, n: int, sd: float, days: float
) -> list[float]:
    r"""Draw `n` knots of a stationary AR(1).

    $x_0 \sim N(0, s^2)$ and $x_k = \phi x_{k-1} + s\sqrt{1 - \phi^2}
    e_k$, with $\phi = e^{-7 / \tau}$ for a time scale of $\tau$ days.

    Parameters
    ----------
    rng : numpy.random.Generator
        The generator.
    n : int
        Knots.
    sd : float
        The stationary sd, $s$.
    days : float
        The time scale, $\tau$.

    Returns
    -------
    list of float
        The knots.
    """
    phi = float(np.exp(-KNOT_DAYS / max(float(days), 1e-9)))
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = sd * e[0]
    inno = sd * np.sqrt(1 - phi**2)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + inno * e[k]
    return [float(a) for a in x]


def knot_path(
    days: Any, knots: Sequence[float] | Any, phase: float = 0.0
) -> np.ndarray:
    """Read knots a week apart on `days` (0 the first), smoothly.

    Knot `k` sits on day `7 k - phase`. Linear between knots, then
    averaged over a kernel of `smooth.WALK_DAYS` days
    (`smooth.smooth_path`) on days set by the knots alone, so a day's
    value does not depend on how many days are asked for; past the last
    knot it holds.

    Parameters
    ----------
    days : array_like
        Days, read linearly between whole days.
    knots : array_like
        The knots' values.
    phase : float
        Days the knots sit before the weeks from day 0, in `[0, 7)`.

    Returns
    -------
    numpy.ndarray
        The path on each day.
    """
    knots = np.atleast_1d(np.asarray(knots, dtype=float))
    last = len(knots) - 1
    reach = int(np.ceil(RADIUS * WALK_DAYS))
    grid = np.arange(KNOT_DAYS * last + 2 * reach + 1)
    x = (grid + float(phase)) / KNOT_DAYS
    w = np.floor(x).astype(int)
    f = x - w
    line = knots[np.minimum(w, last)] * (1 - f)
    line = line + knots[np.minimum(w + 1, last)] * f
    smooth = np.asarray(smooth_path(line), dtype=float)
    return np.asarray(np.interp(np.asarray(days, dtype=float), grid, smooth))


def pattern(
    kinds: Sequence[str],
    v: Mapping[str, Any],
    day: Any,
    last: int | None = None,
) -> np.ndarray:
    """Return a pattern's change by day, the sum of its components.

    Parameters
    ----------
    kinds : sequence of str
        The components on (`COMPONENTS`); `"static"` adds nothing.
    v : mapping
        The pattern's values, unprefixed (`SETTINGS`).
    day : array_like
        Days since the first, `(T,)`.
    last : int, optional
        The last day the trend and the steps' places refer to; the
        largest of `day` if None.

    Returns
    -------
    numpy.ndarray
        `(T,)`, 0 on the first day unless smooth or periodic.

    Raises
    ------
    ValueError
        If a kind is not on the menu.
    """
    day = np.asarray(day, dtype=float)
    end = max(float(day.max() if last is None else last), 1.0)
    x = np.zeros(day.shape)
    for kind in kinds:
        if kind == "static":
            continue
        if kind == "trend":
            x = x + float(v["trend"]) * day / end
        elif kind == "smooth":
            x = x + knot_path(day, v["smooth"], float(v["smooth_phase"]))
        elif kind == "steps":
            for at, size in zip(
                np.atleast_1d(v["step_at"]),
                np.atleast_1d(v["step_size"]),
                strict=True,
            ):
                x = x + float(size) * (day >= float(at) * end)
        elif kind == "periodic":
            x = x + float(v["periodic"]) * np.sin(
                2 * np.pi * day / float(v["period"]) + float(v["phase"])
            )
        else:
            raise ValueError(f"unknown pattern component {kind!r}")
    return x


def _value(x: Any) -> Any:
    if isinstance(x, (list, tuple, np.ndarray)):
        return [float(e) for e in np.asarray(x, dtype=float).ravel()]
    return float(x)


def shared_pattern(
    v: Mapping[str, Any], prefix: str, extra: Sequence[str] = ()
) -> dict[str, Any]:
    """Return a process's shared pattern values, unprefixed.

    Parameters
    ----------
    v : mapping
        The simulation's values.
    prefix : str
        The process's prefix (`PREFIX`).
    extra : sequence of str
        The process's own settings beyond `SETTINGS`.

    Returns
    -------
    dict
        The settings present, unprefixed.
    """
    return {
        k: _value(v[f"{prefix}{k}"])
        for k in (*SETTINGS, *extra)
        if f"{prefix}{k}" in v
    }


def own_pattern(
    v: Mapping[str, Any], prefix: str, g: int, extra: Sequence[str] = ()
) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Return stratum `g`'s own pattern: its kinds and values.

    Parameters
    ----------
    v : mapping
        The values: `{prefix}change`, each stratum's kinds joined by `+`,
        and `{prefix}{setting}` by stratum.
    prefix : str
        The own values' prefix, as `"inc_own_"`.
    g : int
        The stratum, 0-based.
    extra : sequence of str
        The process's own settings beyond `SETTINGS`.

    Returns
    -------
    tuple
        The kinds and the values (`pattern`).
    """
    kinds = tuple(str(v[f"{prefix}change"][g]).split("+"))
    out = {
        k: _value(v[f"{prefix}{k}"][g])
        for k in (*SETTINGS, *extra)
        if f"{prefix}{k}" in v
    }
    return kinds, out


KNOT_BUCKET = 16
"""Knots an AR(1) is sampled over are rounded up to a multiple of this."""


class SmoothKnots(RandomVariable):
    r"""The smooth component's weekly knots: a stationary AR(1) each.

    Extends pyrenew's `AR1`: with a stationary sd $s$ and a time scale
    of $\tau$ days, its coefficient is $\phi = e^{-7 / \tau}$ and its
    innovation sd $s\sqrt{1 - \phi^2}$, so the knots start from and
    stay at sd $s$. With `processes` set, $s$ and $\tau$ are vectors
    and each entry is a process of its own (strata's own patterns).
    The knots and the processes are padded to a few sizes (`KNOT_BUCKET`,
    powers of two), so simulations of near sizes share the AR(1)'s
    compiled scan, and cropped: each AR(1) runs forward and the
    processes are independent, so the knots kept are as without the
    padding. The knots are recorded as `name`; `AR1`'s innovations are
    inner sites (`_/{name}_*`).

    Parameters
    ----------
    name : str
        The knots' name.
    n : int
        Knots, a week apart.
    sd_rv, days_rv : RandomVariable
        The stationary sd and the time scale in days.
    processes : int, optional
        Processes, for vectors of `sd_rv` and `days_rv`; one if None.
    """

    def __init__(
        self,
        name: str,
        n: int,
        sd_rv: RandomVariable,
        days_rv: RandomVariable,
        processes: int | None = None,
    ) -> None:
        super().__init__(name=name)
        self.n = int(n)
        self.sd_rv = sd_rv
        self.days_rv = days_rv
        self.processes = processes

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],
        sd_setting: str,
        n: int,
        processes: int | None = None,
    ) -> SmoothKnots:
        """Build it from the grid settings `sd_setting` and `smooth_days`.

        Their sites are `{name}_sd` and `{name}_days`.
        """
        return cls(
            name,
            n,
            grid_variable(grid, sd_setting, f"{name}_sd", processes),
            grid_variable(grid, "smooth_days", f"{name}_days", processes),
            processes,
        )

    def sample(self, **kwargs: object) -> Array:
        """Return the knots: `(n,)`, or `(processes, n)`."""
        sds = jnp.atleast_1d(jnp.asarray(self.sd_rv(), dtype=float))
        tau = jnp.maximum(jnp.atleast_1d(jnp.asarray(self.days_rv())), 1e-9)
        phi = jnp.exp(-KNOT_DAYS / tau)
        inno = sds * jnp.sqrt(1 - phi**2)
        k = int(sds.shape[0])
        width = 1 << (k - 1).bit_length()
        length = -(-self.n // KNOT_BUCKET) * KNOT_BUCKET
        ar = AR1(
            autoreg_rv=DeterministicVariable(
                f"{self.name}_phi",
                jnp.pad(phi, (0, width - k), constant_values=0.5),
            ),
            innovation_sd_rv=DeterministicVariable(
                f"{self.name}_inno",
                jnp.pad(inno, (0, width - k), constant_values=1.0),
            ),
        )
        with handlers.scope(prefix="_", divider="/"):
            x = ar.sample(
                n_timepoints=length, n_processes=width, name_prefix=self.name
            )
        out = jnp.asarray(x).T[:k, : self.n]
        knots = out if self.processes is not None else out[0]
        numpyro.deterministic(self.name, knots)
        return knots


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
    "quality": (
        "quality_trend",
        "quality_smooth_sd",
        "quality_step",
        "quality_periodic",
    ),
}
"""Each process's scales in the grid: its trend, smooth sd, step and
periodic size."""

RHO: Final = {
    "delay": ("delay_change_rho", "delay_switch_at", "delay_switch_days"),
    "ascertainment": ("asc_rho", "asc_switch_at", "asc_switch_days"),
    "incubation": ("inc_rho", "inc_switch_at", "inc_switch_days"),
    "quality": ("qual_rho", "qual_switch_at", "qual_switch_days"),
}
"""The values naming related strata's shared share and their switch."""


def sample_pattern(
    p: Any,
    process: str,
    kinds: set[str],
    structure: Mapping[str, Any],
    span: int,
    site: str,
) -> dict[str, Any]:
    """Sample one pattern's values (`SETTINGS`) as parameter sites.

    The design-time `structure` (`draws.pattern_structure`) gives the
    trend's and the steps' signs, how many steps there are and, for the
    delay, the slowdown's weeks; the sizes, places and smooth knots (over
    `span` weeks, pyrenew's `AR1`) are sites named from `site`, drawn
    only for the components that are on, as the menu reads them.

    Parameters
    ----------
    p : components.parameters.Parameters
        The sampler.
    process : str
        One of `SCALES`.
    kinds : set of str
        The components on.
    structure : Mapping
        The pattern's design-time draws.
    span : int
        Weeks the smooth knots cover.
    site : str
        The sites' prefix, as `"delay_"`.

    Returns
    -------
    dict
        The pattern's values, unprefixed.
    """
    trend, smooth_sd, step, periodic = SCALES[process]
    sign = float(structure["trend_sign"])
    v: dict[str, Any] = {"trend": sign * p(trend, site=f"{site}trend_size")}
    v["smooth"] = (
        p.sample(
            SmoothKnots.from_grid(
                f"{site}smooth",
                {},
                grid=p.grid,
                sd_setting=smooth_sd,
                n=span + 1,
            )
        ).tolist()
        if "smooth" in kinds
        else []
    )
    v["smooth_phase"] = p("knot_phase", site=f"{site}smooth_phase")
    signs = np.asarray(structure["step_sign"], dtype=float)
    n = len(signs)
    v["step_at"] = [float(e) for e in p("step_at", n, site=f"{site}step_at")]
    v["step_size"] = [
        float(e) for e in signs * p(step, n, site=f"{site}step_size_abs")
    ]
    v["periodic"] = p(periodic, site=f"{site}periodic")
    floor = float(p.grid["floors"]["period_days"])
    v["period"] = float(max(floor, p("period", site=f"{site}period_raw")))
    v["phase"] = p("phase", site=f"{site}phase")
    if process == "delay":
        v["slow_at"] = p("slow_at", site=f"{site}slow_at")
        v["slow_weeks"] = int(structure["slow_weeks"])
        v["slow_mult"] = p("slow_mult", site=f"{site}slow_mult")
    for k in ("trend", "period"):
        p.record(f"{site}{k}", v[k])
    if n:
        p.record(f"{site}step_size", v["step_size"])
    return v


def sample_own_patterns(
    p: Any,
    process: str,
    kinds: Sequence[str],
    structures: Sequence[Mapping[str, Any]],
    span: int,
    prefix: str,
) -> list[dict[str, Any]]:
    """Sample each stratum's own pattern, every setting at once.

    As `sample_pattern` for each stratum, from the same distributions,
    but each setting is one site over the strata (and the steps one site
    over all strata's steps), and the smooth knots of the strata whose
    kinds include `smooth` one pyrenew `AR1` with a process each. The
    sites are under the innovations' scope (`param/_/{prefix}own_*`):
    the settings record each setting's list by stratum.

    Returns
    -------
    list of dict
        Each stratum's values, unprefixed, as `sample_pattern` gives them.
    """
    trend, smooth_sd, step, periodic = SCALES[process]
    n = len(structures)
    site = f"_/{prefix}own_"
    signs = np.asarray([float(st["trend_sign"]) for st in structures])
    trend_size = signs * p(trend, n, site=f"{site}trend_size")
    smooth = [i for i, k in enumerate(kinds) if "smooth" in str(k).split("+")]
    knots: dict[int, list[float]] = {}
    if smooth:
        drawn = p.sample(
            SmoothKnots.from_grid(
                f"{site}smooth",
                {},
                grid=p.grid,
                sd_setting=smooth_sd,
                n=span + 1,
                processes=len(smooth),
            )
        ).tolist()
        knots = dict(zip(smooth, drawn, strict=True))
    smooth_phase = p("knot_phase", n, site=f"{site}smooth_phase")
    counts = [len(st["step_sign"]) for st in structures]
    step_sign = np.concatenate(
        [np.asarray(st["step_sign"], dtype=float) for st in structures]
    )
    m = int(sum(counts))
    at = p("step_at", m, site=f"{site}step_at")
    size = step_sign * p(step, m, site=f"{site}step_size_abs")
    ends = np.cumsum([0, *counts])
    periodic_size = p(periodic, n, site=f"{site}periodic")
    floor = float(p.grid["floors"]["period_days"])
    period = np.maximum(floor, p("period", n, site=f"{site}period_raw"))
    phase = p("phase", n, site=f"{site}phase")
    if process == "delay":
        slow_at = p("slow_at", n, site=f"{site}slow_at")
        slow_mult = p("slow_mult", n, site=f"{site}slow_mult")
    out: list[dict[str, Any]] = []
    for j, st in enumerate(structures):
        lo, hi = int(ends[j]), int(ends[j + 1])
        v: dict[str, Any] = {
            "trend": float(trend_size[j]),
            "smooth": knots.get(j, []),
            "smooth_phase": float(smooth_phase[j]),
            "step_at": [float(e) for e in at[lo:hi]],
            "step_size": [float(e) for e in size[lo:hi]],
            "periodic": float(periodic_size[j]),
            "period": float(period[j]),
            "phase": float(phase[j]),
        }
        if process == "delay":
            v["slow_at"] = float(slow_at[j])
            v["slow_weeks"] = int(st["slow_weeks"])
            v["slow_mult"] = float(slow_mult[j])
        out.append(v)
    return out


def sample_change(
    p: Any,
    process: str,
    design: Mapping[str, Any],
    structure: Mapping[str, Any],
    span: int,
) -> dict[str, Any]:
    """Sample how a process changes over time, shared and by stratum.

    The shared pattern is of the design's components; strata that do not
    share it (`*_change_strata` related or independent) have their own
    patterns of the kinds the design-time structure gives them
    (`{prefix}own_change`). Each stratum's own values are sites under
    the innovations' scope, recorded as lists by stratum
    (`{prefix}own_{setting}`).

    Parameters
    ----------
    p : components.parameters.Parameters
        The sampler.
    process : str
        One of `SCALES`.
    design : Mapping
        The simulation's design.
    structure : Mapping
        Its design-time draws (`draws.draw_structure`).
    span : int
        Weeks the smooth knots cover.

    Returns
    -------
    dict
        The values, prefixed (`PREFIX`), as the simulator reads them.
    """
    prefix = PREFIX[process]
    key = {
        "delay": "delay_change",
        "ascertainment": "ascertainment_change",
        "incubation": "incubation_change",
        "quality": "quality_change",
    }[process]
    kinds = set(str(design[key]).split("+"))
    shared = sample_pattern(
        p, process, kinds, structure[f"{prefix}pattern"], span, prefix
    )
    out = {f"{prefix}{k}": e for k, e in shared.items()}
    own_kinds = list(structure[f"{prefix}own_change"])
    out[f"{prefix}own_change"] = own_kinds
    own_structure = structure.get(f"{prefix}own_pattern") or []
    if own_structure:
        own = sample_own_patterns(
            p, process, own_kinds, own_structure, span, prefix
        )
        for k in own[0]:
            out[f"{prefix}own_{k}"] = p.record(
                f"{prefix}own_{k}", [o[k] for o in own]
            )
    rho, at, days = RHO[process]
    out[rho] = p("delay_change_rho", site=rho)
    out[at] = p("delay_switch_at", site=at)
    out[days] = p("delay_switch_days", site=days)
    return out
