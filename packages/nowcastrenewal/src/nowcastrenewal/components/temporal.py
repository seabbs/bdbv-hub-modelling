# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""One menu of patterns over time for the simulator's processes.

Log R, ascertainment's log odds, the infection-to-reference delay's log
mean and the reporting delay's location each change over time by the
same components, on independently, so a process is fixed (none on) or
any combination of them:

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
from typing import Any

import numpy as np

from .smooth import RADIUS, WALK_DAYS, smooth_path

__all__ = [
    "COMPONENTS",
    "KNOT_DAYS",
    "PREFIX",
    "PROCESSES",
    "SETTINGS",
    "ar_knots",
    "knot_path",
    "own_pattern",
    "pattern",
    "shared_pattern",
]

COMPONENTS = ("trend", "smooth", "steps", "periodic")
"""The menu, in the order a combination is named (`"trend+steps"`)."""

PROCESSES = ("rt", "ascertainment", "incubation", "delay")
"""The processes that draw from the menu."""

PREFIX = {
    "rt": "rt_",
    "ascertainment": "asc_",
    "incubation": "inc_",
    "delay": "delay_",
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
