# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The reporting delay's pmf from a simulation's values.

The parametric delays are the shared double interval censored pmfs
(`components.pmfs`), as the simulator's pinned epinowcast discretises
them. With no parametric delay (`"none"`) the hazard is constant, a
geometric delay already on whole days.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import jax
import numpy as np
from scipy import stats

from ..components.pmfs import Delay, censored_pmf

__all__ = [
    "FAMILIES",
    "delay_family",
    "delay_q99",
    "max_delay_for",
    "report_delay_pmf",
    "triangle_cells",
]

FAMILIES = ("exponential", "lognormal", "gamma")
"""The simulator grid's parametric reporting delays (`Delay.from_values`)."""


def report_delay_pmf(
    family: str, values: Mapping[str, Any], max_delay: int
) -> np.ndarray:
    r"""Return the reporting delay's pmf on 0, ..., max_delay - 1.

    Parameters
    ----------
    family : str
        One of `FAMILIES` (double censored, truncated at `max_delay`) or
        `"none"`, a geometric delay with hazard $1 / (1 + \text{delay\_mean})$
        truncated at `max_delay` and renormalised.
    values : mapping
        The values (`Delay.from_values`).
    max_delay : int
        Delays in the window.

    Returns
    -------
    numpy.ndarray
        The pmf, summing to 1.

    Raises
    ------
    ValueError
        If `family` is unknown.
    """
    if family == "none":
        hazard = 1 / (1 + values["delay_mean"])
        pmf = hazard * (1 - hazard) ** np.arange(max_delay)
        return np.asarray(pmf / pmf.sum(), dtype=float)
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    with jax.enable_x64(True):
        delay = Delay.from_values(family, values)
        return np.asarray(censored_pmf(delay, max_delay), dtype=float)


def triangle_cells(strata: int, weeks: int, max_delay: int) -> int:
    """Return a simulation's reporting-triangle cells.

    Strata by longest delay by days, the days being the series, the
    longest delay and a four-week horizon.
    """
    return strata * max_delay * 7 * (weeks + max_delay // 7 + 4)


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


def delay_family(design: Mapping[str, Any]) -> str:
    """Return the design's parametric delay family, or `"none"`.

    A non-parametric delay (`delay_form`) has no parametric family.
    """
    parametric = design["delay_form"] != "non_parametric"
    return str(design["delay_family"]) if parametric else "none"
