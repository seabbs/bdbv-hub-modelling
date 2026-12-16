# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The reporting delay's parameters, sampled as numpyro sites.

`reporting_delay_parameters` is the reporting side's shared block
(`reporting.simulate.REPORTING`): the outbreak model samples it before
the reporting frame exists, as it sets the frame's length. It samples
the delay's parameters from grid.yaml's distributions as pyrenew
`DistributionalVariable`s (`components.parameters.Parameters`) and
records the longest delay the frame holds:

- the parametric delay's `delay_median` and `delay_sdlog` (lognormal),
  `delay_mean` and `delay_cv` (gamma, from `delay_shape`; exponential and
  the geometric delay of a non-parametric one use the mean);
- the delay's spread by place and age (`delay_place_sd`,
  `delay_age_sd`), its non-parametric hazard's walk and noise
  (`hazard_walk_sd`, `hazard_sd`) and its weekday effect
  (`delay_dow_sd`);
- `max_delay`: the first of the grid's `max_delay_days` at or above the
  delay's 99th centile (`delays.max_delay_for`), else the longest that
  keeps the reporting triangle within `max_triangle_cells`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..components.parameters import Parameters
from .delays import delay_q99, max_delay_for, triangle_cells

__all__ = ["reporting_delay_parameters"]


def reporting_delay_parameters(
    name: str,  # noqa: ARG001 - a block of parameters
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Sample the reporting delay's parameters and its longest delay."""
    p = Parameters(grid)
    v: dict[str, Any] = {
        "delay_median": p("delay_median"),
        "delay_sdlog": p("delay_sdlog"),
        "delay_mean": p("delay_mean"),
    }
    v["delay_cv"] = p.record("delay_cv", 1 / float(np.sqrt(p("delay_shape"))))
    for key in (
        "delay_place_sd",
        "delay_age_sd",
        "hazard_walk_sd",
        "hazard_sd",
        "delay_dow_sd",
    ):
        v[key] = p(key)
    parametric = design["delay_form"] != "non_parametric"
    family = str(design["delay_family"]) if parametric else "none"
    n_s = int(design["n_places"]) * int(design["n_ages"])
    weeks = int(values["weeks"])
    options = list(grid["max_delay_days"])
    wanted = max_delay_for(delay_q99(family, v), options)
    fit = [
        d
        for d in options
        if d <= wanted
        and triangle_cells(n_s, weeks, d) <= grid["max_triangle_cells"]
    ]
    v["max_delay"] = p.record(
        "max_delay", int(max(fit)) if fit else int(min(options))
    )
    return v
