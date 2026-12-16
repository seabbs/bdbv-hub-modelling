# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The latent side's shared parameters, sampled as numpyro sites.

Parameters that several parts of a simulated outbreak read are sampled
once, by a slot of their own run before those parts
(`latent.simulate.LATENT`):

- `generation_time_parameters`: the generation time's mean and CV;
- `strata_parameters`: the strata's spread in size, each place's
  population, and the scale of the outbreak's start (the seed of an
  early outbreak, the level of an established or endemic one);
- `incubation_parameters`: the infection-to-reference delay's mean by
  stratum (a shared mean times place and age effects, pyrenew's
  `HierarchicalNormalPrior`), its CV, and how it changes over time;
- `ascertainment_parameters`: each stratum's ascertainment, shared,
  pooled or independent.

Each samples its settings from grid.yaml's distributions as pyrenew
`DistributionalVariable`s (`components.parameters.Parameters`) and
returns them under the settings' names.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from pyrenew.latent import HierarchicalNormalPrior

from ..components.parameters import Parameters, grid_variable
from ..components.strata import OBSERVATION_STRATA
from ..components.temporal import sample_change

__all__ = [
    "ascertainment_parameters",
    "generation_time_parameters",
    "incubation_parameters",
    "span_weeks",
    "strata_parameters",
]


def span_weeks(grid: Mapping[str, Any], weeks: int) -> int:
    """Return the weeks a smooth pattern's knots cover.

    The series, the longest delay possible and a horizon.
    """
    return int(weeks) + int(max(grid["max_delay_days"])) // 7 + 6


def generation_time_parameters(
    name: str,  # noqa: ARG001 - a block of parameters
    values: Mapping[str, Any],  # noqa: ARG001
    *,
    grid: Mapping[str, Any],
) -> dict[str, Any]:
    """Sample the generation time's mean and CV (`gt_mean`, `gt_cv`)."""
    p = Parameters(grid)
    return {"gt_mean": p("gt_mean"), "gt_cv": p("gt_cv")}


def strata_parameters(
    name: str,  # noqa: ARG001 - a block of parameters
    values: Mapping[str, Any],  # noqa: ARG001
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Sample the strata's sizes and the start's scale.

    `stratum_sd` (concentrated or even spread), each place's
    `population` (larger for an endemic setting), `seed` (at least the
    grid's floor) and `level` (higher for an endemic setting).
    """
    p = Parameters(grid)
    n_p = int(design["n_places"])
    endemic = design["window"] == "endemic"
    concentrated = design["spread"] == "concentrated"
    sd = "stratum_sd_concentrated" if concentrated else "stratum_sd_even"
    pop = "endemic_population" if endemic else "population"
    floor = float(grid["floors"]["seed"])
    return {
        "stratum_sd": p(sd, site="stratum_sd"),
        "population": p(pop, n_p, site="population").tolist(),
        "seed": p.record("seed", max(floor, p("seed", site="seed_raw"))),
        "level": p("endemic_level" if endemic else "level", site="level"),
    }


def incubation_parameters(
    name: str,  # noqa: ARG001 - a block of parameters
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Sample the infection-to-reference delay by stratum.

    A shared mean (`incubation_mean_baseline`) times a place effect and
    an age effect, each pyrenew's `HierarchicalNormalPrior` with sd
    `incubation_place_sd` or `incubation_age_sd` (strata are places, then
    ages): `incubation_mean`, constant over time; its CV
    `incubation_cv`; and its change over time
    (`components.temporal.sample_change`).
    """
    p = Parameters(grid)
    n_p, n_a = int(design["n_places"]), int(design["n_ages"])
    out: dict[str, Any] = {"incubation_cv": p("incubation_cv")}
    place = p.sample(
        HierarchicalNormalPrior(
            "incubation_place_effect",
            grid_variable(grid, "incubation_place_sd"),
        ),
        n_groups=n_p,
    )
    age = p.sample(
        HierarchicalNormalPrior(
            "incubation_age_effect", grid_variable(grid, "incubation_age_sd")
        ),
        n_groups=n_a,
    )
    mean = p("incubation_mean", site="incubation_mean_baseline")
    out["incubation_mean"] = p.record(
        "incubation_mean",
        (mean * np.exp(np.add.outer(place, age).ravel())).tolist(),
    )
    span = span_weeks(grid, int(values["weeks"]))
    out.update(sample_change(p, "incubation", design, values, span))
    return out


def ascertainment_parameters(
    name: str,  # noqa: ARG001 - a block of parameters
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
) -> dict[str, Any]:
    """Sample each stratum's ascertainment.

    Shared, pooled on the logit scale or independent, as the design's
    `observation_strata` level builds it (`components.strata`).
    """
    n_s = int(design["n_places"]) * int(design["n_ages"])
    rv = OBSERVATION_STRATA.build(
        str(design["observation_strata"]),
        "ascertainment",
        values,
        grid=grid,
        setting="ascertainment",
        n=n_s,
        probability=True,
    )
    return {"ascertainment": Parameters(grid).sample(rv).tolist()}
