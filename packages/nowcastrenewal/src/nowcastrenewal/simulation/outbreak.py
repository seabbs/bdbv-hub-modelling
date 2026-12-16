# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A simulated outbreak as one numpyro model.

`outbreak_model` runs a simulation's layers in one model from the shared
components: the generation time and the reporting delay's parameters,
which set the series' length, then the latent infections and expected
reference events (`latent.simulate.simulate_latent`), then the reporting
delay's effects, the report days, the observation noise and the
revisions (`reporting.simulate.reporting_model`). The design and its
design-time structure (`nowcastfoundation.simulator.draws`) enter as
fixed values. Every continuous parameter is a numpyro site sampled by
the part that uses it, a pyrenew `DistributionalVariable` built from
grid.yaml (`components.parameters`), so the model is sampled forward
under one seed and its trace holds every parameter under `param/`. The
latent arrays
run over the frame's days rounded up to a multiple of `BUCKET`, so
simulations of near lengths share compiled shapes; the latent run is
cropped to the frame and is the same as without the padding. The
triangle's count and revision draws are made on flat arrays of a few
sizes (`components.draws.padded_draws`).

`simulate_outbreak` samples it and returns the latent run, with every
value of the simulation (`Latent.settings`), the counts in the simulator's
long format and the values the reporting adds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import jax
import numpy as np
import pandas as pd
from numpyro import handlers

from ..components.draws import padded_draws
from ..components.parameters import parameters_of
from ..components.pmfs import Delay, generation_time_pmf
from ..components.registry import ModelParts
from ..latent.rt import KINDS
from ..latent.simulate import LATENT, Latent, round_up, simulate_latent
from ..reporting.simulate import (
    REPORTING,
    reporting_frame,
    reporting_model,
    tabulate,
)

__all__ = [
    "BUCKET",
    "LAG_BUCKET",
    "MODEL_PARTS",
    "SIMULATOR_VERSION",
    "frame_days",
    "outbreak_model",
    "simulate_outbreak",
]

BUCKET = 56
"""Days the latent and reporting arrays' lengths are rounded up to a
multiple of. Frames are whole weeks (161 to 546 days), so 8 weeks pads a
series by 3.5 weeks on average while one round's 52 frame lengths share 8
shapes."""

LAG_BUCKET = 16
"""Days the generation time and incubation pmfs are padded to a multiple
of. Their lengths run from about 12 to 55 days, so this leaves at most 4
lengths and pads a pmf by at most 15 zero lags."""

SIMULATOR_VERSION = 2
"""The simulator's version: which simulations a seed gives. A change that
changes any seed's simulation raises it (and retires the grid's rounds);
a refactor keeps it, and `test_simulator_reference` checks such a
refactor's output is unchanged."""

MODEL_PARTS: ModelParts = LATENT | REPORTING
"""The outbreak's parts, by slot: the latent side's (`LATENT`) and the
reporting side's (`REPORTING`). Replace a slot to simulate with another
part, `MODEL_PARTS.replace(mixing=...)`."""


def frame_days(weeks: int, max_delay: int) -> int:
    """Return the reporting frame's days: series, longest delay, horizon."""
    return 7 * (int(weeks) + int(max_delay) // 7 + 4)


def outbreak_model(
    strata: pd.DataFrame,
    design: Mapping[str, Any],
    structure: Mapping[str, Any],
    draws: int = 1,
    kinds: Sequence[str] = KINDS,
    incubation_cv: float = 0.5,
    depletion: str = "linear",
    parts: ModelParts | None = None,
    *,
    grid: Mapping[str, Any],
) -> Latent:
    """Run a simulated outbreak's layers as one numpyro model.

    Parameters
    ----------
    strata : pandas.DataFrame
        The strata (`place`, `age`, `.group`), places first then ages.
    design, structure : mapping
        The simulation's design and its design-time structure
        (`draws.draw_structure`).
    draws : int
        Observation draws.
    kinds, incubation_cv, depletion
        As `latent.simulate.simulate_latent`.
    parts : ModelParts, optional
        The outbreak's parts, by slot; `MODEL_PARTS` if None.
    grid : Mapping
        The grid, whose distributions the parts sample their parameters
        from.

    Returns
    -------
    Latent
        The latent run, with the simulation's structure and sampled
        parameters in `settings`; the reporting is in the trace's sites.
    """
    sim = MODEL_PARTS if parts is None else parts
    v: dict[str, Any] = dict(structure)
    v.update(
        sim.component(
            "generation_time", design, "generation_time", v, grid=grid
        )
    )
    gt = generation_time_pmf(
        Delay.from_mean_cv(design["gt_family"], v["gt_mean"], v["gt_cv"])
    )
    v.update(
        sim.component(
            "reporting_delay",
            design,
            "reporting_delay",
            v,
            grid=grid,
            design=design,
        )
    )
    n_days = frame_days(v["weeks"], v["max_delay"])
    latent = simulate_latent(
        n_days - len(gt),
        gt,
        strata,
        design,
        v,
        kinds,
        incubation_cv,
        depletion,
        days=round_up(n_days - len(gt), BUCKET),
        lag_bucket=LAG_BUCKET,
        parts=sim,
        grid=grid,
    )
    frame = reporting_frame(
        latent.settings,
        n_days,
        list(strata["place"]),
        list(strata["age"]),
        days=round_up(n_days, BUCKET),
    )
    with padded_draws(min_ndim=3):
        latent.settings = reporting_model(
            frame,
            design,
            latent.settings,
            latent.onsets,
            draws,
            parts=sim,
            grid=grid,
        )
    return latent


def simulate_outbreak(
    key: int,
    strata: pd.DataFrame,
    design: Mapping[str, Any],
    structure: Mapping[str, Any],
    draws: int = 1,
    kinds: Sequence[str] = KINDS,
    incubation_cv: float = 0.5,
    depletion: str = "linear",
    parts: ModelParts | None = None,
    *,
    grid: Mapping[str, Any],
) -> tuple[Latent, pd.DataFrame, dict[str, Any]]:
    """Sample a simulated outbreak forward (`outbreak_model`).

    Parameters
    ----------
    key : int
        The simulation's seed.
    strata, design, structure, draws, kinds, incubation_cv, depletion
        As `outbreak_model`.
    parts, grid
        As `outbreak_model`.

    Returns
    -------
    tuple
        The latent run, whose `settings` hold the structure and every
        parameter (`components.parameters.parameters_of` and the parts'
        values); the counts (`reporting.simulate.COUNT_COLUMNS`); and the
        values the reporting adds.
    """
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=jax.random.key(int(key))),
    ):
        latent = outbreak_model(
            strata,
            design,
            structure,
            draws,
            kinds,
            incubation_cv,
            depletion,
            parts,
            grid=grid,
        )
    latent.settings = {**parameters_of(tr), **latent.settings}
    counts, added = tabulate(
        tr,
        design,
        latent.settings,
        np.asarray(latent.onsets),
        list(strata["place"]),
        list(strata["age"]),
        draws,
    )
    return latent, counts, added
