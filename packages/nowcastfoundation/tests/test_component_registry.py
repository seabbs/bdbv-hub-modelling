"""The simulator's parts, by slot and grid level (`components.registry`).

Each level of a registered grid factor has one component, and each
component one level, so a design never draws a level the simulator
cannot build. The simulator's steps take each part from its slot, so a
part is swapped by replacing the slot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
import pytest
from numpyro import handlers

from nowcastfoundation.simulator import batch as sb
from nowcastfoundation.simulator.draws import (
    draw_design,
    draw_structure,
    generator,
    read_grid,
)
from nowcastrenewal.components.parameters import fixed
from nowcastrenewal.components.pmfs import Delay, generation_time_pmf
from nowcastrenewal.components.registry import (
    Fixed,
    ModelParts,
    ModelPartsBuilder,
    Registry,
)
from nowcastrenewal.components.strata import (
    OBSERVATION_STRATA,
    REPORTING_STRATA,
)
from nowcastrenewal.latent import mixing as mx
from nowcastrenewal.latent.imports import IMPORTS
from nowcastrenewal.latent.simulate import (
    LATENT,
    LATENT_SLOTS,
    simulate_latent,
)
from nowcastrenewal.reporting.observation import OBSERVATION
from nowcastrenewal.reporting.simulate import BURSTS, REPORTING_SLOTS
from nowcastrenewal.simulation.outbreak import MODEL_PARTS, frame_days

GRID_FILE = (
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)
GRID = read_grid(GRID_FILE)

REGISTRIES = [
    mx.MIXING,
    IMPORTS,
    BURSTS,
    OBSERVATION_STRATA,
    REPORTING_STRATA,
    OBSERVATION,
]


@pytest.mark.parametrize("registry", REGISTRIES, ids=lambda r: r.factor)
def test_a_registry_has_one_component_per_grid_level(registry) -> None:
    assert set(registry.levels) == set(GRID["factors"][registry.factor])


def test_an_unknown_level_names_the_levels() -> None:
    with pytest.raises(ValueError, match="mixing must be one of"):
        mx.MIXING.build("gravity", "mixing", {}, grid=GRID)


def test_each_mixing_level_builds_its_own_component() -> None:
    # The order and the switch's direction and days are design-time
    # draws; the share, coordinates, range and the switch's place are
    # sampled as sites, here fixed.
    structure = {
        "mixing_order": [3, 1, 2],
        "mixing_switch": "off",
        "mixing_switch_days": 4.0,
    }
    parameters = fixed(
        {
            "mixing_eps": 0.2,
            "mixing_x": [0.0, 1.0, 3.0],
            "mixing_y": [0.0, 0.0, 0.0],
            "mixing_range": 2.0,
            "mixing_switch_at": 0.5,
        }
    )
    with handlers.seed(rng_seed=0), parameters:
        built = {
            level: mx.MIXING.build(
                level, "mixing", structure, grid=GRID, quiet=[1], horizon=20
            )
            for level in mx.MIXING.levels
        }
    assert {k: type(v) for k, v in built.items()} == {
        "none": mx.NoMixing,
        "symmetric": mx.SymmetricMixing,
        "asymmetric": mx.AsymmetricMixing,
        "distance": mx.DistanceMixing,
        "time_varying": mx.TimeVaryingMixing,
    }
    assert all(m.quiet == [1] and m.horizon == 20 for m in built.values())
    # The drawn order counts places from 1, the component from 0.
    assert built["asymmetric"].order == [2, 0, 1]
    np.testing.assert_array_equal(built["distance"].xy[:, 0], [0.0, 1.0, 3.0])
    assert built["time_varying"].switch == "off"
    assert built["time_varying"].switch_at == 0.5
    np.testing.assert_allclose(built["symmetric"].shares(3), 0.2)
    np.testing.assert_allclose(built["none"].shares(3), 0.0)


def test_the_simulator_fills_every_slot_its_steps_ask_for() -> None:
    # The steps' slots, and the outbreak model's two shared blocks that
    # set the series' length.
    shared = {"generation_time", "reporting_delay"}
    assert set(MODEL_PARTS.slots) == {*LATENT_SLOTS, *REPORTING_SLOTS, *shared}
    MODEL_PARTS.require(LATENT_SLOTS)
    MODEL_PARTS.require(REPORTING_SLOTS)


def test_the_builder_refuses_a_slot_twice_and_a_missing_slot() -> None:
    builder = ModelPartsBuilder().add("mixing", mx.MIXING)
    with pytest.raises(ValueError, match="already filled"):
        builder.add("mixing", Fixed(mx.NoMixing.from_grid))
    with pytest.raises(ValueError, match="'imports'"):
        builder.build(required=("mixing", "imports"))
    with pytest.raises(KeyError, match="no 'imports' slot"):
        builder.build().component("imports", {}, "imports", {})


def test_slots_replace_and_join() -> None:
    none = Fixed(mx.NoMixing.from_grid)
    swapped = LATENT.replace(mixing=none)
    assert swapped.slots["mixing"] is none
    assert LATENT.slots["mixing"] is mx.MIXING
    assert set((LATENT | ModelParts({"extra": none})).slots) == {
        *LATENT.slots,
        "extra",
    }
    with pytest.raises(ValueError, match="mixing"):
        LATENT | swapped


def test_a_registry_default_fills_a_design_without_the_factor() -> None:
    # Designs that predate a factor take its default level.
    assert MODEL_PARTS.component("bursts", {}, "bursts", {}, frame=None) is None
    strict = Registry("mixing", mx.MIXING.builders)
    with pytest.raises(KeyError):
        strict.choose({})


def test_the_latent_step_needs_its_slots() -> None:
    with pytest.raises(ValueError, match="slots"):
        simulate_latent(
            10,
            np.ones(3) / 3,
            pd.DataFrame(),
            {},
            {},
            parts=ModelParts({}),
            grid=GRID,
        )


def _mixing_sim() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], int]:
    """A grid simulation of a few places that mix symmetrically."""
    grid = read_grid(GRID_FILE)
    for i in range(500):
        design = draw_design(grid, generator(77, i, 1), weeks=8)
        n_s = int(design["n_places"]) * int(design["n_ages"])
        two = int(design["n_places"]) >= 2
        if design["mixing"] != "symmetric" or not two or n_s > 6:
            continue
        values = {
            **draw_structure(grid, design, generator(77, i, 2)),
            "gt_mean": 7.0,
            "gt_cv": 0.6,
            "quiet_places": [],
        }
        strata = pd.DataFrame(sb._strata(design))
        return strata, design, values, frame_days(values["weeks"], 28)
    raise RuntimeError("no such simulation")


def test_a_replaced_slot_is_the_part_the_run_uses() -> None:
    # The run builds mixing from the slot it is given: a spy in the
    # slot is called once, and with no mixing the infections differ.
    strata, design, values, n_days = _mixing_sim()
    gt = generation_time_pmf(
        Delay.from_mean_cv(
            design["gt_family"], values["gt_mean"], values["gt_cv"]
        )
    )
    calls: list[dict[str, Any]] = []

    def spy(name: str, v: dict[str, Any], **context: Any) -> mx.NoMixing:
        calls.append(context)
        return mx.NoMixing.from_grid(name, v, **context)

    def run(simulator: ModelParts) -> Any:
        # Half the force moves between places where they mix.
        with jax.enable_x64(True), fixed({"mixing_eps": 0.5}):
            return handlers.seed(simulate_latent, jax.random.key(3))(
                n_days - len(gt),
                gt,
                strata,
                design,
                values,
                kinds=tuple(GRID["factors"]["trajectory"]),
                parts=simulator,
                grid=GRID,
            )

    mixed = run(LATENT)
    alone = run(LATENT.replace(mixing=Fixed(spy)))
    assert len(calls) == 1
    assert set(calls[0]) == {"grid", "quiet", "horizon"}
    assert not np.allclose(mixed.infections, alone.infections)


def test_each_imports_level_builds_its_own_component() -> None:
    values = {"import_pulses": 2, "late_days": 3}
    gt = np.array([0.5, 0.3, 0.2])
    with handlers.seed(rng_seed=0):
        built = {
            level: IMPORTS.build(
                level, "imports", values, grid=GRID, spread=gt, horizon=20
            )
            for level in IMPORTS.levels
        }
    assert {k: type(v).__name__ for k, v in built.items()} == {
        "none": "NoImports",
        "constant": "ConstantImports",
        "pulses": "PulseImports",
    }
    # Every level has the late days and a trickle; pulses their places,
    # sorted, as many as were drawn.
    assert all(m.late_days == 3 and m.trickle > 0 for m in built.values())
    assert built["constant"].rate > 0
    at = built["pulses"].pulse_at
    assert len(at) == 2
    assert np.all(np.diff(at) >= 0)


def test_each_observation_level_builds_its_own_component() -> None:
    # Poisson has no dispersion to sample; NB1 samples and scales its own.
    design = {
        "n_places": 2,
        "n_ages": 1,
        "obs_strata": "shared",
        "delay_form": "parametric",
        "delay_family": "lognormal",
    }
    values = {"delay_median": 3.0, "delay_sdlog": 0.7}
    with handlers.seed(rng_seed=0):
        built = {
            level: OBSERVATION.build(
                level,
                "reports",
                values,
                grid=GRID,
                design=design,
                onsets=np.full((10, 2), 5.0),
                max_delay=7,
            )
            for level in OBSERVATION.levels
        }
    assert {k: type(v).__name__ for k, v in built.items()} == {
        "negbin1d": "NegBin1Reports",
        "poisson": "PoissonReports",
    }
    poisson, nb1 = built["poisson"].values, built["negbin1d"].values  # noqa: PD011
    assert poisson == {}
    assert set(nb1) == {"sqrt_phi", "obs_sqrt_phi"}
