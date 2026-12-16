"""The smooth component's weekly knots (`components.temporal.SmoothKnots`).

Each is a stationary AR(1), pyrenew's `AR1`, with coefficient
exp(-7 / days) and stationary sd `sd`; one process, or one per stratum.
Padding to bucketed sizes keeps the knots as without it.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
from numpyro import handlers
from pyrenew.deterministic import DeterministicVariable

from nowcastfoundation.simulator.draws import read_grid
from nowcastrenewal.components.parameters import Parameters, parameters_of
from nowcastrenewal.components.temporal import SmoothKnots

GRID = read_grid(
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)


def knots(n: int, sd, days, seed: int, processes=None) -> np.ndarray:
    """Sample knots with fixed sd and days."""
    rv = SmoothKnots(
        "k",
        n,
        DeterministicVariable("k_sd", np.asarray(sd, dtype=float)),
        DeterministicVariable("k_days", np.asarray(days, dtype=float)),
        processes,
    )
    with jax.enable_x64(True), handlers.seed(rng_seed=seed):
        return np.asarray(rv())


def test_one_process_is_stationary_with_the_given_sd_and_coefficient() -> None:
    xs = np.array([knots(120, 0.3, 28.0, s) for s in range(300)])
    assert xs.shape == (300, 120)
    np.testing.assert_allclose(xs.std(), 0.3, rtol=0.05)
    lag1 = np.corrcoef(xs[:, :-1].ravel(), xs[:, 1:].ravel())[0, 1]
    np.testing.assert_allclose(lag1, np.exp(-7 / 28), atol=0.02)


def test_each_process_has_its_own_sd_and_coefficient() -> None:
    sd, days = [0.1, 0.3, 0.5], [10.0, 28.0, 60.0]
    xs = np.array([knots(100, sd, days, s, processes=3) for s in range(300)])
    assert xs.shape == (300, 3, 100)
    np.testing.assert_allclose(xs.std(axis=(0, 2)), sd, rtol=0.06)
    for j, d in enumerate(days):
        a, b = xs[:, j, :-1].ravel(), xs[:, j, 1:].ravel()
        np.testing.assert_allclose(
            np.corrcoef(a, b)[0, 1], np.exp(-7 / d), atol=0.03
        )


def test_padding_to_bucketed_sizes_keeps_the_knots_shape() -> None:
    # 47 knots and 5 processes run as 48 and 8, and are cropped back.
    assert knots(47, [0.2] * 5, [28.0] * 5, 0, processes=5).shape == (5, 47)
    assert knots(1, 0.2, 28.0, 0).shape == (1,)


def test_built_from_the_grid_the_settings_are_sites() -> None:
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=1),
    ):
        x = Parameters(GRID).sample(
            SmoothKnots.from_grid(
                "delay_smooth",
                {},
                grid=GRID,
                sd_setting="delay_smooth_sd",
                n=20,
            )
        )
    got = parameters_of(tr)
    assert {"delay_smooth_sd", "delay_smooth_days", "delay_smooth"} <= set(got)
    np.testing.assert_array_equal(got["delay_smooth"], x)
    # AR1's innovations are inner sites, left out of the settings.
    assert not any(k.startswith("delay_smooth_init") for k in got)
