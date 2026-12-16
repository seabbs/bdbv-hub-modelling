"""A setting's value for each stratum (`components.strata`).

Shared, pooled and independent strata are pyrenew random variables of
their own, built by the grid's level; a pooled value moves each stratum
on its setting's link scale, so it stays within the setting's support.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy import special

from nowcastfoundation.simulator.draws import read_grid
from nowcastrenewal.components.parameters import Parameters, parameters_of
from nowcastrenewal.components.strata import (
    OBSERVATION_STRATA,
    IndependentValues,
    PooledValues,
    SharedValue,
)

GRID = read_grid(
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)


def draw(level: str, setting: str, n: int, seed: int, probability=False):
    """Build and sample a level's values; return them and the trace."""
    with (
        jax.enable_x64(True),
        handlers.trace() as tr,
        handlers.seed(rng_seed=seed),
    ):
        rv = OBSERVATION_STRATA.build(
            level,
            setting,
            {},
            grid=GRID,
            setting=setting,
            n=n,
            probability=probability,
        )
        x = np.asarray(Parameters(GRID).sample(rv))
    return rv, x, parameters_of(tr)


def test_each_level_builds_its_own_component() -> None:
    kinds = {
        "shared": SharedValue,
        "pooled": PooledValues,
        "independent": IndependentValues,
    }
    for level, kind in kinds.items():
        rv, x, _ = draw(level, "revise_keep", 5, 0)
        assert type(rv) is kind
        assert x.shape == (5,)


def test_shared_strata_take_one_value_and_independent_their_own() -> None:
    _, shared, got = draw("shared", "revise_keep", 4, 1)
    assert np.all(shared == got["revise_keep_shared"])
    _, own, got = draw("independent", "revise_keep", 4, 1)
    np.testing.assert_array_equal(own, got["revise_keep_strata"])
    assert len(set(own)) == 4


@pytest.mark.parametrize(
    ("setting", "probability"),
    [
        ("ascertainment", True),  # a probability: logit scale
        ("coupling", False),  # a beta on (0.5, 1): logit of its support
        ("revise_keep", False),  # a lognormal: log scale
    ],
)
def test_pooled_strata_move_on_the_link_scale(setting, probability) -> None:
    _, x, got = draw("pooled", setting, 6, 2, probability=probability)
    shared, dev = got[f"{setting}_shared"], np.asarray(got[f"{setting}_dev"])
    spec = GRID["distributions"][setting]
    if probability:
        want = special.expit(special.logit(shared) + dev)
    elif spec["dist"] == "beta":
        lo, hi = spec["lower"], spec["upper"]
        z = special.logit((shared - lo) / (hi - lo))
        want = lo + (hi - lo) * special.expit(z + dev)
    else:
        want = shared * np.exp(dev)
    np.testing.assert_allclose(x, want, rtol=1e-10)
    np.testing.assert_allclose(got[setting], x)
    assert set(got) == {
        f"{setting}_shared",
        f"{setting}_tau",
        f"{setting}_dev",
        setting,
    }


def test_pooled_values_stay_within_their_support() -> None:
    lo, hi = GRID["distributions"]["coupling"]["lower"], 1.0
    xs = np.concatenate(
        [draw("pooled", "coupling", 8, s)[1] for s in range(50)]
    )
    assert xs.min() > lo
    assert xs.max() < hi
