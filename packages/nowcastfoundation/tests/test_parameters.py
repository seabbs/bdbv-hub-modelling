"""The grid's distributions as numpyro sites (`components.parameters`).

Each continuous setting's numpyro distribution draws as the grid's numpy
sampler (`draws.draw_setting`) does, so moving a draw into the model
changes which values a seed gives, not their distribution.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy import stats

from nowcastfoundation.simulator.draws import draw_setting, read_grid
from nowcastrenewal.components.parameters import (
    Parameters,
    fixed,
    grid_distribution,
)

GRID = read_grid(
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)


@pytest.mark.parametrize("name", sorted(GRID["distributions"]))
def test_a_setting_draws_as_the_numpy_sampler(name: str) -> None:
    # Fixed seeds, so the test is deterministic; a KS p-value below 1e-4
    # over 20,000 draws each would mean the two distributions differ.
    old = draw_setting(GRID, name, np.random.default_rng(1), 20_000)
    spec = GRID["distributions"][name]
    with jax.enable_x64(True):
        new = np.asarray(
            grid_distribution(spec).sample(jax.random.key(2), (20_000,))
        )
    assert stats.ks_2samp(old, new).pvalue > 1e-4


def test_parameters_are_named_sites() -> None:
    with handlers.trace() as tr, handlers.seed(rng_seed=0):
        p = Parameters(GRID)
        share = p("mixing_eps")
        x = p("mixing_xy", 3, site="mixing_x")
        none = p("import_at", 0)
    assert isinstance(share, float)
    assert x.shape == (3,)
    assert none.shape == (0,)
    assert set(tr) == {"param/mixing_eps", "param/mixing_x"}


def test_fixed_parameters_replace_their_draws() -> None:
    with (
        handlers.seed(rng_seed=0),
        fixed({"mixing_eps": 0.25, "not_a_number": "x"}),
    ):
        p = Parameters(GRID)
        assert p("mixing_eps") == 0.25
        assert p("mixing_range") != 0.25


def test_an_unknown_setting_raises() -> None:
    with pytest.raises(KeyError, match="no sampling distribution"):
        Parameters(GRID)("no_such_setting")
