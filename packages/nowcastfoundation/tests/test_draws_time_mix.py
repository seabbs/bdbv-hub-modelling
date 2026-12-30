"""The grid's mix of time-varying settings (`simulator.draws`).

Over-reporting withdrawals are none or a share drawn from a wide prior
over a segment; noise by time moves over weeks, not days. How each
process changes over time is tested in `test_draws_temporal`.
"""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy import stats

from nowcastfoundation.simulator import batch as sb
from nowcastfoundation.simulator import draws
from nowcastrenewal.reporting import simulate as reporting

GRID_FILE = (
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)
N = 3000


@pytest.fixture(scope="module")
def grid():
    return draws.read_grid(GRID_FILE)


@pytest.fixture(scope="module")
def designs(grid):
    return [
        draws.draw_design(grid, np.random.default_rng(s), weeks=8)
        for s in range(N)
    ]


def test_withdrawals_are_none_or_some_in_about_half_each(designs) -> None:
    some = np.mean([d["withdrawals"] == "some" for d in designs])
    assert 0.4 <= some <= 0.6
    assert {d["withdrawals"] for d in designs} == {"none", "some"}


def test_withdrawn_share_prior_reaches_sustained_rates(grid) -> None:
    d = grid["distributions"]["withdraw_share"]
    prior = stats.beta(d["a"], d["b"], d["lower"], d["upper"] - d["lower"])
    # Mostly one or two percent, as most German strata and BDBV, and tens
    # of percent in few, as Bremen's ~30% over weeks.
    assert 0.015 < prior.median() < 0.02
    assert 0.002 < prior.sf(0.3) < 0.006
    assert prior.ppf(0.99) < 0.7


def test_withdrawal_segments_are_drawn_per_simulation(grid) -> None:
    # The revisions' builder samples each stratum's withdrawn share and the
    # segment it is withdrawn over, as the model does.
    rng = np.random.default_rng(2)
    seen = []
    for s in range(50):
        design = draws.draw_design(grid, np.random.default_rng(s), weeks=20)
        if design["withdrawals"] != "some":
            continue
        structure = draws.draw_structure(grid, design, rng)
        strata = sb._strata(design)
        frame = reporting.reporting_frame(
            structure,
            7 * (20 + 4),
            [x["place"] for x in strata],
            [x["age"] for x in strata],
        )
        with jax.enable_x64(True), handlers.seed(rng_seed=s):
            revisions = reporting.report_revisions(
                "revisions",
                structure,
                grid=grid,
                design=design,
                frame=frame,
                reports=None,
            )
        v = revisions.values
        n_s = int(design["n_places"]) * int(design["n_ages"])
        for k in ("withdraw_share", "withdraw_at", "withdraw_span"):
            assert len(np.atleast_1d(v[k])) == n_s
        seen.append(float(np.atleast_1d(v["withdraw_span"])[0]))
    assert len(seen) > 15
    assert all(0 <= x <= 1 for x in seen)


def test_withdrawal_segments_span_most_of_the_series_in_most_sims(grid):
    """German strata withdraw a few percent over most of the series, so a
    segment mostly covers most of the observed days; short episodes, as
    Bremen's five weeks, are kept."""
    d = grid["distributions"]["withdraw_span"]
    prior = stats.beta(d["a"], d["b"])
    assert prior.median() > 0.8
    assert prior.sf(0.9) > 0.4
    assert prior.cdf(0.2) > 0.05


def test_smooth_noise_time_scale_is_weeks_not_days(grid) -> None:
    d = grid["distributions"]["noise_days"]
    prior = stats.lognorm(d["sdlog"], scale=d["median"])
    assert prior.ppf(0.05) > 3
    assert prior.ppf(0.95) < 30
