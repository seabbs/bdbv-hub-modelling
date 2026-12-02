"""The grid's mix of time-varying settings (`simulator.draws`).

Each time-varying process is fixed in a sizeable share of simulations,
varies smoothly in most of the others and steps in a few; over-reporting
withdrawals are none or a share drawn from a wide prior over a segment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from nowcastfoundation.simulator import draws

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


def _fixed(d) -> bool:
    """Ascertainment that never changes over time."""
    return (
        d["ascertainment_change"] == "static"
        and d["ascertainment_change_strata"] != "independent"
        and d["ascertainment_counts"] == "none"
        and d["ascertainment_noise"] in ("none", "strata")
    )


def test_a_sizeable_share_of_sims_have_fixed_ascertainment(designs) -> None:
    share = np.mean([_fixed(d) for d in designs])
    assert 0.4 <= share <= 0.6


def test_ascertainment_steps_are_rare(designs) -> None:
    step = np.mean([d["ascertainment_change"] == "step" for d in designs])
    smooth = np.mean(
        [
            d["ascertainment_change"] in ("drift", "periodic", "smooth", "walk")
            or d["ascertainment_noise"] in ("time", "strata_time", "all")
            for d in designs
        ]
    )
    assert 0.02 <= step <= 0.08
    assert smooth > 4 * step


def test_withdrawals_are_none_or_some_in_about_half_each(designs) -> None:
    some = np.mean([d["withdrawals"] == "some" for d in designs])
    assert 0.4 <= some <= 0.6
    assert {d["withdrawals"] for d in designs} == {"none", "some"}


def test_withdrawn_share_prior_reaches_sustained_rates(grid) -> None:
    d = grid["distributions"]["withdraw_share"]
    prior = stats.beta(d["a"], d["b"], d["lower"], d["upper"] - d["lower"])
    # Mostly a few percent, as most German strata and BDBV, but tens of
    # percent in some, as Bremen's ~30% over weeks.
    assert 0.01 < prior.median() < 0.06
    assert prior.sf(0.3) > 0.02
    assert prior.ppf(0.99) < 0.7


def test_withdrawal_segments_are_drawn_per_simulation(grid) -> None:
    rng = np.random.default_rng(2)
    seen = []
    for s in range(200):
        design = draws.draw_design(grid, np.random.default_rng(s), weeks=20)
        if design["withdrawals"] != "some":
            continue
        v = draws.draw_values(grid, design, rng)
        n_s = int(design["n_places"]) * int(design["n_ages"])
        for k in ("withdraw_share", "withdraw_at", "withdraw_span"):
            assert len(np.atleast_1d(v[k])) == n_s
        seen.append(float(np.atleast_1d(v["withdraw_span"])[0]))
    assert len(seen) > 50
    assert all(0 <= x <= 1 for x in seen)


def test_withdrawal_segments_span_most_of_the_series_in_most_sims(grid):
    """German strata withdraw a few percent over most of the series, so a
    segment mostly covers most of the observed days; short episodes, as
    Bremen's five weeks, are kept."""
    d = grid["distributions"]["withdraw_span"]
    prior = stats.beta(d["a"], d["b"])
    assert prior.median() > 0.5
    assert prior.sf(0.9) > 0.15
    assert prior.cdf(0.2) > 0.05


def test_smooth_noise_time_scale_is_weeks_not_days(grid) -> None:
    d = grid["distributions"]["noise_days"]
    prior = stats.lognorm(d["sdlog"], scale=d["median"])
    assert prior.ppf(0.05) > 3
    assert prior.ppf(0.95) < 30
