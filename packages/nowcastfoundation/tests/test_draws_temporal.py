"""How each process changes over time in the grid (`grid.yaml`
`temporal`, `simulator.draws`).

R, ascertainment, the infection-to-reference delay and the reporting
delay draw from one menu: each component is on independently with its
chance, so the shares of every combination sum to one, fixed is none on,
and steps co-occur with smooth variation. Strata share a process's
pattern, relate to it or follow their own.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import jax
import numpy as np
import pytest
from numpyro import handlers

from nowcastfoundation.simulator import draws
from nowcastrenewal.components import temporal
from nowcastrenewal.components.parameters import Parameters
from nowcastrenewal.latent.parameters import span_weeks

GRID_FILE = (
    Path(__file__).parents[3]
    / "packages/nowcastfoundation/config/finetune/grid.yaml"
)
N = 4000
DESIGN_KEY = {
    "rt": "rt_change",
    "ascertainment": "ascertainment_change",
    "incubation": "incubation_change",
    "delay": "delay_change",
    "quality": "quality_change",
}


@pytest.fixture(scope="module")
def grid():
    return draws.read_grid(GRID_FILE)


@pytest.fixture(scope="module")
def designs(grid):
    return [
        draws.draw_design(grid, np.random.default_rng(s), weeks=8)
        for s in range(10_000, 10_000 + N)
    ]


def _kinds(d, process):
    k = d[DESIGN_KEY[process]]
    return set() if k == "static" else set(k.split("+"))


def test_every_process_has_a_chance_for_each_component(grid) -> None:
    for process in temporal.PROCESSES:
        chance = grid["temporal"][process]["chance"]
        assert set(temporal.COMPONENTS) <= set(chance)
        assert all(0 <= p <= 1 for p in chance.values())


def test_the_shares_of_every_combination_sum_to_one(grid) -> None:
    for process in temporal.PROCESSES:
        shares = draws.temporal_shares(grid, process)
        assert sum(shares.values()) == pytest.approx(1.0)
        chance = grid["temporal"][process]["chance"]
        fixed = np.prod([1 - p for p in chance.values()])
        assert shares["static"] == pytest.approx(fixed)


def test_drawn_combinations_follow_the_documented_shares(grid, designs) -> None:
    for process in ("ascertainment", "incubation", "delay", "quality"):
        shares = draws.temporal_shares(grid, process)
        seen = [d[DESIGN_KEY[process]] for d in designs]
        for combo, p in shares.items():
            got = np.mean([s == combo for s in seen])
            assert abs(got - p) < 3.5 * np.sqrt(p * (1 - p) / N) + 1e-3


def test_steps_occur_with_and_without_smooth_variation(designs) -> None:
    for process in ("ascertainment", "delay"):
        kinds = [_kinds(d, process) for d in designs]
        both = np.mean([{"steps", "smooth"} <= k for k in kinds])
        alone = np.mean([k == {"steps"} for k in kinds])
        assert both > 0.01
        assert alone > 0.01


def test_a_sizeable_share_of_sims_have_fixed_ascertainment(designs) -> None:
    fixed = np.mean(
        [
            d["ascertainment_change"] == "static"
            and d["ascertainment_change_strata"] != "independent"
            and d["ascertainment_counts"] == "none"
            for d in designs
        ]
    )
    assert 0.3 <= fixed <= 0.55


def test_steps_are_rare(grid) -> None:
    for process in ("ascertainment", "incubation", "delay"):
        assert grid["temporal"][process]["chance"]["steps"] <= 0.12


def test_each_process_draws_how_its_strata_relate(designs) -> None:
    for process in ("ascertainment", "incubation", "delay", "quality"):
        key = f"{DESIGN_KEY[process]}_strata"
        levels = {d[key] for d in designs}
        assert levels == {"shared", "related", "independent"}


def test_the_noise_layers_by_time_are_gone(grid, designs) -> None:
    """Smooth variation and the strata relation replace them."""
    for key in ("ascertainment_noise", "delay_change_combine"):
        assert key not in grid["factors"]
        assert key not in designs[0]
    assert "ascertainment_fixed" not in grid["shares"]


def _paths(grid, process, n=150):
    """Each sampled shared pattern by day, without steps or slowdowns.

    The pattern's structure is drawn at design time; its values are
    sampled as the model samples them (`temporal.sample_change`).
    """
    out = []
    for s in range(n):
        rng = np.random.default_rng(10_000 + s)
        d = draws.draw_design(grid, rng, weeks=20)
        kinds = [
            k for k in _kinds(d, process) if k not in ("steps", "slowdown")
        ]
        if not kinds:
            continue
        # Strata share the pattern here: their own patterns are not read.
        d[f"{DESIGN_KEY[process]}_strata"] = "shared"
        structure = draws.draw_structure(grid, d, rng)
        with jax.enable_x64(True), handlers.seed(rng_seed=s):
            v = temporal.sample_change(
                Parameters(grid), process, d, structure, span_weeks(grid, 20)
            )
        prefix = temporal.PREFIX[process]
        own = temporal.shared_pattern(v, prefix)
        day = np.arange(140)
        out.append(temporal.pattern(tuple(kinds), own, day))
    return out


@pytest.mark.parametrize("process", ["ascertainment", "incubation", "delay"])
def test_drawn_patterns_change_on_no_fixed_weekday(grid, process) -> None:
    paths = _paths(grid, process)
    assert len(paths) > 20
    change = np.zeros(7)
    for x in paths:
        d = np.abs(np.diff(x, 2))
        for k in range(7):
            change[k] += d[k::7].mean()
    assert change.max() / change.min() < 1.25


def test_r_steps_are_the_shifts_and_only_when_on(grid) -> None:
    # How many shifts, and how each moves, are drawn at design time; the
    # renewal samples one place, size and length for each.
    for s in range(300):
        rng = np.random.default_rng(20_000 + s)
        d = draws.draw_design(grid, rng, weeks=12)
        v = draws.draw_structure(grid, d, rng)
        on = "steps" in _kinds(d, "rt")
        assert (len(v["shift_up"]) > 0) == on
        assert len(v["shift_reactive"]) == len(v["shift_up"])


def test_independent_strata_draw_their_own_combinations(grid) -> None:
    seen = set()
    for s in range(400):
        rng = np.random.default_rng(30_000 + s)
        d = draws.draw_design(grid, rng, weeks=8)
        if d["delay_change_strata"] != "independent":
            continue
        v = draws.draw_structure(grid, d, rng)
        seen.update(v["delay_own_change"])
    assert len(seen) >= 4
    assert any("+" in k for k in seen)


def test_fall_rise_is_a_little_more_common(grid) -> None:
    w = grid["factors"]["trajectory"]
    share = w["fall_rise"] / sum(w.values())
    assert 0.12 <= share <= 0.2


def test_combinations_are_named_in_menu_order(grid) -> None:
    combos = draws.temporal_shares(grid, "delay")
    order = [*temporal.COMPONENTS, "slowdown"]
    for c in combos:
        if c == "static":
            continue
        parts = c.split("+")
        assert parts == sorted(parts, key=order.index)
    n = len(grid["temporal"]["delay"]["chance"])
    assert len(combos) == 2**n
    assert set(combos) >= {
        "+".join(c) for c in itertools.combinations(temporal.COMPONENTS, 2)
    }
