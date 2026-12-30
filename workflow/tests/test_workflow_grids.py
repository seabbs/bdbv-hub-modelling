"""The grid's rounds, and the rounds of its earlier versions, are never
simulated twice."""

from pathlib import Path

import pytest
import yaml
from flowlib import grids

ROOT = Path(__file__).parents[2]

CONFIG = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
TABLE = CONFIG["grid_rounds"]
RETIRED = CONFIG["retired_rounds"]


def test_the_grid_has_rounds_81_to_92():
    # Ten training rounds for 8,000 simulations, of the simulator's
    # version 2.
    assert TABLE["rounds"] == [82, 83, 84, 85, 87, 88, 89, 90, 91, 92]
    assert grids.owner(92, TABLE) == grids.GRID
    assert TABLE["validation_round"] == 81
    # Never trained on or monitored, and scored only for the final model.
    assert TABLE["test_round"] == 86
    assert grids.owner(86, TABLE) == grids.GRID


def test_earlier_versions_rounds_are_retired():
    assert (RETIRED["first"], RETIRED["last"]) == (9, 80)
    for r in (9, 20, 33, 44, 45, 56, 57, 68, 69, 74, 80):
        assert grids.owner(r, TABLE, RETIRED) == grids.RETIRED
    assert grids.owner(81, TABLE, RETIRED) == grids.GRID
    assert grids.owner(8, TABLE, RETIRED) is None


def test_the_grid_s_rounds_are_distinct_and_none_retired():
    seen = [
        r
        for r in (
            *TABLE["rounds"],
            TABLE["validation_round"],
            TABLE["test_round"],
            TABLE["topup_round"],
        )
        if r is not None
    ]
    assert len(seen) == len(set(seen))
    assert not [r for r in seen if RETIRED["first"] <= r <= RETIRED["last"]]


def test_a_run_takes_the_grid_s_rounds_unless_set():
    unset = {"rounds": None, "validation_round": None, "sources": None}
    ft = grids.resolve(dict(unset), TABLE)
    assert ft["rounds"] == TABLE["rounds"]
    assert ft["validation_round"] == TABLE["validation_round"]
    assert ft["sources"] == TABLE["sources"]
    ft = grids.resolve(
        {"rounds": [1], "validation_round": 2, "sources": ["a"]}, TABLE
    )
    assert (ft["rounds"], ft["validation_round"]) == ([1], 2)


def test_rounds_are_unset_by_default():
    assert CONFIG["rounds"] is None


def test_all_rounds_are_the_grid_s_own_once_each():
    assert grids.all_rounds(TABLE) == list(range(81, 93))
    assert grids.all_rounds({**TABLE, "topup_round": 93})[-1] == 93
    bare = {"rounds": [2, 1], "validation_round": 1}
    assert grids.all_rounds(bare) == [1, 2]


def test_a_retired_round_is_never_released():
    grids.check_release([81, 82, 86, 4], TABLE, RETIRED)
    with pytest.raises(ValueError, match="round 45 is an earlier grid's"):
        grids.check_release([81, 45], TABLE, RETIRED)
    with pytest.raises(ValueError, match="round 57 is an earlier grid's"):
        grids.check_release([81, 57], TABLE, RETIRED)


def test_the_config_names_no_grid_version():
    text = (ROOT / "workflow" / "config.yaml").read_text()
    assert "grids/" not in text
    assert "grid" not in CONFIG["finetune"]
    assert (
        CONFIG["simulate"]["grid_file"]
        == "packages/nowcastfoundation/config/finetune/grid.yaml"
    )
    assert "name" not in yaml.safe_load(
        (ROOT / CONFIG["simulate"]["grid_file"]).read_text()
    )
