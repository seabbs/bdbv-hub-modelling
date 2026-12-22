"""The example triangles the Space offers."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import app
import make_examples as me
import triangle as tr

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("path", sorted(me.OUT.glob("*.csv")), ids=str)
def test_each_example_reads_with_nothing_to_note(path):
    assert tr.read(path.read_text()).notes == []


def test_the_simulated_seed_is_in_no_round_of_the_grid():
    config = yaml.safe_load((ROOT / "workflow/config.yaml").read_text())
    base = config["simulate"]["seed_base"]
    assert base + 100 * 1000 < me.SEED


def test_the_german_example_ends_in_the_development_half():
    tri = tr.read((me.OUT / "german-hospitalisations.csv").read_text())
    assert str(tri.dates[-1].date()) == me.GERMAN_DATES[1]
    assert me.GERMAN_DATES[1] < me.SPLIT_DATE


@pytest.mark.parametrize("name", list(app.EXAMPLES.values()))
def test_each_example_is_the_same_triangle_in_both_formats(name):
    new = tr.read(app.example(name, app.NEW))
    total = tr.read(app.example(name, app.TOTAL), cumulative=True)
    assert total.notes == []
    np.testing.assert_array_equal(new.reported, total.reported)
    np.testing.assert_array_equal(new.partial, total.partial)
    # And each says so if it is read as the other.
    assert tr.read(app.example(name, app.TOTAL)).notes
