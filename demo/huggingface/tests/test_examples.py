"""The example triangles the Space offers."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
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


def test_the_german_example_holds_nothing_of_the_held_out_half():
    text = (me.OUT / "german-hospitalisations.csv").read_text()
    rows = [r.split(",") for r in text.splitlines()[1:]]
    germany = tomllib.loads(
        (ROOT / "packages/nowcastgermany/config/germany.toml").read_text()
    )
    split = germany["nowcast"]["split_date"]
    assert split == me.SPLIT_DATE
    assert max(r[1] for r in rows) == me.GERMAN_DATES[1] < split
    # Nor does the forecast shown, at its longest.
    end = pd.Timestamp(max(app.OPENING["german-hospitalisations"]))
    assert end + pd.Timedelta(weeks=4) < pd.Timestamp(split)


@pytest.mark.parametrize("name", list(app.EXAMPLES.values()))
def test_each_example_opens_with_every_final_count_known(name):
    last = max(app.OPENING[name])
    tri = tr.read(app.example(name), date=last)
    assert str(tri.cutoff.date()) == last
    ahead = tri.cutoff + pd.Timedelta(weeks=2)
    final = tri.final[tri.final.index <= ahead]
    assert final.index[-1] == ahead
    assert final.notna().all(axis=None)


@pytest.mark.parametrize("name", list(app.EXAMPLES.values()))
def test_each_example_is_the_same_triangle_in_both_formats(name):
    new = tr.read(app.example(name, app.NEW))
    total = tr.read(app.example(name, app.TOTAL), cumulative=True)
    assert total.notes == []
    np.testing.assert_array_equal(new.reported, total.reported)
    np.testing.assert_array_equal(new.partial, total.partial)
    # And each says so if it is read as the other.
    assert tr.read(app.example(name, app.TOTAL)).notes
