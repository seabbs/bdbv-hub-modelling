"""The BDBV real-data training blocks of the real-only checkpoint."""

import tomllib
from pathlib import Path

import numpy as np
import pytest

from bdbvhub import finetune_blocks as fb
from nowcastfoundation.finetune.stream import BLOCK_KEYS

ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DATA = ROOT / "tests" / "fixtures" / "data"


def _config() -> dict:
    path = ROOT / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    return tomllib.loads(path.read_text())["realdata_bdbv"]


def test_the_cut_is_the_configs_release_and_truth_date():
    cut = fb.realdata_cut()
    raw = _config()
    assert cut.release == raw["release"] == "2026-11-08"
    assert cut.cutoff == raw["cutoff"]
    assert cut.truth_until == raw["truth_until"] == "2026-10-01"


def test_every_release_to_the_cut_is_a_slice():
    # Every public release up to the cut, each cut once, less the first
    # release, a cumulative dump the Ebola study leaves out.
    inputs = fb.load_inputs(FIXTURE_DATA)
    releases = fb.releases(inputs, fb.realdata_cut())
    assert releases == sorted(set(releases))
    assert releases[0] == "2026-10-09"
    assert "2026-08-18" not in releases
    assert releases[-1] == "2026-11-08"
    assert all(r <= "2026-11-08" for r in releases)


@pytest.fixture(scope="module")
def blocks():
    cut = fb.realdata_cut()
    return fb.realdata_blocks(fb.load_inputs(FIXTURE_DATA), cut)


def _late(block: dict, truth_until: str) -> np.ndarray:
    """The targets' values at steps after the truth date."""
    late = [i for i, t in enumerate(block["times"]) if t > truth_until]
    return block["context"][: block["n_targets"], late]


@pytest.mark.slow
def test_no_bdbv_truth_after_the_truth_date(blocks):
    cut = fb.realdata_cut()
    assert blocks
    for b in blocks:
        assert set(BLOCK_KEYS) <= set(b)
        assert (b["data"], b["mix"]) == ("bdbv", "bdbv")
        assert b["cut"] <= cut.release
        assert b["truth_end"] <= cut.truth_until
        assert len(b["times"]) == b["context"].shape[1]
        assert np.isnan(_late(b, cut.truth_until)).all()


@pytest.mark.slow
def test_every_release_trains_where_it_has_truth(blocks):
    # The maximum delay's lags reach back before the truth date, so each
    # release's blocks hold truth there and are masked only after it.
    cut = fb.realdata_cut()
    assert {b["cut"] for b in blocks} == set(
        fb.releases(fb.load_inputs(FIXTURE_DATA), cut)
    )
    for b in blocks:
        kept = [
            i
            for i, t in enumerate(b["times"])
            if t and t <= cut.truth_until and i >= 364
        ]
        assert kept
        assert not np.isnan(b["context"][: b["n_targets"], kept]).all()


@pytest.mark.slow
def test_the_lags_are_the_ebola_maximum_delay(blocks):
    # 42 days (backtest.toml `max_delay`), lags 0 to 42, jittered in 10%
    # of blocks, or what the history holds when it is shorter.
    lags = [b["lag"] for b in blocks]
    assert max(lags) <= 43 * 1.3
    assert sum(lag == 43 for lag in lags) >= 0.5 * len(lags)


@pytest.mark.slow
def test_blocks_are_laid_out_as_the_ebola_forecast(blocks):
    # The forecasting path's layout: daily with 7-day rows, the joint block
    # of the country, provinces and active zones, and a block per province
    # of the province and its zones; no weekly-only blocks.
    assert {b["source"] for b in blocks} == {"daily+rolling7"}
    joint = [b for b in blocks if b["view"] == "joint"]
    provinces = [b for b in blocks if b["view"] == "province"]
    assert joint
    assert provinces
    for b in joint:
        assert b["places"][0] == "CD"
        assert any(p.count("-") == 1 for p in b["places"])
    for b in provinces:
        assert b["places"][0].count("-") == 1
        assert all(p.startswith(b["places"][0]) for p in b["places"])
    for b in blocks:
        assert b["n_targets"] == 2 * len(b["places"])
        assert b["context"].shape[0] <= fb.BLOCK_LIMIT


def _old_cells(block: dict, delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Return a block's targets older than `delay` days at its cut-off.

    With each the count reported at the cut-off: its lag series' value at
    its age, from the cut-off's release.
    """
    from nowcastfoundation.finetune import chronos as ft

    x, n, lags = block["context"], len(block["places"]), block["lag"]
    last = ft.CONTEXT + block["nowcast"] - 1
    got, at_cut = [], []
    for j in range(ft.CONTEXT, last + 1):
        d = last - j
        if delay < d < lags and np.isfinite(x[:n, j]).all():
            got += list(x[:n, j])
            at_cut += [
                x[block["n_targets"] + p * lags + d, j] for p in range(n)
            ]
    return np.array(got), np.array(at_cut)


@pytest.mark.slow
def test_targets_older_than_t_are_the_cut_offs_counts(blocks):
    # Lags reach 42 days back and the truth delay is 35: a day 36 or more
    # days before a release's cut-off targets its count at the cut-off,
    # never less than the block shows reported.
    cut = fb.realdata_cut()
    cells = 0
    for b in blocks:
        got, at_cut = _old_cells(b, cut.truth_delay)
        cells += len(got)
        np.testing.assert_array_equal(got, at_cut)
    assert cells
