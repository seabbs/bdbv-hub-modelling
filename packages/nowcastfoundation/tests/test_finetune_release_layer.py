"""The release layer: late release starts and cadences, with no resimulation.

Raggedness and weekly releases are drawn per block at
fine-tune time from the simulations already made. A block's releases
before its drawn start day are dropped, so its first kept release
backfills the onsets before it, its lag series start there and its counts
keep the whole history, as the BDBV hub's.
"""

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import stream
from nowcastfoundation.forecaster import (
    LOW_MEMORY,
    LagPattern,
    low_memory_pattern,
)

DAYS = [d.date().isoformat() for d in pd.date_range("2026-01-03", "2026-05-01")]


def _counts():
    rows = [
        (place, onset, onset + pd.Timedelta(days=d), 5)
        for place in ("P01", "P02")
        for onset in pd.date_range("2026-01-03", periods=160)
        for d in (0, 2, 6)
    ]
    counts = pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )
    for col in ("reference_date", "report_date"):
        counts[col] = counts[col].dt.date.astype(str)
    return counts


def _blocks(layer, seed=0):
    old = ft.RELEASE_LAYER
    ft.RELEASE_LAYER = layer
    try:
        return ft.outbreak_blocks(
            _counts(), ["P01", "P02"], np.random.default_rng(seed), 1, 3
        )
    finally:
        ft.RELEASE_LAYER = old


HALF = {"dist": "uniform", "lower": 0.5, "upper": 0.5}
START_ALL = {"start": {"share": 1.0, "age_share": HALF}}
FIRST = pd.Timestamp("2026-01-03")


def _half_the_age(block):
    """Return half the block's age at its cut-off, in whole days."""
    return (pd.Timestamp(block["cut_date"]) - FIRST).days // 2


def _recipe():
    return ft.read_release_layer(
        ft.ROOT
        / "packages"
        / "nowcastfoundation"
        / "config"
        / "finetune"
        / "release-layer.yaml"
    )


def test_a_late_start_drops_the_releases_before_it_and_keeps_the_cut():
    rng = np.random.default_rng(0)
    kept, delay = ft.release_start(DAYS, DAYS[0], START_ALL["start"], rng)
    # Half of the 118 days from the first report to the cut-off.
    assert delay == 59
    assert kept == [d for d in DAYS if d >= "2026-03-03"]
    assert kept[-1] == DAYS[-1]


def test_a_start_after_the_last_release_but_the_cut_s_leaves_it_alone():
    # Weekly releases, and a start in the week before the cut-off.
    weekly = DAYS[::-1][::7][::-1]
    late = {"dist": "uniform", "lower": 0.99, "upper": 0.99}
    spec = {"share": 1.0, "age_share": late}
    kept, delay = ft.release_start(
        weekly, DAYS[0], spec, np.random.default_rng(0)
    )
    assert kept == DAYS[-1:]
    assert delay == 116


def test_starts_spread_evenly_over_the_age_at_the_cut():
    # The recipe's starts: 15% of blocks, each at a uniform share of the
    # days from the first report to the cut-off, at any age.
    spec = _recipe()["start"]
    rng = np.random.default_rng(1)
    for age in (40, 118, 300):
        first = pd.Timestamp(DAYS[-1]) - pd.Timedelta(days=age)
        days = [d.date().isoformat() for d in pd.date_range(first, DAYS[-1])]
        drawn = [
            ft.release_start(days, days[0], spec, rng) for _ in range(8000)
        ]
        assert all(kept[-1] == days[-1] for kept, _ in drawn)
        delay = np.array([d for _, d in drawn])
        assert delay.max() < age
        # A start on the first day drops nothing.
        late = delay[delay > 0] / age
        assert abs(len(late) / len(drawn) - 0.15) < 0.015
        np.testing.assert_allclose(
            np.quantile(late, [0.1, 0.25, 0.5, 0.75, 0.9]),
            [0.1, 0.25, 0.5, 0.75, 0.9],
            atol=0.06,
        )
        assert late.min() < 0.05
        assert late.max() > 0.95


def test_the_same_seed_gives_the_same_blocks():
    layer = {**_recipe(), "start": {**_recipe()["start"], "share": 0.5}}
    one, again, other = (_blocks(layer, seed) for seed in (3, 3, 4))
    starts = [[b["release_start_days"] for b in x] for x in (one, again, other)]
    assert any(starts[0])
    assert starts[0] == starts[1] != starts[2]
    for a, b in zip(one, again, strict=True):
        assert a["first_release"] == b["first_release"]
        np.testing.assert_array_equal(a["context"], b["context"])


def test_with_no_late_starts_the_blocks_are_as_without_the_layer():
    # The layer draws from its own generator: every other draw, and every
    # later block's, is as before.
    off = _blocks(None)
    none_late = _blocks({"start": {**START_ALL["start"], "share": 0.0}})
    assert len(off) == len(none_late)
    for a, b in zip(off, none_late, strict=True):
        assert a["cadence"] == b["cadence"]
        np.testing.assert_array_equal(a["context"], b["context"])
        assert b["release_start_days"] == 0


def _filled(block):
    rows = block["context"][block["n_targets"] :]
    return np.isfinite(rows).sum()


def _history(block):
    """Return the first target's context, from its first onset."""
    row = block["context"][0, : ft.CONTEXT]
    return row[np.isfinite(row)]


def test_a_late_block_keeps_its_counts_and_loses_its_early_lag_cells():
    off = {(b["source"], b["cut"]): b for b in _blocks(None)}
    late = _blocks(START_ALL)
    assert late
    for b in late:
        a = off[(b["source"], b["cut"])]
        delay = _half_the_age(b)
        assert b["release_start_days"] == delay
        start = FIRST + pd.Timedelta(days=delay)
        assert b["first_release"] >= start.date().isoformat()
        assert b["first_release"] <= b["cut_date"]
        # The counts row holds the whole history known at the cut, from
        # the first onset. Compared over the context both share: the lag
        # rule can give the late block another lag count, so its context
        # ends at another step, after which the row is the truth.
        ha, hb = _history(a), _history(b)
        n = min(len(ha), len(hb))
        assert n > 0
        np.testing.assert_array_equal(ha[:n], hb[:n])
        if b["n_covariates"]:
            assert _filled(b) < _filled(a)


def test_the_layer_s_cadences_replace_the_block_design_s():
    layer = {"cadences": {"daily": {"weekly": 1.0}}}
    blocks = _blocks(layer)
    daily = [b for b in blocks if ft.DAYS_PER_STEP[b["source"]] == 1]
    assert daily
    assert {b["cadence"] for b in daily} == {"weekly"}


@pytest.mark.parametrize(
    "bad",
    [
        {
            "start": {
                "share": 1.5,
                "age_share": HALF,
            }
        },
        {"start": {"share": 0.2, "age_share": {"dist": "gamma"}}},
        {"start": {"share": 0.2}},
        # A share of the age is from 0 to 1.
        {
            "start": {
                "share": 0.2,
                "age_share": {"dist": "uniform", "lower": 7, "upper": 182},
            }
        },
        {
            "start": {
                "share": 0.2,
                "age_share": {"dist": "lognormal", "median": 0.5, "sdlog": 1},
            }
        },
        {"cadences": {"daily": {"fortnightly": 1.0}}},
        {"cadences": {"daily": {"daily": 0.5}}},
        {"cadences": {"hourly": {"daily": 1.0}}},
        {"thin": 0.15},
    ],
)
def test_a_layer_that_cannot_be_drawn_is_refused(bad):
    with pytest.raises(ValueError, match="release layer"):
        ft.check_release_layer(bad)


def test_the_proposed_layer_file_is_valid():
    layer = ft.read_release_layer(
        ft.ROOT
        / "packages"
        / "nowcastfoundation"
        / "config"
        / "finetune"
        / "release-layer.yaml"
    )
    ft.check_release_layer(layer)
    # A third of daily-step blocks are released
    # weekly, and 15% of blocks start late.
    assert layer["cadences"]["daily"]["weekly"] == 1 / 3
    assert layer["start"] == {
        "share": 0.15,
        "age_share": {"dist": "uniform", "lower": 0, "upper": 1},
    }


def test_each_block_s_releases_are_recorded_under_a_layer(tmp_path):
    from nowcastfoundation.finetune import stream as fs

    assert fs.release_settings(None) == {}
    assert fs.release_settings(START_ALL) == {"release_layer": START_ALL}
    pairs = [("1-0001-1", b) for b in _blocks(START_ALL)]
    old = ft.RELEASE_LAYER
    try:
        ft.RELEASE_LAYER = None
        assert fs.record_releases(tmp_path, pairs, "held-out") == ""
        assert not (tmp_path / fs.RELEASES_FILE).exists()
        ft.RELEASE_LAYER = START_ALL
        line = fs.record_releases(tmp_path, pairs, "held-out")
        # A resumed run records the same blocks once.
        fs.record_releases(tmp_path, pairs, "held-out")
    finally:
        ft.RELEASE_LAYER = old
    assert "100% of" in line
    table = pd.read_csv(tmp_path / fs.RELEASES_FILE)
    assert len(table) == len(pairs)
    assert list(table["release_start_days"]) == [
        _half_the_age(b) for _, b in pairs
    ]


def test_a_share_of_blocks_has_no_lag_rows():
    # A small share of blocks trains on counts alone, as
    # when only the latest data are available: no lag series at all.
    none = _blocks({"no_lags": {"share": 1.0}})
    assert none
    assert all(b["n_covariates"] == 0 and b["no_lags"] for b in none)
    off = _blocks(None)
    some = _blocks({"no_lags": {"share": 0.0}})
    for a, b in zip(off, some, strict=True):
        np.testing.assert_array_equal(a["context"], b["context"])
        assert not b["no_lags"]


def test_no_lag_rows_combine_with_a_late_start():
    both = _blocks({**START_ALL, "no_lags": {"share": 1.0}})
    assert all(b["release_start_days"] == _half_the_age(b) for b in both)
    assert all(b["n_covariates"] == 0 for b in both)


@pytest.mark.parametrize("bad", [{"no_lags": {"share": -0.1}}, {"no_lags": {}}])
def test_a_no_lags_share_outside_0_to_1_is_refused(bad):
    with pytest.raises(ValueError, match="release layer"):
        ft.check_release_layer(bad)


def test_the_proposed_layer_trains_5_percent_without_lag_rows():
    layer = ft.read_release_layer(
        ft.ROOT
        / "packages"
        / "nowcastfoundation"
        / "config"
        / "finetune"
        / "release-layer.yaml"
    )
    assert layer["no_lags"]["share"] == 0.05


JITTER = {"lag_jitter": {"share": 1.0, "sd": 0.05}}


def test_a_jittered_block_scales_the_rule_s_lag_count():
    # 10% of blocks take the rule's D times a factor
    # from Normal(1, 0.05), rounded, at least 1, within the history.
    off = {(b["source"], b["cut"]): b for b in _blocks(None)}
    on = _blocks(JITTER)
    assert on
    moved = 0
    for b in on:
        a = off[(b["source"], b["cut"])]
        assert b["lag_scale"] != 1.0
        d_a = a["n_covariates"] // a["n_targets"]
        d_b = b["n_covariates"] // b["n_targets"]
        assert d_b >= 1
        moved += d_b != d_a
    assert moved


def test_no_jitter_leaves_the_rule_s_lag_count():
    off = _blocks(None)
    none = _blocks({"lag_jitter": {"share": 0.0, "sd": 0.05}})
    for a, b in zip(off, none, strict=True):
        np.testing.assert_array_equal(a["context"], b["context"])
        assert b["lag_scale"] == 1.0


def test_a_scaled_lag_count_stays_within_the_history():
    counts = _counts()
    days = [d for d in DAYS if d <= "2026-02-01"]
    big = ft.training_block(counts, "daily", ("P01",), days, lag_scale=50.0)
    one = ft.training_block(counts, "daily", ("P01",), days, lag_scale=1e-6)
    assert big["n_covariates"] <= len(days)
    assert one["n_covariates"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"lag_jitter": {"share": 1.2, "sd": 0.05}},
        {"lag_jitter": {"share": 0.1}},
    ],
)
def test_a_lag_jitter_that_cannot_be_drawn_is_refused(bad):
    with pytest.raises(ValueError, match="release layer"):
        ft.check_release_layer(bad)


def test_the_recipe_s_layer_jitters_a_tenth_of_lag_counts():
    layer = ft.read_release_layer(
        ft.ROOT
        / "packages"
        / "nowcastfoundation"
        / "config"
        / "finetune"
        / "release-layer.yaml"
    )
    assert layer["lag_jitter"] == {"share": 0.1, "sd": 0.05}


def _patterned(**mix):
    return {
        "lag_patterns": {
            "share": 1.0,
            "oversize_share": 0.0,
            "tail_share": {"dist": "uniform", "lower": 0.25, "upper": 0.75},
            "mix": mix,
        }
    }


EVEN = {"widening": 0.4, "equal": 0.3, "tail": 0.3}


def _per_place(block):
    return block["n_covariates"] // len(block["places"])


def _latest(block):
    """Return each place's latest count of each step, over its lags."""
    x = block["context"][block["n_targets"] :]
    lags = x.reshape(len(block["places"]), _per_place(block), -1)
    seen = np.isfinite(lags)
    last = seen.shape[1] - 1 - seen[:, ::-1].argmax(axis=1)
    return np.take_along_axis(lags, last[:, None], axis=1)[:, 0]


@pytest.mark.parametrize("kind", LOW_MEMORY)
def test_a_patterned_block_keeps_every_step_s_latest_count(kind):
    off = {(b["source"], b["cut"]): b for b in _blocks(None)}
    on = _blocks(_patterned(**{kind: 1.0}))
    widths = set()
    for b in on:
        a = off[(b["source"], b["cut"])]
        n = a["n_targets"]
        np.testing.assert_array_equal(a["context"][:n], b["context"][:n])
        assert b["context"].shape[0] == n + b["n_covariates"]
        assert b["n_future_covariates"] == b["n_covariates"]
        assert stream.nowcast_steps(b) == stream.nowcast_steps(a)
        if _per_place(a) < 2:
            assert b["lag_pattern"] == "all"
            continue
        assert _per_place(b) < _per_place(a)
        np.testing.assert_array_equal(_latest(a), _latest(b))
        assert b["lag_pattern"].split(":")[0] == kind
        # The groups are the ones a forecast with the option makes.
        groups = low_memory_pattern(b["lag_pattern"], _per_place(a)).starts
        assert _per_place(b) == len(groups)
        widths.add(ft.DAYS_PER_STEP[b["source"]])
    # Every step width takes a pattern, not daily steps alone.
    assert widths == {1, 3, 7}


def test_one_lag_takes_no_pattern():
    spec = _patterned(**EVEN)["lag_patterns"]
    rng = np.random.default_rng(1)
    assert ft.draw_lag_pattern(spec, 1, rng) == ("all", None)


def test_a_training_block_s_lag_series_are_a_forecast_s():
    block = ft.training_block(_counts(), "daily", ("P01", "P02"), DAYS[:40])
    pattern = LagPattern((0, 1, 3))
    lags = _per_place(block)
    thin = ft.pattern_block(block, pattern)
    for place in range(2):
        full = block["context"][2 + place * lags :][:lags]
        k = _per_place(thin)
        np.testing.assert_array_equal(
            thin["context"][2 + place * k :][:k],
            pattern.series(full.T[None])[0].T,
        )
    np.testing.assert_array_equal(
        thin["future_covariates"], thin["context"][:, thin["start"] :]
    )


def test_no_share_of_patterns_leaves_every_lag():
    layer = _patterned(**EVEN)
    layer["lag_patterns"]["share"] = 0.0
    for a, b in zip(_blocks(None), _blocks(layer), strict=True):
        np.testing.assert_array_equal(a["context"], b["context"])
        assert b["lag_pattern"] == "all"


def test_a_block_with_no_lag_series_records_no_pattern():
    on = _blocks({"no_lags": {"share": 1.0}, **_patterned(**EVEN)})
    assert on
    for b in on:
        assert b["n_covariates"] == 0
        assert b["lag_pattern"] == "all"


@pytest.mark.parametrize(
    "bad",
    [
        {"share": 1.2},
        {"oversize_share": -0.1},
        {"tail_share": {"dist": "uniform", "lower": 0, "upper": 1.5}},
        {"tail_share": {"dist": "other"}},
        {"mix": {"other": 1.0}},
        {"mix": {"tail": 0.5}},
        {"mix": {}},
        {"step": 7},
    ],
)
def test_lag_patterns_that_cannot_be_drawn_are_refused(bad):
    layer = _patterned(**EVEN)
    layer["lag_patterns"] |= bad
    with pytest.raises(ValueError, match="release layer"):
        ft.check_release_layer(layer)


def test_the_recipe_trains_a_tenth_of_blocks_with_patterns():
    patterns = _recipe()["lag_patterns"]
    assert patterns["share"] == 0.1
    assert patterns["oversize_share"] == pytest.approx(1 / 3, abs=0.001)
    assert set(patterns["mix"]) == set(LOW_MEMORY)
    assert max(patterns["mix"].values()) - min(patterns["mix"].values()) < 0.02


def _oversize(monkeypatch, limit, share=1.0):
    """Return blocks whose oversized systems may be grouped."""
    layer = _patterned(**EVEN)
    layer["lag_patterns"] |= {"share": 0.0, "oversize_share": share}
    monkeypatch.setattr(ft, "BLOCK_LIMIT", limit)
    return _blocks(layer)


def _whole(blocks):
    return {
        (b["source"], b["cut"]): b
        for b in blocks
        if b["view"]["kind"] == "whole"
    }


def test_an_oversized_system_is_kept_whole_with_its_lags_grouped(monkeypatch):
    full = _whole(_blocks(None))
    limit = 20
    big = {k for k, b in full.items() if b["context"].shape[0] > limit}
    assert big
    assert big < set(full)
    on = _oversize(monkeypatch, limit)
    assert set(_whole(on)) == set(full)
    for key, b in _whole(on).items():
        assert b["context"].shape[0] <= limit
        assert (b["lag_pattern"] != "all") == (key in big)
        assert b["places"] == full[key]["places"]
        np.testing.assert_array_equal(_latest(full[key]), _latest(b))


@pytest.mark.parametrize(
    ("most", "options"),
    [
        (43, {"widening", "equal", "tail"}),
        # At 43 lags, widening has 6 series, equal 7 and tail 12 or more.
        (11, {"widening", "equal"}),
        (6, {"widening"}),
        (5, {"all"}),
    ],
)
def test_an_oversized_system_takes_only_an_option_that_fits(most, options):
    spec = _patterned(**EVEN)["lag_patterns"]
    rng = np.random.default_rng(1)
    drawn = [ft.draw_lag_pattern(spec, 43, rng, most) for _ in range(300)]
    assert {name.split(":")[0] for name, _ in drawn} == options
    assert all(p is None or len(p.starts) <= most for _, p in drawn)


def test_training_draws_the_share_of_lags_the_tail_option_keeps():
    spec = _patterned(tail=1.0)["lag_patterns"]
    rng = np.random.default_rng(1)
    kept = [
        len(ft.draw_lag_pattern(spec, 43, rng)[1].starts) - 1
        for _ in range(300)
    ]
    assert min(kept) == 11
    assert max(kept) >= 32
    # The default, half, is in the middle of the draws.
    assert abs(np.mean(kept) - 22) < 1


def test_an_oversized_system_no_option_fits_is_cut(monkeypatch):
    on = _oversize(monkeypatch, 2)
    off = _oversize(monkeypatch, 2, share=0.0)
    cut = [b for b in on if b["view"]["kind"] != "whole"]
    assert cut
    assert len(on) == len(off)
    for a, b in zip(off, on, strict=True):
        np.testing.assert_array_equal(a["context"], b["context"])


def test_the_rest_of_the_oversized_systems_are_cut_as_before(monkeypatch):
    on = _oversize(monkeypatch, 20, share=0.0)
    assert {b["lag_pattern"] for b in on} == {"all"}
    assert any(b["view"]["kind"] != "whole" for b in on)
