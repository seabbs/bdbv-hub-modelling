"""The grid's draws of the reporting delay's structure across strata and
time, of ascertainment that changes over time and of over-reporting
bursts (`nowcastfoundation.simulator.draws`)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from test_draws import GRID_FILE

from nowcastfoundation.simulator import draws


@pytest.fixture(scope="module")
def grid():
    return draws.read_grid(GRID_FILE)


@pytest.fixture(scope="module")
def sims(grid):
    out = []
    for i in range(1_500):
        d = draws.draw_design(grid, draws.generator(46, i, 1))
        v = draws.draw_values(grid, d, draws.generator(46, i, 2))
        out.append((d, v))
    return out


def _share(sims, factor, level):
    return np.mean([d[factor] == level for d, _ in sims])


def _weight(grid, factor, level):
    w = grid["factors"][factor]
    return w[level] / sum(w.values())


def test_new_factors_have_a_layer_and_keep_todays_level(grid):
    keep = {
        "delay_strata_noise": "none",
        "delay_change_strata": "shared",
        "delay_change_switch": "none",
        "delay_change_combine": "single",
        "delay_counts": "none",
        "bursts": "none",
        "ascertainment_change": "static",
        "ascertainment_change_strata": "shared",
        "ascertainment_change_switch": "none",
        "ascertainment_counts": "none",
        "ascertainment_noise": "none",
    }
    for factor, level in keep.items():
        assert factor in grid["factor_layers"]
        assert level in grid["factors"][factor]


def test_stratum_noise_layers_follow_their_weights(grid, sims):
    for level in ("none", "strata", "strata_time", "both"):
        want = _weight(grid, "delay_strata_noise", level)
        assert abs(_share(sims, "delay_strata_noise", level) - want) < 0.05
    for _, v in sims:
        assert v["delay_strata_sd"] > 0
        assert v["delay_strata_jitter_sd"] > 0


def test_strata_draw_their_own_delay_changes(grid, sims):
    kinds = set(grid["factors"]["delay_change"])
    seen = set()
    for d, v in sims:
        n_s = d["n_places"] * d["n_ages"]
        own = v["own_change"]
        assert len(own) == n_s
        for key in ("own_drift", "own_step_at", "own_slow_weeks"):
            assert len(v[key]) == n_s
        first, second = d["delay_change"], v["delay_change_second"]
        if d["delay_change_combine"] == "single" or first == "static":
            assert second == "none"
        else:
            assert second in kinds - {"static", first}
        shared = first if second == "none" else f"{first}+{second}"
        if d["delay_change_strata"] != "independent":
            assert set(own) == {shared}
        for k in own:
            parts = k.split("+")
            assert set(parts) <= kinds
            assert len(set(parts)) == len(parts)
            seen.add(len(parts))
        assert 0.3 <= v["delay_change_rho"] <= 0.9
        assert 0 <= v["delay_switch_at"] <= 1
        assert v["delay_switch_days"] > 0
    assert seen == {1, 2}
    for factor in (
        "delay_change_strata",
        "delay_change_switch",
        "delay_change_combine",
    ):
        for level in grid["factors"][factor]:
            want = _weight(grid, factor, level)
            assert abs(_share(sims, factor, level) - want) < 0.05


def test_delay_counts_slopes_take_either_sign(grid, sims):
    longer, mixed = [], 0
    for d, v in sims:
        sign = v["delay_counts_sign"]
        assert len(sign) == d["n_places"] * d["n_ages"]
        assert set(sign) <= {1, -1}
        if d["delay_counts"] in ("none", "shared"):
            assert len(set(sign)) == 1
        mixed += len(set(sign)) > 1
        longer += sign
        assert v["delay_counts_slope"] > 0
        assert v["delay_counts_sd"] > 0
    share = grid["shares"]["delay_counts_longer"]
    assert abs(np.mean(np.asarray(longer) > 0) - share) < 0.05
    assert mixed > 0
    for level in grid["factors"]["delay_counts"]:
        want = _weight(grid, "delay_counts", level)
        assert abs(_share(sims, "delay_counts", level) - want) < 0.05


def test_bursts_are_rare_short_and_mostly_one_stratum(grid, sims):
    with_bursts = [(d, v) for d, v in sims if d["bursts"] == "yes"]
    assert abs(len(with_bursts) / len(sims) - 0.05) < 0.02
    one = 0
    for d, v in sims:
        n = len(v["burst_strata"])
        for key in ("burst_at", "burst_days", "burst_mult", "burst_keep"):
            assert len(v[key]) == n
        if d["bursts"] == "none":
            assert n == 0
            continue
        n_a = d["n_ages"]
        quiet = set(v["quiet_places"])
        assert n >= 1
        assert all((s - 1) // n_a + 1 not in quiet for s in v["burst_strata"])
        assert all(1 <= k <= 7 for k in v["burst_keep"])
        assert all(k >= 2 for k in v["burst_days"])
        one += n == 1
    assert one / len(with_bursts) > 0.6
    # The first report over the final count: about 1.5 to 7 (5-95%).
    mult = np.asarray(
        [
            draws.draw_setting(grid, "burst_mult", draws.generator(1, i))
            for i in range(4_000)
        ]
    )
    lo, hi = np.quantile(mult, [0.05, 0.95])
    assert 1.3 < lo < 1.8
    assert 6 < hi < 8


def test_over_reporting_rates_are_lognormal_with_a_rare_tail(grid):
    # A steady high error rate across a stratum is implausible, so the
    # rate is a narrow lognormal: 0.33% to 8.8% (5-95%), above 0.2 in
    # about 1 in 150 strata, above 0.5 in 1 in 2,800 and above 1 in 1 in
    # 43,000. Large over-reporting comes from the bursts instead.
    d = grid["distributions"]["revise_over"]
    assert d["dist"] == "lognormal"
    assert "upper" not in d
    rate = stats.lognorm(s=d["sdlog"], scale=d["median"])
    lo, mid, hi = rate.ppf([0.05, 0.5, 0.95])
    assert mid == pytest.approx(0.017)
    assert lo == pytest.approx(0.0033, abs=5e-5)
    assert hi == pytest.approx(0.088, abs=5e-4)
    assert 1 / rate.sf(0.2) == pytest.approx(150, rel=0.05)
    assert 1 / rate.sf(0.5) == pytest.approx(2_800, rel=0.05)
    assert 1 / rate.sf(1.0) == pytest.approx(43_000, rel=0.05)
    # The sampler draws the same distribution.
    x = draws.draw_setting(grid, "revise_over", draws.generator(2), 200_000)
    q = np.quantile(x, [0.05, 0.5, 0.95])
    np.testing.assert_allclose(q, [lo, mid, hi], rtol=0.03)
    assert np.mean(x > 0.2) == pytest.approx(rate.sf(0.2), rel=0.15)
    assert x.min() > 0


def test_pooled_over_reporting_rates_are_positive_and_unbounded(grid):
    # Pooling multiplies the shared rate by each stratum's deviation: the
    # rates stay positive, with no upper bound.
    rng = draws.generator(3)
    rates = np.concatenate(
        [
            draws.stratum_values(grid, "pooled", 8, "revise_over", rng)
            for _ in range(5_000)
        ]
    )
    assert rates.min() > 0
    assert 0.014 < np.median(rates) < 0.02
    assert rates.max() > 0.5


def test_ascertainment_changes_are_drawn_by_stratum(grid, sims):
    kinds = set(grid["factors"]["ascertainment_change"])
    lower = []
    for d, v in sims:
        n_s = d["n_places"] * d["n_ages"]
        own = v["asc_own_change"]
        assert len(own) == n_s
        assert set(own) <= kinds
        if d["ascertainment_change_strata"] != "independent":
            assert set(own) == {d["ascertainment_change"]}
        for key in ("asc_own_drift", "asc_own_step_at", "asc_counts_sign"):
            assert len(v[key]) == n_s
        span = d["weeks"] + max(grid["max_delay_days"]) // 7 + 6
        assert len(v["asc_walk"]) == span
        if d["ascertainment_counts"] in ("none", "shared"):
            assert len(set(v["asc_counts_sign"])) == 1
        lower += [s < 0 for s in v["asc_counts_sign"]]
        assert v["asc_noise_sd"] > 0
    share = grid["shares"]["ascertainment_counts_lower"]
    assert abs(np.mean(lower) - share) < 0.05
    for factor in (
        "ascertainment_change",
        "ascertainment_change_strata",
        "ascertainment_change_switch",
        "ascertainment_counts",
        "ascertainment_noise",
    ):
        for level in grid["factors"][factor]:
            want = _weight(grid, factor, level)
            assert abs(_share(sims, factor, level) - want) < 0.05
