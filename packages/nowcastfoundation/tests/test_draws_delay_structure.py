"""The grid's draws of the reporting delay's structure across strata and
time, of ascertainment that changes over time and of over-reporting
bursts (`nowcastfoundation.simulator.draws`).

The structure (signs, counts, which strata, each stratum's kinds) is
drawn at design time; the parameters (sizes, scales, places in time) are
the model's, sampled here as the reporting parts sample them.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy import stats
from test_draws import GRID_FILE

from nowcastfoundation.simulator import draws
from nowcastrenewal.components.parameters import Parameters
from nowcastrenewal.components.strata import REPORTING_STRATA
from nowcastrenewal.components.temporal import sample_change
from nowcastrenewal.latent.parameters import span_weeks


@pytest.fixture(scope="module")
def grid():
    return draws.read_grid(GRID_FILE)


@pytest.fixture(scope="module")
def sims(grid):
    out = []
    for i in range(1_500):
        d = draws.draw_design(grid, draws.generator(46, i, 1), weeks=8)
        v = draws.draw_structure(grid, d, draws.generator(46, i, 2))
        out.append((d, v))
    return out


def _changes(grid, sims, process, n=8):
    """The change over time of strata that do not share the pattern.

    Sampled as the model samples it (`temporal.sample_change`), for the
    first `n` sims of 2 to 6 strata whose strata relate to or are
    independent of it (each stratum's own smooth pattern is an AR(1) of
    its own, so larger systems only take longer).
    """
    key = {"delay": "delay_change", "ascertainment": "ascertainment_change"}
    out = []
    for i, (d, v) in enumerate(sims):
        n_s = d["n_places"] * d["n_ages"]
        if d[f"{key[process]}_strata"] == "shared" or not 2 <= n_s <= 6:
            continue
        with jax.enable_x64(True), handlers.seed(rng_seed=i):
            out.append(
                (
                    d,
                    sample_change(
                        Parameters(grid), process, d, v, span_weeks(grid, 8)
                    ),
                )
            )
        if len(out) == n:
            break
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
        "delay_counts": "none",
        "bursts": "none",
        "ascertainment_change_strata": "shared",
        "ascertainment_change_switch": "none",
        "ascertainment_counts": "none",
        "incubation_change_strata": "shared",
        "incubation_change_switch": "none",
    }
    for factor, level in keep.items():
        assert factor in grid["factor_layers"]
        assert level in grid["factors"][factor]


def test_stratum_noise_layers_follow_their_weights(grid, sims):
    for level in ("none", "strata", "strata_time", "both"):
        want = _weight(grid, "delay_strata_noise", level)
        assert abs(_share(sims, "delay_strata_noise", level) - want) < 0.05


def test_strata_draw_their_own_delay_changes(grid, sims):
    menu = set(grid["temporal"]["delay"]["chance"])
    seen = set()
    for d, v in sims:
        n_s = d["n_places"] * d["n_ages"]
        own = v["delay_own_change"]
        assert len(own) == n_s
        shared = d["delay_change"]
        if d["delay_change_strata"] != "independent":
            assert set(own) == {shared}
        related = d["delay_change_strata"] != "shared" and n_s > 1
        assert len(v["delay_own_pattern"]) == (n_s if related else 0)
        for k in own:
            parts = [] if k == "static" else k.split("+")
            assert set(parts) <= menu
            assert len(set(parts)) == len(parts)
            seen.add(len(parts))
    assert {0, 1, 2} <= seen
    for d, v in _changes(grid, sims, "delay"):
        n_s = d["n_places"] * d["n_ages"]
        for key in ("delay_own_trend", "delay_own_step_at"):
            assert len(v[key]) == n_s
        assert 0.3 <= v["delay_change_rho"] <= 0.9
        assert 0 <= v["delay_switch_at"] <= 1
        assert v["delay_switch_days"] > 0
    for factor in (
        "delay_change_strata",
        "delay_change_switch",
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
    share = grid["shares"]["delay_counts_longer"]
    assert abs(np.mean(np.asarray(longer) > 0) - share) < 0.05
    assert mixed > 0
    for level in grid["factors"]["delay_counts"]:
        want = _weight(grid, "delay_counts", level)
        assert abs(_share(sims, "delay_counts", level) - want) < 0.05


def test_bursts_are_rare_short_and_cluster_in_a_few_strata(grid, sims):
    with_bursts = [(d, v) for d, v in sims if d["bursts"] == "yes"]
    assert abs(len(with_bursts) / len(sims) - 0.1) < 0.02
    one = again = 0
    for d, v in sims:
        n = len(v["burst_strata"])
        for key in ("burst_days", "burst_keep"):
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
        own = [
            s
            for s, j in zip(v["burst_strata"], v["burst_source"], strict=True)
            if j < 0
        ]
        one += len(set(own)) == 1
        again += len(own) > len(set(own))
    # Mostly one stratum, and often more than one burst in it.
    assert one / len(with_bursts) > 0.5
    assert again / len(with_bursts) > 0.5
    # The first report over the final count: about 1.5 to 7 (5-95%), as
    # the bursts' builder samples it.
    with handlers.seed(rng_seed=1):
        mult = Parameters(grid)("burst_mult", 4_000)
    lo, hi = np.quantile(mult, [0.05, 0.95])
    assert 1.3 < lo < 1.8
    assert 6 < hi < 8


def test_problems_spread_to_other_places_with_cases_after_their_source(sims):
    seen = 0
    for d, v in sims:
        n_a = d["n_ages"]
        place = [(s - 1) // n_a + 1 for s in v["burst_strata"]]
        for at, source, lag in (
            (place, v["burst_source"], v["burst_lag"]),
            (v["one_off_places"], v["one_off_source"], v["one_off_lag"]),
        ):
            assert len(at) == len(source) == len(lag)
            for i, (s, days) in enumerate(zip(source, lag, strict=True)):
                if s < 0:
                    assert days == 0
                    continue
                seen += 1
                assert d["problem_spread"] == "linked"
                assert s < i
                assert source[s] < 0
                assert days >= 3
                assert at[i] != at[s]
                assert at[i] not in v["quiet_places"]
        assert len(v["one_off_back"]) == len(v["one_off_places"])
        assert bool(v["one_off_places"]) == (d["one_offs"] == "yes")
    assert seen > 20


def test_about_half_of_sims_have_no_corrections(sims):
    none = [
        d["withdrawals"] == "none"
        and d["revisions"] == "no"
        and d["bursts"] == "none"
        and d["one_offs"] == "none"
        for d, _ in sims
    ]
    assert 0.44 < np.mean(none) < 0.55


def test_withdrawn_shares_are_beta_with_a_tail_of_sustained_rates(grid):
    # Mostly a few percent of first reports withdrawn, as most German
    # strata and BDBV, with tens of percent in few, as Bremen's.
    d = grid["distributions"]["withdraw_share"]
    assert d["dist"] == "beta"
    share = stats.beta(d["a"], d["b"], d["lower"], d["upper"] - d["lower"])
    lo, mid, hi = share.ppf([0.05, 0.5, 0.95])
    assert 0.015 < mid < 0.02
    assert 0.1 < hi < 0.2
    # The sampler draws the same distribution, within (0, 1).
    x = draws.draw_setting(grid, "withdraw_share", draws.generator(2), 200_000)
    q = np.quantile(x, [0.05, 0.5, 0.95])
    np.testing.assert_allclose(q, [lo, mid, hi], rtol=0.05, atol=1e-4)
    assert x.min() > 0
    assert x.max() < 1


def test_pooled_withdrawn_shares_stay_within_zero_and_one(grid):
    # Pooling moves each stratum's share on the logit scale of its
    # support, so the shares stay within it.
    shares = []
    for i in range(500):
        with jax.enable_x64(True), handlers.seed(rng_seed=i):
            rv = REPORTING_STRATA.build(
                "pooled",
                "withdraw_share",
                {},
                grid=grid,
                setting="withdraw_share",
                n=8,
            )
            shares.extend(Parameters(grid).sample(rv))
    shares = np.asarray(shares)
    assert shares.min() > 0
    assert shares.max() < 1
    assert 0.01 < np.median(shares) < 0.03


def test_ascertainment_changes_are_drawn_by_stratum(grid, sims):
    menu = set(grid["temporal"]["ascertainment"]["chance"])
    lower = []
    for d, v in sims:
        n_s = d["n_places"] * d["n_ages"]
        own = v["asc_own_change"]
        assert len(own) == n_s
        for k in own:
            assert set([] if k == "static" else k.split("+")) <= menu
        if d["ascertainment_change_strata"] != "independent":
            assert set(own) == {d["ascertainment_change"]}
        related = d["ascertainment_change_strata"] != "shared" and n_s > 1
        assert len(v["asc_own_pattern"]) == (n_s if related else 0)
        assert len(v["asc_counts_sign"]) == n_s
        if d["ascertainment_counts"] in ("none", "shared"):
            assert len(set(v["asc_counts_sign"])) == 1
        lower += [s < 0 for s in v["asc_counts_sign"]]
    share = grid["shares"]["ascertainment_counts_lower"]
    assert abs(np.mean(lower) - share) < 0.05
    for d, v in _changes(grid, sims, "ascertainment", n=6):
        n_s = d["n_places"] * d["n_ages"]
        for key in ("asc_own_trend", "asc_own_step_at"):
            assert len(v[key]) == n_s
    for factor in (
        "ascertainment_change_strata",
        "ascertainment_change_switch",
        "ascertainment_counts",
    ):
        for level in grid["factors"][factor]:
            want = _weight(grid, factor, level)
            assert abs(_share(sims, factor, level) - want) < 0.05
