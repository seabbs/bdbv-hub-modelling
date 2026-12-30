"""The simulator's design and structure draws (`simulator.draws`).

Checked against the grid's own shares and sampling distributions. The
continuous parameters are the model's, sampled by the parts that use
them (`nowcastrenewal.components.parameters`); where a check is about
them, the part's parameter block or builder runs under a numpyro seed,
on the design-time structure, as it does in the model.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import jax
import numpy as np
import pytest
from numpyro import handlers
from scipy import stats

from nowcastfoundation.simulator import batch as sb
from nowcastfoundation.simulator import draws
from nowcastrenewal.components.parameters import Parameters
from nowcastrenewal.latent import parameters as latent_parameters
from nowcastrenewal.latent.simulate import place_rt
from nowcastrenewal.reporting import simulate as reporting
from nowcastrenewal.reporting.effects import weekday_profile
from nowcastrenewal.reporting.observation import OBSERVATION
from nowcastrenewal.reporting.parameters import reporting_delay_parameters
from nowcastrenewal.simulation.outbreak import frame_days

ROOT = Path(__file__).parents[3]
GRID_FILE = (
    ROOT
    / "packages"
    / "nowcastfoundation"
    / "config"
    / "finetune"
    / "grid.yaml"
)
OPTIONS = tuple(draws.read_grid(GRID_FILE)["max_delay_days"])


@pytest.fixture(scope="module")
def grid():
    return draws.read_grid(GRID_FILE)


def _sampled(fn, *args, seed=0, **kwargs):
    """Run a parameter block or a part's builder as the model does."""
    with jax.enable_x64(True), handlers.seed(rng_seed=seed):
        return fn(*args, **kwargs)


def _structure(grid, seed, i, weeks=None):
    """A design and its structure, keyed as the batch keys them."""
    d = draws.draw_design(grid, draws.generator(seed, i, 1), weeks=weeks)
    return d, draws.draw_structure(grid, d, draws.generator(seed, i, 2))


@pytest.fixture(scope="module")
def delays(grid):
    """Designs and their reporting delay's parameters, as the model's."""
    out = []
    for i in range(1_200):
        d, s = _structure(grid, 8, i)
        v = _sampled(
            reporting_delay_parameters,
            "reporting_delay",
            s,
            seed=i,
            grid=grid,
            design=d,
        )
        out.append((d, v))
    return out


def _scipy(d):
    match d["dist"]:
        case "lognormal":
            return stats.lognorm(d["sdlog"], scale=d["median"])
        case "normal":
            return stats.norm(d["mean"], d["sd"])
        case "halfnormal":
            return stats.halfnorm(scale=d["scale"])
        case "gamma":
            shape = (d["mean"] / d["sd"]) ** 2
            return stats.gamma(shape, scale=d["sd"] ** 2 / d["mean"])
        case "beta":
            return stats.beta(
                d["a"], d["b"], loc=d["lower"], scale=d["upper"] - d["lower"]
            )
        case "uniform":
            return stats.uniform(d["lower"], d["upper"] - d["lower"])
    raise AssertionError(d)


@pytest.mark.slow
def test_factor_levels_follow_their_weights(grid):
    rng = draws.generator(1)
    n = 20_000
    cells = [draws.draw_cell(grid, rng) for _ in range(n)]
    for name, levels in grid["factors"].items():
        w = np.asarray(list(levels.values()), dtype=float)
        p = w / w.sum()
        seen = Counter(c[name] for c in cells)
        assert set(seen) <= set(levels)
        for level, share in zip(levels, p, strict=True):
            se = np.sqrt(share * (1 - share) / n)
            assert abs(seen[level] / n - share) < 5 * se, (name, level)


def test_every_setting_follows_its_sampling_distribution(grid):
    rng = draws.generator(2)
    for name, d in grid["distributions"].items():
        x = draws.draw_setting(grid, name, rng, 5_000)
        assert stats.kstest(x, _scipy(d).cdf).pvalue > 1e-4, name
    assert isinstance(draws.draw_setting(grid, "gt_mean", rng), float)


def test_counts_are_their_base_plus_a_poisson_or_negative_binomial(grid):
    rng = draws.generator(3)
    for name, k in grid["counts"].items():
        x = draws.draw_count(grid, name, rng, 5_000)
        assert x.min() >= k["base"], name
        var = k["mean"] + k["mean"] ** 2 / k.get("size", np.inf)
        se = np.sqrt(max(var, 1e-9) / 5_000)
        assert abs(x.mean() - k["base"] - k["mean"]) < 5 * se + 1e-9, name
        # The variance is the Poisson's or the negative binomial's.
        if k["mean"] > 0:
            assert x.var() == pytest.approx(var, rel=0.15), name


def test_a_count_with_a_size_is_a_negative_binomial():
    grid = {"counts": {"n": {"base": 2, "mean": 10.0, "size": 1.5}}}
    x = draws.draw_count(grid, "n", draws.generator(31), 20_000)
    assert x.min() >= 2
    expected = stats.nbinom(1.5, 1.5 / 11.5)
    k = np.arange(60)
    seen = (x[:, None] - 2 <= k).mean(axis=0)
    assert np.abs(seen - expected.cdf(k)).max() < 0.02
    assert x.var() == pytest.approx(10 + 100 / 1.5, rel=0.1)


def test_the_strata_counts_reach_the_case_studies(grid):
    # Germany is 16 states by 6 age groups; Ebola in the DRC 26 provinces
    # of 519 health zones, a few provinces holding most of them.
    rng = draws.generator(32)
    n = 20_000

    def share(name, at_least):
        x = draws.draw_count(grid, name, rng, n)
        return float((x >= at_least).mean())

    assert share("places_by_ages", 16) > 0.05
    assert share("ages_by_places", 6) > 0.2
    assert share("places_concentrated", 60) > 0.2
    assert share("places_even", 30) > 0.02
    assert grid["regions"] >= 26
    # Most systems stay small or medium.
    assert share("places_even", 20) < 0.25
    assert share("places_by_ages", 20) < 0.05


def test_unknown_names_are_refused(grid):
    rng = draws.generator(4)
    with pytest.raises(KeyError):
        draws.draw_setting(grid, "nope", rng)
    with pytest.raises(KeyError):
        draws.draw_count(grid, "nope", rng)
    with pytest.raises(KeyError):
        draws.draw_share(grid, "nope", rng)


def test_keyed_generators_repeat_and_differ(grid):
    a = draws.draw_design(grid, draws.generator(7, 1, 2))
    b = draws.draw_design(grid, draws.generator(7, 1, 2))
    assert a == b
    others = [
        draws.draw_design(grid, draws.generator(7, 1, k)) for k in range(20)
    ]
    assert len({json.dumps(o, sort_keys=True) for o in others}) > 1


def test_designs_fit_the_budget_and_report_on_their_days(grid):
    rng = draws.generator(5)
    for _ in range(3_000):
        d = draws.draw_design(grid, rng)
        assert d["weeks"] >= grid["floors"]["weeks"]
        n_p, n_a = d["n_places"], d["n_ages"]
        if d["strata_link"] != "independent":
            shortest = min(grid["max_delay_days"])
            cells = draws.triangle_cells(n_p * n_a, d["weeks"], shortest)
            assert cells <= grid["max_triangle_cells"]
        else:
            m = grid["max_independent"]
            if d["strata"] == "places_ages":
                assert n_p == 2
                assert n_a <= m // 2
            if d["strata"] == "ages":
                assert n_a <= m
        days = d["report_weekdays"]
        match d["report_days"]:
            case "daily":
                assert days == "all"
            case "weekdays":
                assert days == "Monday;Tuesday;Wednesday;Thursday;Friday"
            case "fixed_days":
                got = days.split(";")
                assert len(got) in (2, 3)
                assert got == sorted(got, key=draws.WEEK.index)
                # Fixed report days fall on weekdays.
                assert set(got) <= set(draws.WEEK[:5])
            case "weekly":
                assert days in draws.WEEK
    assert draws.draw_design(grid, rng, weeks=9)["weeks"] == 9


def test_structure_has_the_engine_s_shapes(grid):
    rng = draws.generator(6)
    for _ in range(1_000):
        d = draws.draw_design(grid, rng)
        v = draws.draw_structure(grid, d, rng)
        n_p, n_s = d["n_places"], d["n_places"] * d["n_ages"]
        for key in ("obs_family", "delay_counts_sign", "asc_counts_sign"):
            assert len(v[key]) == n_s, key
        for key in ("place_lags", "place_region"):
            assert len(v[key]) == n_p, key
        assert sorted(v["mixing_order"]) == list(range(1, n_p + 1))
        assert v["waves"] >= 2
        assert len(v["quiet_places"]) < n_p
        cases = set(range(1, n_p + 1)) - set(v["quiet_places"])
        assert set(v["late_places"]) <= cases - {min(cases)}
        assert set(v["shock_places"]) <= cases
        assert (d["shocks"] == "none") <= (v["shock_places"] == [])
        assert len(v["shock_weeks"]) == len(v["shock_places"])
        assert len(v["shift_up"]) == len(v["shift_reactive"])
        # Each process's steps, drawn only when the component is on.
        for prefix, key in (
            ("delay_", "delay_change"),
            ("asc_", "ascertainment_change"),
            ("inc_", "incubation_change"),
        ):
            on = "steps" in d[key].split("+")
            assert bool(v[f"{prefix}pattern"]["step_sign"]) == on
            assert len(v[f"{prefix}own_change"]) == n_s
        assert 0 <= v["offset"] <= 6
        if d["window"] == "early":
            assert v["n_variants"] == 0
    one = draws.draw_structure(grid, {**d, "offset": 3}, rng)
    assert one["offset"] == 3


def test_parameters_have_the_engine_s_shapes(grid):
    # The parameter blocks and the parts' builders, run as the model runs
    # them, give each stratum and place its values, smooth knots over the
    # series, the longest delay and the horizon, and every value in range.
    kinds = tuple(grid["factors"]["trajectory"])
    for i in range(4):
        d, v = _structure(grid, 61, i, weeks=8)
        n_p, n_s = d["n_places"], d["n_places"] * d["n_ages"]
        with jax.enable_x64(True), handlers.seed(rng_seed=i):
            v.update(
                latent_parameters.generation_time_parameters("g", v, grid=grid)
            )
            v.update(reporting_delay_parameters("d", v, grid=grid, design=d))
            for block in (
                latent_parameters.strata_parameters,
                latent_parameters.incubation_parameters,
                latent_parameters.ascertainment_parameters,
            ):
                v.update(block("block", v, grid=grid, design=d))
            n = frame_days(v["weeks"], v["max_delay"])
            v.update(
                place_rt(
                    "rt", v, grid=grid, design=d, kinds=kinds, horizon=n
                ).values
            )
            strata = sb._strata(d)
            frame = reporting.reporting_frame(
                v, n, [x["place"] for x in strata], [x["age"] for x in strata]
            )
            expected = reporting.reporting_expectation(
                "e",
                v,
                grid=grid,
                frame=frame,
                design=d,
                max_delay=v["max_delay"],
            )
            v.update(expected.values)
            observed = OBSERVATION.build(
                d["observation"],
                "o",
                v,
                grid=grid,
                design=d,
                onsets=np.ones((n, n_s)),
                max_delay=v["max_delay"],
            )
            v.update(observed.values)
            revisions = reporting.report_revisions(
                "r",
                v,
                grid=grid,
                design=d,
                frame=frame,
                reports=expected.reports,
            )
            if revisions is not None:
                v.update(revisions.values)
                for key in ("withdraw_share", "withdraw_at", "revise_keep"):
                    assert len(v[key]) == n_s, key
        for key in ("ascertainment", "incubation_mean", "obs_sqrt_phi"):
            assert len(v[key]) == n_s, key
        assert len(v["population"]) == n_p
        span = d["weeks"] + max(OPTIONS) // 7 + 6
        for prefix, key in (
            ("rt_", "rt_change"),
            ("delay_", "delay_change"),
            ("asc_", "ascertainment_change"),
            ("inc_", "incubation_change"),
        ):
            on = "smooth" in d[key].split("+")
            assert len(v[f"{prefix}smooth"]) == (span + 1 if on else 0)
        assert len(v["wave_scale"]) == v["waves"] + 1
        assert len(v["shock_at"]) == len(v["shock_mult"])
        assert len(v["shock_at"]) == len(v["shock_places"])
        assert all(0 < a < 1 for a in v["ascertainment"])
        assert v["delay_jitter_sd"] > 0
        assert v["report_cap_days"] > 0
        assert 0.4 <= v["report_stop_at"] <= 0.95
        assert v["max_delay"] in OPTIONS


def test_the_longest_delay_fits_the_budget(grid, delays):
    for d, v in delays:
        assert v["max_delay"] in OPTIONS
        if d["strata_link"] != "independent":
            n_s = d["n_places"] * d["n_ages"]
            cells = draws.triangle_cells(n_s, d["weeks"], v["max_delay"])
            assert cells <= grid["max_triangle_cells"]


def test_the_longest_delay_is_the_first_option_past_the_99th_centile():
    options = (21, 28, 42, 56, 84, 126)
    assert draws.max_delay_for(5, options) == 21
    assert draws.max_delay_for(21, options) == 21
    assert draws.max_delay_for(21.5, options) == 28
    assert draws.max_delay_for(57, options) == 84
    assert draws.max_delay_for(100, options) == 126
    assert draws.max_delay_for(500, options) == 126
    # R's qgeom counts failures: qgeom(0.99, 0.5) is 6.
    assert draws.delay_q99("none", {"delay_mean": 1.0}) == 6


def test_long_delay_tails_are_a_real_share(delays):
    """Over a sixth of draws have a 99% delay of 60 days or more (Germany's
    is 61 to 81), some with a fast head as well, and the longest delay
    reaches the grid's last option. The lognormal tail is trimmed,
    so fast-head long-tail lognormals are fewer, but still a real share."""
    q99, head, longest = [], [], []
    for d, v in delays:
        parametric = d["delay_form"] != "non_parametric"
        family = d["delay_family"] if parametric else "none"
        q = draws.delay_q99(family, v)
        q99.append(q)
        if family == "lognormal":
            p0 = stats.lognorm.cdf(1, v["delay_sdlog"], scale=v["delay_median"])
            head.append(p0 >= 0.2 and q >= 60)
        longest.append(v["max_delay"])
    q99 = np.asarray(q99)
    assert np.mean(q99 >= 60) > 0.15
    assert np.mean(q99 >= 120) > 0.04
    assert np.mean(head) > 0.05
    assert max(OPTIONS) in longest


def test_incubation_is_wide_with_a_drawn_cv_and_family(grid):
    # Infection to reference: cholera-like 1-2 d to Ebola-like 9-12 d and
    # infection to admission 10-15 d.
    d = _scipy(grid["distributions"]["incubation_mean"])
    lo, hi = d.ppf([0.025, 0.975])
    assert lo < 2
    assert hi > 20
    assert "incubation_cv" not in grid["constants"]
    assert set(grid["factors"]["incubation_family"]) == {"gamma", "lognormal"}
    cv = _scipy(grid["distributions"]["incubation_cv"]).ppf([0.025, 0.975])
    assert cv[0] < 0.3
    assert cv[1] > 0.9


def test_incubation_varies_by_place_and_age(grid):
    seen = 0
    for i in range(60):
        # Its change over time is checked in `test_draws_temporal`.
        d = draws.draw_design(grid, draws.generator(21, i, 1), weeks=8)
        d.update(incubation_change="static", incubation_change_strata="shared")
        s = draws.draw_structure(grid, d, draws.generator(21, i, 2))
        v = _sampled(
            latent_parameters.incubation_parameters,
            "incubation",
            s,
            seed=i,
            grid=grid,
            design=d,
        )
        assert d["incubation_family"] in ("gamma", "lognormal")
        assert v["incubation_cv"] > 0
        n_p, n_a = d["n_places"], d["n_ages"]
        m = np.log(np.asarray(v["incubation_mean"])).reshape(n_p, n_a)
        # A place effect plus an age effect (strata are places, then ages).
        fit = m.mean(1, keepdims=True) + m.mean(0, keepdims=True) - m.mean()
        np.testing.assert_allclose(m, fit, atol=1e-9)
        if n_p > 1 and n_a > 1:
            seen += 1
            assert np.ptp(m.mean(1)) > 0
            assert np.ptp(m.mean(0)) > 0
    assert seen > 8


def test_settling_and_oscillating_paths_are_common(grid):
    # Slow declines to R = 1 and oscillation around it are
    # common shapes, in every window; each trajectory has a rising
    # counterpart for early outbreaks not brought under control.
    levels = grid["factors"]["trajectory"]
    assert set(draws.RISING_PATH) == set(levels)
    total = sum(levels.values())
    assert levels["controlled"] / total >= 0.2
    assert levels["oscillating"] / total >= 0.15
    rng = draws.generator(31)
    paths = []
    for _ in range(2_000):
        d = draws.draw_design(grid, rng)
        if d["window"] == "established":
            paths.append(draws.draw_structure(grid, d, rng)["path"])
    assert paths.count("controlled") / len(paths) > 0.15


def test_spike_pieces_are_rare_and_small(grid):
    # Shifts, reactive shifts, variants and independent place R are what
    # give R spikes; they stay, rarer and smaller.
    # Shifts are R's steps (`temporal`): in half of sims, 1.4 on average
    # when on, so 0.7 a sim as before.
    rt = grid["temporal"]["rt"]["chance"]["steps"]
    assert rt <= 0.5
    assert rt * (1 + grid["temporal"]["extra_steps"]) < 1
    assert grid["shares"]["reactive"] <= 0.5
    assert grid["rates"]["variants_per_year"] <= 1.5
    place = grid["factors"]["place_rt"]
    assert place["independent"] == min(place.values())
    assert place["correlated"] == max(place.values())
    size = _scipy(grid["distributions"]["shift_size"])
    assert size.ppf(0.975) < np.log(1.7)


def test_controlled_paths_start_near_r_1_8(grid):
    # Slow declines from about R = 1.8 to 1: a controlled path's amplitude
    # is the log of its starting R, sampled by R's builder.
    kinds = tuple(grid["factors"]["trajectory"])
    starts = []
    for i in range(2_000):
        d, s = _structure(grid, 32, i, weeks=8)
        if s["path"] != "controlled":
            continue
        s.update(gt_mean=7.0, gt_cv=0.6)
        rt = _sampled(
            place_rt,
            "rt",
            s,
            seed=i,
            grid=grid,
            design=d,
            kinds=kinds,
            horizon=56,
        )
        starts.append(np.exp(rt.values["amplitude"]))
        if len(starts) == 60:
            break
    assert len(starts) == 60
    assert 1.65 < np.median(starts) < 1.95
    assert np.quantile(starts, 0.025) > 1.2
    assert np.quantile(starts, 0.975) < 2.8


def test_reporting_delay_shapes_are_not_capped_at_2(grid):
    # The joint model reports any gamma shape, so the shape below
    # 2 that epinowcast's simulate branch needed is gone.
    assert grid["distributions"]["delay_shape"]["dist"] == "lognormal"
    shape = _scipy(grid["distributions"]["delay_shape"])
    assert shape.ppf(0.995) > 2
    assert shape.ppf(0.025) < 0.3


def test_strata_mostly_deviate_moderately_from_a_shared_path(grid):
    # Moderate strata deviations. Strata are mostly linked
    # (one outbreak), not each an outbreak of its own.
    link = grid["factors"]["strata_link"]
    assert link["independent"] / sum(link.values()) <= 0.25
    coupling = _scipy(grid["distributions"]["coupling"])
    assert coupling.ppf(0.025) >= 0.5


def test_oscillating_paths_come_in_every_window(grid):
    rng = draws.generator(41)
    by_window = Counter()
    oscillating = Counter()
    for _ in range(4_000):
        d = draws.draw_design(grid, rng)
        v = draws.draw_structure(grid, d, rng)
        by_window[d["window"]] += 1
        oscillating[d["window"]] += v["path"] == "oscillating"
    for window in ("early", "established", "endemic"):
        assert oscillating[window] / by_window[window] > 0.05, window


def test_reporting_delays_centre_on_a_month_with_short_and_long_tails(
    delays,
):
    # The per-sim 99th centile delay centres on 30-40 days, with real mass
    # at Germany's ~69 days (40-90), a fair share of short delays (within
    # two weeks) and a long tail (90 days or more) kept small.
    q99 = []
    for d, v in delays:
        parametric = d["delay_form"] != "non_parametric"
        family = d["delay_family"] if parametric else "none"
        q99.append(draws.delay_q99(family, v))
    q99 = np.asarray(q99)
    assert 30 <= np.median(q99) <= 40
    assert np.mean((q99 >= 40) & (q99 <= 90)) >= 0.25
    assert np.mean(q99 <= 14) >= 0.12
    assert np.mean(q99 >= 90) <= 0.2


def test_a_third_of_sims_jitter_their_delay(grid):
    # The jitter's sd is a parameter of every sim (checked with the
    # reporting parts in `test_parameters_have_the_engine_s_shapes`).
    rng = draws.generator(44)
    on = [
        draws.draw_design(grid, rng)["delay_jitter"] == "yes"
        for _ in range(1_500)
    ]
    assert abs(np.mean(on) - 1 / 3) < 0.05


def test_places_sit_in_one_or_several_uneven_regions(grid):
    rng = draws.generator(43)
    seen, uneven = set(), 0
    for _ in range(2_000):
        d = draws.draw_design(grid, rng)
        v = draws.draw_structure(grid, d, rng)
        n_p, k = int(d["n_places"]), v["n_regions"]
        region = v["place_region"]
        assert len(region) == n_p
        if n_p < 4 or d["regions"] == "one":
            assert k == 1
        else:
            assert 2 <= k <= min(grid["regions"], n_p // 2)
        if n_p >= 4:
            seen.add(k)
        # Every region has a place; sizes are uneven, as provinces are.
        sizes = np.bincount(region, minlength=k + 1)[1:]
        assert sizes.min() >= 1
        uneven += int(sizes.max() - sizes.min() > 1)
    assert {1, 2, 3, 4, 5, 6, 10} <= seen
    assert uneven > 100


def test_half_of_sims_draw_a_structured_weekday_pattern(grid):
    # Structured patterns (weekend dip, first-day catch-up, Friday surge,
    # quiet day, weekdays high, combined) in half of sims, free otherwise.
    # The parts and their days are drawn at design time; their sizes are
    # parameters, sampled as the reporting parts sample them.
    shaped, profiles = [], []
    for i in range(300):
        _, v = _structure(grid, 11, i)
        shaped.append("reference_dow_parts" in v)
        if shaped[-1]:
            for kind in ("reference", "report"):
                parts = v[f"{kind}_dow_parts"]
                sizes = _sampled(
                    Parameters(grid),
                    "weekday_pattern_size",
                    len(parts),
                    seed=i,
                    site=f"{kind}_dow_sizes",
                )
                p = weekday_profile(parts, sizes)
                assert abs(p.mean()) < 1e-9
                assert abs(p.std() - 1) < 1e-9
                profiles.append(p)
            assert v["weekday_noise"] == grid["weekday_noise"]
    assert abs(np.mean(shaped) - grid["shares"]["weekday_pattern"]) < 0.08
    # Drawn per sim, not one fixed shape.
    distinct = {tuple(np.round(p, 6)) for p in profiles}
    assert len(distinct) > len(profiles) // 2


def _profile(grid, seed):
    """A structured weekday profile: drawn parts, sizes from the grid."""
    rng = np.random.default_rng(seed)
    parts = draws.weekday_parts(grid, rng)
    sizes = draws.draw_setting(grid, "weekday_pattern_size", rng, len(parts))
    return weekday_profile(parts, sizes)


@pytest.mark.parametrize(
    ("part", "check"),
    [
        # Saturday, Sunday, both, Sunday and Monday, or Monday low.
        ("weekend_dip", lambda p: int(np.argmin(p)) in (5, 6, 0)),
        (
            "monday_dip",
            lambda p: np.isclose(p[6], p[0]) and p[0] < p[1:6].min(),
        ),
        ("friday_surge", lambda p: p[4] == p.max()),
        ("weekdays_high", lambda p: p[:5].min() > p[5:].max()),
    ],
)
def test_each_pattern_part_has_its_shape(grid, part, check):
    one = {**grid, "weekday_patterns": [part]}
    for seed in range(20):
        assert check(_profile(one, seed))


def test_first_day_catch_up_follows_the_dip(grid):
    one = {
        **grid,
        "weekday_patterns": ["weekend_dip", "first_day_catch_up"],
        "shares": {**grid["shares"], "weekday_pattern_part": 1.0},
    }
    for seed in range(40):
        p = _profile(one, seed)
        low = [int(d) for d in np.flatnonzero(np.isclose(p, p.min()))]
        assert set(low) <= {5, 6, 0}
        # The day after the run of low days, read round the week: Tuesday
        # after a Sunday and Monday dip, not Monday.
        after = next((d + 1) % 7 for d in low if (d + 1) % 7 not in low)
        assert np.argmax(p) == after


def test_unknown_weekday_pattern_parts_are_refused(grid):
    with pytest.raises(ValueError, match="unknown weekday pattern"):
        draws.weekday_parts(
            {**grid, "weekday_patterns": ["holiday"]}, np.random.default_rng(0)
        )
    with pytest.raises(ValueError, match="unknown weekday pattern"):
        weekday_profile([{"part": "holiday"}], [1.0])


def test_some_sims_cap_their_delay_stop_reporting_or_revise(grid):
    # The cap's days and the stop's place are parameters of every sim
    # (checked in `test_parameters_have_the_engine_s_shapes`).
    rng = draws.generator(45)
    cap, stop, revise = [], [], []
    for _ in range(1_500):
        d = draws.draw_design(grid, rng)
        cap.append(d["report_cap"] == "yes")
        stop.append(d["report_stop"] == "yes")
        revise.append(d["revisions"] == "yes")
    assert abs(np.mean(cap) - 0.25) < 0.05
    assert abs(np.mean(stop) - 0.05) < 0.025
    assert abs(np.mean(revise) - 0.15) < 0.04
