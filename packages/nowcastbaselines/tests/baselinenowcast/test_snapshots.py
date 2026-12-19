"""Snapshot extension and hub weeks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from bnc_helpers import RECON, ZEROS, ZEROS_PMF, read, read_vec
from scipy.optimize import nnls

from nowcastbaselines.baselinenowcast import (
    fill_row,
    growth,
    hub_week_matrix,
    hub_weeks,
    log_factors,
    pair_sums,
    window_pairs,
)


def test_hub_week_matrix_uses_sunday_to_saturday_weeks() -> None:
    first = "2026-07-05"  # a Sunday
    w, sats = hub_week_matrix(first, 17)
    assert w.shape == (3, 17)
    assert [str(s) for s in sats] == ["2026-07-11", "2026-07-18", "2026-07-25"]
    np.testing.assert_array_equal(w.sum(1), [7, 7, 3])
    w2, sats2 = hub_week_matrix("2026-07-08", 17)
    assert str(sats2[0]) == "2026-07-11"
    assert w2[0].sum() == 4
    assert w2.sum() == 17
    np.testing.assert_array_equal(w2.sum(0), np.ones(17))


def test_hub_weeks_give_12_horizons_at_a_saturday_and_13_otherwise() -> None:
    d = 84
    n_ref = 250
    for cutoff, expected in (("2026-10-24", 12), ("2026-10-16", 13)):
        first = pd.Timestamp(cutoff) - pd.Timedelta(days=n_ref - 1)
        t = np.arange(n_ref)[:, None]
        dl = np.arange(d + 1)[None, :]
        mask = (t + dl) <= n_ref - 1
        agg = hub_weeks(first.date())
        _, m = agg(np.where(mask, 1.0, 0.0), mask)
        assert int((~m.all(axis=1)).sum()) == expected
        # The cut-off week holds only days up to the cut-off.
        w, _ = hub_week_matrix(first.date(), n_ref)
        assert w[-1].sum() == {"2026-10-24": 7, "2026-10-16": 6}[cutoff]


def test_hub_weeks_sum_days_and_propagate_unobserved() -> None:
    first = "2026-07-05"
    n = 16
    v = np.ones((n, 2))
    m = np.ones((n, 2), bool)
    m[-1, 1] = False
    out, ok = hub_weeks(first)(v, m)
    np.testing.assert_allclose(np.asarray(out)[:, 0], [7, 7, 2])
    np.testing.assert_array_equal(ok[:, 1], [True, True, False])
    assert ok[:, 0].all()


# ---- E1: skipped cells in the chain ladder ratio of sums ---------------


def _recon() -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """A right-truncated triangle as daily release snapshots."""
    tri = read("recon", "tri")
    d, n, n_use = RECON
    t = np.arange(n)
    counts = np.zeros((1, n, n))
    for r in range(n):
        for day in range(r + 1):
            counts[0, r, day] = np.nansum(tri[day, : r - day + 1])
    observed = (t[None, :] <= t[:, None]) & (t[None, :] >= n - n_use)
    return counts, observed, t, d, n, n_use


def test_daily_snapshots_reduce_to_estimate_delay() -> None:
    counts, observed, cut, d, _, _ = _recon()
    pairs, steps = window_pairs(cut, d)
    assert set(steps) == {1}
    num, den = pair_sums(counts, observed, cut, pairs, d)
    assert bool(jnp.all(jnp.sum(den, axis=1) > 0))
    g = growth(log_factors(num, den, steps), np.arange(d + 1), d)[0]
    np.testing.assert_allclose(g[d], 1.0)
    np.testing.assert_allclose(
        np.cumsum(read_vec("recon", "pmf"))[:d], 1.0 / g[:d], rtol=1e-12
    )


def test_daily_snapshots_reproduce_the_filled_row_totals() -> None:
    counts, observed, cut, d, n, n_use = _recon()
    pairs, steps = window_pairs(cut, d)
    num, den = pair_sums(counts, observed, cut, pairs, d)
    rows = np.arange(n - n_use, n)
    g = growth(log_factors(num, den, steps), n - 1 - rows, d)[0]
    got = counts[0, n - 1, rows] * g
    np.testing.assert_allclose(got, read_vec("recon", "row_totals"), rtol=1e-12)


def test_pair_sums_skip_cells_unobserved_in_either_release() -> None:
    # Three releases (cut-offs on days 2, 4 and 5) of two places with a
    # delay window of 3. Day 1 is missing from release 1, so the pair
    # sums skip it at age 1 of pair 0; release 1 reports 0 on day 4, a
    # zero denominator at age 0 of pair 1. Junk fills unobserved cells.
    j = 12345.0
    one = [
        [5, 6, 7, j, j, j],
        [6, j, 9, 4, 0, j],
        [6, 9, 11, 6, 3, 1],
    ]
    counts = np.array([one, np.multiply(one, 2)], dtype=float)
    observed = np.array(
        [[1, 1, 1, 0, 0, 0], [1, 0, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], bool
    )
    cut = np.array([2, 4, 5])
    num, den = pair_sums(counts, observed, cut, np.arange(2), 3)
    # Age x of pair p is day cut[p] - x in releases p and p + 1.
    want_num = np.array([[9.0, 0, 6], [3, 6, 11]])
    want_den = np.array([[7.0, 0, 5], [0, 4, 9]])
    np.testing.assert_array_equal(num, [want_num, 2 * want_num])
    np.testing.assert_array_equal(den, [want_den, 2 * want_den])


def _toy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nan = 99999.0  # unobserved cells hold junk
    r0 = [10, 8, 5] + [nan] * 5
    r1 = [12, 10, 9, 7, 0] + [nan] * 3
    r2 = [13, 11, 10, 9, 2, 3, 4, 1]
    counts = np.array([[r0, r1, r2]], float)
    cut = np.array([2, 4, 7])
    observed = np.arange(8)[None, :] <= cut[:, None]
    return counts, observed, cut


def test_pairs_of_equal_step_are_summed_before_the_ratio() -> None:
    counts = np.array([[[4.0, 2.0, 0, 0], [5, 3, 0, 0], [6, 4, 1, 0]]])
    observed = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    cut = np.array([1, 2, 3])
    pairs, _ = window_pairs(cut, 3)
    num, den = pair_sums(counts, observed, cut, pairs, 3)
    g = log_factors(num, den, [1, 1])
    # Age 0 has the cell of pair 0 only, the other is unobserved.
    np.testing.assert_allclose(np.exp(g[0]), [3 / 2, 9 / 7, 6 / 5])


def test_the_longest_gap_gives_no_pair_but_keeps_its_counts() -> None:
    counts = np.ones((1, 2, 60))
    observed = np.ones((2, 60), bool)
    cut = np.array([0, 50])
    pairs, _ = window_pairs(cut, 42)
    assert len(pairs) == 0
    _, den = pair_sums(counts, observed, cut, [0], 42)
    assert float(den.sum()) == 1.0
    assert counts.sum() == 120


def test_chain_vmaps_over_locations() -> None:
    counts, observed, cut = _toy()
    both = np.concatenate([counts, 2 * counts])
    pairs, _ = window_pairs(cut, 4)
    num, den = pair_sums(both, observed, cut, pairs, 4)
    g = log_factors(num, den, [2, 3])
    # Doubling every count leaves every ratio, so the delay, the same.
    np.testing.assert_allclose(g[0], g[1], atol=1e-12)
    single = jax.vmap(
        lambda c: pair_sums(c[None], observed, cut, pairs, 4)[0][0]
    )(jnp.asarray(both))
    np.testing.assert_allclose(single, np.asarray(num))


def test_gaps_7_8_and_9_recover_one_daily_delay() -> None:
    d = 12
    true = np.array([0.6, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05, 0.04, 0, 0.02, 0, 0])
    total = np.concatenate([[0.0], np.cumsum(true)])
    cut = np.array([9, 16, 24, 33])
    n_day = 34
    counts = np.zeros((1, len(cut), n_day))
    for r, c in enumerate(cut):
        age = np.clip(c - np.arange(n_day), 0, d)
        share = np.exp(total[age] - total[d])
        counts[0, r] = np.where(c >= np.arange(n_day), 1e4 * share, 0)
    observed = np.arange(n_day)[None, :] <= cut[:, None]
    pairs, gaps = window_pairs(cut, d)
    np.testing.assert_array_equal(gaps, [7, 8, 9])
    num, den = pair_sums(counts, observed, cut, pairs, d)
    g = log_factors(num, den, gaps)
    np.testing.assert_allclose(g[0], true, atol=1e-9)
    # Growth to final is the sum of the delay from the age on.
    np.testing.assert_allclose(
        growth(g, np.arange(d), d)[0], np.exp(total[d] - total[:d])
    )


def test_the_delay_is_never_negative() -> None:
    num = np.array([[[10.0, 4.0, 5.0]]])
    den = np.array([[[5.0, 5.0, 5.0]]])
    g = log_factors(num, den, [1])
    # Age 1 fell from 5 to 4, which is no removal in the delay.
    np.testing.assert_allclose(g[0], [np.log(2), 0, 0])


# Haut Uele, release of 15 Nov against 22 Nov (8 days apart), ages 0 to 6
# at 15 Nov. Ages 1, 2 and 4 show 0 and gain 4, 2 and 9 cases.
HU_DEN = np.array([3.0, 0, 0, 1, 0, 4, 4])
HU_NUM = np.array([4.0, 4, 2, 6, 9, 7, 5])


def test_a_day_shown_as_0_passes_its_later_cases_to_the_next_age() -> None:
    from nowcastbaselines.baselinenowcast.delays import delay_equations

    d = 15
    den = np.zeros((1, 1, d))
    num = np.zeros((1, 1, d))
    den[0, 0, :7], num[0, 0, :7] = HU_DEN, HU_NUM
    rows, later, earlier = delay_equations(num, den, [8])
    fitted = earlier[0] > 0
    # Every one of the 37 later cases is in an equation, the 15 the days
    # shown as 0 gained among them, over the 12 shown at 15 Nov.
    assert later[0, fitted].sum() == 37
    assert earlier[0, fitted].sum() == 12
    # Ages 1 and 2 join age 3 (12 of 1) and age 4 joins age 5 (16 of 4).
    np.testing.assert_array_equal(later[0, fitted], [4, 12, 16, 5])
    np.testing.assert_array_equal(earlier[0, fitted], [3, 1, 4, 4])
    # A band's row is its ages' rows of growth over the 8 days, weighted
    # by their later cases.
    span = (np.arange(d)[None, :] >= np.arange(7)[:, None]) & (
        np.arange(d)[None, :] < np.arange(7)[:, None] + 8
    )
    np.testing.assert_allclose(
        rows[0, fitted][1], (4 * span[1] + 2 * span[2] + 6 * span[3]) / 12
    )
    np.testing.assert_allclose(rows[0, fitted][0], span[0])


def _old_log_factors(num: np.ndarray, den: np.ndarray, gaps: list[int]):
    """The fit that leaves out each gap and age with no denominator."""
    gaps_ = np.asarray(gaps)
    uniq = np.unique(gaps_)
    member = (gaps_[:, None] == uniq[None, :]).astype(float)
    n_sum = np.einsum("lpa,ps->lsa", num, member)
    d_sum = np.einsum("lpa,ps->lsa", den, member)
    d = num.shape[2]
    j = np.arange(d)[None, None, :]
    lo = np.arange(d)[None, :, None]
    rows = ((j >= lo) & (j < lo + uniq[:, None, None])).reshape(-1, d)
    g = np.zeros((num.shape[0], d))
    for n in range(num.shape[0]):
        w = d_sum[n].ravel()
        seen = w > 0
        y = np.log(np.where(seen, n_sum[n].ravel() / np.where(seen, w, 1), 1))
        g[n] = nnls(rows * np.sqrt(w)[:, None], y * np.sqrt(w))[0]
    return g


def test_with_no_day_shown_as_0_the_fit_is_the_ratio_fit() -> None:
    rng = np.random.default_rng(1)
    den = rng.integers(1, 20, size=(3, 4, 12)).astype(float)
    num = den + rng.integers(0, 10, size=den.shape)
    # A day that shows 0 and gains nothing changes nothing.
    num[0, :, 5] = den[0, :, 5] = 0.0
    num[1, 2, 7] = den[1, 2, 7] = 0.0
    gaps = [2, 3, 3, 5]
    np.testing.assert_allclose(
        log_factors(num, den, gaps),
        _old_log_factors(num, den, gaps),
        atol=1e-12,
    )


def test_a_pair_past_the_window_keeps_only_its_days_with_a_count() -> None:
    # A gap longer than the window, the fallback pairs, measures each
    # age's share directly, from one stale pair: its days shown as 0 give
    # no equation, as before.
    d = 10
    den = np.zeros((1, 1, d))
    num = np.zeros((1, 1, d))
    den[0, 0, :7], num[0, 0, :7] = HU_DEN, HU_NUM
    dropped = np.where(den > 0, num, 0.0)
    np.testing.assert_allclose(
        log_factors(num, den, [50]),
        _old_log_factors(dropped, den, [50]),
        atol=1e-12,
    )


def test_fill_row_matches_r_apply_delay_on_zero_rows() -> None:
    tri, pmf = ZEROS, ZEROS_PMF
    want = np.cumsum(read("zeros", "apply"), axis=1)
    cdf = np.cumsum(pmf)
    for row in np.flatnonzero(np.isnan(tri).any(axis=1)):
        a = int(np.flatnonzero(~np.isnan(tri[row])).max())
        got = [
            fill_row(np.nansum(tri[row]), cdf[a : b + 1])
            for b in range(a, cdf.size)
        ]
        np.testing.assert_allclose(got, want[row, a:], rtol=1e-12)
