"""Revisions of reported counts (`reporting.revisions`).

No external tool computes these revisions, so `revise` is checked on a
hand-worked case and `Revisions` on what revisions must leave alone.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from numpyro import handlers

from nowcastrenewal.reporting.revisions import Revisions, revise

G, T, D = 3, 30, 8
VALUES = {
    "revise_over": [0.05, 0.2, 0.1],
    "revise_move": [0.1, 0.3, 0.05],
    "revise_keep": [3.0, 14.0, 6.6],
}


def _counts() -> np.ndarray:
    rng = np.random.default_rng(7)
    y = rng.poisson(4.0, (G, T, D)).astype(float)
    t = np.arange(T)[:, None] + np.arange(D)[None, :]
    y[:, t > T - 1] = 0
    # The first reference day and the last report day have reports, so the
    # engine's first and last dates are the triangle's.
    y[:, 0, 0] = 3
    y[:, T - D, D - 1] = 2
    return y


COUNTS = _counts()


def test_revise_moves_errs_and_corrects_by_hand() -> None:
    # Two cells of one stratum, ten days. Cell (t=2, d=1), report day 3:
    # 5 cases, 2 in error, 1 moved a day earlier, corrected 3 days later
    # (day 6). Cell (t=8, d=1), report day 9, the last: 4 cases, 1 in
    # error, 2 moved 3 days later; the correction and the move are
    # clipped to day 9, so they cancel there. Exact.
    counts = np.zeros((1, 10, 3))
    errors, moved, shift = (np.zeros_like(counts) for _ in range(3))
    counts[0, 2, 1], errors[0, 2, 1], moved[0, 2, 1], shift[0, 2, 1] = (
        5,
        2,
        1,
        -1,
    )
    counts[0, 8, 1], errors[0, 8, 1], moved[0, 8, 1], shift[0, 8, 1] = (
        4,
        1,
        2,
        3,
    )
    out = np.asarray(revise(counts, errors, moved, shift, [3.0]))
    want = np.zeros((1, 10, 10))
    want[0, 2, 3] = 5 + 2 - 1
    want[0, 2, 6] = -2 + 1
    want[0, 1, 3] = 1
    want[0, 1, 6] = -1
    want[0, 8, 9] = 4
    np.testing.assert_array_equal(out, want)


def test_corrections_wait_for_the_next_report_day() -> None:
    # As the hand-worked case's first cell, but day 6 and 7 are not
    # report days: the correction is released on day 8. A correction with
    # no report day before the last day falls on the last day (9).
    counts = np.zeros((1, 10, 3))
    errors, moved, shift = (np.zeros_like(counts) for _ in range(3))
    counts[0, 2, 1], errors[0, 2, 1], moved[0, 2, 1], shift[0, 2, 1] = (
        5,
        2,
        1,
        -1,
    )
    counts[0, 4, 1], errors[0, 4, 1], shift[0, 4, 1] = 3, 1, 1
    reports = np.array([[1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0]])
    out = np.asarray(
        revise(counts, errors, moved, shift, [3.0], reports=reports)
    )
    want = np.zeros((1, 10, 10))
    want[0, 2, 3] = 5 + 2 - 1
    want[0, 2, 8] = -2 + 1
    want[0, 1, 3] = 1
    want[0, 1, 8] = -1
    # Cell (t=4, d=1), report day 5: corrected at 8, the next report day.
    want[0, 4, 5] = 3 + 1
    want[0, 4, 8] = -1
    np.testing.assert_array_equal(out, want)
    # Past the last report day (8), a correction falls on the last day.
    late = np.zeros((1, 10, 3))
    late_err = np.zeros_like(late)
    late[0, 7, 1], late_err[0, 7, 1] = 2, 1
    out = np.asarray(
        revise(late, late_err, np.zeros_like(late), np.ones_like(late), [1.0],
               reports=reports)
    )  # fmt: skip
    assert out[0, 7, 8] == 3
    assert out[0, 7, 9] == -1


def test_revisions_release_only_on_report_days() -> None:
    # Weekdays only (days 5 and 6 of each week off): every revised
    # increment is on a report day, or the last day.
    reports = np.tile((np.arange(T + D) % 7 < 5).astype(int), (G, 1))
    r = np.arange(T)[:, None] + np.arange(D)[None, :]
    on = np.where(r < T, reports[0][np.minimum(r, T - 1)], 0)
    y = COUNTS * on[None]
    rev = Revisions("revisions", 0.3, 0.3, 4.0, reports=reports)
    with handlers.seed(rng_seed=1):
        out = np.asarray(rev(counts=y))
    released = np.abs(out).sum(axis=(0, 1)) > 0
    off = reports[0, :T] == 0
    off[T - 1] = False
    assert released.any()
    assert not released[off].any()
    np.testing.assert_allclose(out.sum(axis=2), y.sum(axis=2))


def test_revisions_leave_the_final_counts() -> None:
    rev = Revisions("revisions", 0.3, 0.3, 5.0)
    with handlers.seed(rng_seed=1):
        out = np.asarray(rev(counts=COUNTS))
    # By the last report day each reference day has its unrevised total,
    # and cumulative counts by report day never go below zero.
    np.testing.assert_allclose(out.sum(axis=2), COUNTS.sum(axis=2))
    assert np.all(np.cumsum(out, axis=2) >= -1e-9)


def test_error_rates_above_one_withdraw_only_what_was_added() -> None:
    # The error rate has no upper bound: in the rare tail it exceeds 1,
    # so more cases are reported in error than in fact. Each withdrawal
    # removes only errors added earlier, so cumulative counts never go
    # below zero and end at the unrevised totals.
    rev = Revisions("revisions", [1.5, 3.0, 8.0], 0.3, [2.0, 5.0, 14.0])
    with handlers.seed(rng_seed=2):
        out = np.asarray(rev(counts=COUNTS))
    np.testing.assert_allclose(out.sum(axis=2), COUNTS.sum(axis=2))
    assert np.all(np.cumsum(out, axis=2) >= -1e-9)
    assert (out < 0).any()


def test_no_revisions_is_the_triangle_by_report_day() -> None:
    zero = jnp.zeros_like(COUNTS)
    out = np.asarray(
        revise(COUNTS, zero, zero, jnp.ones_like(COUNTS), [1.0] * G)
    )
    want = np.zeros((G, T, T))
    for dd in range(D):
        tt = np.arange(T - dd)
        want[:, tt, tt + dd] = COUNTS[:, tt, dd]
    np.testing.assert_allclose(out, want)
