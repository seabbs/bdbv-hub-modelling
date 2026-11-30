"""The walk in weeks by phase: seven for days, one from each weekday's anchor.

Day `c + j` after the cut-off `c` is the anchor of its weekday, the
sample's count on day `c - 6 + (j - 1) % 7`, walked `(j - 1) // 7 + 1`
weeks. The weekday pattern is the anchors', the spread grows by week, and
each weekday's walk draws from its own keys.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from nowcastbaselines.walk import phase_walks, random_walks

PATTERN = np.array([0.5, 1.2, 1.4, 1.3, 1.2, 1.0, 0.6])
"""A weekday profile, oldest anchor day first, cut-off day last."""


def _anchors(n_loc: int, n: int, level: float) -> np.ndarray:
    return np.broadcast_to(level * PATTERN, (n_loc, n, 7)).astype(np.float64)


def test_each_day_walks_from_its_weekday_s_anchor() -> None:
    # With no spread each day is its anchor's count up to Poisson noise:
    # day c + 1 the oldest anchor's, c + 7 the cut-off day's, c + 8 the
    # oldest's again.
    anchors = _anchors(1, 200, 1e5)
    out = phase_walks(jax.random.key(0), anchors, np.zeros(1), 21)[1]
    assert out.shape == (1, 200, 21)
    med = np.median(out[0], axis=0)
    for j in range(1, 22):
        want = 1e5 * PATTERN[(j - 1) % 7]
        assert med[j - 1] == pytest.approx(want, rel=0.01), j
    assert med[0] == pytest.approx(1e5 * PATTERN[0], rel=0.01)
    assert med[6] == pytest.approx(1e5 * PATTERN[6], rel=0.01)
    assert med[7] == pytest.approx(1e5 * PATTERN[0], rel=0.01)


def test_the_weekday_ratios_of_the_anchors_are_kept() -> None:
    anchors = _anchors(1, 4000, 200.0)
    out = phase_walks(jax.random.key(1), anchors, np.full(1, 0.2), 28)[1]
    med = np.median(out[0], axis=0)
    for week in range(4):
        days = med[7 * week : 7 * week + 7]
        ratio = days / days[0]
        assert ratio == pytest.approx(PATTERN / PATTERN[0], rel=0.1), week


def test_spread_grows_with_weeks_ahead_not_days() -> None:
    # Large counts make the Poisson noise negligible: the log-scale sd of
    # day c + j is sigma times the square root of its weeks ahead.
    sigma = 0.2
    anchors = _anchors(1, 8000, 1e6)
    out = phase_walks(jax.random.key(2), anchors, np.full(1, sigma), 21)[1]
    sd = np.log1p(out[0]).std(axis=0)
    for j in range(1, 22):
        weeks = (j - 1) // 7 + 1
        assert sd[j - 1] == pytest.approx(sigma * np.sqrt(weeks), rel=0.06), j
    assert sd[0] == pytest.approx(sd[6], rel=0.06)
    assert sd[7] == pytest.approx(sigma * np.sqrt(2), rel=0.06)


def test_one_unstable_anchor_moves_only_its_own_weekday() -> None:
    # A cut-off day whose nowcast is a heavy tail (a tiny share reported)
    # changes that weekday's forecasts alone; the other six weekdays draw
    # the same values, in every place.
    rng = np.random.default_rng(3)
    anchors = _anchors(2, 500, 50.0).copy()
    wild = anchors.copy()
    wild[0, :, 6] = rng.negative_binomial(0.2, 0.2 / 500.2, 500)
    key = jax.random.key(4)
    sigma = np.full(2, 0.15)
    a = phase_walks(key, anchors, sigma, 28)[1]
    b = phase_walks(key, wild, sigma, 28)[1]
    own = np.array([(j - 1) % 7 == 6 for j in range(1, 29)])
    np.testing.assert_array_equal(a[:, :, ~own], b[:, :, ~own])
    np.testing.assert_array_equal(a[1], b[1])
    assert not np.array_equal(a[0][:, own], b[0][:, own])


def test_a_horizon_shorter_than_a_week() -> None:
    lam, out = phase_walks(
        jax.random.key(5), _anchors(3, 10, 30.0), np.full(3, 0.1), 3
    )
    assert out.shape == lam.shape == (3, 10, 3)


def test_one_phase_is_the_walk_in_weeks() -> None:
    # Blocks of 7 days have one phase: the walk from the anchor with one
    # key per place, as `random_walks` draws it.
    anchors = _anchors(3, 50, 20.0)[:, :, :1]
    key = jax.random.key(6)
    sigma = np.full(3, 0.2, np.float32)
    got = phase_walks(key, anchors, sigma, 5)
    want = random_walks(
        jax.random.split(key, 3), anchors[:, :, 0].astype(np.float32), sigma, 5
    )
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, np.asarray(w, np.float64))
