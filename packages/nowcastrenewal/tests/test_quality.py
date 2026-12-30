"""Reporting quality (`reporting.quality`): corrections come in spells,
and cleans correct many past days in one release."""

from __future__ import annotations

import numpy as np
import pytest
from numpyro import handlers

from nowcastrenewal.reporting.effects import ReferenceFrame
from nowcastrenewal.reporting.quality import ReportingQuality, burst_days
from nowcastrenewal.reporting.revisions import Revisions, revise

G, T, D = 2, 60, 5


def _frame(n_days=None):
    return ReferenceFrame(
        np.datetime64("2026-01-03") + np.arange(T),
        np.arange(G),
        np.zeros(G, int),
        n_days,
    )


def _step(at, size):
    return {
        "trend": 0.0, "smooth": [], "smooth_phase": 0.0, "step_at": [at],
        "step_size": [size], "periodic": 0.0, "period": 60.0, "phase": 0.0,
    }  # fmt: skip


def _values(own):
    v = {f"qual_{k}": e for k, e in _step(0.5, np.log(9.0)).items()}
    v["qual_own_change"] = ["steps"] * G
    for k in own[0]:
        v[f"qual_own_{k}"] = [o[k] for o in own]
    return {**v, "qual_rho": 0.5}


def _quality(relation, n_days=None):
    own = [_step(0.2, np.log(9.0)), _step(0.8, np.log(9.0))]
    design = {"quality_change": "steps", "quality_change_strata": relation}
    return ReportingQuality(_frame(n_days), design, _values(own))


@pytest.mark.parametrize("relation", ["shared", "related", "independent"])
def test_the_level_has_mean_one_over_the_observed_days(relation) -> None:
    level = _quality(relation, 50).level
    assert level.shape == (G, T)
    np.testing.assert_allclose(level[:, :50].mean(axis=1), 1.0)
    np.testing.assert_array_equal(level[:, 50:], level[:, 49:50] * [[1] * 10])


def test_strata_share_the_level_or_follow_their_own() -> None:
    same = _quality("shared").level
    np.testing.assert_array_equal(same[0], same[1])
    own = _quality("independent").level
    assert own[0, 30] > 1 > own[1, 30]


def test_bursts_start_where_corrections_are_likely() -> None:
    level = np.where(np.arange(T) < 40, 0.1, 1.0)[None, :]
    rank = np.linspace(0.01, 0.99, 99)
    at = np.asarray(burst_days(level, np.ones(99, int), rank, T))
    assert np.mean(at * T >= 40) == pytest.approx(20 / 24, abs=0.02)
    assert at.min() >= 0
    assert at.max() < 1


def test_errors_follow_the_day_the_report_was_made() -> None:
    # Reports made from day 30 on are in error, whichever day they are for.
    y = np.zeros((1, T, D))
    y[0, : T - D] = 50.0
    level = np.where(np.arange(T) < 30, 0.0, 2.0)[None, :]
    rev = Revisions("revisions", 0.5, 0.0, 3.0, level=level)
    with handlers.seed(rng_seed=0), handlers.trace() as tr:
        rev(counts=y)
    errors = np.asarray(tr["revisions::errors"]["value"])[0]
    made = np.arange(T)[:, None] + np.arange(D)
    assert errors[made < 30].sum() == 0
    assert errors[(made >= 30) & (y[0] > 0)].mean() == pytest.approx(
        50, rel=0.1
    )


def test_a_level_of_one_changes_nothing() -> None:
    y = np.random.default_rng(1).poisson(5.0, (G, T, D)).astype(float)
    out = []
    for level in (None, np.ones((G, T))):
        rev = Revisions("revisions", 0.2, 0.1, 4.0, level=level)
        with handlers.seed(rng_seed=3):
            out.append(np.asarray(rev(counts=y)))
    np.testing.assert_array_equal(*out)


def test_a_clean_corrects_every_past_day_in_one_release() -> None:
    y = np.zeros((1, T, D))
    y[0, :50, 0] = 10.0
    errors = np.zeros_like(y)
    errors[0, :50, 0] = 1.0
    cleans = np.zeros((1, T))
    cleans[0, 30] = 1
    zero, one = np.zeros_like(y), np.ones_like(y)
    out = np.asarray(revise(y, errors, zero, one, [4.0], cleans=cleans))[0]
    withdrawn = np.where(out < 0, -out, 0)
    # Every error made before day 30 goes on day 30; later ones 4 days on.
    assert withdrawn[:30, 30].sum() == 30
    assert withdrawn[:30].sum() == 30
    assert all(withdrawn[t, t + 4] == 1 for t in range(30, 50))
    np.testing.assert_allclose(out.sum(axis=1), y[0].sum(axis=1))
