"""Time-varying simulation processes change smoothly, with no regular
change on a fixed weekday.

Noise by time (`structure.NoiseLayers`), the delay and ascertainment
changes (`effects.change_term`), the walks (`latent.rt.daily_walk`,
`structure.StructuredChange`) and the over-reporting withdrawals
(`revisions.withdrawal_rates`) are checked at the days a calendar week
would start (every seventh day from the first) against the other days.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpyro import handlers

from nowcastrenewal.latent.rt import daily_walk
from nowcastrenewal.reporting.effects import ReferenceFrame, change_term
from nowcastrenewal.reporting.revisions import Revisions, withdrawal_rates
from nowcastrenewal.reporting.structure import NoiseLayers, StructuredChange

N_DAYS = 210


def _frame(n_strata: int = 3, n_days: int = N_DAYS) -> ReferenceFrame:
    return ReferenceFrame(
        dates=np.datetime64("2026-01-05") + np.arange(n_days),
        place=np.arange(n_strata),
        age=np.zeros(n_strata, dtype=int),
    )


def _week_starts(n: int) -> np.ndarray:
    """Whether each day-to-day change ends on a week start (day 7k)."""
    return (np.arange(1, n) % 7) == 0


def _jump_ratio(x: np.ndarray) -> float:
    """Mean absolute change into week starts over that into other days."""
    d = np.abs(np.diff(np.atleast_2d(x), axis=-1))
    on = _week_starts(d.shape[-1] + 1)
    return float(d[..., on].mean() / d[..., ~on].mean())


def _noise(seed: int, scale: float = 7.0, **sds: float) -> np.ndarray:
    with handlers.seed(rng_seed=seed):
        layer = NoiseLayers("n", _frame(), scale_days=scale, **sds)
        return np.asarray(layer(term="x"))


@pytest.mark.parametrize("layer", ["time_sd", "strata_time_sd"])
def test_noise_by_time_has_no_jump_at_week_starts(layer: str) -> None:
    x = np.concatenate([_noise(s, **{layer: 0.2}) for s in range(20)])
    assert 0.8 < _jump_ratio(x) < 1.25


@pytest.mark.parametrize("layer", ["time_sd", "strata_time_sd"])
def test_noise_by_time_moves_smoothly_at_its_size(layer: str) -> None:
    x = np.concatenate([_noise(s, **{layer: 0.2}) for s in range(20)])
    # Its size is its sd; from day to day it moves a fraction of that.
    assert 0.12 < x.std() < 0.28
    assert np.diff(x, axis=1).std() < 0.3 * x.std()


def test_noise_time_scale_sets_how_fast_it_moves() -> None:
    fast = np.concatenate([_noise(s, 3.0, time_sd=0.2) for s in range(20)])
    slow = np.concatenate([_noise(s, 21.0, time_sd=0.2) for s in range(20)])
    assert np.diff(slow, axis=1).std() < 0.5 * np.diff(fast, axis=1).std()


def test_time_layer_is_shared_and_strata_time_differs_by_stratum() -> None:
    shared = _noise(1, time_sd=0.2)
    own = _noise(1, strata_time_sd=0.2)
    assert np.allclose(shared, shared[:1])
    assert not np.allclose(own, own[:1])


def test_noise_of_a_padded_frame_keeps_the_triangle_days() -> None:
    frame = _frame(n_days=N_DAYS + 30)
    padded = ReferenceFrame(frame.dates, frame.place, frame.age, N_DAYS)
    with handlers.seed(rng_seed=3):
        a = np.asarray(NoiseLayers("n", _frame(), time_sd=0.2)(term="x"))
    with handlers.seed(rng_seed=3):
        b = np.asarray(NoiseLayers("n", padded, time_sd=0.2)(term="x"))
    np.testing.assert_allclose(b[:, :N_DAYS], a, atol=1e-6)


@pytest.mark.parametrize("term", ["trend", "periodic"])
def test_drift_and_periodic_changes_move_every_day(term: str) -> None:
    v = {"trend": 1.0, "periodic": 1.0, "period": 37.1, "phase": 0.0}
    x = change_term(term, _frame(1), v)
    assert np.all(np.diff(x) != 0)
    assert 0.8 < _jump_ratio(x) < 1.25


def test_a_step_lands_on_its_drawn_day_not_a_week_start() -> None:
    frame = _frame(1)
    last = N_DAYS - 1
    for at in (0.31, 0.5, 0.77):
        x = change_term("steps", frame, {"step_at": [at], "step_size": [1]})
        day = int(np.argmax(x))
        assert day == int(np.ceil(at * last))
        assert np.diff(x).sum() == 1


def test_walks_bend_smoothly_not_at_week_starts() -> None:
    rng = np.random.default_rng(1)
    days = np.arange(N_DAYS)
    walks = [np.cumsum(rng.normal(0, 0.1, 32)) for _ in range(40)]
    x = np.stack([daily_walk(days, w) for w in walks])
    bend = np.abs(np.diff(x, n=2, axis=1))
    on = (np.arange(1, N_DAYS - 1) % 7) == 0
    assert bend[:, on].mean() < 1.5 * bend[:, ~on].mean()


def test_own_smooth_patterns_bend_smoothly_not_at_week_starts() -> None:
    frame = _frame(3)
    rng = np.random.default_rng(2)
    xs = []
    for _ in range(10):
        own = [
            (
                ("smooth",),
                {
                    "smooth": list(np.cumsum(rng.normal(0, 0.1, 32))),
                    "smooth_phase": float(rng.uniform(0, 7)),
                },
            )
            for _ in range(3)
        ]
        change = StructuredChange(
            "c",
            frame,
            shared=lambda _sign: np.zeros(N_DAYS),
            own=own,
            relation="independent",
            rho=0.5,
            switch="none",
            switch_at=0.5,
            switch_days=14.0,
        )
        xs.append(np.asarray(change(sign=1.0)))
    bend = np.abs(np.diff(np.concatenate(xs), n=2, axis=1))
    on = (np.arange(1, N_DAYS - 1) % 7) == 0
    assert bend[:, on].mean() < 1.5 * bend[:, ~on].mean()


def test_withdrawals_run_over_their_segment_at_their_share() -> None:
    frame = _frame(2)
    rates = withdrawal_rates(
        frame, share=[0.3, 0.05], at=[0.25, 1.0], span=[0.5, 0.2]
    )
    assert rates.shape == (2, N_DAYS)
    # Half the days, a quarter of the way into the room left.
    days = int(np.round(0.5 * N_DAYS))
    start = int(np.round(0.25 * (N_DAYS - days)))
    on = np.flatnonzero(rates[0] > 0)
    assert on[0] == start and len(on) == days
    # The rate of cases in error that makes the share of first reports
    # withdrawn 30%.
    assert rates[0, on] == pytest.approx(0.3 / 0.7)
    # A segment at the end runs to the last observed day.
    assert np.flatnonzero(rates[1] > 0)[-1] == N_DAYS - 1


def test_withdrawal_segment_fits_in_the_observed_days() -> None:
    frame = _frame(3)
    rates = withdrawal_rates(
        frame, share=[0.1, 0.1, 0.1], at=[0.0, 0.6, 1.0], span=[1.0, 1.0, 0.9]
    )
    # A whole-window segment covers every observed day wherever it is put.
    assert (rates[:2] > 0).all()
    assert (rates[2] > 0).sum() == int(np.round(0.9 * N_DAYS))


def test_withdrawn_share_of_first_reports_is_the_drawn_share() -> None:
    frame = _frame(1, 60)
    rates = withdrawal_rates(frame, share=[0.3], at=[0.0], span=[1.0])
    y = np.zeros((1, 60, 5))
    y[..., 0] = 200.0
    with handlers.seed(rng_seed=1):
        out = np.asarray(Revisions("r", rates, 0.0, 7.0, 60)(counts=y))
    first = np.clip(out, 0, None).sum()
    withdrawn = -np.clip(out, None, 0).sum()
    assert withdrawn / first == pytest.approx(0.3, abs=0.03)
