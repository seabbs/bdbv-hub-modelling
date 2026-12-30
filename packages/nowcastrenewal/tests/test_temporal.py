"""One menu of patterns over time for every process
(`components.temporal`): R, ascertainment, the infection-to-reference
delay and the reporting delay each take any combination of a trend,
smooth variation, steps on drawn days and a periodic term, from one
implementation with process-specific scales."""

from __future__ import annotations

import numpy as np
import pytest

from nowcastrenewal.components import temporal

N_DAYS = 140


def _values(**kw):
    v = {
        "trend": 0.4,
        "smooth": [0.0, 0.2, -0.1, 0.3, 0.1, -0.2] * 4,
        "smooth_phase": 0.0,
        "step_at": [0.37],
        "step_size": [0.5],
        "periodic": 0.3,
        "period": 60.0,
        "phase": 1.0,
    }
    return {**v, **kw}


def test_one_menu_for_every_process() -> None:
    assert temporal.COMPONENTS == ("trend", "smooth", "steps", "periodic")
    assert set(temporal.PROCESSES) == {
        "rt",
        "ascertainment",
        "incubation",
        "delay",
        "quality",
    }


def test_a_fixed_pattern_is_zero() -> None:
    day = np.arange(N_DAYS)
    assert np.all(temporal.pattern(("static",), _values(), day) == 0)
    assert np.all(temporal.pattern((), _values(), day) == 0)


def test_components_add() -> None:
    day = np.arange(N_DAYS)
    v = _values()
    total = temporal.pattern(("trend", "smooth", "steps", "periodic"), v, day)
    parts = sum(temporal.pattern((k,), v, day) for k in temporal.COMPONENTS)
    np.testing.assert_allclose(total, parts)


def test_the_trend_runs_from_zero_to_its_size() -> None:
    day = np.arange(N_DAYS)
    x = temporal.pattern(("trend",), _values(), day)
    assert x[0] == pytest.approx(0.0)
    assert x[-1] == pytest.approx(0.4)
    assert np.allclose(np.diff(x), 0.4 / (N_DAYS - 1))


def test_steps_jump_once_each_on_their_drawn_day() -> None:
    day = np.arange(N_DAYS)
    v = _values(step_at=[0.37, 0.8], step_size=[0.5, -0.2])
    x = temporal.pattern(("steps",), v, day)
    jumps = np.flatnonzero(np.diff(x)) + 1
    last = N_DAYS - 1
    assert list(jumps) == [int(np.ceil(0.37 * last)), int(np.ceil(0.8 * last))]
    assert x[-1] == pytest.approx(0.3)


def test_the_periodic_term_has_a_drawn_phase() -> None:
    day = np.arange(N_DAYS)
    x = temporal.pattern(("periodic",), _values(), day)
    np.testing.assert_allclose(x, 0.3 * np.sin(2 * np.pi * day / 60 + 1.0))


def test_smooth_variation_bends_on_no_fixed_weekday() -> None:
    """Over many draws with random knot phases, the daily bends are as
    large on every day of the week."""
    rng = np.random.default_rng(1)
    day = np.arange(N_DAYS)
    bend = np.zeros(7)
    for _ in range(400):
        v = _values(
            smooth=list(rng.normal(size=30)),
            smooth_phase=float(rng.uniform(0, 7)),
        )
        x = temporal.pattern(("smooth",), v, day)
        b = np.abs(np.diff(x, 2))
        for k in range(7):
            bend[k] += b[k::7].mean()
    assert bend.max() / bend.min() < 1.1


def test_smooth_variation_moves_every_day() -> None:
    x = temporal.pattern(("smooth",), _values(), np.arange(N_DAYS))
    assert np.all(np.abs(np.diff(x)) > 0)


def test_the_knot_phase_moves_the_knots() -> None:
    day = np.arange(N_DAYS)
    a = temporal.pattern(("smooth",), _values(smooth_phase=0.0), day)
    b = temporal.pattern(("smooth",), _values(smooth_phase=3.0), day)
    assert not np.allclose(a, b)


def test_a_day_does_not_depend_on_how_many_days_are_asked_for() -> None:
    v = _values()
    kinds = ("trend", "smooth", "steps", "periodic")
    long = temporal.pattern(kinds, v, np.arange(N_DAYS), last=N_DAYS - 1)
    short = temporal.pattern(kinds, v, np.arange(60), last=N_DAYS - 1)
    np.testing.assert_allclose(short, long[:60])


def test_values_by_stratum() -> None:
    v = {
        "inc_own_change": ["trend+steps", "static"],
        "inc_own_trend": [0.2, -0.1],
        "inc_own_step_at": [[0.5], []],
        "inc_own_step_size": [[0.3], []],
        "inc_own_smooth": [[0.0, 0.1], [0.2, 0.0]],
        "inc_own_smooth_phase": [1.0, 2.0],
        "inc_own_periodic": [0.0, 0.0],
        "inc_own_period": [60.0, 60.0],
        "inc_own_phase": [0.0, 0.0],
    }
    kinds, own = temporal.own_pattern(v, "inc_own_", 0)
    assert kinds == ("trend", "steps")
    assert own["trend"] == 0.2
    assert own["step_at"] == [0.5]
    kinds, _ = temporal.own_pattern(v, "inc_own_", 1)
    assert kinds == ("static",)


def test_knots_are_an_ar1_with_the_drawn_sd_and_time_scale() -> None:
    rng = np.random.default_rng(3)
    x = np.array(
        [temporal.ar_knots(rng, 200, sd=0.3, days=28.0) for _ in range(300)]
    )
    assert x.std() == pytest.approx(0.3, rel=0.05)
    phi = np.exp(-7 / 28)
    r = np.corrcoef(x[:, :-1].ravel(), x[:, 1:].ravel())[0, 1]
    assert r == pytest.approx(phi, abs=0.03)
