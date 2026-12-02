"""The latent processes' changes over time from the shared menu
(`components.temporal`): log R's pattern added to every stratum
(`latent.rt.PlaceRt`), and the infection-to-reference delay's log mean
by infection day (`components.reference.varying_delayed_events`)."""

from __future__ import annotations

import numpy as np
import pytest
from numpyro import handlers

from nowcastrenewal.components.pmfs import Delay, delay_pmf
from nowcastrenewal.components.reference import (
    delayed_events,
    varying_delayed_events,
)
from nowcastrenewal.latent.rt import PlaceRt, RtPath


def _pmf(mean: float, width: int = 40) -> np.ndarray:
    p = np.asarray(delay_pmf(Delay.from_mean_cv("gamma", mean, 0.5)))
    return np.pad(p, (0, width - len(p)))[:width]


def test_a_fixed_delay_gives_the_shared_convolution() -> None:
    rng = np.random.default_rng(1)
    x = rng.gamma(2.0, 50.0, size=90)
    p = _pmf(6.0)
    want = np.asarray(delayed_events(x[:, None], [p], 1.0, before=[20.0]))
    got = varying_delayed_events(x, np.tile(p, (90, 1)), before=20.0)
    np.testing.assert_allclose(got, want[:, 0], rtol=1e-6, atol=1e-8)


def test_later_infections_take_the_longer_delay() -> None:
    n = 120
    pmfs = np.stack([_pmf(4.0 if s < 60 else 10.0) for s in range(n)])
    early = np.zeros(n)
    early[20] = 1000.0
    late = np.zeros(n)
    late[80] = 1000.0
    d = np.arange(n)

    def mean_delay(x: np.ndarray, at: int) -> float:
        e = varying_delayed_events(x, pmfs, before=0.0)
        return float((e * (d - at)).sum() / e.sum())

    assert mean_delay(early, 20) == pytest.approx(4.0, abs=0.6)
    assert mean_delay(late, 80) == pytest.approx(10.0, abs=0.6)


def test_r_takes_the_shared_pattern_on_every_stratum() -> None:
    n = 50
    change = np.linspace(0.0, -0.3, n)
    path = RtPath("growth", amplitude=0.2)
    kw = {"relation": "shared", "coupling": 1.0, "horizon": n}
    with handlers.seed(rng_seed=0):
        base = np.asarray(PlaceRt("rt", path, **kw).sample(n, [0, 0, 1]))
    with handlers.seed(rng_seed=0):
        moved = np.asarray(
            PlaceRt("rt", path, change=change, **kw).sample(n, [0, 0, 1])
        )
    np.testing.assert_allclose(
        moved - base, np.tile(change, (3, 1)).T, atol=1e-6
    )


def test_endemic_and_controlled_paths_leave_the_walk_to_the_pattern() -> None:
    """Their walk is the shared smooth component, not part of the path."""
    t = np.arange(30)
    assert np.allclose(RtPath("endemic").log_r(30), 0.0)
    c = RtPath("controlled", amplitude=0.5, control_days=10.0).log_r(30)
    np.testing.assert_allclose(c, 0.5 * np.exp(-t / 10.0))
