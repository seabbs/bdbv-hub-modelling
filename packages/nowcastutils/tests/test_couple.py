"""Coherent sample trajectories from quantile forecasts (trajectories)."""

import numpy as np
import pytest

from nowcastutils.trajectories import couple, read_quantiles

LEVELS = np.array([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])


def _quantiles(series=3, steps=10):
    """Quantiles `[series, steps, levels]`: each cell its own scale."""
    base = np.arange(1, series * steps + 1, dtype=float).reshape(series, steps)
    spread = np.array([-2.0, -1.3, -0.7, 0.0, 0.7, 1.3, 2.0])
    return base[..., None] * 10 + spread


def test_quantile_reading_is_linear_between_levels_and_flat_beyond():
    q = np.array([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    u = np.array([0.5, 0.01, 0.99, (0.25 + 0.5) / 2])
    got = read_quantiles(LEVELS, np.repeat(q, 4, axis=0), u)
    assert got == pytest.approx([3.0, 0.0, 6.0, 2.5])


INDEPENDENT = {"rho": 0.0, "s": 0.0}
TOGETHER = {"rho": 0.9, "s": 0.3}


@pytest.mark.parametrize("fit", [INDEPENDENT, TOGETHER])
def test_each_cell_keeps_its_marginal(fit):
    q = _quantiles()
    draws = couple(q, LEVELS, fit, n_samples=4000, seed=1)
    assert draws.shape == (4000, 3, 10)
    # Each cell's draws have the cell's own median and quartiles.
    for i, j in [(0, 0), (2, 9), (1, 4)]:
        got = np.quantile(draws[:, i, j], [0.25, 0.5, 0.75])
        assert got == pytest.approx(q[i, j, 2:5], abs=0.15)
        # The end quantiles carry the tails: flat beyond them.
        assert draws[:, i, j].min() == pytest.approx(q[i, j, 0])
        assert draws[:, i, j].max() == pytest.approx(q[i, j, -1])


def test_rho_joins_steps_and_s_joins_series():
    q = _quantiles(series=2, steps=6)
    ind = couple(q, LEVELS, INDEPENDENT, n_samples=3000, seed=2)
    gau = couple(q, LEVELS, TOGETHER, n_samples=3000, seed=2)

    def corr(d, a, b):
        return np.corrcoef(d[:, a[0], a[1]], d[:, b[0], b[1]])[0, 1]

    # Over steps within a series.
    assert abs(corr(ind, (0, 0), (0, 5))) < 0.1
    assert 0.4 < corr(gau, (0, 0), (0, 1)) < 0.95
    # Across series at one step.
    assert abs(corr(ind, (0, 0), (1, 0))) < 0.1
    assert 0.1 < corr(gau, (0, 0), (1, 0)) < 0.5
    # Sums are wider when cells move together.
    assert ind.sum(axis=2).std() < gau.sum(axis=2).std()


def test_draws_are_reproducible_and_the_fit_is_checked():
    q = _quantiles()
    a = couple(q, LEVELS, TOGETHER, n_samples=10, seed=3)
    b = couple(q, LEVELS, TOGETHER, n_samples=10, seed=3)
    assert np.array_equal(a, b)
    c = couple(q, LEVELS, TOGETHER, n_samples=10, seed=4)
    assert not np.array_equal(a, c)
    with pytest.raises(ValueError, match="rho"):
        couple(q, LEVELS, {}, n_samples=10, seed=3)


@pytest.mark.parametrize(
    "fit",
    [{"rho": 0.5, "s": 1.2}, {"rho": 0.5, "s": -0.1}, {"rho": 1.0, "s": 0.3}],
)
def test_a_fit_outside_its_range_is_an_error(fit):
    with pytest.raises(ValueError, match="-1 < rho < 1"):
        couple(_quantiles(), LEVELS, fit, n_samples=10, seed=1)


def test_no_correlation_draws_every_cell_on_its_own():
    q = _quantiles(series=2, steps=6)
    gau = couple(q, LEVELS, INDEPENDENT, 4000, seed=5)
    cells = gau.reshape(4000, -1)
    off = np.corrcoef(cells, rowvar=False)[~np.eye(cells.shape[1], dtype=bool)]
    assert np.abs(off).max() < 0.06


def test_read_quantiles_inverts_the_quantile_function() -> None:
    levels = np.array([0.1, 0.5, 0.9])
    values = np.array([[[0.0, 1.0, 3.0]], [[2.0, 2.0, 2.0]]])
    u = np.array([[0.5], [0.3]])
    out = read_quantiles(levels, values, u)
    assert out.shape == (2, 1)
    assert out[0, 0] == pytest.approx(1.0)
    assert out[1, 0] == pytest.approx(2.0)
    # Outside the levels the draw is the outermost quantile.
    low = read_quantiles(levels, values[:1], np.array([[0.01]]))
    assert low[0, 0] == pytest.approx(0.0)
