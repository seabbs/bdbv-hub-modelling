"""The delay layer: each lag row's delay, told to and read by the model."""

from __future__ import annotations

import numpy as np
import pytest

from nowcastfoundation import delay_layer


def triangle(lags: int, steps: int) -> np.ndarray:
    """One place's lag series: lag d is known up to d steps before the end."""
    cells = np.tile(np.arange(steps, dtype=float), (lags, 1))
    for d in range(lags):
        cells[d, steps - d :] = np.nan
    return cells


@pytest.mark.parametrize("step", [1, 3, 7])
def test_a_lag_s_delay_is_read_from_its_own_series(step):
    days = delay_layer.lag_days(triangle(12, 40), step)
    assert days.tolist() == [d * step for d in range(12)]


def test_delays_do_not_depend_on_the_order_of_the_rows():
    # Forecasts sort the rows by name as text: 0, 1, 10, 11, 2, ...
    order = sorted(range(12), key=str)
    days = delay_layer.lag_days(triangle(12, 40)[order], 1)
    assert days.tolist() == order


def test_grouped_lags_take_their_first_lag_s_delay():
    cells = triangle(8, 40)[[0, 1, 3, 7]]
    assert delay_layer.lag_days(cells, 1).tolist() == [0, 1, 3, 7]


def test_a_lag_with_nothing_known_has_no_delay():
    cells = np.vstack([triangle(2, 10), np.full((1, 10), np.nan)])
    assert np.isnan(delay_layer.lag_days(cells, 1)[2])
    assert delay_layer.lag_days(np.empty((0, 10)), 1).shape == (0,)


def batch():
    """A count row and three lags, 3 tokens, 8 wide."""
    import torch

    x = torch.randn(4, 3, 8, generator=torch.Generator().manual_seed(1))
    days = torch.tensor([np.nan, 0.0, 7.0, 30.0])
    return x, torch.ones(4, 3, dtype=torch.bool), days


def layer(trained: bool = False):
    import torch

    module = delay_layer.layer(8)
    if trained:
        rng = torch.Generator().manual_seed(2)
        with torch.no_grad():
            module.label.add_(torch.randn(module.label.shape, generator=rng))
    return module


def test_a_new_layer_changes_nothing():
    torch = pytest.importorskip("torch")
    x, seen, days = batch()
    assert torch.equal(layer()(x, seen, days), x)


def test_each_lag_row_gets_its_own_delay_s_label_and_counts_get_none():
    torch = pytest.importorskip("torch")
    x, seen, days = batch()
    added = layer(True)(x, seen, days) - x
    assert torch.equal(added[0], torch.zeros(3, 8))
    # One label a row, the same at every token.
    torch.testing.assert_close(added[1:, 0], added[1:, 2])
    assert not torch.allclose(added[1], added[2])
    assert not torch.allclose(added[2], added[3])


def test_the_labels_follow_the_rows_in_any_order():
    torch = pytest.importorskip("torch")
    x, seen, days = batch()
    module, order = layer(True), torch.tensor([3, 0, 2, 1])
    torch.testing.assert_close(
        module(x[order], seen, days[order]), module(x, seen, days)[order]
    )


def test_tokens_not_attended_to_are_not_labelled():
    torch = pytest.importorskip("torch")
    x, seen, days = batch()
    seen[2, 1] = False
    out = layer(True)(x, seen, days)
    assert torch.equal(out[2, 1], x[2, 1])
    assert not torch.equal(out[2, 0], x[2, 0])


def test_the_layer_works_in_fp32_and_keeps_the_dtype_given():
    torch = pytest.importorskip("torch")
    x, seen, days = batch()
    module = layer(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = module(x.to(torch.bfloat16), seen, days)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert module.label.grad.dtype == torch.float32
