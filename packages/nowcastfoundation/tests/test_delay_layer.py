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


def layer(width: int = 8):
    pytest.importorskip("torch")
    return delay_layer.layer(width, hidden=4)


def batch():
    """Two places of a count row and two lags each, 3 tokens, 8 wide."""
    import torch

    x = torch.randn(6, 3, 8, generator=torch.Generator().manual_seed(1))
    place = torch.tensor([0, 1, 0, 0, 1, 1])
    days = torch.tensor([np.nan, np.nan, 0.0, 7.0, 0.0, 7.0])
    return x, torch.ones(6, 3, dtype=torch.bool), place, days


def trained(module):
    import torch

    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.1)
    return module


def test_a_new_layer_changes_nothing():
    import torch

    x, seen, place, days = batch()
    assert torch.equal(layer()(x, seen, place, days), x)


def test_a_count_row_reads_its_own_place_s_lags_alone():
    import torch

    x, seen, place, days = batch()
    module = trained(layer())
    before = module(x, seen, place, days)
    moved = x.clone()
    moved[4] = moved[4].flip(-1)  # A lag of place 1.
    after = module(moved, seen, place, days)
    assert torch.equal(before[0], after[0])
    assert not torch.allclose(before[1], after[1])


def test_the_order_of_a_place_s_lags_does_not_matter():
    import torch

    x, seen, place, days = batch()
    module = trained(layer())
    order = torch.tensor([0, 1, 5, 3, 4, 2])
    out = module(x[order], seen, place[order], days[order])
    torch.testing.assert_close(out, module(x, seen, place, days)[order])


def test_tokens_with_nothing_known_are_not_read():
    import torch

    x, seen, place, days = batch()
    module = trained(layer())
    seen[3, 2] = False
    before = module(x, seen, place, days)
    moved = x.clone()
    moved[3, 2] += 5.0
    after = module(moved, seen, place, days)
    assert torch.equal(before[0], after[0])


def test_rows_with_no_lags_pass_through():
    import torch

    x, seen, place, _ = batch()
    none = torch.full((6,), torch.nan)
    assert torch.equal(trained(layer())(x, seen, place, none), x)


def test_the_layer_works_in_fp32_and_keeps_the_dtype_given():
    import torch

    x, seen, place, days = batch()
    module = trained(layer())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = module(x.to(torch.bfloat16), seen, place, days)
    assert out.dtype == torch.bfloat16
    out.float().sum().backward()
    assert all(p.grad.dtype == torch.float32 for p in module.parameters())
