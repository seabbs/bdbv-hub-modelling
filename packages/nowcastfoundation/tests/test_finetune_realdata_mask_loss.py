"""Masked real-data targets leave Chronos-2's loss their cells' terms short.

The real-data trainer masks training targets on the validation targets'
days (`realtasks.mask_targets`) as missing, not zero. Chronos-2's loss
drops a missing target's terms and keeps its denominator, every step and
row of the batch, as it does for the truth's masked days and the
simulated blocks' missing targets.
"""

import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos")

from chronos_toy import N_PLACES, T, batch_of, tiny_model, toy_block  # noqa: E402

from nowcastfoundation.finetune import stream as fs  # noqa: E402


def _loss(block: dict) -> float:
    from chronos.chronos2.model import Chronos2Model

    model = tiny_model()
    accepted = inspect.signature(Chronos2Model.forward).parameters
    with torch.no_grad():
        return float(fs.forward(model, batch_of(block), accepted).loss)


def _with(block: dict, cells: list[tuple[int, int]], value: float) -> dict:
    x = block["context"].copy()
    for row, step in cells:
        x[row, T + step] = value
    return {**block, "context": x}


A = [(0, 1), (1, 2), (2, 3)]
B = [(0, 9), (2, 12)]


def test_masked_targets_are_dropped_not_zeroed():
    block = toy_block()
    masked = _loss(_with(block, A, np.nan))
    assert masked != pytest.approx(_loss(_with(block, A, 0.0)))
    # A masked cell's value has no bearing on the loss.
    other = _with(_with(block, A, 1e4), A, np.nan)
    assert _loss(other) == pytest.approx(masked, rel=1e-6)


def test_masking_keeps_the_loss_denominator():
    # With a fixed denominator the loss is a sum over cells, so masking
    # A and B apart sums as masking neither and both.
    block = toy_block()
    assert all(r < N_PLACES for r, _ in A + B)
    parts = _loss(_with(block, A, np.nan)) + _loss(_with(block, B, np.nan))
    whole = _loss(block) + _loss(_with(block, A + B, np.nan))
    assert parts == pytest.approx(whole, rel=1e-5)
