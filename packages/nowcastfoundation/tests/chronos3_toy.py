"""A tiny Chronos-3 and batches of toy blocks for the Chronos-3 tests."""

import numpy as np
import torch
from chronos_toy import LAG, N_PLACES, toy_block

PER = N_PLACES * (1 + LAG)
"""Rows of one toy block."""


def tiny_model(seed: int = 0, aggregation: bool = False, d_kv: int = 8):
    """A small, randomly initialised Chronos-3 with no dropout.

    Its series phase and length-scale gains are set off their zero and one
    starts, so the rotation and the length scale move the scores.
    """
    from chronos.chronos3.config import Chronos3Config
    from chronos.chronos3.model import Chronos3Model

    torch.manual_seed(seed)
    config = Chronos3Config(
        d_model=32,
        d_kv=d_kv,
        d_ff=64,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
        use_aggregation_head=aggregation,
        chronos_config={
            "context_length": 256,
            "input_patch_size": 16,
            "input_patch_stride": 16,
            "output_patch_size": 16,
            "max_output_patches": 4,
            "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        },
    )
    model = Chronos3Model(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("series_rope.signal") or name.endswith(
                "logn_gain"
            ):
                p.add_(0.3 * torch.randn_like(p))
    return model


def ragged_inputs() -> dict:
    """Two toy blocks in two groups, the second with shorter series."""
    a = toy_block(0)["context"]
    b = toy_block(1)["context"].copy()
    b[:, :20] = np.nan
    both = np.concatenate([a, b])
    return {
        "context": torch.from_numpy(both)[:, :48],
        "group_ids": torch.tensor([0] * PER + [1] * PER),
        "num_output_patches": 1,
        "future_target": torch.from_numpy(both)[:, 48:64],
    }


def two_block_rows() -> np.ndarray:
    """The two toy blocks' rows' places, parents and roles."""
    from nowcastfoundation import series_bias

    one = series_bias.block_rows(range(N_PLACES), N_PLACES * LAG, [-1, 0, 0])
    return series_bias.batch_rows([one, one])
