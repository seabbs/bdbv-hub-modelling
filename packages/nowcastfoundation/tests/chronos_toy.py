"""A tiny Chronos-3 and toy ragged blocks for the model tests."""

import numpy as np
import torch

N_PLACES, LAG, T, H = 3, 2, 48, 16

PER = N_PLACES * (1 + LAG)
"""Rows of one toy block."""


HIER = ("CD", "R2", "R1", "R2-P01", "R1-P03", "A1", "P05", "P05-A1")
"""Places of a training block over several levels (the trainer's names)."""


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


def toy_block(seed: int = 0) -> dict:
    """A ragged block: three places' counts, then each place's two lags."""
    rng = np.random.default_rng(seed)
    level = np.array([5.0, 50.0, 500.0])[:, None]
    target = rng.poisson(level, (N_PLACES, T + H)).astype(np.float32)
    lags = np.stack(
        [target[p] * share for p in range(N_PLACES) for share in (0.4, 0.8)]
    ).astype(np.float32)
    lags[:, T + 4 :] = np.nan
    context = np.concatenate([target, lags])
    return {
        "context": context,
        "n_targets": N_PLACES,
        "n_covariates": N_PLACES * LAG,
        "n_future_covariates": N_PLACES * LAG,
        "prediction_length": H,
    }


def swapped(block: dict) -> dict:
    """The block with the lag series of places 0 and 2 swapped."""
    x = block["context"].copy()
    rows = x[N_PLACES:].reshape(N_PLACES, LAG, -1)
    x[N_PLACES:] = rows[[2, 1, 0]].reshape(N_PLACES * LAG, -1)
    return {**block, "context": x}


def batch_of(block: dict) -> dict:
    """The validation batch of a block, as the trainer builds it."""
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    prepared = {
        **block,
        "context": torch.from_numpy(block["context"]),
        "future_covariates": torch.from_numpy(block["context"][:, T:]),
    }
    data = Chronos2Dataset(
        inputs=[prepared],
        context_length=T,
        prediction_length=H,
        batch_size=1000,
        output_patch_size=16,
        mode=DatasetMode.VALIDATION,
    )
    return next(iter(data))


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


def toy_base(_device: str, _size: str = "base"):
    """`tiny_model` with its aggregation head, as `adapter.load_base` gives
    the base model, for a validation-loss pass's worker processes."""
    return tiny_model(aggregation=True)
