"""A tiny Chronos-3 and toy ragged blocks for the model tests."""

from pathlib import Path

import numpy as np
import torch

N_PLACES, LAG, T, H = 3, 2, 48, 16

PER = N_PLACES * (1 + LAG)
"""Rows of one toy block."""


HIER = ("CD", "R2", "R1", "R2-P01", "R1-P03", "A1", "P05", "P05-A1")
"""Places of a training block over several levels (the trainer's names)."""


def tiny_model(
    seed: int = 0,
    aggregation: bool = False,
    d_kv: int = 8,
    num_layers: int = 2,
):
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
        num_layers=num_layers,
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
        "source": "daily",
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


LOADS_ENV = "TOY_LOADS"
"""A file each `served_pipeline` call appends its process id to."""


def served_pipeline(checkpoint=None):
    """A tiny Chronos-3 pipeline with a series bias, the same in any process.

    As `backends.served.serve` loads one (its `loader`, in place of
    `forecaster._chronos`): the aggregation head, the group attention
    and a pair bias set off zero, so each pass reads its rows' places.
    Checkpoint `"oom"` runs out of memory in any pass of more than one
    group, `"oom-1"` in every pass. Each call is counted in `LOADS_ENV`.
    """
    import os

    from nowcastfoundation import group_attention, series_bias
    from nowcastfoundation.backends import chronos3 as b3

    loads = os.environ.get(LOADS_ENV)
    if loads:
        with Path(loads).open("a") as f:
            f.write(f"{os.getpid()}\n")
    model = tiny_model(aggregation=True)
    group_attention.install(model)
    series_bias.attach(model)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if series_bias.BIAS_MODULE in name:
                p.add_(torch.randn(p.shape, generator=generator))
    cls = b3._pipeline_class()
    if checkpoint in ("oom", "oom-1"):
        most = 1 if checkpoint == "oom" else 0

        class Short(cls):
            def predict_quantiles(self, inputs, *args, **kwargs):
                if len(inputs) > most:
                    raise torch.OutOfMemoryError("toy card full")
                return super().predict_quantiles(inputs, *args, **kwargs)

        cls = Short
    return cls(model=model)


def served_pipeline_with_delays(checkpoint=None):
    """`served_pipeline`, with a delay layer set off zero."""
    from nowcastfoundation import delay_layer

    pipeline = served_pipeline(checkpoint)
    delay_layer.attach(pipeline.model)
    with torch.no_grad():
        getattr(pipeline.model, delay_layer.MODULE).label.fill_(0.5)
    return pipeline


def served_groups(seed: int = 0, horizon: int = 16) -> list[dict]:
    """Groups of two schemas, one twice, as a forecast gives them.

    Ragged blocks of three places with a lag each, known three steps of
    `horizon` ahead, a block's targets alone, and one block again.
    """
    rng = np.random.default_rng(seed)
    places = ["CD", "CD-KN", "CD-KN-01"]

    def ragged(level: float) -> dict:
        target = rng.poisson(level, (3, 40)).astype(float)
        lags = rng.poisson(level / 2, (3, 40 + horizon)).astype(float)
        lags[:, 43:] = np.nan
        names = [f"{p}_lag_0" for p in places]
        return {
            "target": target,
            "past_covariates": {n: lags[i, :40] for i, n in enumerate(names)},
            "future_covariates": {n: lags[i, 40:] for i, n in enumerate(names)},
            "places": places,
        }

    alone = {
        "target": rng.poisson(30.0, (2, 56)).astype(float),
        "places": ["CD", "CD-KN"],
    }
    first = ragged(10.0)
    return [first, ragged(200.0), alone, first, ragged(3.0)]


def served_start(_counter, _workers, _parent) -> None:
    """A pool worker's start (`nowcastutils.workers.pooled`): nothing."""


def served_quantiles(groups: list, horizon: int):
    """Return the pipeline's kind and the groups' quantiles in this process.

    As a scoring worker asks for them (`forecaster._native`).
    """
    from nowcastfoundation import forecaster

    pipeline = forecaster._chronos(None)
    return type(pipeline).__name__, forecaster._native(
        pipeline, groups, horizon
    )
