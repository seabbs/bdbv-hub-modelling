"""Fine-tuning checkpoints, as models named `<model>@<outbreaks>`.

The fine-tune saves checkpoints at doublings of simulated outbreaks from
1,000 upwards. The synthetic study forecasts with each it finds, as
`foundation@1000` and so on, and the main model is the
last. `checkpoint_of`
splits a name, and `drop_checkpoints` keeps every other model, for the
results panel and tables. The ablation runs' reported checkpoints are
models of their own (`ablation_model`), compared with the fine-tuned
model in the SI only (`drop_ablations`).
"""

from __future__ import annotations

from typing import Final

import pandas as pd

__all__ = [
    "ABLATIONS",
    "REAL_DATA",
    "SEP",
    "ablation_model",
    "checkpoint_of",
    "drop_ablations",
    "drop_checkpoints",
    "drop_real_data",
]

ABLATIONS: Final = ("nobiases",)
"""The ablation runs, by their name in the paper config's `comparisons`:
upstream grouping of the block, with no attention biases."""

REAL_DATA: Final = "_real"
"""Suffix of the models fine-tuned on real data alone (the German
development half and BDBV to date), compared with the simulation-trained
models in the SI only."""

SEP: Final = "@"
"""Separates a fine-tuned model from its number of training outbreaks."""


def checkpoint_of(model: str) -> tuple[str, int] | None:
    """Return a checkpoint's model and training outbreaks, or None."""
    name, sep, size = model.rpartition(SEP)
    if not sep or not size.isdigit():
        return None
    return name, int(size)


def drop_checkpoints(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of models that are not checkpoints."""
    keep = [checkpoint_of(m) is None for m in df["model"]]
    return df.loc[keep].reset_index(drop=True)


def drop_real_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of models not fine-tuned on real data."""
    keep = ~df["model"].astype(str).str.endswith(REAL_DATA)
    return df.loc[keep].reset_index(drop=True)


def ablation_model(name: str) -> str:
    """Return the model name of ablation `name`'s reported checkpoint."""
    if name not in ABLATIONS:
        raise ValueError(f"Unknown ablation {name!r}; use one of {ABLATIONS}.")
    return f"foundation_{name}"


def drop_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of models that are not ablations."""
    ablations = {ablation_model(a) for a in ABLATIONS}
    keep = ~df["model"].astype(str).isin(ablations)
    return df.loc[keep].reset_index(drop=True)
