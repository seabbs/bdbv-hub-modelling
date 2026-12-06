"""The ablation runs' forecasts, named as models of their own.

Each ablation run's reported checkpoint forecasts as the fine-tuned model
does, as `foundation` (or `foundation_complete`, for a run on complete
counts), from its own segment folder (`BDBV_CHRONOS_FT`). `relabel`
names those forecasts after the ablation (`ablation_model`), so they join
a study's forecasts beside the fine-tuned model's, and
`outputs.ablation_table` scores them relative to it.
"""

from __future__ import annotations

import pandas as pd

from paperfigs.checkpoints import ABLATIONS, ablation_model
from paperpipe.outputs import ablation_table

__all__ = [
    "ABLATIONS",
    "ablation_model",
    "ablation_table",
    "relabel",
]


def relabel(frame: pd.DataFrame, name: str, model: str) -> pd.DataFrame:
    """Return one ablation's forecasts under its own model name.

    Only the rows of `model`, the model the ablation's checkpoint
    forecasts as, are kept: a checkpoint's German unit also holds the
    other models fine-tuned on simulations.

    Raises
    ------
    ValueError
        If `frame` holds no rows of `model`.
    """
    rows = frame.loc[frame["model"] == model]
    if rows.empty:
        models = sorted(frame["model"].unique())
        raise ValueError(
            f"Ablation {name}'s forecasts hold no {model} rows, only {models}."
        )
    return rows.assign(model=ablation_model(name)).reset_index(drop=True)
