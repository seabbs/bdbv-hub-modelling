"""An equally weighted ensemble of a hub's sample forecasts.

The Ebola hub's teams submit sample trajectories and the hub publishes
no ensemble of them, so the paper builds one: `pool_trajectories` pools
the teams' trajectories of each forecast (a linear pool, the mixture of
the teams' forecast distributions), each team with the same weight. The
pool keeps trajectories whole, so it can be scored as any team's
samples are, by the fair CRPS or jointly.
"""

from __future__ import annotations

from typing import Final

import pandas as pd

__all__ = ["ENSEMBLE", "pool_trajectories"]

ENSEMBLE: Final = "hub_ensemble"
"""The model id of the ensemble (`nowcasteval.labels.MODEL_LABELS`)."""

_OWN: Final = ("model", "sample_id", "value", "quantile_level")
"""Columns that do not name a forecast's cell."""

_MIN_MEMBERS: Final = 2
"""The fewest models a cell needs to be pooled."""


def pool_trajectories(samples: pd.DataFrame) -> pd.DataFrame:
    """Pool the models' sample trajectories into one equally weighted model.

    A cell is one value of every column but `model`, `sample_id`,
    `value` and `quantile_level` (a round, location and target date).
    Each cell that at least two models forecast pools their samples, the
    same number from each (the fewest any of them has there, by sample
    id), so every member has the same weight. A model's trajectory keeps
    one id over its cells.

    Parameters
    ----------
    samples : pandas.DataFrame
        Sample forecasts of the member models, one row per sample, with
        `model`, `sample_id` and `value`.

    Returns
    -------
    pandas.DataFrame
        The ensemble's samples, named `ENSEMBLE`, in the columns of
        `samples`.
    """
    if samples.empty:
        return samples.copy()
    cell = [c for c in samples.columns if c not in _OWN]
    kw = {"observed": True, "sort": False, "dropna": False}
    out = samples.sort_values("sample_id", kind="stable")
    by_member = out.groupby([*cell, "model"], **kw)["sample_id"]
    out = out.assign(_n=by_member.transform("size"), _at=by_member.cumcount())
    by_cell = out.groupby(cell, **kw)
    kept = (by_cell["model"].transform("nunique") >= _MIN_MEMBERS) & (
        out["_at"] < by_cell["_n"].transform("min")
    )
    out = out.loc[kept]
    # A trajectory is a model and one of its sample ids, in every cell.
    ids = out.groupby(["model", "sample_id"], observed=True, sort=True).ngroup()
    out = out.assign(model=ENSEMBLE, sample_id=ids)
    return out[list(samples.columns)].sort_index().reset_index(drop=True)
