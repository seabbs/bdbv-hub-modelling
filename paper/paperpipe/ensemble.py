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


def pool_trajectories(
    samples: pd.DataFrame,
    *,
    name: str = ENSEMBLE,
    min_members: int = 2,
) -> pd.DataFrame:
    """Pool the models' sample trajectories into one equally weighted model.

    A cell is one value of every column but `model`, `sample_id`,
    `value` and `quantile_level` (a round, location and target date).
    Each cell pools the samples of the models that forecast it, the same
    number from each (the fewest any of them has there, its lowest
    sample ids), so every member has the same weight. A model's
    trajectory keeps one id over its cells.

    Parameters
    ----------
    samples : pandas.DataFrame
        Sample forecasts of the member models, one row per sample, with
        `model`, `sample_id` and `value`.
    name : str
        The ensemble's model id.
    min_members : int
        The fewest models a cell needs to be pooled.

    Returns
    -------
    pandas.DataFrame
        The ensemble's samples, in the columns of `samples`.
    """
    if samples.empty:
        return samples.copy()
    cell = [c for c in samples.columns if c not in _OWN]
    by_cell = samples.groupby(cell, observed=True, sort=False, dropna=False)
    by_member = samples.groupby(
        [*cell, "model"], observed=True, sort=False, dropna=False
    )
    out = samples.assign(
        _members=by_cell["model"].transform("nunique"),
        _n=by_member["sample_id"].transform("size"),
        # A trajectory's rank among its model's ids, the same in each cell.
        _rank=samples.groupby("model", observed=True)["sample_id"]
        .rank(method="dense")
        .astype(int)
        - 1,
        _at=by_member["sample_id"].rank(method="first").astype(int) - 1,
    )
    out["_take"] = out.groupby(cell, observed=True, sort=False, dropna=False)[
        "_n"
    ].transform("min")
    out = out.loc[
        (out["_members"] >= min_members) & (out["_at"] < out["_take"])
    ]
    code = out["model"].astype("category").cat.codes.astype(int)
    width = int(
        samples.groupby("model", observed=True)["sample_id"].nunique().max()
    )
    out = out.assign(model=name, sample_id=code * width + out["_rank"])
    return out[list(samples.columns)].reset_index(drop=True)
