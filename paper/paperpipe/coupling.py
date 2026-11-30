"""How Chronos-2's Ebola trajectories score under each coupling.

The Ebola hub takes trajectories. Chronos-2 draws them with its default
coupling, `online` (`nowcastfoundation.forecaster.FoundationModel`):
at each forecast `nowcastutils.trajectories.choose_coupling` picks a
Gaussian copula over a look-back window or the Schaake shuffle, fitted
from its forecasts at earlier releases. Its samples are those
trajectories, so the reference is the samples as drawn (`online`), and
the coupling is not fitted again here. `coupling_rows` reads the paper
run's Ebola samples of each cell with its truth and level (national,
provinces or zones; `paperpipe.outputs`). `ebola_coupling` scores, at
each origin and level, the trajectories as drawn, with each cell's draws
shuffled apart (independent) and sorted (comonotone), so every cell keeps
the draws the model made and only their dependence changes; and
summarises each coupling against the trajectories as drawn, by level.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from nowcasteval.coupling import joint_scores, summary

from paperpipe.outputs import _level

__all__ = [
    "COUPLINGS",
    "COUPLING_MODELS",
    "LEVEL_ORDER",
    "coupling_rows",
    "ebola_coupling",
    "recouple",
]

COUPLING_MODELS: Final = ("foundation",)
"""The models scored: the fine-tuned Chronos-2, from the release
backtest (it is not submitted to the hub)."""

COUPLINGS: Final = ("online", "independent", "comonotone")
"""The trajectories as Chronos-2 drew them (its `online` coupling), then
each cell's draws shuffled on their own and sorted to one rank per
trajectory."""

LEVEL_ORDER: Final = ("national", "provinces", "zones")
"""The levels scored apart, as the paper reports them."""

_CELL: Final = ["location", "target_date"]


def coupling_rows(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    models: Sequence[str] = COUPLING_MODELS,
) -> pd.DataFrame:
    """Return each cell's samples with its truth and level.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        The Ebola forecasts in the paper's schema, sample forecasts. A
        `sample_id` is one trajectory across the cells of an origin.
    truth : pandas.DataFrame
        The rolling truth (`paperfigs.truth.rolling_truth`).
    models : sequence of str
        The models kept.

    Returns
    -------
    pandas.DataFrame
        `model`, `origin_date`, `location`, `level`, `target_date`,
        `horizon`, `sample_id`, `value` and `truth`, for cells with a
        truth.
    """
    fc = forecasts.loc[forecasts["model"].isin(models)]
    fc = fc[["model", "origin_date", *_CELL, "horizon", "sample_id", "value"]]
    rows = fc.merge(truth[[*_CELL, "truth"]], on=_CELL, how="inner").dropna(
        subset=["truth"]
    )
    rows = rows.assign(
        location=rows["location"].astype(str),
        level=_level(rows.assign(stratum="all")).to_numpy(),
        horizon=rows["horizon"].astype(int),
        sample_id=rows["sample_id"].astype(int),
        value=rows["value"].astype(float),
        truth=rows["truth"].astype(float),
    )
    return rows.reset_index(drop=True)


def recouple(
    draws: np.ndarray, method: str, rng: np.random.Generator
) -> np.ndarray:
    """Return the trajectories `method` makes of each cell's own draws.

    `draws` are `[samples, places, steps]` as drawn. `online` keeps them;
    `independent` shuffles each cell's draws on its own; `comonotone`
    sorts them, one rank for every cell of a trajectory. Each cell keeps
    its draws.
    """
    if method == "online":
        return draws
    if method == "comonotone":
        return np.sort(draws, axis=0)
    if method == "independent":
        return rng.permuted(draws, axis=0)
    raise ValueError(f"unknown coupling {method!r}; one of {COUPLINGS}")


def _grid(
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one origin and level's draws, truth and horizons on a grid.

    `draws` `[samples, places, dates]`, `truth` and `horizon`
    `[places, dates]`; a cell without every sample has NaN truth, so it is
    not scored.
    """
    wide = rows.pivot_table(
        index=_CELL, columns="sample_id", values="value", aggfunc="first"
    )
    cells = wide.index.to_frame(index=False)
    places = sorted(cells["location"].unique())
    dates = sorted(cells["target_date"].unique())
    p = pd.Index(places).get_indexer(pd.Index(cells["location"]))
    d = pd.Index(dates).get_indexer(pd.Index(cells["target_date"]))
    values = wide.to_numpy(dtype=float)
    full = np.isfinite(values).all(axis=1)
    draws = np.zeros((values.shape[1], len(places), len(dates)))
    draws[:, p, d] = np.nan_to_num(values).T
    first = rows.drop_duplicates(_CELL).set_index(_CELL)
    truth = np.full((len(places), len(dates)), np.nan)
    horizon = np.full((len(places), len(dates)), np.nan)
    truth[p, d] = np.where(full, first.loc[wide.index, "truth"], np.nan)
    horizon[p, d] = first.loc[wide.index, "horizon"]
    return draws, truth, horizon


def ebola_coupling(
    rows: pd.DataFrame, seed: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the trajectories of each coupling and summarise them.

    Parameters
    ----------
    rows : pandas.DataFrame
        `coupling_rows`' samples.
    seed : int
        Seed of the independent shuffles, one stream per origin and level.

    Returns
    -------
    tuple of pandas.DataFrame
        The scores by `model`, `level`, `origin` and `coupling`
        (`nowcasteval.coupling.joint_scores` of that level's cells), and
        their `nowcasteval.coupling.summary` within each level, every
        coupling's ratio to the trajectories as drawn (`online`) with the
        mean 90% coverage of the nowcast sums as `cover90`.
    """
    out = []
    for (model, level, origin), g in rows.groupby(
        ["model", "level", "origin_date"], sort=True
    ):
        draws, truth, horizon = _grid(g)
        day = pd.Timestamp(origin).toordinal()
        rng = np.random.default_rng([seed, day, LEVEL_ORDER.index(level)])
        for method in COUPLINGS:
            out.append(
                {
                    "model": model,
                    "level": level,
                    "origin": pd.Timestamp(origin).strftime("%Y-%m-%d"),
                    "coupling": method,
                    **joint_scores(
                        recouple(draws, method, rng), truth, horizon
                    ),
                }
            )
    scores = pd.DataFrame(out)
    parts = [
        summary(g, reference="online").assign(level=level)
        for level, g in scores.groupby("level", sort=False)
    ]
    return scores, pd.concat(parts, ignore_index=True)
