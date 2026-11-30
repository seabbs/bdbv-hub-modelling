"""Joint scores of sample trajectories across a forecast's target dates.

A sample forecast's draws with one `sample_id` form a trajectory over its
target dates. `joint_scores` scores each forecast (model, location,
stratum and origin) over its targets with known truth, at least two, with
the energy score on log(x + 1) counts, in its fair form (Ferro 2014),
whose expectation does not depend on the number of draws (scoringrules).
Unlike the per-target scores, it sees whether the draws are paired into
trajectories.
`relative_joint_scores` divides each model's mean by the study
baseline's on the forecasts both made.

`place_energy` scores trajectories jointly over places instead: each
pair of models at each origin and target date, over the places both
forecast, as models forecast different places. `pairwise_joint` turns
those into pairwise relative skill against a reference, as scoringutils
does for scores of single forecasts.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
import scoringrules as sr

from paperfigs.schema import with_keys
from paperfigs.scores import STUDY_BASELINES

__all__ = [
    "JOINT",
    "joint_scores",
    "pairwise_joint",
    "place_energy",
    "relative_joint_scores",
]

JOINT: Final = ("energy_log",)
"""The joint score, the energy score on log(x + 1) counts."""

_KEYS: Final = [
    "study",
    "model",
    "location",
    "stratum",
    "target",
    "origin_date",
]


def joint_scores(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Score each sample forecast's trajectories jointly.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Sample forecasts in the schema, with `truth` attached.

    Returns
    -------
    pandas.DataFrame
        `_KEYS`, `n_targets` and `JOINT`, one row per forecast with at
        least two targets with known truth.
    """
    fc = forecasts.loc[
        forecasts["sample_id"].notna() & forecasts["truth"].notna()
    ]
    fc = with_keys(fc)
    rows = []
    for key, one in fc.groupby(_KEYS, sort=True):
        if one["target_date"].nunique() < 2:
            continue
        wide = one.pivot_table(
            index="sample_id", columns="target_date", values="value"
        ).dropna()
        truth = one.groupby("target_date")["truth"].first().loc[wide.columns]
        x = np.log1p(wide.to_numpy(float))
        y = np.log1p(truth.to_numpy(float))
        rows.append(
            (
                *key,
                x.shape[1],
                float(sr.es_ensemble(y, x, estimator="fair")),
            )
        )
    return pd.DataFrame(rows, columns=[*_KEYS, "n_targets", *JOINT])


def relative_joint_scores(
    scores: pd.DataFrame,
    by: list[str] | None = None,
    baseline: str | None = None,
) -> pd.DataFrame:
    """Return each model's mean joint scores and their ratio to the baseline.

    Parameters
    ----------
    scores : pandas.DataFrame
        `joint_scores` output for one study.
    by : list of str, optional
        Columns to group by beyond the model.
    baseline : str, optional
        The reference model. Defaults to the study's `STUDY_BASELINES`.

    Returns
    -------
    pandas.DataFrame
        `model`, `by`, `n`, `JOINT` and `rel_<score>` for each, on the
        forecasts each model shares with the baseline.
    """
    by = by or []
    study = str(scores["study"].iloc[0])
    base = scores.loc[scores["model"] == (baseline or STUDY_BASELINES[study])]
    keys = [k for k in _KEYS if k != "model"]
    paired = scores.merge(
        base[[*keys, *JOINT]], on=keys, suffixes=("", "_base")
    )
    g = paired.groupby(["model", *by])
    out = g[list(JOINT)].mean()
    for s in JOINT:
        out[f"rel_{s}"] = g[s].sum() / g[f"{s}_base"].sum()
    out.insert(0, "n", g.size())
    return out.reset_index()


_CELL: Final = ["origin_date", "target_date", "horizon"]


def place_energy(
    forecasts: pd.DataFrame, max_samples: int = 200
) -> pd.DataFrame:
    """Score each pair of models' trajectories jointly over shared places.

    At each origin and target date, a model's draws with one `sample_id`
    form a vector over its places (location and stratum). Each ordered
    pair of models is scored on the places both forecast there, so the
    two scores are of the same places, with the fair energy score on
    log(x + 1) counts.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Sample forecasts in the schema, with `truth` attached.
    max_samples : int
        Samples kept per forecast, the lowest `sample_id`s, which bounds
        the cost. The fair score's expectation does not depend on it.

    Returns
    -------
    pandas.DataFrame
        `model`, `other`, `origin_date`, `target_date`, `horizon`,
        `n_places` and `energy_log`: the model's score on the places it
        shares with `other`.
    """
    columns = ["model", "other", *_CELL, "n_places", *JOINT]
    fc = forecasts.loc[
        forecasts["sample_id"].notna() & forecasts["truth"].notna()
    ]
    if fc.empty:
        return pd.DataFrame(columns=columns)
    stratum = fc.get("stratum", "all")
    fc = fc.assign(place=fc["location"].astype(str) + "|" + stratum)
    rows = []
    for cell, one in fc.groupby(_CELL, sort=True):
        truth = one.groupby("place")["truth"].first()
        wide = {}
        for model, draws in one.groupby("model", sort=True):
            table = draws.pivot_table(
                index="sample_id", columns="place", values="value"
            )
            wide[str(model)] = table.iloc[:max_samples]
        for a, xa in wide.items():
            for b, xb in wide.items():
                if a == b:
                    continue
                shared = sorted(set(xa.columns) & set(xb.columns))
                x = xa[shared].dropna().to_numpy(float)
                if not shared or len(x) < 2:
                    continue
                y = truth.loc[shared].to_numpy(float)
                score = sr.es_ensemble(
                    np.log1p(y), np.log1p(x), estimator="fair"
                )
                rows.append((a, b, *cell, len(shared), float(score)))
    return pd.DataFrame(rows, columns=columns)


def pairwise_joint(
    pairs: pd.DataFrame, reference: str, by_horizon: bool = True
) -> pd.DataFrame:
    """Return each model's pairwise relative joint score.

    For each pair of models, the ratio of their mean scores on the cells
    (origin and target date) both forecast, each scored on the places
    the pair shares. A model's skill is the geometric mean of its ratios
    against every other model, and is given relative to the reference's.

    Parameters
    ----------
    pairs : pandas.DataFrame
        `place_energy` output.
    reference : str
        The model whose skill is 1.
    by_horizon : bool
        Whether to add the same within each horizon.

    Returns
    -------
    pandas.DataFrame
        `model`, `horizon` (missing for the score over all horizons),
        `value` and `n`, the cells the model shares with the reference.
        Empty if the reference has no scores.
    """
    columns = ["model", "horizon", "value", "n"]
    score = JOINT[0]

    def skill(one: pd.DataFrame) -> pd.DataFrame:
        back = one.rename(
            columns={"model": "other", "other": "model", score: "theirs"}
        )
        both = one.merge(back[["model", "other", *_CELL, "theirs"]])
        sums = both.groupby(["model", "other"])[[score, "theirs"]].sum()
        ratio = np.log(sums[score] / sums["theirs"])
        mean = np.exp(ratio.groupby("model").mean())
        if reference not in mean.index:
            return pd.DataFrame(columns=["model", "value", "n"])
        n = both.loc[both["other"] == reference].groupby("model").size()
        out = (mean / mean[reference]).rename("value").reset_index()
        out["n"] = out["model"].map(n)
        return out

    if pairs.empty:
        return pd.DataFrame(columns=columns)
    parts = [skill(pairs).assign(horizon=np.nan)]
    if by_horizon:
        parts += [
            skill(one).assign(horizon=h) for h, one in pairs.groupby("horizon")
        ]
    out = pd.concat(parts, ignore_index=True)
    return out.loc[:, columns]
