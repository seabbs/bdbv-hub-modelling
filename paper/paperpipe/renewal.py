"""The renewal model variants compared on the Ebola hub rounds.

The renewal models were run only for our weekly hub submissions, so their
forecasts are those submissions as submitted, which the paper's Ebola
table reads with every hub model (`paperdata.ebola.load`): the one each
round sent, under its hub id `seabbs-renewal`, from the hub's copy, and
the others from that round's release (`round-<reference date>`).
`renewal_variants` names each hub id's forecast by the model the
submission ledger says went out (`paperdata.ebola.submitted`), keeps the
variants' forecasts of the rounds, and compares each pair of
`RENEWAL_PAIRS` on the forecasts both made, by WIS on the natural and
log scales, for the country, provinces and zones apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd

from paperdata import ebola
from paperfigs.scores import relative_scores
from paperpipe.outputs import _level as level_of

__all__ = ["LEVELS", "RENEWAL_PAIRS", "renewal_variants", "round_scores"]

RENEWAL_PAIRS: Final = {
    "bvd": ("renewalbvd", "renewal"),
    "pooling": ("renewal", "renewalsp"),
}
"""Each comparison: the model and the model it is relative to. `bvd` is
what stabilising with BVDOutbreakSize adds, and `pooling` what pooling
and transmission between places add over fitting each zone on its own."""

LEVELS: Final = ("national", "provinces", "zones")
"""The Ebola levels, each compared on its own."""

COLUMNS: Final = (
    "comparison",
    "model",
    "baseline",
    "level",
    "rel_score",
    "rel_log_score",
    "n",
)


VARIANTS: Final = frozenset(m for pair in RENEWAL_PAIRS.values() for m in pair)
"""The renewal models compared."""


def round_scores(scores: pd.DataFrame, ledger: str | Path) -> pd.DataFrame:
    """Return the variants' scores on the hub rounds, as submitted.

    A hub id's rows of a round are named by the model the ledger's table
    (`ledger`) says went out under it, where that is a variant. Only the
    variants' rows of the rounds the ledger records are kept, so a
    release-backtest forecast of another date is left out.
    """
    sent = ebola.submitted(ledger)
    rounds = set(sent["origin_date"])
    sent = sent.loc[sent["model"].isin(VARIANTS)]
    names = dict(
        zip(
            zip(sent["hub_id"], sent["origin_date"], strict=True),
            sent["model"],
            strict=True,
        )
    )
    scores = scores.assign(origin_date=pd.to_datetime(scores["origin_date"]))
    keys = zip(scores["model"], scores["origin_date"], strict=True)
    scores = scores.assign(model=[names.get(k, k[0]) for k in keys])
    keep = scores["model"].isin(VARIANTS) & scores["origin_date"].isin(rounds)
    return scores.loc[keep].reset_index(drop=True)


def renewal_variants(scores: pd.DataFrame, ledger: str | Path) -> pd.DataFrame:
    """Return each renewal pair's relative WIS by level, on the rounds.

    Parameters
    ----------
    scores : pandas.DataFrame
        The Ebola scores (`paperfigs.scores.score_forecasts`), every model.
    ledger : str or pathlib.Path
        The submission ledger's table of what each round sent
        (`round_scores`).

    Returns
    -------
    pandas.DataFrame
        One row per comparison and level in `LEVELS`: `model`,
        `baseline`, `rel_score` and `rel_log_score` (the model's mean WIS
        over the baseline's on the forecasts both made) and `n`, those
        forecasts. A pair with no shared forecast at a level has no row.
    """
    scores = round_scores(scores, ledger)
    scores = scores.assign(level=level_of(scores))
    out = []
    for name, (model, baseline) in RENEWAL_PAIRS.items():
        pair = scores.loc[scores["model"].isin([model, baseline])]
        if baseline not in set(pair["model"]):
            continue
        rel = relative_scores(pair, by=["level"], baseline=baseline)
        rel = rel.loc[(rel["model"] == model) & rel["level"].isin(LEVELS)]
        out.append(rel.assign(comparison=name, baseline=baseline))
    if not out:
        return pd.DataFrame(columns=list(COLUMNS))
    table = pd.concat(out, ignore_index=True)
    table["_level"] = table["level"].map(LEVELS.index)
    table = table.sort_values(["comparison", "_level"])
    return table[list(COLUMNS)].reset_index(drop=True)
