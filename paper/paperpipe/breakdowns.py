"""Each study's scores broken down by target and level, plus overall.

Following the German hub's evaluation (Wolffram et al. 2023), the scores
of each study are summarised overall and by level of its hierarchy
(`score_levels`): national, states and age groups for Germany; national,
provinces and health zones for Ebola; and for the synthetic study the
country, its places, its age groups and the age groups of each place.
They are also broken down by target (`paperfigs.schema` `target`): the
German 7-day sums and daily counts, which are never pooled, and the
synthetic study's data aggregations, which are also pooled
(`POOLED_STUDIES`), as its overall score.

`breakdown_table` gives the full table for the SI, `key_breakdown` the
main text's (by level of the hub's target for the case studies, by
aggregation for the synthetic study) and `breakdown_summary` the numbers
the text quotes. Relative scores are against the random walk nowcast
(`paperpipe.outputs.REFERENCE`).
"""

from __future__ import annotations

from typing import Final

import pandas as pd

from paperfigs.periods import PERIODS, add_period
from paperfigs.schema import DEFAULT_TARGETS, with_keys
from paperpipe.outputs import REFERENCE, _level, _table
from paperpipe.validation import synthetic_level

__all__ = [
    "LEVEL_ALL",
    "LEVEL_ORDER",
    "POOLED_STUDIES",
    "TARGET_ALL",
    "TARGET_ORDER",
    "breakdown_summary",
    "breakdown_table",
    "key_breakdown",
    "score_levels",
]

LEVEL_ALL: Final = "all"
"""The level of the scores over every level."""

TARGET_ALL: Final = "all"
"""The target of the scores pooled over a study's targets."""

LEVEL_ORDER: Final = (
    LEVEL_ALL,
    "national",
    "states",
    "provinces",
    "places",
    "zones",
    "age groups",
    "places by age",
)
"""Levels in the order the tables and figures show them."""

TARGET_ORDER: Final = (
    TARGET_ALL,
    "weekly",
    "weekly_counts",
    "weekly_daily_releases",
    "7day",
    "daily",
)
"""Targets in the order the tables and figures show them."""

POOLED_STUDIES: Final = ("synthetic",)
"""Studies whose overall score pools their targets: the synthetic study's
data aggregations, of the same simulations. The German targets are two
views of one forecast and are reported apart."""

PENDING: Final = "pending"
"""A quoted number with no score yet."""


def score_levels(scores: pd.DataFrame) -> pd.Series:
    """Return the level of each row of one or more studies' scores.

    Synthetic series take theirs from their hub code
    (`paperpipe.validation.synthetic_level`), the case studies' from
    their location and stratum (`paperpipe.outputs._level`).
    """
    rows = with_keys(scores)
    out = pd.Series(index=rows.index, dtype=object)
    syn = rows["study"] == "synthetic"
    if syn.any():
        out[syn] = rows.loc[syn, "location"].astype(str).map(synthetic_level)
    if (~syn).any():
        out[~syn] = _level(rows.loc[~syn])
    return out


def _order(values: pd.Series, order: tuple[str, ...]) -> pd.Series:
    rank = {v: i for i, v in enumerate(order)}
    return values.map(lambda v: rank.get(v, len(order)))


def breakdown_table(
    scores: pd.DataFrame,
    split: pd.Timestamp | None = None,
    baseline: str = REFERENCE,
) -> pd.DataFrame:
    """Return one study's scores by target and level, and overall.

    Parameters
    ----------
    scores : pandas.DataFrame
        One study's scores (`paperfigs.scores.score_forecasts`).
    split : pandas.Timestamp, optional
        First held-out origin date: the table is then split by `period`.
    baseline : str
        The model relative scores divide by.

    Returns
    -------
    pandas.DataFrame
        `outputs._table`'s columns by (`period`,) `target` and `level`:
        level `LEVEL_ALL` over every level, and for a study of
        `POOLED_STUDIES` target `TARGET_ALL` over every target.
    """
    rows = with_keys(scores)
    if rows.empty or baseline not in set(rows["model"]):
        return pd.DataFrame(columns=["study", "model", "target", "level"])
    rows = add_period(rows, split) if split is not None else rows
    period = ["period"] if split is not None else []
    rows = rows.assign(level=score_levels(rows))
    every = pd.concat([rows.assign(level=LEVEL_ALL), rows], ignore_index=True)
    parts = [every]
    studies = set(rows["study"])
    several = (rows["target"] != rows["target"].iloc[0]).any()
    if studies & set(POOLED_STUDIES) and several:
        parts.append(_shared(every).assign(target=TARGET_ALL))
    by = [*period, "target", "level"]
    table = pd.concat(
        [_table(p, by, baseline) for p in parts], ignore_index=True
    )
    keys = [
        *period,
        _order(table["target"], TARGET_ORDER),
        _order(table["level"], LEVEL_ORDER),
    ]
    order = pd.DataFrame(
        {f"k{i}": k for i, k in enumerate(keys)} | {"model": table["model"]}
    )
    return table.loc[order.sort_values(list(order.columns)).index].reset_index(
        drop=True
    )


def _shared(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the models and locations scored under every target.

    The further aggregations are run on fewer outbreaks by fewer models,
    so the pooled score is over what every aggregation shares.
    """
    n = rows["target"].nunique()
    models = rows.groupby("model")["target"].nunique()
    places = rows.groupby("location")["target"].nunique()
    keep = rows["model"].isin(models.index[models == n]) & rows[
        "location"
    ].isin(places.index[places == n])
    return rows.loc[keep]


def _latest(table: pd.DataFrame) -> pd.DataFrame:
    """Keep the latest period the table has, as the text quotes it."""
    if "period" not in table.columns:
        return table
    present = [p for p in PERIODS if p in set(table["period"])]
    return table.loc[table["period"] == present[-1]] if present else table


def key_breakdown(table: pd.DataFrame, study: str) -> pd.DataFrame:
    """Return the main text's breakdown: models by category, `rel_score`.

    The case studies by level of their default target (the hub's), the
    synthetic study by target over every level. The first column is
    `model`, then each category with scores, in `LEVEL_ORDER` or
    `TARGET_ORDER`; the latest period only.
    """
    if table.empty:
        return pd.DataFrame(columns=["model"])
    rows = _latest(table)
    order: tuple[str, ...]
    if study in POOLED_STUDIES:
        rows = rows.loc[rows["level"] == LEVEL_ALL]
        by, order = "target", TARGET_ORDER
    else:
        rows = rows.loc[rows["target"] == DEFAULT_TARGETS[study]]
        by, order = "level", LEVEL_ORDER
    wide = rows.pivot_table(
        index="model", columns=by, values="rel_score", observed=True
    )
    cols = sorted(wide.columns, key=lambda c: (_rank(c, order), str(c)))
    return wide.reindex(columns=cols).reset_index()


def _rank(value: str, order: tuple[str, ...]) -> int:
    return order.index(value) if value in order else len(order)


def _key(name: str) -> str:
    """Return a metadata key: spaces and `-` as `_`."""
    return str(name).replace(" ", "_").replace("-", "_")


def breakdown_summary(
    table: pd.DataFrame, models: tuple[str, ...] | None = None
) -> dict[str, dict[str, dict[str, float | str]]]:
    """Return each target's and level's relative scores, as the text quotes.

    Parameters
    ----------
    table : pandas.DataFrame
        `breakdown_table` output.
    models : tuple of str, optional
        The models quoted; every model of the table by default.

    Returns
    -------
    dict
        `{target: {level: {model: rel_score}}}`, to two decimals, keys
        with `_` for spaces and `-`, from the latest period; `pending`
        where a model has no score.
    """
    rows = _latest(table)
    quoted = models or tuple(dict.fromkeys(rows["model"]))
    out: dict[str, dict[str, dict[str, float | str]]] = {}
    for (target, level), one in rows.groupby(["target", "level"], sort=False):
        rel = one.set_index("model")["rel_score"].dropna()
        out.setdefault(_key(str(target)), {})[_key(str(level))] = {
            _key(m): round(float(rel[m]), 2) if m in rel.index else PENDING
            for m in quoted
        }
    return out
