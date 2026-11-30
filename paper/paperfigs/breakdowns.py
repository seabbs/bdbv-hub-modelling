"""The SI's breakdown of each study's scores, as model by category grids.

One grid per target of a case study (columns its levels, overall first),
or per level of the synthetic study (columns its data aggregations,
pooled first), from `paperpipe.breakdowns.breakdown_table`. Each cell is
a model's relative WIS against the random walk nowcast, printed, and
coloured on a log scale from blue (better) through white at 1 to red.
Models are rows named on the axis, the reference first and the rest by
their overall score. With a split, each period has its own row of grids.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from nowcasteval.labels import model_label

from paperfigs.periods import PERIODS

__all__ = [
    "TARGET_LABELS",
    "breakdown_figure",
    "level_label",
    "target_label",
]

TARGET_LABELS: Final[dict[str, str]] = {
    "all": "All aggregations",
    "weekly": "Weekly totals",
    "weekly_counts": "Weekly totals,\nweekly counts",
    "weekly_daily_releases": "Weekly totals,\ndaily releases",
    "7day": "7-day rolling sums",
    "daily": "Daily counts",
    "3day_steps": "3-day totals,\n3-day steps",
    "3day_totals": "3-day totals,\ndaily counts",
    "3day_rolling": "3-day rolling sums",
}
"""Display names of the targets."""

_SYNTHETIC_LABELS: Final[dict[str, str]] = {
    "weekly": "Weekly totals,\ndaily counts,\nweekly releases",
    "weekly_counts": "Weekly totals,\nweekly counts,\nweekly releases",
    "weekly_daily_releases": "Weekly totals,\ndaily counts,\ndaily releases",
    "7day": "7-day rolling\nsums, daily\nreleases",
    "daily": "Daily counts,\ndaily releases",
    "3day_steps": "3-day totals,\n3-day steps,\ndaily releases",
    "3day_totals": "3-day totals,\ndaily counts,\ndaily releases",
    "3day_rolling": "3-day rolling\nsums, daily\nreleases",
}
"""The synthetic study's aggregations: what is scored, from which data
and releases."""

_CMAP: Final = LinearSegmentedColormap.from_list(
    "rel", ["#2166ac", "#f7f7f7", "#b2182b"]
)
_LIMIT: Final = np.log(3.0)


def level_label(level: str, pooled: bool = False) -> str:
    """Return a level's display name: `all` as overall."""
    if level == "all":
        return "All levels" if pooled else "Overall"
    return level[:1].upper() + level[1:]


def target_label(study: str, target: str) -> str:
    """Return a target's display name in a study."""
    if study == "synthetic" and target in _SYNTHETIC_LABELS:
        return _SYNTHETIC_LABELS[target]
    return TARGET_LABELS.get(target, target)


def _model_order(table: pd.DataFrame, reference: str) -> list[str]:
    from paperpipe.breakdowns import LEVEL_ALL

    overall = table.loc[table["level"] == LEVEL_ALL]
    mean = overall.groupby("model")["rel_score"].mean().sort_values()
    rest = [m for m in mean.index if m != reference]
    others = sorted(set(table["model"]) - set(mean.index) - {reference})
    return [reference, *rest, *others]


def _grid(
    ax: Axes, wide: pd.DataFrame, models: Sequence[str], labels: list[str]
) -> None:
    v = wide.reindex(index=list(models)).to_numpy(dtype=float)
    shade = np.clip(np.log(np.where(v > 0, v, np.nan)), -_LIMIT, _LIMIT)
    ax.imshow(
        np.ma.masked_invalid(shade),
        cmap=_CMAP,
        norm=Normalize(-_LIMIT, _LIMIT),
        aspect="auto",
        interpolation="nearest",
    )
    for (i, j), x in np.ndenumerate(v):
        dark = np.isfinite(x) and abs(shade[i, j]) > 0.6 * _LIMIT
        ax.text(
            j,
            i,
            f"{x:.2f}" if np.isfinite(x) else "\N{EN DASH}",
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if dark else "black",
        )
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_yticks(range(len(models)), [model_label(m) for m in models])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def breakdown_figure(
    table: pd.DataFrame, study: str, reference: str = "randomwalknowcast"
) -> Figure:
    """Plot a study's relative WIS by target and level.

    Parameters
    ----------
    table : pandas.DataFrame
        `paperpipe.breakdowns.breakdown_table` output for one study.
    study : str
        The study, which sets the panels: one per target of a case study,
        one per level of the synthetic study.
    reference : str
        The model scores are relative to, the first row.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from paperpipe.breakdowns import (
        LEVEL_ORDER,
        POOLED_STUDIES,
        TARGET_ORDER,
    )

    pooled = study in POOLED_STUDIES
    facet, column = ("level", "target") if pooled else ("target", "level")
    facet_order = LEVEL_ORDER if pooled else TARGET_ORDER
    col_order = TARGET_ORDER if pooled else LEVEL_ORDER
    periods = (
        [p for p in PERIODS if p in set(table["period"])]
        if "period" in table.columns
        else [None]
    )
    facets = sorted(
        set(table[facet]),
        key=lambda v: facet_order.index(v) if v in facet_order else 99,
    )
    models = _model_order(table, reference)
    ncol = max(len(facets), 1)
    widths = [
        max(table.loc[table[facet] == f, column].nunique(), 1) for f in facets
    ] or [1]
    fig, axes = plt.subplots(
        len(periods),
        ncol,
        figsize=(
            1.2 * sum(widths) + 2.5,
            0.32 * len(models) * len(periods) + 1.6,
        ),
        gridspec_kw={"width_ratios": widths},
        squeeze=False,
        layout="constrained",
    )
    for r, period in enumerate(periods):
        rows = table if period is None else table.loc[table["period"] == period]
        for c, f in enumerate(facets):
            ax = axes[r][c]
            one = rows.loc[rows[facet] == f]
            cols = sorted(
                set(one[column]),
                key=lambda v: col_order.index(v) if v in col_order else 99,
            )
            wide = one.pivot_table(
                index="model", columns=column, values="rel_score"
            ).reindex(columns=cols)
            labels = [
                target_label(study, x)
                if column == "target"
                else level_label(str(x))
                for x in cols
            ]
            _grid(ax, wide, models, labels)
            name = (
                target_label(study, f)
                if facet == "target"
                else level_label(str(f), pooled=True)
            )
            title = name.replace("\n", " ")
            if period is not None:
                title = f"{title} ({period})"
            ax.set_title(title, fontsize=8.5)
            if c:
                ax.set_yticklabels([])
    fig.suptitle(f"Relative WIS against {model_label(reference)}", fontsize=9)
    return fig
