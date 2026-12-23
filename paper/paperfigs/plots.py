"""The SI score plots, and the styles and axes other figures share.

The score is the WIS for quantile forecasts and the CRPS for samples, and
the labels follow it. Relative scores divide by the baseline's mean score
on matched forecasts and are shown on a log axis with a dashed line at 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    NullFormatter,
)
from nowcasteval.labels import WIS_PART_FILLS, model_label

from paperfigs.factors import (
    bin_factors,
    factor_label,
    relative_by_factor,
)
from paperfigs.periods import PERIOD_ALPHA, PERIODS, add_period
from paperfigs.schema import DEFAULT_STRATUM
from paperfigs.scores import (
    STUDY_BASELINES,
    metric_of,
    relative_scores,
    summarise_scores,
)
from paperfigs.style import (
    INK,
    line_style,
    model_order,
    point_style,
)

__all__ = [
    "DAILY",
    "HUB_TARGETS",
    "RATIO_TICKS",
    "STUDY_HORIZON_BIN",
    "pad_log_limits",
    "part_style",
    "rows_of_target",
    "si_place_dots",
    "si_scores_by_factor",
    "si_scores_by_location_horizon",
    "si_wis_over_time",
    "tint",
]

HATCHES: Final[dict[str, str | None]] = {
    "solid": None,
    "hatch-up": "////",
    "hatch-down": "\\\\\\\\",
}
"""Matplotlib hatch of each WIS part fill (`labels.WIS_PART_FILLS`)."""


def part_style(colour: str, part: str) -> dict:
    """Return a WIS part segment's style: solid, or hatched on white."""
    hatch = HATCHES[WIS_PART_FILLS[part]]
    return {
        "facecolor": colour if hatch is None else "white",
        "edgecolor": colour,
        "hatch": hatch,
        "linewidth": 0.6,
    }


RATIO_TICKS: Final = (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10)
"""The ticks of a log axis of ratios."""

STUDY_HORIZON_BIN: Final[dict[str, int]] = {"synthetic": 7}
"""Studies whose horizons, in days, are binned to weeks for the panels.

The synthetic targets are weekly totals with origins on varying weekdays,
so day horizons are ragged; `horizon // 7` gives weeks from the origin's
week.
"""


def _label(ax: Axes, letter: str, title: str = "") -> None:
    ax.set_title(letter, loc="left", fontweight="bold", fontsize=12)
    if title:
        ax.set_title(title, loc="center")


def _one_study(forecasts: pd.DataFrame) -> str:
    studies = forecasts["study"].unique()
    if len(studies) != 1:
        raise ValueError("The plot shows one study at a time.")
    return str(studies[0])


def _log_ratio_axis(ax: Axes, axis: str = "y") -> None:
    """Log axis for ratios with plain tick labels and a line at 1."""
    which = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    which.set_major_locator(FixedLocator(RATIO_TICKS))
    which.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    which.set_minor_formatter(NullFormatter())
    line = ax.axhline if axis == "y" else ax.axvline
    line(1, color=INK["muted"], linestyle="--", linewidth=1, zorder=0)


def pad_log_limits(ax: Axes, values: np.ndarray, axis: str = "y") -> None:
    """Pad a log axis to hold 1 and the positive finite `values`."""
    v = values[np.isfinite(values) & (values > 0)]
    if v.size == 0:
        return
    lo, hi = min(v.min(), 1.0), max(v.max(), 1.0)
    lims = (lo / 1.15, hi * 1.15)
    (ax.set_ylim if axis == "y" else ax.set_xlim)(*lims)


def _main_stratum(df: pd.DataFrame) -> str:
    """Return `all` if present, else the first stratum."""
    strata = sorted(df["stratum"].unique())
    return DEFAULT_STRATUM if DEFAULT_STRATUM in strata else strata[0]


def _periods(df: pd.DataFrame) -> list[tuple[str | None, float]]:
    """Return each period in `df` with its shade, or one unsplit entry."""
    if "period" not in df.columns:
        return [(None, 1.0)]
    present = set(df["period"])
    return [(p, PERIOD_ALPHA[p]) for p in PERIODS if p in present]


def _pick(df: pd.DataFrame, period: str | None) -> pd.DataFrame:
    return df if period is None else df.loc[df["period"] == period]


def tint(colour: str, share: float) -> tuple[float, float, float]:
    """Mix `share` of `colour` with white."""
    rgb = np.asarray(mpl.colors.to_rgb(colour))
    return tuple(share * rgb + (1 - share))


def _points_by(
    ax: Axes,
    rel: pd.DataFrame,
    by: str,
    models: Sequence[str],
    col: str = "rel_score",
    lines: bool = False,
    rotate: bool = False,
    order: Sequence | None = None,
) -> None:
    cats = (
        list(order)
        if order is not None
        else sorted(rel[by].unique(), key=lambda v: (str(type(v)), v))
    )
    x = np.arange(len(cats))
    periods = _periods(rel)
    n = max(len(models), 1) * len(periods)
    width = 0.75 / n
    for j, m in enumerate(models):
        for k, (period, alpha) in enumerate(periods):
            one = _pick(rel, period)
            one = one.loc[one["model"] == m].set_index(by)[col].reindex(cats)
            if lines:
                ax.plot(
                    cats,
                    one.to_numpy(),
                    lw=1.4,
                    alpha=alpha,
                    **line_style(m, models),
                )
                continue
            offset = (j * len(periods) + k - (n - 1) / 2) * width
            ax.plot(
                x + offset,
                one.to_numpy(),
                ls="none",
                ms=4.5,
                alpha=alpha,
                **point_style(m, models),
            )
    if not lines:
        ax.set_xticks(x)
        if rotate:
            ax.set_xticklabels([str(c) for c in cats], rotation=45, ha="right")
        else:
            ax.set_xticklabels([str(c) for c in cats])
        ax.grid(axis="x", visible=False)
    _log_ratio_axis(ax, "y")
    pad_log_limits(ax, rel[col].to_numpy(dtype=float), "y")


def _split_line(ax: Axes, split: pd.Timestamp | None) -> None:
    """Mark the development/held-out split on a date axis."""
    if split is None:
        return
    ax.axvline(split, color=INK["ink"], ls=":", lw=1.3, zorder=6)
    ax.text(
        split,
        0.98,
        "development | held out",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=7,
        color=INK["ink"],
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        zorder=7,
    )


def _period_handles(split: pd.Timestamp | None) -> list[Patch]:
    if split is None:
        return []
    return [
        Patch(
            color=INK["muted"],
            alpha=PERIOD_ALPHA["development"],
            label="Development half",
        ),
        Patch(
            color=INK["muted"],
            alpha=PERIOD_ALPHA["held out"],
            label="Held-out half",
        ),
    ]


def _level_order(levels: Sequence[str]) -> list[str]:
    """Order levels by their leading number if they have one."""

    def key(v: str) -> tuple[int, float, str]:
        try:
            return (0, float(v.split(" to ")[0]), v)
        except ValueError:
            return (1, 0.0, v)

    return sorted(levels, key=key)


HUB_TARGETS: Final = {"germany": "7day", "ebola": "weekly"}
"""Each case study's hub target, which the main text scores."""

DAILY: Final = "daily"
"""The daily target, scored in the SI only."""


def rows_of_target(df: pd.DataFrame, target: str | None) -> pd.DataFrame:
    """Return the rows of one target, or every row if `target` is None.

    A table with no `target` column holds the hub's target only, so it
    has no rows for `DAILY` and every row for any other target.
    """
    if target is None:
        return df
    if "target" not in df:
        return df.iloc[0:0] if target == DAILY else df
    return df.loc[df["target"] == target]


def si_scores_by_location_horizon(
    scores: pd.DataFrame,
    baseline: str | None = None,
    col: str = "rel_score",
    ncol: int = 4,
    split: pd.Timestamp | None = None,
) -> Figure:
    """Plot the relative score by horizon for every location and stratum.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study.
    baseline : str, optional
        Reference model. Defaults to the study's in `STUDY_BASELINES`.
    col : str
        `rel_score` or `rel_log_score`.
    ncol : int
        Panels per row.
    split : pandas.Timestamp, optional
        First held-out origin date; each half then gets its own line,
        the development half lighter.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per location, sharing axes.
    """
    name = metric_of(scores).upper()
    halves = ["period"] if split is not None else []
    rel = relative_scores(
        add_period(scores, split),
        ["location", "stratum", "horizon", *halves],
        baseline,
    )
    main = _main_stratum(rel)
    rel["series"] = rel["location"].where(
        rel["stratum"] == main, rel["location"] + " " + rel["stratum"]
    )
    models = model_order(rel["model"].unique())
    # Each location's main stratum comes before its other strata.
    order = rel.assign(_sub=rel["stratum"] != main).sort_values(
        ["location", "_sub", "stratum"]
    )
    locs = list(dict.fromkeys(order["series"]))
    nrow = int(np.ceil(len(locs) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(3 * ncol, 2.4 * nrow + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    flat = list(axes.ravel())
    for ax in flat[len(locs) :]:
        ax.remove()
    for ax, loc in zip(flat, locs, strict=False):
        _points_by(
            ax,
            rel.loc[rel["series"] == loc],
            "horizon",
            models,
            col,
            lines=True,
        )
        ax.set_title(loc)
    pad_log_limits(flat[0], rel[col].to_numpy(dtype=float))
    scale = "log scale" if col == "rel_log_score" else "natural scale"
    fig.supylabel(f"Relative {name} ({scale})", fontsize=9)
    for ax in flat[max(0, len(locs) - ncol) : len(locs)]:
        ax.set_xlabel("Horizon")
    _legend_models(fig, models, split)
    return fig


def _legend_models(
    fig: Figure, models: Sequence[str], split: pd.Timestamp | None = None
) -> None:
    handles: list = [
        Line2D([], [], lw=1.6, label=model_label(m), **line_style(m, models))
        for m in models
    ]
    handles += _period_handles(split)
    # As many columns, up to four, as fit the figure's width.
    for ncol in range(min(len(handles), 4), 0, -1):
        key = fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=ncol,
            handlelength=2.6,
        )
        if ncol == 1 or key.get_window_extent().width <= fig.bbox.width:
            return
        key.remove()


def si_wis_over_time(
    scores: pd.DataFrame, split: pd.Timestamp | None = None
) -> Figure:
    """Plot the mean score by origin date, natural and log scale.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study.
    split : pandas.Timestamp, optional
        First held-out origin date, marked with a dotted line.

    Returns
    -------
    matplotlib.figure.Figure
        Two panels: the score on a log axis, and the log-scale score.
    """
    name = metric_of(scores).upper()
    summary = summarise_scores(scores, ["origin_date"])
    models = model_order(summary["model"].unique())
    origins = sorted(summary["origin_date"].unique())
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 3.8), sharex=True, layout="constrained"
    )
    for ax, col, letter, title in (
        (axes[0], "score", "A", name),
        (axes[1], "log_score", "B", f"{name}, log scale"),
    ):
        for m in models:
            # Reindex on every origin so a skipped origin breaks the line.
            one = (
                summary.loc[summary["model"] == m]
                .set_index("origin_date")[col]
                .reindex(origins)
            )
            ax.plot(origins, one.to_numpy(), lw=1.4, **line_style(m, models))
        _label(ax, letter, title)
        locator = mdates.AutoDateLocator(maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_xlabel("Origin date")
        _split_line(ax, split)
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].set_ylabel(f"Mean {name}")
    axes[1].set_ylabel(f"Mean {name} of log(x + 1)")
    # Lines are not shaded by half here; the dotted line marks the split.
    _legend_models(fig, models)
    return fig


def si_scores_by_factor(
    scores: pd.DataFrame,
    factors: pd.DataFrame,
    baseline: str | None = None,
    col: str = "rel_score",
    ncol: int = 3,
    split: pd.Timestamp | None = None,
) -> Figure:
    """Plot relative scores by level for every scenario factor.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for the synthetic study.
    factors : pandas.DataFrame
        Scenario factor values by `location`.
    baseline : str, optional
        Reference model. Defaults to the study's in `STUDY_BASELINES`.
    col : str
        `rel_score` or `rel_log_score`.
    ncol : int
        Panels per row.
    split : pandas.Timestamp, optional
        First held-out origin date; each half then gets its own points,
        the development half lighter.

    Returns
    -------
    matplotlib.figure.Figure
        One panel per factor, sharing the y axis.
    """
    name = metric_of(scores).upper()
    halves = ["period"] if split is not None else []
    rel = relative_by_factor(
        add_period(scores, split), bin_factors(factors), baseline, halves
    )
    models = model_order(rel["model"].unique())
    names = list(dict.fromkeys(rel["factor"]))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(
        nrow,
        ncol,
        figsize=(3.6 * ncol, 2.8 * nrow + 0.6),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    flat = list(axes.ravel())
    for ax in flat[len(names) :]:
        ax.remove()
    for ax, f in zip(flat, names, strict=False):
        one = rel.loc[rel["factor"] == f]
        order = _level_order(one["level"].unique())
        _points_by(ax, one, "level", models, col, rotate=True, order=order)
        ax.set_title(factor_label(f))
    pad_log_limits(flat[0], rel[col].to_numpy(dtype=float))
    scale = "log scale" if col == "rel_log_score" else "natural scale"
    fig.supylabel(f"Relative {name} ({scale})", fontsize=9)
    _legend_models(fig, models, split)
    return fig


def si_place_dots(
    scores: pd.DataFrame,
    models: Sequence[str],
    baseline: str | None = None,
) -> Figure:
    """Plot each place's relative score, one dot per model.

    Every location and stratum of the study gets a row, so the SI covers
    all places without a panel each.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study.
    models : sequence of str
        Models to show.
    baseline : str, optional
        Model relative scores are divided by. Defaults to the study's
        entry in `STUDY_BASELINES`.

    Returns
    -------
    matplotlib.figure.Figure
        A dot plot on a log axis with a line at 1.
    """
    study = _one_study(scores)
    baseline = baseline or STUDY_BASELINES[study]
    name = metric_of(scores).upper()
    rel = relative_scores(scores, ["location", "stratum"], baseline)
    rel = rel.loc[rel["model"].isin(models)]
    rel = rel.assign(
        place=[
            loc if st == DEFAULT_STRATUM else f"{loc}, {st}"
            for loc, st in zip(rel["location"], rel["stratum"], strict=True)
        ]
    )
    places = sorted(rel["place"].unique())
    y = {p: i for i, p in enumerate(places)}
    fig, ax = plt.subplots(
        figsize=(5, 0.22 * len(places) + 1.2), layout="constrained"
    )
    for m in models:
        one = rel.loc[rel["model"] == m]
        ax.plot(
            one["rel_score"],
            one["place"].map(y),
            ls="none",
            ms=5,
            label=model_label(m),
            **point_style(m, models),
        )
    _log_ratio_axis(ax, axis="x")
    ax.set_yticks(range(len(places)), places, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"{name} relative to {model_label(baseline)}")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    return fig
