"""Results figures with one row per model, named on the axis.

They follow the German COVID-19 nowcast hub's evaluation (Wolffram et
al. 2023, Figs 5, 7 and 8): models are rows with their display names
(`nowcasteval.labels.model_label`) as y tick labels, so no legend is
needed to tell them apart, and colours only reinforce. Scores by horizon,
by location level and by scenario factor are model by category grids
with the relative score printed in each cell, where the hub's own figures
drew unlabelled lines.

Each figure shows a study's development part above its held-out part
(`PART_TITLES`), each a block of the same panels with the same model
rows. A part without rows is a short placeholder saying why, so a
development build shows the held-out part as pending. Rows are ordered
by score in the latest part present, held out once the paper run has it.

- `ours_figure`: the random walk nowcast and our Chronos-2 models,
  relative to the random walk nowcast (`OURS` in the main text; the
  variants in the SI with the same layout).
- `hub_figure`: every hub team's model, the hub's baseline and ensembles
  as ordinary rows, with the random walk nowcast and the fine-tuned model
  (`HUB_OURS`), scored against the random walk nowcast as each hub did
  (`HUB_METHODS`): on the forecasts every model made for Germany, by
  pairwise relative skill on shared forecasts for Ebola.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure, SubFigure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from nowcasteval.labels import (
    MODEL_LABELS,
    NEUTRAL,
    WIS_PART_STACK,
    model_label,
)

from paperfigs.factors import (
    ALWAYS_SHOWN,
    bin_factors,
    factor_label,
    redundant_factors,
    relative_by_factor,
    top_factors,
)
from paperfigs.periods import PERIODS, add_period
from paperfigs.plots import (
    STUDY_HORIZON_BIN,
    _log_ratio_axis,
    _main_stratum,
    _pad_log_limits,
    _part_columns,
    _part_style,
    _split_line,
    _tint,
    plot_nowcasts,
)
from paperfigs.scores import (
    WIS_PARTS,
    common_rows,
    coverage_columns,
    metric_of,
    pairwise_scores,
    relative_scores,
    shared_forecasts,
    summarise_scores,
)
from paperfigs.style import INK, MODEL_ORDER, model_style

__all__ = [
    "HUB_METHODS",
    "HUB_OURS",
    "NATIONALS",
    "OURS",
    "PART_TITLES",
    "REFERENCE",
    "VARIANTS",
    "hub_figure",
    "hub_models",
    "hub_rows",
    "label_parts",
    "location_level",
    "ours_figure",
    "row_order",
]

REFERENCE: Final = "randomwalknowcast"
"""The model every relative score divides by."""

OURS: Final = (
    "randomwalknowcast",
    "foundation_zeroshot_complete",
    "foundation_zeroshot",
    "foundation",
)
"""Our models in the main text: the random walk nowcast, zero-shot
Chronos-2 on complete data and on the reporting triangle, and the
fine-tuned model."""

VARIANTS: Final = (
    "randomwalknowcast",
    "foundation",
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
    "foundation_real",
)
"""The SI's variants of our models, with the random walk nowcast and the
fine-tuned model for reference: Chronos-2 given the random walk nowcast's
median (zero-shot and fine-tuned) and fine-tuned on real data. Those a
study has no scores for are left out."""

HUB_OURS: Final = ("randomwalknowcast", "foundation")
"""Our models in the figure against the hub."""

HUB_METHODS: Final[dict[str, str]] = {
    "germany": "common",
    "ebola": "pairwise",
}
"""How each figure against the hub scores, following the hub. Germany as
Wolffram et al. (2023): mean and relative WIS on the forecasts every model
made, with the pairwise comparison an SI check. Ebola: the hub's models
cover different targets, places and rounds, so pairwise relative skill on
shared forecasts."""

HUB_SHARED: Final = ("KIT-frozen_baseline", "BDBVHub-baseline", "hub_ensemble")
"""The hubs' own models that have display names: shown as hub models."""

_OUR_PREFIXES: Final = ("foundation", "randomwalk", "pprandomwalk", "renewal")

NATIONALS: Final = ("DE", "CD")
"""The national location of each case study."""

PART_TITLES: Final[dict[str, dict[str, str]]] = {
    "synthetic": {
        PERIODS[0]: "Validation simulations",
        PERIODS[1]: "Test simulations",
    },
    "germany": {
        PERIODS[0]: "Development period, 22 Nov 2021 to 9 Feb 2022",
        PERIODS[1]: "Test period, 10 Feb to 29 Apr 2022",
    },
    "ebola": {
        PERIODS[0]: "Development rounds",
        PERIODS[1]: "Test rounds",
    },
}
"""Each study's title of its development and held-out parts."""

_EMPTY: Final[dict[tuple[str, str], str]] = {
    ("ebola", PERIODS[0]): "none, as the Ebola study is held out whole.",
    ("synthetic", PERIODS[0]): "scored in the development build.",
}
"""Why a study's part has no rows, where it is not held out."""

_HELD: Final = "held out until the paper run."

_ROW_IN: Final = 0.2
"""Height of one model row, in inches."""

_GRID_CMAP: Final = LinearSegmentedColormap.from_list(
    "relative", ["#3b7dc4", "#f6f6f3", "#d0573f"]
)
"""Grid cells: blue below 1 (better than the reference), red above."""

_GRID_LIMIT: Final = np.log(3.0)
"""Grid colours saturate at a third and three times the reference."""


def label_parts(
    df: pd.DataFrame, split: pd.Timestamp | None, held_out_run: bool
) -> pd.DataFrame:
    """Label each row `development` or `held out` in a `period` column.

    With a `split`, rows from it are held out (`add_period`). Without one
    the run decides: a paper run's rows are all held out (the test
    simulations, the Ebola rounds) and a development run's none.
    """
    if split is not None:
        return add_period(df, split)
    return df.assign(period=PERIODS[1] if held_out_run else PERIODS[0])


def row_order(
    scores: Mapping[str, pd.Series], models: Sequence[str]
) -> list[str]:
    """Order models by score in the latest part present, best first.

    Parameters
    ----------
    scores : mapping
        Each part's score by model (a lower score is better).
    models : sequence of str
        The models to order. Those without a score in that part go last,
        in their given order.

    Returns
    -------
    list of str
        The models, top row first.
    """
    present = [p for p in PERIODS if p in scores and not scores[p].empty]
    if not present:
        return list(models)
    by = scores[present[-1]].reindex(list(models))
    scored = by.dropna().sort_values(kind="stable")
    return [*scored.index, *[m for m in models if m not in scored.index]]


def location_level(scores: pd.DataFrame) -> pd.Series:
    """Return the level of each German or Ebola row.

    Age groups (German strata of the country), national, zones (Ebola
    health zones, two parts below the country) and states or provinces.
    """

    def level(location: str, stratum: str) -> str:
        if stratum != "all":
            return "age groups"
        if location in NATIONALS:
            return "national"
        if location.count("-") >= 2:
            return "zones"
        return "states" if location.startswith("DE") else "provinces"

    return pd.Series(
        [
            level(str(loc), str(st))
            for loc, st in zip(
                scores["location"],
                scores["stratum"].fillna("all"),
                strict=True,
            )
        ],
        index=scores.index,
        dtype=object,
    )


_LEVEL_ORDER: Final = (
    "national",
    "states",
    "provinces",
    "zones",
    "age groups",
)


def _is_ours(model: str) -> bool:
    if model in HUB_SHARED:
        return False
    base = model.split("@", 1)[0].removesuffix("_real")
    return base in MODEL_LABELS or base.startswith(_OUR_PREFIXES)


def hub_models(models: Sequence[str]) -> list[str]:
    """Return the models of the figure against the hub.

    Every hub model (teams, the hub's baseline and ensembles) and our
    `HUB_OURS`, in `MODEL_ORDER` and then by name.
    """
    keep = {str(m) for m in models if m in HUB_OURS or not _is_ours(str(m))}
    known = [m for m in MODEL_ORDER if m in keep]
    return known + sorted(keep - set(known))


def hub_rows(scores: pd.DataFrame) -> pd.DataFrame:
    """Return the scores the figure against the hub compares.

    The hub models' and `HUB_OURS`' rows at the horizons the hub's models
    forecast, so our forecasts beyond them do not enter.
    """
    models = hub_models(list(scores["model"].unique()))
    rows = scores.loc[scores["model"].isin(models)]
    teams = rows.loc[~rows["model"].isin(HUB_OURS), "horizon"]
    if not teams.empty:
        rows = rows.loc[rows["horizon"].isin(set(teams))]
    return rows


def _colour(model: str, models: Sequence[str]) -> str:
    """Return a model's colour; hub teams without one are neutral."""
    from paperfigs.style import _STYLE

    if model in _STYLE:
        return model_style(model, models)[0]
    return NEUTRAL


def _rows_axis(ax: Axes, models: Sequence[str], names: bool) -> None:
    """Put the models on the y axis, top first, named in their colour."""
    ax.set_yticks(range(len(models)))
    ax.set_ylim(len(models) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if not names:
        ax.set_yticklabels([])
        return
    ax.set_yticklabels([model_label(m) for m in models])
    for tick, m in zip(ax.get_yticklabels(), models, strict=True):
        known = _colour(m, models) != NEUTRAL
        tick.set_color(_colour(m, models) if known else INK["ink"])
        tick.set_fontweight("bold" if m in HUB_OURS and known else "normal")
    ax.set_gid("rows")


def _value(ax: Axes, y: float, x: float, text: str) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(2, 0),
        textcoords="offset points",
        va="center",
        fontsize=6.5,
        color=INK["text"],
    )


def _col(df: pd.DataFrame, col: str) -> np.ndarray:
    """Return a column as floats, row by row."""
    return df[col].to_numpy(dtype=float)


def _bars_relative(
    ax: Axes,
    rel: pd.DataFrame,
    models: Sequence[str],
    name: str,
    col: str = "rel_score",
) -> None:
    """Relative score, stacked from its WIS parts.

    Each part is over the reference's WIS on the same forecasts, so they
    sum to the relative WIS: `rel_score` on counts, `rel_log_score` on log
    counts. A CRPS has no parts and is one bar.
    """
    rel = rel.set_index("model").reindex(list(models))
    cols = _part_columns(rel.reset_index(), col)
    prefix = "rel_log_" if col == "rel_log_score" else "rel_"
    for i, m in enumerate(models):
        total = _col(rel, col)[i]
        if not np.isfinite(total):
            continue
        colour = _colour(m, models)
        if cols:
            left = 0.0
            for part in WIS_PART_STACK:
                width = _col(rel, f"{prefix}{part}")[i]
                ax.barh(
                    i,
                    width,
                    left=left,
                    height=0.72,
                    **_part_style(colour, part),
                )
                left += width
        else:
            ax.barh(i, total, height=0.72, color=colour)
        _value(ax, i, total, f"{total:.2f}")
    ax.axvline(1, color=INK["muted"], ls="--", lw=1, zorder=3)
    top = np.nanmax(rel[col].to_numpy(dtype=float), initial=1.0)
    ax.set_xlim(0, max(top, 1.0) * 1.3)
    ax.set_xlabel(f"Relative {name}")


def _dots_log(
    ax: Axes, values: pd.Series, models: Sequence[str], label: str
) -> None:
    """One dot per model on a log axis, with a line at 1."""
    v = values.reindex(list(models)).to_numpy(dtype=float)
    for i, m in enumerate(models):
        if not np.isfinite(v[i]):
            continue
        colour = _colour(m, models)
        ax.plot([1, v[i]], [i, i], color=colour, lw=1.4, zorder=2)
        ax.plot(v[i], i, "o", ms=4.5, color=colour, zorder=3)
    _log_ratio_axis(ax, "x")
    _pad_log_limits(ax, v, "x")
    ax.set_xlabel(label)


def _bars_mean_wis(
    ax: Axes, summary: pd.DataFrame, models: Sequence[str]
) -> None:
    """Mean score stacked from its WIS parts, as the hub's Fig 7."""
    s = summary.set_index("model").reindex(list(models))
    parts = all(p in s and s[p].notna().any() for p in WIS_PARTS)
    for i, m in enumerate(models):
        total = _col(s, "score")[i]
        if not np.isfinite(total):
            continue
        colour = _colour(m, models)
        if parts:
            left = 0.0
            for part in WIS_PART_STACK:
                width = _col(s, part)[i]
                ax.barh(
                    i,
                    width,
                    left=left,
                    height=0.72,
                    **_part_style(colour, part),
                )
                left += width
        else:
            ax.barh(i, total, height=0.72, color=colour)
        _value(ax, i, total, f"{total:,.0f}")
    top = np.nanmax(s["score"].to_numpy(dtype=float), initial=1.0)
    ax.set_xlim(0, top * 1.35)
    ax.set_xlabel("National")


def _bars_coverage(
    ax: Axes, summary: pd.DataFrame, models: Sequence[str]
) -> None:
    """Narrowest interval solid and widest light, with the nominal lines."""
    cols = coverage_columns(summary)
    narrow, wide = cols[0], cols[-1]
    levels = [int(c.split("_")[1]) / 100 for c in (narrow, wide)]
    s = summary.set_index("model").reindex(list(models))
    for i, m in enumerate(models):
        colour = _colour(m, models)
        ax.barh(
            i - 0.18,
            _col(s, wide)[i],
            height=0.36,
            color=_tint(colour, 0.4),
            ec=colour,
            lw=0.5,
        )
        ax.barh(i + 0.18, _col(s, narrow)[i], height=0.36, color=colour)
    for level in levels:
        ax.axvline(level, color=INK["muted"], ls="--", lw=1, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel(f"{levels[0]:.0%} solid\n{levels[1]:.0%} light")


def _bars_bias(ax: Axes, summary: pd.DataFrame, models: Sequence[str]) -> None:
    s = summary.set_index("model")["bias"].reindex(list(models))
    for i, m in enumerate(models):
        if np.isfinite(s[m]):
            ax.barh(i, s[m], height=0.72, color=_colour(m, models))
    ax.axvline(0, color=INK["muted"], ls="--", lw=1, zorder=0)
    lim = max(0.25, float(np.nanmax(np.abs(s.to_numpy(float)))) * 1.15)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Mean bias")


def _grid(
    ax: Axes,
    table: pd.DataFrame,
    models: Sequence[str],
    xlabel: str,
    rotate: bool = False,
) -> None:
    """Models by categories, each cell its relative score, printed.

    Colours run on the log scale from blue (better than the reference)
    through white at 1 to red, saturating at a third and three times.
    """
    t = table.reindex(index=list(models))
    v = t.to_numpy(dtype=float)
    shade = np.clip(
        np.log(np.where(v > 0, v, np.nan)), -_GRID_LIMIT, _GRID_LIMIT
    )
    norm = Normalize(-_GRID_LIMIT, _GRID_LIMIT)
    ax.imshow(
        np.ma.masked_invalid(shade),
        cmap=_GRID_CMAP,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )
    size = 6.5 if v.shape[1] <= 6 else 5.8
    for (i, j), x in np.ndenumerate(v):
        ax.text(
            j,
            i,
            "\N{EN DASH}" if not np.isfinite(x) else f"{x:.2f}",
            ha="center",
            va="center",
            fontsize=size,
            color=INK["ink"] if np.isfinite(x) else INK["muted"],
        )
    ax.set_xticks(range(len(t.columns)))
    labels = [str(c) for c in t.columns]
    if rotate or any(":" in label for label in labels):
        ax.set_xticklabels(labels, rotation=40, ha="right")
    else:
        ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(xlabel)


def _horizon_bins(scores: pd.DataFrame, study: str) -> tuple[pd.Series, str]:
    """Return each row's horizon group, as a label, and the axis name.

    Daily horizons are grouped by week, labelled by their range of days;
    the synthetic study's are weeks from the origin's week.
    """
    h = scores["horizon"].astype(int)
    if (bin_days := STUDY_HORIZON_BIN.get(study)) is not None:
        return (h // bin_days), "Horizon (weeks)"
    if h.nunique() <= 9:
        unit = "weeks" if study == "ebola" else "days"
        return h, f"Horizon ({unit})"
    group = h // 7
    lo = h.groupby(group).transform("min")
    hi = h.groupby(group).transform("max")
    label = [
        f"{a}" if a == b else f"{a}:{b}" for a, b in zip(lo, hi, strict=True)
    ]
    keyed = pd.Series(label, index=scores.index)
    order = dict(zip(keyed, group, strict=True))
    cats = sorted(set(label), key=order.__getitem__)
    return pd.Series(
        pd.Categorical(label, categories=cats, ordered=True),
        index=scores.index,
    ), "Horizon (days)"


def _wide(rel: pd.DataFrame, by: str, col: str) -> pd.DataFrame:
    return rel.pivot_table(index="model", columns=by, values=col, observed=True)


def _levels(scores: pd.DataFrame) -> pd.DataFrame:
    level = location_level(scores)
    cats = [lv for lv in _LEVEL_ORDER if lv in set(level)]
    return scores.assign(
        level=pd.Categorical(level, categories=cats, ordered=True)
    )


def _factor_grid(
    ax: Axes,
    scores: pd.DataFrame,
    factors: pd.DataFrame,
    models: Sequence[str],
    n_factors: int,
) -> None:
    """Relative score by level of the most spread scenario factors."""
    shown = factors.drop(columns=redundant_factors(factors))
    rel = relative_by_factor(scores, bin_factors(shown), REFERENCE, [])
    keep = top_factors(rel, n_factors, always=ALWAYS_SHOWN)
    rel = rel.loc[rel["factor"].isin(keep)]
    cols: list[tuple[str, str]] = []
    for f in keep:
        levels = rel.loc[rel["factor"] == f, "level"].unique()
        cols += [(f, lv) for lv in sorted(levels, key=_level_key)]
    rel = rel.assign(
        cat=rel["factor"].astype(str) + "|" + rel["level"].astype(str)
    )
    table = rel.pivot_table(index="model", columns="cat", values="rel_score")
    table = table.reindex(columns=[f"{f}|{lv}" for f, lv in cols])
    table.columns = [lv for _, lv in cols]
    _grid(ax, table, models, "Scenario factor level", rotate=True)
    start = 0
    for k, f in enumerate(keep):
        n = sum(1 for g, _ in cols if g == f)
        if k:
            ax.axvline(start - 0.5, color="white", lw=2)
        ax.text(
            start + (n - 1) / 2,
            -0.7,
            factor_label(f),
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK["text"],
        )
        start += n


def _level_key(v: str) -> tuple[int, float, str]:
    try:
        return (0, float(str(v).split(" to ")[0]), str(v))
    except ValueError:
        return (1, 0.0, str(v))


def _letter(ax: Axes, letter: str, title: str | None = None) -> None:
    if letter:
        # Just left of the axes, clear of a narrow panel's title.
        ax.set_title(
            letter,
            loc="left",
            fontweight="bold",
            fontsize=10,
            x=-0.06,
            ha="right",
        )
    if title is not None:
        ax.set_title(title, loc="center", fontsize=8.5)


def _placeholder(sub: SubFigure, study: str, part: str) -> None:
    ax = sub.add_subplot()
    ax.set_gid("placeholder")
    ax.set_axis_off()
    text = _EMPTY.get((study, part), _HELD)
    ax.text(
        0.0,
        0.5,
        f"{PART_TITLES[study][part]}: {text}",
        ha="left",
        va="center",
        fontsize=8.5,
        color=INK["muted"],
        style="italic",
        transform=ax.transAxes,
    )


def _part_title(sub: SubFigure, study: str, part: str, n: int) -> None:
    where = f"{PART_TITLES[study][part]}"
    sub.suptitle(
        f"{where} ({n:,} forecasts)" if n else where,
        x=0.0,
        ha="left",
        fontsize=9,
        fontweight="bold",
        color=INK["ink"],
    )


def _blocks(
    fig: Figure,
    heights: Sequence[float],
) -> list[SubFigure]:
    subs = fig.subfigures(len(heights), 1, height_ratios=list(heights))
    return [subs] if isinstance(subs, SubFigure) else list(subs.ravel())


def _parts_present(scores: pd.DataFrame) -> list[str]:
    return [p for p in PERIODS if (scores["period"] == p).any()]


def _block_height(n_models: int, panel_rows: int) -> float:
    return panel_rows * (n_models * _ROW_IN + 0.85) + 0.3


def _note(fig: Figure, note: str) -> None:
    if note:
        fig.text(
            0.005,
            0.002,
            note,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color=INK["muted"],
        )


def _nowcast_row(
    sub: SubFigure,
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    models: Sequence[str],
    location: str | None,
    origins: Sequence[pd.Timestamp] | None,
    truth: pd.DataFrame | None,
    split: pd.Timestamp | None,
) -> list[Axes]:
    """Small multiples of the nowcasts, one titled facet per model."""
    shown = [m for m in models if m in set(forecasts["model"])]
    axes = sub.subplots(1, max(len(shown), 1), sharey=True, squeeze=False)[0]
    main = _main_stratum(forecasts)
    fc = forecasts.loc[forecasts["stratum"] == main]
    obs = observations.loc[observations["stratum"] == main]
    tr = None if truth is None else truth.loc[truth["stratum"] == main]
    if location is None:
        final = obs.loc[obs["as_of_date"] == obs["as_of_date"].max()]
        location = str(final.groupby("location")["value"].sum().idxmax())
    top = 0.0
    for k, (ax, m) in enumerate(zip(axes, shown, strict=False)):
        plot_nowcasts(ax, fc, obs, [m], location, models, origins, tr)
        _split_line(ax, split)
        if k:
            # The split's name once, on the first facet.
            for t in ax.texts:
                t.remove()
        ax.set_title(model_label(m), fontsize=8, color=_colour(m, models))
        top = max(top, ax.get_ylim()[1])
        ax.tick_params(axis="x", labelsize=6.5)
    for k, ax in enumerate(axes):
        if k:
            ax.set_ylabel("")
    if top:
        axes[0].set_ylim(0, top)
    sub.legend(
        handles=[
            Line2D(
                [], [], color=INK["data"], lw=1, marker="o", ms=2, label="Truth"
            ),
            Line2D(
                [], [], color=INK["asof"], lw=1.2, label="Data as of origin"
            ),
            Patch(color=INK["muted"], alpha=0.3, label="50% and 90% intervals"),
        ],
        loc="outside lower center",
        ncol=3,
        fontsize=7,
    )
    return list(axes)


def _part_legend(sub: SubFigure, parts: bool) -> None:
    """Add the WIS parts' swatches, the only legend of the score panels."""
    if not parts:
        return
    sub.legend(
        handles=[
            Patch(**_part_style(INK["text"], p), label=p.capitalize())
            for p in WIS_PART_STACK
        ],
        loc="outside lower center",
        ncol=3,
        fontsize=7,
    )


def ours_figure(
    forecasts: pd.DataFrame | None,
    observations: pd.DataFrame | None,
    scores: pd.DataFrame,
    *,
    study: str,
    models: Sequence[str] = OURS,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    location: str | None = None,
    origins: Sequence[pd.Timestamp] | None = None,
    truth: pd.DataFrame | None = None,
    factors: pd.DataFrame | None = None,
    n_factors: int = 4,
    nowcast: bool = True,
    note: str = "",
) -> Figure:
    """Plot our models' scores relative to the random walk nowcast.

    Panels, each with one row per model: nowcasts against the truth, one
    facet per model; relative score stacked from its WIS parts; relative
    score on the log scale; coverage of the study's two intervals; bias;
    relative score by horizon; and by location level (or by scenario
    factor with `factors`). The development part is drawn above the
    held-out part (`label_parts`).

    Parameters
    ----------
    forecasts, observations : pandas.DataFrame or None
        The study's forecasts and observations, for the nowcasts.
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target.
    study : str
        The study, for the parts' titles and the horizon groups.
    models : sequence of str
        Models to show, those of them with scores; the reference is
        always shown.
    split : pandas.Timestamp, optional
        First held-out origin date.
    held_out_run : bool
        Whether the run is the paper run, whose rows without a split are
        held out.
    location, origins, truth
        The nowcast facets' place, origins and rolling truth.
    factors : pandas.DataFrame, optional
        Scenario factor values by location (synthetic study).
    n_factors : int
        Factors to show when `factors` is given.
    nowcast : bool
        Whether to draw the nowcast facets.
    note : str
        A line at the foot of the figure, such as the checkpoint used.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    keep = [m for m in models if m in set(scores["model"])]
    if REFERENCE not in keep:
        keep = [REFERENCE, *keep]
    sc = label_parts(
        scores.loc[scores["model"].isin(keep)], split, held_out_run
    )
    name = metric_of(sc).upper()
    present = _parts_present(sc)
    rel = {
        p: relative_scores(sc.loc[sc["period"] == p], baseline=REFERENCE)
        for p in present
    }
    order = row_order(
        {p: r.set_index("model")["rel_score"] for p, r in rel.items()}, keep
    )
    panel_rows = 3 if factors is not None else 2
    draw_nowcast = (
        nowcast and forecasts is not None and observations is not None
    )
    heights = [2.2] if draw_nowcast else []
    heights += [
        _block_height(len(order), panel_rows) if p in present else 0.35
        for p in PERIODS
    ]
    fig = plt.figure(figsize=(7.5, sum(heights) + 0.2), layout="constrained")
    subs = _blocks(fig, heights)
    letters = iter("ABCDEFGH")
    if draw_nowcast:
        assert forecasts is not None
        assert observations is not None
        axes = _nowcast_row(
            subs[0],
            forecasts.loc[forecasts["model"].isin(order)],
            observations,
            order,
            location,
            origins,
            truth,
            split,
        )
        _letter(axes[0], next(letters))
        subs[0].suptitle(
            "Nowcasts against the truth",
            x=0.0,
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=INK["ink"],
        )
        subs = subs[1:]
    layout: Any = (
        [["rel", "log", "cov"], ["bias", "hz", "hz"], ["where"] * 3]
        if factors is not None
        else [["rel", "log", "cov"], ["bias", "hz", "where"]]
    )
    titles = {
        "rel": f"Relative {name}",
        "log": "Log scale",
        "cov": "Coverage",
        "bias": "Bias",
        "hz": "By horizon",
        "where": (
            "By scenario factor" if factors is not None else "By location level"
        ),
    }
    lettered = False
    for sub, part in zip(subs, PERIODS, strict=True):
        if part not in present:
            _placeholder(sub, study, part)
            continue
        one = sc.loc[sc["period"] == part]
        _part_title(sub, study, part, int((one["model"] == REFERENCE).sum()))
        axd = sub.subplot_mosaic(layout, width_ratios=[1.0, 1.3, 0.85])
        r = rel[part]
        summary = summarise_scores(one)
        _bars_relative(axd["rel"], r, order, name)
        _bars_relative(axd["log"], r, order, name, "rel_log_score")
        _bars_coverage(axd["cov"], summary, order)
        _bars_bias(axd["bias"], summary, order)
        hz, hz_label = _horizon_bins(one, study)
        hrel = relative_scores(one.assign(hbin=hz), ["hbin"], REFERENCE)
        _grid(axd["hz"], _wide(hrel, "hbin", "rel_score"), order, hz_label)
        if factors is not None:
            _factor_grid(axd["where"], one, factors, order, n_factors)
        else:
            lrel = relative_scores(_levels(one), ["level"], REFERENCE)
            _grid(
                axd["where"],
                _wide(lrel, "level", "rel_score"),
                order,
                "Location level",
            )
        first_col = {row[0] for row in layout}
        for key, ax in axd.items():
            _rows_axis(ax, order, names=key in first_col)
            letter = "" if lettered else next(letters)
            _letter(ax, letter, titles[key])
        if factors is not None:
            # Room for the factor names above the grid.
            axd["where"].set_title(titles["where"], fontsize=8.5, pad=14)
        lettered = True
        if part == present[-1]:
            _part_legend(sub, bool(_part_columns(r, "rel_score")))
    _note(fig, note)
    return fig


def _bars_count(ax: Axes, counts: pd.Series, models: Sequence[str]) -> None:
    """Forecasts per model, as bars labelled with the count."""
    v = counts.reindex(list(models)).to_numpy(dtype=float)
    for i, m in enumerate(models):
        if not np.isfinite(v[i]):
            continue
        ax.barh(i, v[i], height=0.72, color=_colour(m, models))
        _value(ax, i, v[i], f"{v[i]:,.0f}")
    top = np.nanmax(v, initial=1.0)
    ax.set_xlim(0, top * 1.6)
    ax.set_xticks([])
    ax.set_xlabel("Forecasts")


def _hub_scores(
    one: pd.DataFrame, method: str, by: Sequence[str] = ()
) -> pd.DataFrame:
    """Return each model's score against the reference by `method`.

    Columns `model`, `by` and `value`; `method` as `HUB_METHODS`.
    """
    if method == "common":
        out = relative_scores(one, list(by), REFERENCE)
        return out.rename(columns={"rel_score": "value"})
    out = pairwise_scores(one, list(by), REFERENCE)
    return out.rename(columns={"pair_score": "value"})


def hub_figure(
    scores: pd.DataFrame,
    *,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    note: str = "",
    method: str | None = None,
) -> Figure:
    """Plot every hub model with ours, scored as the study's hub did.

    Panels, each with one row per model (`hub_models`): relative score
    against the random walk nowcast on the log scale, by which the rows
    are ranked; mean score at the national level stacked from its WIS
    parts; coverage; relative score by horizon; and by location level.
    By `method` (default `HUB_METHODS[study]`): `common` scores every
    panel on the forecasts every model made (`common_rows`), with the
    relative score a ratio of mean scores; `pairwise` uses pairwise
    relative skill on shared forecasts and adds a panel of each model's
    forecasts shared with the reference (`shared_forecasts`). Rows are
    those `hub_rows` keeps. The development part is drawn above the
    held-out part.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target, with the hub's
        models.
    study : str
        The study, for the parts' titles and the horizon groups.
    split : pandas.Timestamp, optional
        First held-out origin date.
    held_out_run : bool
        Whether the run is the paper run.
    note : str
        A line at the foot of the figure.
    method : str, optional
        `common` or `pairwise`.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    method = method or HUB_METHODS[study]
    if method not in ("common", "pairwise"):
        raise ValueError(f"Unknown hub scoring method {method}.")
    sc = label_parts(hub_rows(scores), split, held_out_run)
    models = hub_models(list(sc["model"].unique()))
    name = metric_of(sc).upper()
    present = _parts_present(sc)
    rows: dict[str, pd.DataFrame] = {}
    lines = []
    for p in present:
        one = sc.loc[sc["period"] == p]
        if method == "common":
            kept, missing = common_rows(one)
            rows[p] = kept
            short = int((missing > 0).sum())
            lines.append(
                f"{PART_TITLES[study][p].split(',')[0]}: scored on the "
                f"{kept.groupby('model').size().max():,} forecasts all "
                f"{one['model'].nunique()} models made"
                + (
                    f"; {short} model{'s' if short > 1 else ''} missed some."
                    if short
                    else "."
                )
            )
        else:
            rows[p] = one
    main = {p: _hub_scores(rows[p], method) for p in present}
    order = row_order(
        {p: x.set_index("model")["value"] for p, x in main.items()}, models
    )
    heights = [
        _block_height(len(order), 1) if p in present else 0.35 for p in PERIODS
    ]
    fig = plt.figure(figsize=(7.5, sum(heights) + 0.3), layout="constrained")
    subs = _blocks(fig, heights)
    keys = ["rel", "wis", "cov", "hz", "where"]
    if method == "pairwise":
        keys.insert(1, "n")
    letters = iter("ABCDEF")
    titles = {
        "rel": f"Relative {name}",
        "n": "Shared",
        "wis": f"Mean {name}",
        "cov": "Coverage",
        "hz": "By horizon",
        "where": "By level",
    }
    label = "Pairwise" if method == "pairwise" else "Ratio of means"
    lettered = False
    for sub, part in zip(subs, PERIODS, strict=True):
        if part not in present:
            _placeholder(sub, study, part)
            continue
        one = rows[part]
        _part_title(sub, study, part, 0)
        hz, hz_label = _horizon_bins(one, study)
        n_hz = max(len(pd.unique(hz)), 1)
        pairwise = method == "pairwise"
        widths = {
            "rel": 1.25 if pairwise else 1.0,
            "n": 0.65,
            "wis": 0.9 if pairwise else 1.0,
            "cov": 0.85 if pairwise else 0.75,
            "hz": 0.3 * n_hz + 0.2,
            "where": 1.0,
        }
        layout: Any = [keys]
        axd = sub.subplot_mosaic(layout, width_ratios=[widths[k] for k in keys])
        _dots_log(
            axd["rel"], main[part].set_index("model")["value"], order, label
        )
        if "n" in axd:
            _bars_count(axd["n"], shared_forecasts(one, REFERENCE), order)
        national = one.loc[
            one["location"].isin(NATIONALS) & (one["stratum"] == "all")
        ]
        _bars_mean_wis(
            axd["wis"],
            summarise_scores(national if not national.empty else one),
            order,
        )
        _bars_coverage(axd["cov"], summarise_scores(one), order)
        hrel = _hub_scores(one.assign(hbin=hz.astype(str)), method, ["hbin"])
        cats = [str(c) for c in pd.unique(hz.sort_values())]
        _grid(
            axd["hz"],
            _wide(hrel, "hbin", "value").reindex(columns=cats),
            order,
            hz_label,
        )
        lone = _levels(one)
        lrel = _hub_scores(
            lone.assign(level=lone["level"].astype(str)), method, ["level"]
        )
        lcats = [str(c) for c in lone["level"].cat.categories]
        _grid(
            axd["where"],
            _wide(lrel, "level", "value").reindex(columns=lcats),
            order,
            "",
            rotate=True,
        )
        for key, ax in axd.items():
            _rows_axis(ax, order, names=key == "rel")
            letter = "" if lettered else next(letters)
            _letter(ax, letter, titles[key])
        lettered = True
        if part == present[-1]:
            _part_legend(sub, True)
    _note(fig, " ".join([*lines, note]).strip())
    return fig
