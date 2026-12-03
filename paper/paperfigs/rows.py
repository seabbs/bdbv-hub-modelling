"""Results figures: one grid, one row per model, named once at the left.

They follow the German COVID-19 nowcast hub's evaluation (Wolffram et
al. 2023, Figs 7 and 8): models are rows with their display names
(`nowcasteval.labels.model_label`) as y tick labels of the first panel,
in one order for every panel, so no legend is needed to tell them apart
and colours only reinforce. The columns are the metrics. Scores by horizon
and by location level are drawn inside each model's row, so their lines
are labelled by the row, where the hub's own figures drew unlabelled
lines. Nothing is written inside a figure but panel letters, short panel
labels and axis labels: what a figure shows is for its caption.

Each study has time chunks (`CHUNKS`). A figure shows one or more of
them, each a marker on the model's row: the first filled and the second
open, joined by a thin line. The main text shows the held-out chunks
(`HELD_OUT`) in a paper run and the development chunks in a development
build (`shown_chunks`); no Ebola round is held out, so both its chunks
are shown in either. A figure without scores keeps its rows and panels,
empty.

The Ebola rows are of two forecast types (`row_group`): real time, what
we submitted to the hub and the hub's own models, and retrospective, our
final models forecasting each round from its data afterwards.

- `ours_figure`: the random walk nowcast and our Chronos-2 models,
  relative to the random walk nowcast (`OURS` in the main text; the
  variants in the SI with the same layout). `style="bars"` draws one
  chunk with the relative WIS stacked from its parts.
- `hub_figure`: every hub team's model, the hub's baseline and ensembles
  as ordinary rows, with the random walk nowcast and the fine-tuned model
  (`HUB_OURS`), scored against the random walk nowcast as each hub did
  (`HUB_METHODS`): on the forecasts every model made for Germany, by
  pairwise relative skill on shared forecasts for Ebola, with the rounds
  and share of places each model forecast.
- `joint_figure`: the models that give trajectories, by the fair energy
  score over the places each pair shares.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import TICKRIGHT
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath
from matplotlib.ticker import (
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    NullFormatter,
    NullLocator,
)
from nowcasteval.labels import (
    MODEL_LABELS,
    NEUTRAL,
    WIS_PART_STACK,
    model_label,
)

from paperfigs.plots import (
    RATIO_TICKS,
    STUDY_HORIZON_BIN,
    pad_log_limits,
    part_style,
    tint,
)
from paperfigs.scores import (
    STUDY_COVERAGE,
    WIS_PARTS,
    common_rows,
    coverage_column,
    coverage_columns,
    metric_of,
    pairwise_scores,
    relative_scores,
    shared_forecasts,
    summarise_scores,
)
from paperfigs.style import INK, MODEL_ORDER, TYPE, WIDTH_IN, model_style

__all__ = [
    "BOTH",
    "CHUNKS",
    "DEVELOPMENT",
    "HELD_OUT",
    "HIERARCHY_ORDER",
    "HUB_METHODS",
    "HUB_OURS",
    "MINUS",
    "NATIONALS",
    "OURS",
    "REFERENCE",
    "SUBMITTED_SUFFIX",
    "VARIANTS",
    "categories",
    "drawn_horizons",
    "group_rows",
    "hub_figure",
    "hub_models",
    "hub_rows",
    "is_ours",
    "is_submitted",
    "joint_figure",
    "label_chunks",
    "location_level",
    "ours_figure",
    "relative_to_reference",
    "round_cover",
    "row_colour",
    "row_group",
    "row_order",
    "series_level",
    "shown_chunks",
    "text_width_in",
    "with_levels",
]

REFERENCE: Final = "randomwalknowcast"
"""The model every relative score divides by."""

OURS: Final = (
    "foundation",
    "randomwalknowcast",
    "foundation_zeroshot",
    "foundation_zeroshot_complete",
    "foundation_zeroshot_baselinenowcast",
)
"""Our models in the main text, in their row order: the fine-tuned model,
the random walk nowcast, and zero-shot Chronos-2 on the reporting
triangle, on complete data and on the random walk nowcast as complete
counts."""

VARIANTS: Final = (
    "foundation",
    "randomwalknowcast",
    "foundation_baselinenowcast",
    "foundation_real",
)
"""The SI's variants of our models, with the fine-tuned model and the
random walk nowcast for reference: Chronos-2 fine-tuned and given the
random walk nowcast, and fine-tuned on real data. Those a study has no
scores for are left out."""

HUB_OURS: Final = (
    "randomwalknowcast_submitted",
    "renewal_submitted",
    "foundation_submitted",
    "epiforecasts_renewal_submitted",
    "epiforecasts_integral_submitted",
    "randomwalknowcast",
    "foundation",
    "foundation_zeroshot_baselinenowcast",
)
"""Our models in the figure against the hub: what we submitted to the
Ebola hub (the random walk nowcast, the renewal model, the fine-tuned
model and our group's epiforecasts models), the random walk nowcast, the
fine-tuned model and zero-shot Chronos-2 on the random walk nowcast as
complete counts."""

HUB_METHODS: Final[dict[str, str]] = {
    "germany": "common",
    "ebola": "pairwise",
}
"""How each figure against the hub scores, following the hub. Germany as
Wolffram et al. (2023): mean and relative WIS on the forecasts every model
made, with the pairwise comparison an SI check. Ebola: the hub's models
cover different targets, places and rounds, so pairwise relative skill on
shared forecasts."""

HUB_SHARED: Final = (
    "KIT-frozen_baseline",
    "BDBVHub-baseline",
    "hub_ensemble",
    "MeanEnsemble",
    "MedianEnsemble",
    "Epiforecasts",
)
"""The hubs' models that have display names: shown as hub models. The
German hub's Epiforecasts team ran an epinowcast model, so it is named
as that and has a colour of its own."""

_HUB_BASELINES: Final = (
    "KIT-frozen_baseline",
    "BDBVHub-baseline",
    "MedianEnsemble",
)
"""The hubs' baselines and the German hub's second ensemble, drawn in
the neutral colour of the hubs' other models."""

_OUR_PREFIXES: Final = ("foundation", "randomwalk", "pprandomwalk", "renewal")

NATIONALS: Final = ("DE", "CD")
"""The national location of each case study."""

CHUNKS: Final[dict[str, tuple[str, str]]] = {
    "synthetic": ("validation", "test"),
    "germany": ("development", "test"),
    "ebola": ("retrospective", "prospective"),
}
"""Each study's time chunks, in time order: the synthetic study's
validation and test simulations, the German development and test
periods, and the Ebola rounds before (retrospective) and from
(prospective) the fine-tuned model's first submission."""

SEEN: Final = ("ebola",)
"""Studies none of whose chunks is held out: every Ebola round is in
every run."""

LATER: Final[dict[str, tuple[str, ...]]] = {
    study: chunks[1:] for study, chunks in CHUNKS.items()
}
"""Each study's second chunk, which may have nothing yet."""

HELD_OUT: Final[dict[str, tuple[str, ...]]] = {
    study: () if study in SEEN else chunks[1:]
    for study, chunks in CHUNKS.items()
}
"""The chunks only the paper run scores: each study's second, but for
the studies in `SEEN`."""

DEVELOPMENT: Final[dict[str, tuple[str, ...]]] = {
    study: tuple(c for c in chunks if c not in HELD_OUT[study])
    for study, chunks in CHUNKS.items()
}
"""The chunks a development build scores: each study's first."""

BOTH: Final = SEEN
"""Studies whose main-text figures show both chunks in a paper run, as
two markers on each row: the studies in `SEEN`."""

ROW_GROUPS: Final[dict[str, tuple[str, str]]] = {
    "ebola": ("Real time (submitted)", "Retrospective"),
}
"""A study's groups of rows by forecast type, in row order: forecasts
made in real time (our hub submissions and the hub's models) and our
final models' forecasts of each round made afterwards."""

_WIDTH_IN: Final = WIDTH_IN
"""Figure width in inches."""

_ROW_IN: Final = 0.36
"""Height of one model row, in inches."""

_GAP_IN: Final = 0.17
"""Space between panels, in inches."""

_KEY_IN: Final = 0.3
"""Room right of a panel for the key of its within-row scale, in inches."""

_SIZE: Final = {
    "name": TYPE["text"],
    "tick": TYPE["text"],
    "head": TYPE["text"],
    "letter": TYPE["letter"],
}
"""Type sizes in points: model names, tick labels, panel labels, letters."""

_SWING: Final = 0.4
"""Share of a row's height a within-row score may rise or fall."""

_LIMITS: Final = (1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0, 50.0, 100.0)
"""Ratios a within-row scale may run to, the smallest that holds the data."""

_STEPS: Final = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0)
"""Round distances from a reference value a tick may sit at."""

_FRACTIONS: Final = {1.5: "2/3"}
"""How the foot of a within-row scale is written where not `1/<limit>`."""

MINUS: Final = "\N{MINUS SIGN}"
"""The sign negative tick labels are written with."""


def label_chunks(
    df: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
) -> pd.DataFrame:
    """Label each row with its study's time chunk in a `chunk` column.

    Rows that already have a `chunk` column are returned unchanged.

    Parameters
    ----------
    df : pandas.DataFrame
        Rows with an `origin_date`.
    study : str
        A key of `CHUNKS`.
    split : pandas.Timestamp, optional
        The first origin date of the study's second chunk: the first
        German test date, or the first prospective Ebola round, the
        fine-tuned model's first submission. Without one every row is in
        the first chunk.
        The synthetic study has no date split.
    held_out_run : bool
        Whether the run is the paper run, whose synthetic simulations
        are the test set.

    Returns
    -------
    pandas.DataFrame
        `df` with a `chunk` column.
    """
    if "chunk" in df.columns:
        return df
    first, second = CHUNKS[study]
    if study == "synthetic":
        return df.assign(chunk=second if held_out_run else first)
    if split is None:
        return df.assign(chunk=first)
    late = df["origin_date"] >= pd.Timestamp(split)
    return df.assign(chunk=late.map({False: first, True: second}))


def shown_chunks(study: str, held_out_run: bool) -> tuple[str, ...]:
    """Return the chunks a main-text figure shows.

    The development chunks in a development build. In a paper run the
    held-out chunks, and both chunks for a study in `BOTH`.
    """
    if not held_out_run:
        return DEVELOPMENT[study]
    return CHUNKS[study] if study in BOTH else HELD_OUT[study]


SUBMITTED_SUFFIX: Final = "_submitted"
"""The suffix of a row that scores our hub submissions
(`paperdata.ebola.SUBMITTED`)."""


def is_submitted(model: str) -> bool:
    """Return whether a row scores our hub submissions."""
    return str(model).endswith(SUBMITTED_SUFFIX)


def row_group(model: str, study: str) -> str | None:
    """Return a model's group of rows by forecast type, or None.

    In a study of `ROW_GROUPS`: real time for our hub submissions
    (`<model>_submitted`) and the hub's models, retrospective for our
    other models. None in the other studies.
    """
    groups = ROW_GROUPS.get(study)
    if groups is None:
        return None
    real = is_submitted(model) or not is_ours(model)
    return groups[0] if real else groups[1]


def group_rows(
    order: Sequence[str], study: str
) -> tuple[list[str], list[str] | None]:
    """Return the rows grouped by forecast type and each row's group.

    In a study of `ROW_GROUPS` the rows keep their order within each
    group, real time first; elsewhere they are as given, with no group.
    """
    if study not in ROW_GROUPS:
        return list(order), None
    rank = {g: i for i, g in enumerate(ROW_GROUPS[study])}
    groups = {m: str(row_group(m, study)) for m in order}
    out = sorted(order, key=lambda m: rank[groups[m]])
    return out, [groups[m] for m in out]


def row_order(score: pd.Series, models: Sequence[str]) -> list[str]:
    """Order models by a score, best first.

    Parameters
    ----------
    score : pandas.Series
        A score by model (lower is better).
    models : sequence of str
        The models to order. Those without a score go last, in their
        given order.

    Returns
    -------
    list of str
        The models, top row first.
    """
    by = score.reindex(list(models))
    scored = by.dropna().sort_values(kind="stable")
    return [*scored.index, *[m for m in models if m not in scored.index]]


def series_level(study: str, location: str, stratum: str) -> str:
    """Return the level of one series in its study's hierarchy."""
    if study == "synthetic":
        # `<simulation>_<country>[-<place>][-<age group>]`.
        parts = location.split("_", 1)[-1].split("-")[1:]
        if "_" not in location or not parts:
            return "national"
        if len(parts) > 1:
            return "places by age"
        return "age groups" if parts[0][:1].isalpha() else "places"
    if stratum != "all":
        return "age groups"
    if location in NATIONALS:
        return "national"
    if location.count("-") >= 2:
        return "zones"
    return "states" if location.startswith("DE") else "provinces"


def location_level(scores: pd.DataFrame) -> pd.Series:
    """Return the level of each row in its study's hierarchy.

    Germany: national, states and age groups (strata of the country).
    Ebola: national, provinces and zones (two parts below the country).
    Synthetic: national, places, age groups and places by age, from the
    simulation's location name. Rows without a `study` are read as a
    case study's.
    """
    study = (
        scores["study"]
        if "study" in scores
        else pd.Series("", index=scores.index)
    )
    return pd.Series(
        [
            series_level(str(s), str(loc), str(st))
            for s, loc, st in zip(
                study,
                scores["location"],
                scores["stratum"].fillna("all"),
                strict=True,
            )
        ],
        index=scores.index,
        dtype=object,
    )


HIERARCHY_ORDER: Final = (
    "national",
    "states",
    "provinces",
    "places",
    "zones",
    "age groups",
    "places by age",
)
"""The levels of every study's hierarchy, from the top."""


def is_ours(model: str) -> bool:
    """Return whether a model is one of ours rather than a hub's."""
    if model in HUB_SHARED:
        return False
    base = model.split("@", 1)[0].removesuffix("_real")
    return base in MODEL_LABELS or base.startswith(_OUR_PREFIXES)


def hub_models(models: Sequence[str]) -> list[str]:
    """Return the models of the figure against the hub.

    Every hub model (teams, the hub's baseline and ensembles) and our
    `HUB_OURS`, in `MODEL_ORDER` and then by name.
    """
    keep = {str(m) for m in models if m in HUB_OURS or not is_ours(str(m))}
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


def round_cover(scores: pd.DataFrame) -> pd.DataFrame:
    """Return the share of each round's places each model forecast.

    A round is an origin date, and its places are every location and
    stratum any model forecast in it.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output.

    Returns
    -------
    pandas.DataFrame
        Models by rounds (origin dates, in order), each cell a share
        from 0 to 1.
    """
    place = scores["location"].astype(str) + "|" + scores["stratum"].astype(str)
    cells = scores.assign(place=place).drop_duplicates(
        ["model", "origin_date", "place"]
    )
    made = cells.groupby(["model", "origin_date"], observed=True).size()
    every = cells.groupby("origin_date")["place"].nunique()
    wide = made.unstack("origin_date", fill_value=0).sort_index(axis=1)
    return wide / every.reindex(wide.columns)


def row_colour(model: str, models: Sequence[str]) -> str:
    """Return a model's colour; hub teams and baselines are neutral."""
    if model in MODEL_ORDER and model not in _HUB_BASELINES:
        return model_style(model, models)[0]
    return NEUTRAL


def _col(df: pd.DataFrame, col: str) -> np.ndarray:
    """Return a column as floats, row by row."""
    return df[col].to_numpy(dtype=float)


@dataclass(frozen=True)
class _Panel:
    """One column of the grid: its label, width and how it is drawn."""

    key: str
    label: str
    width: float
    draw: Callable[[Axes], None]
    slanted: bool = False
    keyed: bool = False


def text_width_in(text: str, size: float, weight: str = "normal") -> float:
    """Return the width of `text` in inches at `size` points."""
    prop = FontProperties(family="sans-serif", weight=weight)
    return (
        max(
            TextPath((0, 0), line, size=size, prop=prop).get_extents().width
            for line in text.split("\n")
        )
        / 72
    )


def _markers(colour: str, k: int) -> dict:
    """Marker keywords of chunk `k`: the first filled, the second open."""
    return {
        "marker": "o",
        "ms": 4.2,
        "mew": 1.0,
        "mec": colour,
        "mfc": colour if k == 0 else "white",
        "ls": "none",
        "zorder": 4 - k,
        "clip_on": False,
    }


def _dodge(k: int, n: int) -> float:
    """Return chunk `k` of `n`'s offset from its row's line, in rows.

    Two chunks sit just above and below the line, so markers of close
    values do not hide each other.
    """
    return 0.0 if n < 2 else (k - (n - 1) / 2) * 0.3


def _rule(ax: Axes, x: float) -> None:
    """Draw a dashed line at a reference value, whose tick label stays."""
    ax.axvline(
        x, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=1, gid="reference"
    )


def _dots(
    ax: Axes,
    values: Sequence[pd.Series],
    order: Sequence[str],
    *,
    at: float | None = None,
    log: bool = False,
    within: tuple[float, float] | None = None,
) -> None:
    """One marker per model and chunk, the chunks joined by a thin line.

    `at` is a reference value, marked by a dashed line and kept in view.
    """
    table = np.array(
        [v.reindex(list(order)).to_numpy(dtype=float) for v in values]
    ).reshape(len(values), len(order))
    for i, m in enumerate(order):
        colour = row_colour(m, order)
        row = table[:, i]
        ys = [i + _dodge(k, len(row)) for k in range(len(row))]
        ok = np.isfinite(row)
        if ok.sum() > 1:
            ax.plot(
                row[ok],
                np.asarray(ys)[ok],
                color=colour,
                lw=0.6,
                alpha=0.6,
                zorder=2,
            )
        for k, x in enumerate(row):
            if np.isfinite(x):
                ax.plot(x, ys[k], **_markers(colour, k))
    if at is not None:
        _rule(ax, at)
    seen = table[np.isfinite(table)]
    if at is not None:
        seen = np.append(seen, at)
    if not np.isfinite(table).any():
        ax.xaxis.set_major_locator(NullLocator())
        return
    if log:
        ax.set_xscale("log")
        pad_log_limits(ax, seen, "x")
        lo, hi = ax.get_xlim()
        ticks = [t for t in RATIO_TICKS if lo <= t <= hi]
        ax.xaxis.set_major_locator(FixedLocator(_thin(ticks, 1.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        return
    if at == 0.0:
        # Signed scores: the same reach either side of zero.
        far = float(np.abs(seen).max())
        reach = next((r for r in (0.1, 0.2, 0.5, 1.0) if r >= far), far)
        ax.set_xlim(-1.25 * reach, 1.25 * reach)
        ax.xaxis.set_major_locator(FixedLocator([-reach, 0.0, reach]))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS))
        )
        return
    lo, hi = float(seen.min()), float(seen.max())
    pad = max(hi - lo, 0.02 * max(abs(hi), 1.0)) * 0.16
    lo, hi = lo - pad, hi + pad
    if within is not None:
        lo, hi = max(lo, within[0]), min(hi, within[1])
    ax.set_xlim(lo, hi)
    if at is None:
        _few_ticks(ax)
        return
    # The reference value is always a labelled tick, with a round step
    # either side where the scores reach that far.
    far = max(hi - at, at - lo)
    inside = [x for x in _STEPS if x <= 0.95 * far]
    step = inside[-1] if inside else _STEPS[0]
    ticks = [t for t in (at - step, at, at + step) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:.3g}".replace("-", MINUS))
    )


def _thin(ticks: Sequence[float], keep: float) -> list[float]:
    """Keep at most three ticks: the ends and `keep` where it is one."""
    if len(ticks) <= 3:
        return list(ticks)
    ends = {ticks[0], ticks[-1]}
    return sorted(ends | ({keep} if keep in ticks else set()))


def _few_ticks(ax: Axes) -> None:
    """Two or three round ticks, with plain labels."""
    ax.xaxis.set_major_locator(
        MaxNLocator(nbins=2, min_n_ticks=2, steps=[1, 2, 2.5, 5, 10])
    )
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS))
    )


def _stack(
    ax: Axes,
    table: pd.DataFrame,
    order: Sequence[str],
    total: str,
    parts: Sequence[str],
    *,
    at: float | None = None,
    fmt: str = "{:.2f}",
) -> None:
    """One bar per model, stacked from its WIS parts where it has them."""
    t = table.set_index("model").reindex(list(order))
    stacked = all(p in t and t[p].notna().any() for p in parts)
    top = 0.0
    for i, m in enumerate(order):
        value = _col(t, total)[i]
        if not np.isfinite(value):
            continue
        colour = row_colour(m, order)
        if stacked:
            left = 0.0
            for part, column in zip(WIS_PART_STACK, parts, strict=True):
                width = _col(t, column)[i]
                style = part_style(colour, part) | {"linewidth": 0.5}
                ax.barh(i, width, left=left, height=0.62, **style)
                left += width
        else:
            ax.barh(i, value, height=0.62, color=colour)
        ax.annotate(
            fmt.format(value),
            (value, i),
            xytext=(2.5, 0),
            textcoords="offset points",
            va="center",
            fontsize=_SIZE["tick"],
            color=INK["text"],
            bbox={"fc": "white", "ec": "none", "pad": 0.6},
            zorder=5,
        )
        top = max(top, value)
    if at is not None:
        _rule(ax, at)
        top = max(top, at)
    ax.set_xlim(0, (top or 1.0) * 1.36)
    _few_ticks(ax)


def _limit(tables: Sequence[pd.DataFrame]) -> float:
    """Return the ratio a within-row scale runs to, holding every value."""
    seen = np.concatenate(
        [t.to_numpy(dtype=float).ravel() for t in tables] or [np.array([])]
    )
    seen = seen[np.isfinite(seen) & (seen > 0)]
    far = float(np.exp(np.abs(np.log(seen)).max())) if len(seen) else 1.0
    return next((x for x in _LIMITS if x >= far * 0.999), _LIMITS[-1])


def _spark(
    ax: Axes,
    tables: Sequence[pd.DataFrame],
    order: Sequence[str],
    *,
    line: bool,
) -> None:
    """Each model's relative score across categories, inside its row.

    A value sits above its row's line when over 1 and below when under,
    on a log scale shared by every row of the panel and running to the
    smallest of `_LIMITS` holding its values (`_limit`). The panel's scale
    is drawn as an axis at its right edge (`_ratio_axis`). With `line` the
    categories are ordered (horizons) and joined; otherwise each is a stem
    from the row's line. Each row's line is dashed: it is where the
    relative score is 1.
    """
    limit = _limit(tables)
    for i in range(len(order)):
        ax.axhline(i, color=INK["muted"], ls=(0, (3, 2)), lw=0.6, zorder=1)
    cats = list(tables[0].columns) if tables else []
    xs = np.arange(len(cats), dtype=float)
    numeric = line and all(
        isinstance(c, (int, float, np.integer)) for c in cats
    )
    if numeric:
        xs = np.asarray(cats, dtype=float)
    dense = len(cats) > 9
    for k, table in enumerate(tables):
        t = table.reindex(index=list(order), columns=cats)
        shift = 0.0 if line or len(tables) == 1 else (k - 0.5) * 0.3
        for i, m in enumerate(order):
            v = t.to_numpy(dtype=float)[i]
            ok = np.isfinite(v) & (v > 0)
            if not ok.any():
                continue
            colour = row_colour(m, order)
            y = i - _SWING * np.clip(np.log(v[ok]) / np.log(limit), -1, 1)
            x = xs[ok] + shift
            if line:
                ax.plot(
                    x,
                    y,
                    color=colour,
                    lw=1.0,
                    ls="-" if k == 0 else (0, (2.5, 1.5)),
                    zorder=3,
                )
            else:
                ax.vlines(x, i, y, color=colour, lw=0.9, zorder=2)
            if not (line and dense):
                ax.plot(x, y, **(_markers(colour, k) | {"ms": 3.0, "mew": 0.8}))
    if len(order) and len(cats):
        _ratio_axis(ax, limit)
    if not len(cats):
        ax.xaxis.set_major_locator(NullLocator())
        return
    if numeric:
        span = float(xs.max() - xs.min()) or 1.0
        ax.set_xlim(xs.min() - 0.05 * span, xs.max() + 0.05 * span)
        ends = sorted({float(xs.min()), 0.0, float(xs.max())})
        ticks = [x for x in ends if xs.min() <= x <= xs.max()]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{x:g}".replace("-", MINUS) for x in ticks])
    else:
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.xaxis.set_major_locator(FixedLocator(list(xs)))
        ax.set_xticklabels(
            [str(c).capitalize() for c in cats],
            rotation=38,
            ha="right",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", length=0, pad=2)


def _ratio_axis(ax: Axes, limit: float) -> None:
    """Draw a within-row scale's axis at the right edge of its panel.

    A vertical line over the first row's reach, ticked and labelled at
    `limit`, 1 and its inverse, so each panel's scale reads as its own.
    """
    edge = ax.get_yaxis_transform()
    style = {"color": INK["axis"], "lw": 0.6, "clip_on": False}
    ax.plot(
        [1.0, 1.0], [-_SWING, _SWING], transform=edge, gid="ratio-axis", **style
    )
    marks = [(-_SWING, f"{limit:g}"), (0.0, "1")]
    marks.append((_SWING, _FRACTIONS.get(limit, f"1/{limit:g}")))
    ax.plot(
        [1.0] * len(marks),
        [dy for dy, _ in marks],
        transform=edge,
        ls="none",
        marker=TICKRIGHT,
        ms=2.5,
        mew=0.6,
        mec=INK["axis"],
        clip_on=False,
    )
    for dy, text in marks:
        ax.annotate(
            text,
            (1.0, dy),
            xycoords=edge,
            xytext=(3.5, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=_SIZE["tick"],
            color=INK["text"],
            annotation_clip=False,
            gid="ratio-key",
        )


def _tiles(
    ax: Axes,
    cover: pd.DataFrame,
    order: Sequence[str],
    breaks: Sequence[pd.Timestamp] = (),
) -> None:
    """Each model's rounds as tiles, shaded by its share of the places."""
    rounds = list(cover.columns)
    t = cover.reindex(index=list(order)).to_numpy(dtype=float)
    for i, m in enumerate(order):
        colour = row_colour(m, order)
        for j, share in enumerate(t[i]):
            if not np.isfinite(share) or share <= 0:
                continue
            ax.add_patch(
                Rectangle(
                    (j - 0.42, i - 0.31),
                    0.84,
                    0.62,
                    facecolor=tint(colour, 0.2 + 0.8 * min(share, 1.0)),
                    edgecolor="none",
                    zorder=3,
                )
            )
    for cut in breaks:
        before = sum(1 for r in rounds if r < pd.Timestamp(cut))
        if 0 < before < len(rounds):
            ax.axvline(before - 0.5, color=INK["muted"], lw=0.7, zorder=4)
    ax.set_xlim(-0.6, max(len(rounds), 1) - 0.4)
    # Every round is labelled, set upright to fit beside the next.
    ax.xaxis.set_major_locator(FixedLocator(list(range(len(rounds)))))
    ax.set_xticklabels(
        [f"{pd.Timestamp(r):%-d %b}" for r in rounds],
        rotation=90,
        ha="right",
        va="center",
        rotation_mode="anchor",
    )
    ax.tick_params(axis="x", pad=2)


def _counts(ax: Axes, counts: pd.Series, order: Sequence[str]) -> None:
    """Write a number per model, right aligned, with no axis."""
    v = counts.reindex(list(order))
    for i, m in enumerate(order):
        if pd.notna(v[m]):
            ax.text(
                1.0,
                i,
                f"{int(v[m]):,}",
                ha="right",
                va="center",
                fontsize=_SIZE["tick"],
                color=INK["text"],
                transform=ax.get_yaxis_transform(),
            )
    ax.xaxis.set_major_locator(NullLocator())
    ax.spines["bottom"].set_visible(False)


def _grid_figure(
    order: Sequence[str],
    panels: Sequence[_Panel],
    *,
    bold: Sequence[str] = (),
    handles: Sequence[Patch] = (),
    study: str | None = None,
) -> Figure:
    """Lay the panels out in one row over the shared model rows.

    The first panel names the models on its y axis, as `study` names
    them. Each panel has a letter and a short label above it. `handles`
    are drawn as a legend below the grid (never of models).
    """
    n = len(order)
    names = [model_label(m, study) for m in order]
    name_in = max(
        (
            text_width_in(s, _SIZE["name"], "bold" if m in bold else "normal")
            for s, m in zip(names, order, strict=True)
        ),
        default=0.5,
    )
    slanted = any(p.slanted for p in panels)
    left = 0.04 + name_in + 0.1
    top = 0.42
    bottom = (0.6 if slanted else 0.36) + (0.2 if handles else 0.0)
    body = max(n, 1) * _ROW_IN
    height = top + body + bottom
    fig = plt.figure(figsize=(_WIDTH_IN, height))
    after = [_GAP_IN + (_KEY_IN if p.keyed else 0.0) for p in panels]
    right = 0.08 + (_KEY_IN if panels[-1].keyed else 0.0)
    room = _WIDTH_IN - left - right - sum(after[:-1])
    # Each panel is at least as wide as its label, less the gap beside
    # it; what is left is shared by the panels' weights.
    least = [
        max(text_width_in(p.label, _SIZE["head"]) + 0.17 - 0.6 * _GAP_IN, 0.3)
        for p in panels
    ]
    weights = [p.width for p in panels]
    spare = room - sum(least)
    if spare >= 0:
        widths = [
            a + spare * w / sum(weights)
            for a, w in zip(least, weights, strict=True)
        ]
    else:
        widths = [room * w / sum(weights) for w in weights]
    x = left
    for k, panel in enumerate(panels):
        w = widths[k]
        ax = fig.add_axes(
            (x / _WIDTH_IN, bottom / height, w / _WIDTH_IN, body / height)
        )
        x += w + after[k]
        ax.set_gid("rows" if k == 0 else panel.key)
        ax.grid(False)
        if panel.key != "n":
            for i in range(n):
                ax.axhline(i, color=INK["grid"], lw=0.5, zorder=0)
        panel.draw(ax)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(
            axis="x", labelsize=_SIZE["tick"], width=0.5, color=INK["axis"]
        )
        if panel.key != "n":
            ax.tick_params(axis="x", length=2.5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.set_yticklabels(names if k == 0 else [])
        if k == 0:
            for tick, m in zip(ax.get_yticklabels(), order, strict=True):
                known = row_colour(m, order) != NEUTRAL
                tick.set_color(row_colour(m, order) if known else INK["ink"])
                tick.set_fontsize(_SIZE["name"])
                tick.set_fontweight("bold" if m in bold else "normal")
        letter = "ABCDEFGHIJ"[k]
        ax.annotate(
            letter,
            (0, 1),
            xycoords="axes fraction",
            xytext=(-1, 24.6),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=_SIZE["letter"],
            fontweight="bold",
            color=INK["ink"],
            annotation_clip=False,
        )
        ax.annotate(
            panel.label,
            (0, 1),
            xycoords="axes fraction",
            xytext=(11.5, 23.5),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=_SIZE["head"],
            color=INK["text"],
            linespacing=1.1,
            annotation_clip=False,
            gid="panel-label",
        )
    _clear_ticks(fig)
    if handles:
        fig.legend(
            handles=list(handles),
            loc="lower center",
            ncol=len(handles),
            fontsize=_SIZE["tick"],
            handlelength=1.6,
            handleheight=0.9,
            columnspacing=1.6,
            borderaxespad=0.2,
        )
    return fig


def _clear_ticks(fig: Figure, drop: bool = False) -> None:
    """Hide x tick labels that would touch one already kept.

    Each panel keeps its reference value's label first (the value its
    dashed line marks, else 1 or 0), then the others from the outside in.
    With `drop`, a label that would touch is removed with its tick.
    """
    fig.canvas.draw()
    for ax in fig.axes:
        labels = [
            t
            for t in ax.get_xticklabels()
            if t.get_text() and t.get_rotation() == 0
        ]
        boxes = {id(t): t.get_window_extent() for t in labels}
        rules = [ln for ln in ax.lines if ln.get_gid() == "reference"]
        if rules:
            at = float(rules[0].get_xdata()[0])
            first = [t for t in labels if np.isclose(t.get_position()[0], at)]
        else:
            first = [t for t in labels if t.get_text() in ("1", "0")]
        rest = [t for t in labels if t not in first]
        outside_in = [
            rest[i // 2] if i % 2 == 0 else rest[-1 - i // 2]
            for i in range(len(rest))
        ]
        kept: list = []
        crowded: list = []
        for t in [*first, *outside_in]:
            b = boxes[id(t)]
            if any(
                b.x0 < boxes[id(k)].x1 + 3 and boxes[id(k)].x0 < b.x1 + 3
                for k in kept
            ):
                crowded.append(t)
            else:
                kept.append(t)
        if drop and crowded:
            at = sorted(t.get_position()[0] for t in kept)
            ax.xaxis.set_major_locator(FixedLocator(at))
        else:
            for t in crowded:
                t.set_visible(False)


def drawn_horizons(scores: pd.DataFrame, study: str) -> tuple[pd.Series, str]:
    """Return each row's horizon, as drawn, and its unit.

    The synthetic study's day horizons are weeks from the origin's week
    (`STUDY_HORIZON_BIN`); the others are kept as they are.
    """
    h = scores["horizon"].astype(int)
    if (bin_days := STUDY_HORIZON_BIN.get(study)) is not None:
        return h // bin_days, "weeks"
    return h, "weeks" if study == "ebola" else "days"


def with_levels(scores: pd.DataFrame, study: str) -> pd.DataFrame:
    """Return the scores with each row's `level` (`location_level`)."""
    return scores.assign(level=location_level(scores.assign(study=study)))


def _wide(rel: pd.DataFrame, by: str, col: str, cats: Sequence) -> pd.DataFrame:
    wide = rel.pivot_table(index="model", columns=by, values=col, observed=True)
    return wide.reindex(columns=list(cats))


def categories(parts: Sequence[pd.DataFrame], column: str) -> list:
    """Return the values of `column` in any of `parts`, levels in order."""
    seen = set().union(*[set(p[column].unique()) for p in parts])
    if column == "level":
        return [lv for lv in HIERARCHY_ORDER if lv in seen]
    return sorted(seen)


def relative_to_reference(
    one: pd.DataFrame, method: str, by: Sequence[str] = ()
) -> pd.DataFrame:
    """Return each model's scores against the reference by `method`.

    Columns `model`, `by`, `value` and `value_log` (the natural and log
    scales), with the relative WIS parts for `ratio`; `method` is `ratio`
    (of mean scores on the forecasts shared with the reference) or
    `pairwise` (relative skill).
    """
    if method == "pairwise":
        out = pairwise_scores(one, list(by), REFERENCE)
        return out.rename(
            columns={"pair_score": "value", "pair_log_score": "value_log"}
        )
    out = relative_scores(one, list(by), REFERENCE)
    return out.rename(
        columns={"rel_score": "value", "rel_log_score": "value_log"}
    )


def _coverage_panels(
    parts: Sequence[pd.DataFrame], order: Sequence[str], study: str
) -> list[_Panel]:
    """Two panels: coverage of the study's narrowest and widest interval."""
    summaries = [summarise_scores(p).set_index("model") for p in parts]
    cols = (
        coverage_columns(parts[0])
        if parts
        else [coverage_column(w) for w in STUDY_COVERAGE[study]]
    )
    out = []
    for col in (cols[0], cols[-1]):
        level = int(col.split("_")[1])

        def draw(ax: Axes, col: str = col, level: int = level) -> None:
            _dots(
                ax,
                [s[col] for s in summaries],
                order,
                at=level / 100,
                within=(0.0, 1.0),
            )

        out.append(_Panel(col, f"{level}%\ncoverage", 0.72, draw))
    return out


def _by_panels(
    parts: Sequence[pd.DataFrame],
    order: Sequence[str],
    study: str,
    method: str,
    name: str,
) -> list[_Panel]:
    """Panels of the relative score by horizon and by location level.

    The level panel is left out when the rows are of one level.
    """
    out = []
    with_h = []
    unit = "weeks" if study == "ebola" else "days"
    for p in parts:
        h, unit = drawn_horizons(p, study)
        with_h.append(p.assign(hz=h))
    hcats = categories(with_h, "hz") if with_h else []
    htables = [
        _wide(relative_to_reference(p, method, ["hz"]), "hz", "value", hcats)
        for p in with_h
    ]

    with_l = [with_levels(p, study) for p in parts]
    lcats = categories(with_l, "level") if with_l else []
    levels = len(lcats) > 1
    ltables = [
        _wide(
            relative_to_reference(p, method, ["level"]), "level", "value", lcats
        )
        for p in (with_l if levels else [])
    ]

    # Each panel has its own within-row scale, on an axis at its right.
    def horizon(ax: Axes) -> None:
        _spark(ax, htables, order, line=True)
        ax.set_xlabel(f"Horizon ({unit})", fontsize=_SIZE["tick"], labelpad=2)

    out.append(
        _Panel(
            "hz",
            f"Relative {name}\nby horizon",
            1.0,
            horizon,
            keyed=True,
        )
    )
    if levels:

        def level(ax: Axes) -> None:
            _spark(ax, ltables, order, line=False)

        out.append(
            _Panel(
                "level",
                f"Relative {name}\nby level",
                0.3 + 0.2 * len(lcats),
                level,
                slanted=True,
                keyed=True,
            )
        )
    return out


def _chunk_parts(
    scores: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None,
    held_out_run: bool,
    chunks: Sequence[str] | None,
) -> tuple[list[str], list[pd.DataFrame]]:
    """Return the shown chunks that have rows, and each one's rows."""
    sc = label_chunks(scores, study, split, held_out_run)
    wanted = shown_chunks(study, held_out_run) if chunks is None else chunks
    unknown = set(wanted) - set(CHUNKS[study])
    if unknown:
        raise ValueError(f"Unknown chunks of {study}: {sorted(unknown)}.")
    present = [c for c in wanted if (sc["chunk"] == c).any()]
    return present, [sc.loc[sc["chunk"] == c] for c in present]


def _part_handles() -> list[Patch]:
    """Return the WIS parts' swatches, the only legend a figure has."""
    return [
        Patch(**part_style(INK["text"], p), label=p.capitalize())
        for p in WIS_PART_STACK
    ]


def ours_figure(
    scores: pd.DataFrame,
    *,
    study: str,
    models: Sequence[str] = OURS,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    chunks: Sequence[str] | None = None,
    style: str = "markers",
) -> Figure:
    """Plot our models' scores relative to the random walk nowcast.

    One row per model, in the order of `models`, and one panel per
    metric: relative score on the natural and log scales, coverage of the
    study's narrowest and widest intervals, bias, and relative score by
    horizon and by location level. Each shown chunk is a marker on the
    row. With `style="bars"` the one chunk's relative scores are bars
    stacked from the WIS parts.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target.
    study : str
        The study, for its chunks, coverage levels and horizons.
    models : sequence of str
        Models to show, in row order; those without scores are left out
        unless none has any.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk (`label_chunks`).
    held_out_run : bool
        Whether the run is the paper run.
    chunks : sequence of str, optional
        The chunks to show. Defaults to `shown_chunks`.
    style : str
        `markers` or `bars`.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    if style not in ("markers", "bars"):
        raise ValueError(f"Unknown style {style}.")
    _, parts = _chunk_parts(
        scores.loc[scores["model"].isin([REFERENCE, *models])],
        study,
        split,
        held_out_run,
        chunks,
    )
    parts = [p for p in parts if (p["model"] == REFERENCE).any()]
    if style == "bars" and len(parts) > 1:
        raise ValueError("The bars style shows one chunk.")
    scored = set().union(*[set(p["model"]) for p in parts])
    order = [m for m in models if m in scored] if parts else list(models)
    name = metric_of(parts[0]).upper() if parts else "WIS"
    rel = [relative_to_reference(p, "ratio") for p in parts]
    by_model = [r.set_index("model") for r in rel]
    summaries = [summarise_scores(p).set_index("model") for p in parts]

    def relative(col: str) -> Callable[[Axes], None]:
        def draw(ax: Axes) -> None:
            if style == "bars" and rel:
                prefix = "rel_log_" if col == "value_log" else "rel_"
                _stack(
                    ax,
                    rel[0],
                    order,
                    col,
                    [f"{prefix}{p}" for p in WIS_PART_STACK],
                    at=1.0,
                )
            else:
                _dots(ax, [r[col] for r in by_model], order, at=1.0)

        return draw

    def bias(ax: Axes) -> None:
        _dots(ax, [s["bias"] for s in summaries], order, at=0.0)

    wide = 1.45 if style == "bars" else 1.2
    panels = [
        _Panel("rel", f"Relative\n{name}", wide, relative("value")),
        _Panel(
            "log", f"Relative {name}\n(log scale)", wide, relative("value_log")
        ),
        *_coverage_panels(parts, order, study),
        _Panel("bias", "Bias", 0.9, bias),
        *_by_panels(parts, order, study, "ratio", name),
    ]
    stacked = style == "bars" and bool(rel) and "rel_dispersion" in rel[0]
    return _grid_figure(
        order,
        panels,
        handles=_part_handles() if stacked else (),
        study=study,
    )


def hub_figure(
    scores: pd.DataFrame,
    *,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    chunks: Sequence[str] | None = None,
    method: str | None = None,
) -> Figure:
    """Plot every hub model with ours, scored as the study's hub did.

    One row per model (`hub_models`), ranked by the relative score over
    the shown chunks, and one panel per metric: relative score against
    the random walk nowcast on a log axis; coverage; and relative score
    by horizon and by location level. By `method` (default
    `HUB_METHODS[study]`): `common` scores every panel on the forecasts
    every model made (`common_rows`), with the relative score a ratio of
    mean scores, and with one chunk adds the mean national score stacked
    from its WIS parts; `pairwise` uses pairwise relative skill on shared
    forecasts and adds each model's rounds, shaded by the share of the
    round's places it forecast (`round_cover`), and its forecasts shared
    with the reference (`shared_forecasts`). Each shown chunk is a marker
    on the row.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target, with the hub's
        models.
    study : str
        The study, for its chunks, coverage levels and horizons.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk (`label_chunks`).
    held_out_run : bool
        Whether the run is the paper run.
    chunks : sequence of str, optional
        The chunks to show. Defaults to `shown_chunks`.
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
    how = "pairwise" if method == "pairwise" else "ratio"
    _, raw = _chunk_parts(hub_rows(scores), study, split, held_out_run, chunks)
    raw = [p for p in raw if (p["model"] == REFERENCE).any()]
    parts = [common_rows(p)[0] for p in raw] if method == "common" else raw
    if parts:
        pooled = pd.concat(parts, ignore_index=True)
        models = hub_models(list(pooled["model"].unique()))
        rank = relative_to_reference(pooled, how).set_index("model")["value"]
        order, _ = group_rows(row_order(rank, models), study)
        name = metric_of(pooled).upper()
    else:
        order, _ = group_rows(list(HUB_OURS)[::-1], study)
        name = "WIS"
    main = [
        relative_to_reference(p, how).set_index("model")["value"] for p in parts
    ]

    def relative(ax: Axes) -> None:
        _dots(ax, main, order, at=1.0, log=True)

    panels = [_Panel("rel", f"Relative\n{name}", 1.15, relative)]
    if method == "common" and len(parts) == 1:
        one = parts[0]
        national = one.loc[
            one["location"].isin(NATIONALS) & (one["stratum"] == "all")
        ]
        shown = national if not national.empty else one
        cols = ["score", *[c for c in WIS_PARTS if c in shown]]
        summary = shown.groupby("model", observed=True)[cols].mean()
        big = float(summary["score"].max()) >= 100

        def mean(ax: Axes) -> None:
            _stack(
                ax,
                summary.reset_index(),
                order,
                "score",
                WIS_PART_STACK,
                fmt="{:,.0f}" if big else "{:.3g}",
            )

        panels.append(_Panel("wis", f"Mean {name}\n(national)", 1.5, mean))
    panels += _coverage_panels(parts, order, study)
    panels += _by_panels(parts, order, study, how, name)
    if method == "pairwise" and parts:
        cover = round_cover(pd.concat(raw, ignore_index=True))
        starts = [p["origin_date"].min() for p in raw[1:]]
        shared = shared_forecasts(pd.concat(raw, ignore_index=True), REFERENCE)

        def rounds(ax: Axes) -> None:
            _tiles(ax, cover, order, starts)

        def count(ax: Axes) -> None:
            _counts(ax, shared, order)

        panels.append(
            _Panel(
                "rounds",
                "Rounds\nforecast",
                min(0.9 + 0.09 * cover.shape[1], 1.8),
                rounds,
                slanted=True,
            )
        )
        panels.append(_Panel("n", "Shared\nforecasts", 0.62, count))
    stacked = any(p.key == "wis" for p in panels) and all(
        c in parts[0] and parts[0][c].notna().any() for c in WIS_PARTS
    )
    return _grid_figure(
        order,
        panels,
        bold=HUB_OURS,
        handles=_part_handles() if stacked else (),
        study=study,
    )


def joint_figure(
    skill: Mapping[str, pd.DataFrame],
    cover: pd.DataFrame | None = None,
    *,
    study: str = "ebola",
    chunks: Sequence[str] | None = None,
) -> Figure:
    """Plot the models that give trajectories by their joint score.

    One row per model, ranked by the pairwise relative fair energy score
    over the shown chunks, in the layout of `hub_figure`: the relative
    score against the random walk nowcast on a log axis, the same by
    horizon, each model's rounds and its forecasts shared with the
    reference.

    Parameters
    ----------
    skill : mapping
        Each chunk's `paperfigs.joint.pairwise_joint` table, and `all`,
        the same over every shown chunk, which ranks the rows.
    cover : pandas.DataFrame, optional
        `round_cover` of the models' forecasts.
    study : str
        The study, for its chunks and horizon unit.
    chunks : sequence of str, optional
        The chunks to show. Defaults to both of the study's.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    wanted = CHUNKS[study] if chunks is None else chunks
    tables = [skill[c] for c in wanted if c in skill and not skill[c].empty]
    pooled = skill.get("all")
    if pooled is None or pooled.empty:
        return _grid_figure(
            list(HUB_OURS)[::-1],
            [_Panel("rel", "Relative\nenergy score", 1.0, lambda _: None)],
            bold=HUB_OURS,
            study=study,
        )
    overall = pooled.loc[pooled["horizon"].isna()].set_index("model")
    order, _ = group_rows(
        row_order(overall["value"], hub_models(list(overall.index))), study
    )
    main = [
        t.loc[t["horizon"].isna()].set_index("model")["value"] for t in tables
    ]
    by_h = [t.loc[t["horizon"].notna()] for t in tables]
    hcats = categories(by_h, "horizon") if by_h else []
    htables = [_wide(t, "horizon", "value", hcats) for t in by_h]
    unit = "weeks" if study == "ebola" else "days"

    def relative(ax: Axes) -> None:
        _dots(ax, main, order, at=1.0, log=True)

    def horizon(ax: Axes) -> None:
        _spark(ax, htables, order, line=True)
        ax.set_xlabel(f"Horizon ({unit})", fontsize=_SIZE["tick"], labelpad=2)

    def count(ax: Axes) -> None:
        _counts(ax, overall["n"], order)

    panels = [
        _Panel("rel", "Relative\nenergy score", 1.3, relative),
        _Panel(
            "hz",
            "Relative energy\nscore by horizon",
            1.3,
            horizon,
            keyed=True,
        ),
    ]
    if cover is not None and not cover.empty:

        def rounds(ax: Axes) -> None:
            _tiles(ax, cover, order)

        panels.append(
            _Panel("rounds", "Rounds\nforecast", 1.3, rounds, slanted=True)
        )
    panels.append(_Panel("n", "Shared\nforecasts", 0.6, count))
    return _grid_figure(order, panels, bold=HUB_OURS, study=study)
