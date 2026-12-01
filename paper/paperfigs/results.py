"""Main results figures: forecasts against the truth over the scores.

Two figures, each showing both of a study's chunks
(`paperfigs.rows.CHUNKS`: validation and test simulations, the German
development and test periods, the Ebola development and test rounds). A
chunk without forecasts or scores keeps its panels, empty and grey, so a
development build shows where the held-out part will go.

- `ours_results`: our models. On top, one column per model, named once
  in its colour, and one row per series (`pick_shown`): the model's
  median, central intervals and, for sample forecasts, a few
  trajectories at several forecast dates, against the truth and the
  data as of each date. Below, a row of panels per chunk: WIS
  relative to the random walk nowcast stacked from its parts, coverage,
  and relative WIS by horizon and by location level.
- `hub_results`: every hub model with ours, one named row per model,
  scored as the study's hub did (`paperfigs.rows.HUB_METHODS`): the
  relative score overall and by level and coverage as markers, filled
  for the first chunk and open for the second, and the relative score by
  horizon. With forecasts, the models in `drawn` (the hub's ensemble and
  ours) are drawn against the truth for a few places, as dodged nested
  intervals (Bracher et al. 2021, Nat Commun, Fig 2).

Nothing is written inside a figure but panel letters, short panel and
axis labels and the chunk names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
    NullLocator,
)
from nowcasteval.labels import NEUTRAL, WIS_PART_STACK, model_label

from paperfigs.plots import _part_style, _tint
from paperfigs.rows import (
    _LEVEL_ORDER,
    _MINUS,
    CHUNKS,
    HUB_METHODS,
    HUB_OURS,
    OURS,
    REFERENCE,
    _clear_ticks,
    _colour,
    _dots,
    _horizons,
    _level,
    _levels,
    _relative,
    _stack,
    _text_in,
    hub_models,
    hub_rows,
    label_chunks,
    row_order,
)
from paperfigs.scores import (
    STUDY_COVERAGE,
    common_rows,
    coverage_column,
    metric_of,
    summarise_scores,
)
from paperfigs.style import (
    _DASHES,
    INK,
    TYPE,
    WIDTH_IN,
    model_style,
    point_style,
)

__all__ = [
    "HEIGHT_IN",
    "SCORE_PANELS",
    "Shown",
    "hub_results",
    "ours_results",
    "pick_rounds",
    "pick_shown",
]

HEIGHT_IN: Final = 8.75
"""The tallest figure PLOS takes, in inches."""

SCORE_PANELS: Final = ("rel", "coverage", "horizon", "level")
"""The comparison panels of each chunk in `ours_results`, in order."""

_TEXT: Final = TYPE["text"]
_LETTER: Final = TYPE["letter"]
_TRUTH: Final = "#111111"
_DATA: Final = "#9a9892"
_EMPTY: Final = "#f3f2ee"
"""Face of a panel whose chunk has nothing yet."""

_DRAWN: Final = ("#eda100", "#6250d6", "#008300")
"""Colours of drawn models that have none of their own (a hub's ensemble
under its hub id)."""

_PATHS: Final = 10
"""Sample trajectories drawn over a sample forecast's intervals."""

_CLIP: Final = 2.2
"""How far above the truth and the data a forecast panel's y axis may run
to hold the intervals."""

_RATIOS: Final = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
"""The ticks of every log axis of relative scores."""

_BACK: Final = pd.Timedelta(weeks=8)
"""How long before its cut-off a synthetic forecast panel starts."""


@dataclass(frozen=True)
class Shown:
    """One series of the forecast panels and the dates it is drawn at."""

    location: str
    stratum: str
    label: str
    origins: tuple[pd.Timestamp, ...]


def _chunked(
    df: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None,
    held_out_run: bool,
) -> pd.DataFrame:
    """Label rows with their chunk, keeping a `chunk` column they have."""
    if "chunk" in df.columns:
        return df
    return label_chunks(df, study, split, held_out_run)


def _spaced(forecasts: pd.DataFrame, n: int) -> tuple[pd.Timestamp, ...]:
    """Return up to `n` origins, evenly spread, whose windows are apart."""
    if forecasts.empty:
        return ()
    origins = np.sort(forecasts["origin_date"].unique())
    days = forecasts["target_date"] - forecasts["origin_date"]
    span = days.max() - days.min() + pd.Timedelta(days=1)
    kept: list[pd.Timestamp] = []
    for origin in origins:
        if not kept or pd.Timestamp(origin) - kept[-1] >= span:
            kept.append(pd.Timestamp(origin))
    index = np.unique(np.linspace(0, len(kept) - 1, min(n, len(kept))).round())
    return tuple(kept[int(i)] for i in index)


def _turns(sims: Sequence[tuple[int, list]]) -> list[tuple[int, object]]:
    """Return `(simulation, cut-off)` pairs, a cut-off of each in turn.

    The first turn spreads over the outbreaks: an early cut-off of the
    first simulation through to a late one of the last.
    """
    queues = []
    for k, (i, origins) in enumerate(sims):
        start = round(k * (len(origins) - 1) / max(len(sims) - 1, 1))
        queues.append((i, [*origins[start:], *origins[:start]]))
    out = []
    for turn in range(max((len(q) for _, q in queues), default=0)):
        out += [(i, q[turn]) for i, q in queues if turn < len(q)]
    return out


_ONE_OF: Final = {
    "places": "place",
    "age groups": "age group",
    "places by age": "place by age",
}
"""How a simulation's series below the national one is named in a row."""


def _pick_simulations(
    rows: pd.DataFrame, places: pd.DataFrame, seed: int, n_series: int
) -> list[Shown]:
    """Pick the synthetic rows: a simulation's series at one cut-off each.

    A simulation is drawn at its highest series (the national one first,
    then the largest of each lower level) that every model forecast at
    some cut-off. Those simulations come first, the ones drawn at their
    national series leading, at the cut-offs the models share and in an
    order drawn with the seed; their further cut-offs fill the rows
    before a simulation some model did not forecast.
    """
    n_models = rows["model"].nunique()
    made = rows.groupby(["location", "origin_date"], observed=True)[
        "model"
    ].nunique()
    size = rows.groupby("location", observed=True)["value"].mean()
    series = places.assign(
        sim=places["location"].str.split("_").str[0],
        rank=[_LEVEL_ORDER.index(lv) for lv in places["level"]],
        size=[-float(size.get(loc, 0.0)) for loc in places["location"]],
    ).sort_values(["rank", "size"], kind="stable")
    names = sorted(series["sim"].unique())
    rng = np.random.default_rng(seed)
    full, part = [], []
    drawn = {}
    for k in (int(k) for k in rng.permutation(len(names))):
        mine = series.loc[series["sim"] == names[k]]
        for row in mine.itertuples():
            by_origin = made.loc[row.location]
            shared = sorted(by_origin.index[by_origin == n_models])
            if shared:
                drawn[k] = row
                full.append((k, shared))
                break
        else:
            drawn[k] = next(mine.itertuples())
            part.append((k, sorted(made.loc[drawn[k].location].index)))
    # Simulations drawn at their national series lead.
    full.sort(key=lambda sim: drawn[sim[0]].rank)
    picked = [*_turns(full), *_turns(part)][:n_series]
    order = list(dict.fromkeys(k for k, _ in picked))
    picked.sort(key=lambda p: (order.index(p[0]), p[1]))
    out = []
    for k, origin in picked:
        label = f"Simulation {order.index(k) + 1}"
        if drawn[k].level in _ONE_OF:
            label += f" ({_ONE_OF[drawn[k].level]})"
        mine = [o for j, o in picked if j == k]
        if len(mine) > 1:
            label += f", cut-off {mine.index(origin) + 1}"
        out.append(
            Shown(
                str(drawn[k].location),
                str(drawn[k].stratum),
                label,
                (pd.Timestamp(origin),),
            )
        )
    return out


def _place_label(
    study: str, location: str, stratum: str, names: Mapping[str, str]
) -> str:
    if stratum != "all":
        return f"Ages {stratum}"
    if _level(study, location, stratum) == "national":
        return "National"
    return names.get(location, location)


def pick_shown(
    forecasts: pd.DataFrame,
    *,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    national: str | None = None,
    seed: int = 1,
    n_series: int = 3,
    n_origins: int = 3,
    names: Mapping[str, str] | None = None,
) -> dict[str, list[Shown]]:
    """Pick each chunk's series and forecast dates for `ours_results`.

    A case study shows the national series and then the largest series
    of each lower level in turn (a state and an age group; a province and
    a zone), all at the same dates, spread evenly over the chunk and far
    enough apart that their forecasts do not overlap. The synthetic study
    shows simulations drawn with `seed`, one cut-off per row
    (`_pick_simulations`).

    Parameters
    ----------
    forecasts : pandas.DataFrame
        One study's forecasts of the models to draw.
    study : str
        A key of `paperfigs.rows.CHUNKS`.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk.
    held_out_run : bool
        Whether the run is the paper run (`paperfigs.rows.label_chunks`).
    national : str, optional
        The national location of a case study.
    seed : int
        Seed of the simulations drawn.
    n_series, n_origins : int
        The most series per chunk and dates per series (a synthetic
        row has one date).
    names : mapping, optional
        Display names of locations; the others keep their codes.

    Returns
    -------
    dict
        Each chunk's `Shown` series, empty for a chunk without forecasts.
    """
    fc = _chunked(forecasts, study, split, held_out_run)
    out: dict[str, list[Shown]] = {}
    for chunk in CHUNKS[study]:
        rows = fc.loc[fc["chunk"] == chunk]
        places = rows[["location", "stratum"]].drop_duplicates()
        if rows.empty:
            out[chunk] = []
            continue
        level = [
            _level(study, str(loc), str(st))
            for loc, st in zip(
                places["location"], places["stratum"], strict=True
            )
        ]
        places = places.assign(level=level)
        if study == "synthetic":
            out[chunk] = _pick_simulations(rows, places, seed, n_series)
            continue
        size = rows.groupby(["location", "stratum"], observed=True)[
            "value"
        ].mean()
        places = places.assign(
            size=[
                float(size.get((loc, st), 0.0))
                for loc, st in zip(
                    places["location"], places["stratum"], strict=True
                )
            ]
        ).sort_values("size", ascending=False, kind="stable")
        head = places.loc[
            (places["location"] == national) & (places["stratum"] == "all")
        ]
        rest = places.drop(index=head.index)
        chosen = [*head.index[:1]]
        levels = [lv for lv in _LEVEL_ORDER if lv in set(rest["level"])]
        while len(chosen) < n_series and len(rest):
            for lv in levels:
                left = rest.loc[rest["level"] == lv]
                if len(chosen) < n_series and len(left):
                    chosen.append(left.index[0])
                    rest = rest.drop(index=left.index[0])
        dates = _spaced(
            rows.loc[
                (rows["location"] == places.loc[chosen[0], "location"])
                & (rows["stratum"] == places.loc[chosen[0], "stratum"])
            ],
            n_origins,
        )
        out[chunk] = [
            Shown(
                str(places.loc[i, "location"]),
                str(places.loc[i, "stratum"]),
                _place_label(
                    study,
                    str(places.loc[i, "location"]),
                    str(places.loc[i, "stratum"]),
                    names or {},
                ),
                dates,
            )
            for i in chosen
        ]
    return out


def pick_rounds(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    study: str,
    drawn: Sequence[str],
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
) -> dict[str, pd.Timestamp]:
    """Pick each chunk's round for the forecast panels of `hub_results`.

    The latest origin every drawn model with forecasts in the chunk
    forecast from, among those with truth for any of their dates where
    there are any. A chunk without forecasts has no round.
    """
    fc = forecasts.loc[forecasts["model"].isin(drawn)]
    fc = _chunked(fc, study, split, held_out_run)
    known = set(truth.dropna(subset=["truth"])["target_date"])
    out: dict[str, pd.Timestamp] = {}
    for chunk in CHUNKS[study]:
        rows = fc.loc[fc["chunk"] == chunk]
        if rows.empty:
            continue
        by_model = rows.groupby("model", observed=True)["origin_date"].agg(set)
        shared = set.intersection(*by_model) or set(rows["origin_date"])
        scored = set(rows.loc[rows["target_date"].isin(known), "origin_date"])
        out[chunk] = pd.Timestamp(max((shared & scored) or shared))
    return out


# --------------------------------------------------------------------------
# Drawing


def _bands(one: pd.DataFrame, widths: Sequence[float]) -> pd.DataFrame:
    """Return a forecast's median and central intervals by target date.

    Columns `median` and, for each width, `lo_<width>` and `hi_<width>`;
    a quantile forecast without a level leaves its bound missing.
    """
    levels = {"median": 0.5}
    for w in widths:
        levels[f"lo_{w:g}"] = round((1 - w) / 2, 4)
        levels[f"hi_{w:g}"] = round(1 - (1 - w) / 2, 4)
    if one.empty:
        return pd.DataFrame(columns=list(levels))
    if one["sample_id"].notna().any():
        g = one.groupby("target_date")["value"]
        return pd.DataFrame(
            {name: g.quantile(q) for name, q in levels.items()}
        ).sort_index()
    wide = one.pivot_table(
        index="target_date", columns="quantile_level", values="value"
    ).sort_index()
    wide.columns = [round(float(c), 4) for c in wide.columns]
    return pd.DataFrame(
        {name: wide.get(q, np.nan) for name, q in levels.items()},
        index=wide.index,
    )


def _of_series(df: pd.DataFrame, location: str, stratum: str) -> pd.DataFrame:
    rows = df.loc[df["location"] == location]
    if "stratum" in rows.columns:
        rows = rows.loc[rows["stratum"] == stratum]
    return rows


def _latest(
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    first: pd.Timestamp,
    last: pd.Timestamp,
) -> pd.DataFrame:
    """Return the latest release's counts of dates that have no truth yet."""
    newest = observations.loc[
        observations["as_of_date"] == observations["as_of_date"].max()
    ]
    newest = newest.loc[
        newest["target_date"].between(first, last)
        & ~newest["target_date"].isin(truth["target_date"])
    ]
    return newest.sort_values("target_date")


_LATEST: Final = {
    "color": _TRUTH,
    "lw": 0.6,
    "ls": (0, (1, 1.5)),
    "marker": "o",
    "ms": 2.2,
    "mfc": "white",
    "mew": 0.6,
    "zorder": 4.5,
    "gid": "latest",
}
"""How counts without truth yet are drawn: the latest release, hollow."""


def _blank(ax: Axes) -> None:
    """Leave a panel empty and grey: its chunk has nothing yet."""
    ax.set_facecolor(_EMPTY)
    ax.grid(False)
    ax.xaxis.set_major_locator(NullLocator())
    ax.yaxis.set_major_locator(NullLocator())
    for spine in ax.spines.values():
        spine.set_visible(False)


def _frame(ax: Axes) -> None:
    """Style a panel's frame, ticks and grid."""
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color=INK["grid"], lw=0.5)
    ax.tick_params(labelsize=_TEXT, width=0.5, length=2.5, pad=2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_axisbelow(True)


def _letter(ax: Axes, letter: str, label: str = "", dy: float = 14) -> None:
    """Write a panel's bold letter and short label above its corner."""
    ax.annotate(
        letter,
        (0, 1),
        xycoords="axes fraction",
        xytext=(-1, dy + 1.2),
        textcoords="offset points",
        va="top",
        ha="left",
        fontsize=_LETTER,
        fontweight="bold",
        color=INK["ink"],
        annotation_clip=False,
    )
    if label:
        ax.annotate(
            label,
            (0, 1),
            xycoords="axes fraction",
            xytext=(11, dy),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=_TEXT,
            color=INK["text"],
            annotation_clip=False,
            gid="panel-label",
        )


def _count_axis(ax: Axes) -> None:
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def _ratio_y(ax: Axes, values: Sequence[float]) -> None:
    """Put relative scores on a log y axis about 1, with plain labels."""
    v = np.asarray([x for x in values if np.isfinite(x) and x > 0] + [1.0])
    ax.set_yscale("log")
    lo, hi = float(v.min()), float(v.max())
    reach = max(hi, 1 / lo, 1.25)
    ax.set_ylim(min(lo, 1 / reach**0.25) / 1.12, max(hi, reach**0.25) * 1.12)
    lo, hi = ax.get_ylim()
    span = np.log(hi / lo)
    ticks = [1.0]
    # Round ratios from the outside in, each clear of those kept.
    for t in sorted(_RATIOS, key=lambda t: -abs(np.log(t))):
        apart = all(abs(np.log(t / k)) >= 0.22 * span for k in ticks)
        if lo <= t <= hi and apart and len(ticks) < 4:
            ticks.append(float(t))
    ax.yaxis.set_major_locator(FixedLocator(sorted(ticks)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=1)


def _fans(
    ax: Axes,
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    observations: pd.DataFrame,
    model: str,
    origins: Sequence[pd.Timestamp],
    widths: Sequence[float],
    colour: str,
    x_of,
    back: pd.Timedelta | None = None,
) -> list[float]:
    """Draw one model's forecasts of one series at each origin.

    The truth and the data run over the forecasts' dates, or from `back`
    before each origin. Returns the values the panel's y axis should
    hold: the truth and the data (first) and the forecasts' medians and
    upper bounds.
    """
    core: list[float] = [1.0]
    edge: list[float] = []
    lo_date, hi_date = None, None
    for origin in origins:
        one = forecasts.loc[forecasts["origin_date"] == origin]
        span = one["target_date"]
        if span.empty:
            continue
        first, last = span.min(), span.max()
        if back is not None:
            first = min(first, origin - back)
        lo_date = first if lo_date is None else min(lo_date, first)
        hi_date = last if hi_date is None else max(hi_date, last)
        # The latest release on or before the origin.
        before = observations.loc[observations["as_of_date"] <= origin]
        seen = before.loc[before["as_of_date"] == before["as_of_date"].max()]
        seen = seen.loc[seen["target_date"].between(first, origin)]
        seen = seen.sort_values("target_date")
        ax.plot(
            x_of(seen["target_date"]),
            seen["value"],
            color=_DATA,
            lw=0.8,
            zorder=3,
            gid="data",
        )
        core += list(seen["value"].dropna())
        ax.axvline(
            x_of(pd.Series([origin]))[0],
            color=INK["muted"],
            lw=0.5,
            ls=(0, (1, 2)),
            zorder=1,
            gid="origin",
        )
        mine = one.loc[one["model"] == model]
        q = _bands(mine, widths)
        if q.empty:
            continue
        x = x_of(pd.Series(q.index))
        shades = np.linspace(0.18, 0.38, len(widths))
        for w, alpha in zip(sorted(widths, reverse=True), shades, strict=True):
            lo, hi = q[f"lo_{w:g}"], q[f"hi_{w:g}"]
            if lo.notna().all() and hi.notna().all():
                ax.fill_between(
                    x,
                    lo,
                    hi,
                    color=colour,
                    alpha=alpha,
                    lw=0,
                    zorder=2,
                    gid=f"interval:{model}:{w:g}",
                )
                edge += list(hi)
        if mine["sample_id"].notna().any():
            ids = np.sort(mine["sample_id"].unique())[:_PATHS]
            paths = mine.loc[mine["sample_id"].isin(ids)].pivot_table(
                index="target_date", columns="sample_id", values="value"
            )
            for k, column in enumerate(paths.columns):
                ax.plot(
                    x_of(pd.Series(paths.index)),
                    paths[column],
                    color=colour,
                    lw=0.3,
                    alpha=0.5,
                    zorder=3.5,
                    gid=f"path:{model}:{k}",
                )
        ax.plot(
            x,
            q["median"],
            color=colour,
            lw=1.1,
            zorder=4,
            gid=f"median:{model}",
        )
        edge += list(q["median"].dropna())
    if lo_date is not None:
        tr = truth.loc[truth["target_date"].between(lo_date, hi_date)]
        tr = tr.dropna(subset=["truth"]).sort_values("target_date")
        ax.plot(
            x_of(tr["target_date"]),
            tr["truth"],
            color=_TRUTH,
            lw=0.9,
            marker="o" if len(tr) <= 30 else None,
            ms=1.8,
            zorder=5,
            gid="truth",
        )
        core += list(tr["truth"])
        late = _latest(observations, tr, lo_date, hi_date)
        if len(late):
            ax.plot(x_of(late["target_date"]), late["value"], **_LATEST)
            core += list(late["value"].dropna())
    high = float(np.nanmax(core))
    return [high, min(max([high, *edge]), _CLIP * high)]


def _wrap(name: str) -> str:
    """Break a model's name before its bracket, to head a column."""
    return name.replace(" (", "\n(")


def _chunk_tag(fig: Figure, x: float, y0: float, y1: float, text: str) -> None:
    """Name a chunk beside its panels, with a rule over their height."""
    height = fig.get_figheight()
    fig.add_artist(
        Line2D(
            [(x + 0.11) / WIDTH_IN] * 2,
            [y0 / height, y1 / height],
            color=INK["axis"],
            lw=0.8,
            transform=fig.transFigure,
        )
    )
    fig.text(
        x / WIDTH_IN,
        (y0 + y1) / 2 / height,
        text,
        rotation=90,
        ha="center",
        va="center",
        fontsize=_TEXT,
        color=INK["ink"],
        gid="chunk",
    )


def _coverage_bars(
    ax: Axes, summary: pd.DataFrame, order: Sequence[str], study: str
) -> None:
    """Each model's coverage: the wide interval pale, the narrow solid."""
    widths = sorted(STUDY_COVERAGE[study])
    t = summary.set_index("model").reindex(list(order))
    for i, m in enumerate(order):
        colour = _colour(m, order)
        for w, share, height in zip(
            widths[::-1], (0.3, 1.0), (0.62, 0.34), strict=True
        ):
            col = coverage_column(w)
            if col in t and pd.notna(t[col].iloc[i]):
                ax.barh(
                    i,
                    t[col].iloc[i],
                    height=height,
                    color=_tint(colour, share),
                    zorder=2 + share,
                )
    for w in widths:
        ax.axvline(w, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=4)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(FixedLocator([0, *widths]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def _marks(model: str, order: Sequence[str], shown: bool) -> dict:
    """Return a model's colour and marker: its dash sets the marker.

    Solid models are filled circles, dashed hollow circles and dotted
    hollow squares (`paperfigs.style.point_style`), so models that share
    a colour are told apart.
    """
    style = point_style(model, order)
    return style if shown else {"color": style["color"]}


def _score_row(
    axes: Mapping[str, Axes],
    scores: pd.DataFrame,
    order: Sequence[str],
    study: str,
) -> None:
    """Draw one chunk's comparison panels."""
    rel = _relative(scores, "ratio")
    parts = [f"rel_{p}" for p in WIS_PART_STACK]
    _stack(axes["rel"], rel, order, "value", parts, at=1.0)
    _coverage_bars(axes["coverage"], summarise_scores(scores), order, study)
    for key in ("rel", "coverage"):
        ax = axes[key]
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.yaxis.set_major_locator(NullLocator())
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.tick_params(labelsize=_TEXT, width=0.5, length=2.5, pad=2)
    hz, _ = _horizons(scores, study)
    by_h = _relative(scores.assign(hz=hz), "ratio", ["hz"])
    ax = axes["horizon"]
    seen: list[float] = []
    for m in order:
        one = by_h.loc[by_h["model"] == m].sort_values("hz")
        ax.plot(
            one["hz"],
            one["value"],
            lw=1.1,
            ms=2.6,
            mew=0.8,
            zorder=3 if m != REFERENCE else 2,
            gid=f"line:{m}",
            **_marks(m, order, len(one) <= 9),
            ls=_DASHES[model_style(m, order)[1]],
        )
        seen += list(one["value"])
    _frame(ax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    by_l = _relative(_levels(scores, study), "ratio", ["level"])
    cats = [lv for lv in _LEVEL_ORDER if lv in set(by_l["level"])]
    ax = axes["level"]
    n = len(order)
    for k, m in enumerate(order):
        one = by_l.loc[by_l["model"] == m].set_index("level")["value"]
        one = one.reindex(cats)
        x = np.arange(len(cats)) + (k - (n - 1) / 2) * 0.6 / max(n, 1)
        ax.plot(
            x,
            one.to_numpy(dtype=float),
            ls="none",
            ms=3.2,
            mew=0.8,
            zorder=3,
            gid=f"dots:{m}",
            **_marks(m, order, True),
        )
        seen += list(one.dropna())
    # The two panels share one relative scale, labelled on the first.
    _ratio_y(axes["horizon"], seen)
    _ratio_y(ax, seen)
    _frame(ax)
    ax.tick_params(axis="y", labelleft=False)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.xaxis.set_major_locator(FixedLocator(list(range(len(cats)))))
    ax.set_xticklabels([c.capitalize().replace(" ", "\n", 1) for c in cats])
    ax.tick_params(axis="x", length=0)


def _legend_below(fig: Figure, handles: Sequence, ncol: int) -> None:
    """Draw the figure's one legend, of line and fill styles, at its foot."""
    fig.legend(
        handles=list(handles),
        loc="lower center",
        ncol=ncol,
        fontsize=_TEXT,
        handlelength=1.6,
        handleheight=0.8,
        columnspacing=1.3,
        labelspacing=0.3,
        borderaxespad=0.25,
    )


def ours_results(
    scores: pd.DataFrame,
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    shown: Mapping[str, Sequence[Shown]],
    *,
    study: str,
    models: Sequence[str] = OURS,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
) -> Figure:
    """Plot our models' forecasts against the truth over their scores.

    The top block has a column per model and, for each chunk, a row per
    series of `shown`: the model's median, its central intervals of the
    study's coverage widths and, for a sample forecast, a few
    trajectories at each of the series' dates (dotted lines), with the
    truth (black) and the data as of each date (grey). The panels of a
    row share a y axis. A synthetic row is one simulation at one
    cut-off, from eight weeks before it, in weeks from the cut-off. The
    bottom block has a row of panels per chunk, one bar or line per
    model in the columns' order and colours:
    WIS relative to the random walk nowcast stacked from its parts,
    coverage of the two intervals against their nominal levels, and
    relative WIS by horizon and by location level on log axes. A chunk
    with nothing to show keeps its panels, empty.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target.
    forecasts, observations : pandas.DataFrame
        The study's forecasts (quantiles or samples) and observations.
    truth : pandas.DataFrame
        `rolling_truth` output.
    shown : mapping
        Each chunk's series and dates (`pick_shown`).
    study : str
        A key of `paperfigs.rows.CHUNKS`.
    models : sequence of str
        The models, in column order; those without scores or forecasts
        are left out unless none has any.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk.
    held_out_run : bool
        Whether the run is the paper run.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    chunks = CHUNKS[study]
    sc = _chunked(
        scores.loc[scores["model"].isin([REFERENCE, *models])],
        study,
        split,
        held_out_run,
    )
    parts = {c: sc.loc[sc["chunk"] == c] for c in chunks}
    parts = {
        c: p if (p["model"] == REFERENCE).any() else p.iloc[:0]
        for c, p in parts.items()
    }
    have = set(sc["model"]) | set(forecasts["model"])
    order = [m for m in models if m in have] or list(models)
    widths = sorted(STUDY_COVERAGE[study])
    relative = study == "synthetic"
    rows_of = {c: list(shown.get(c, ())) for c in chunks}
    days = forecasts["target_date"] - forecasts["origin_date"]
    ahead = 0.0 if forecasts.empty else days.max().days / 7
    n_rows = sum(len(r) for r in rows_of.values())
    # Layout, in inches from the top. An empty chunk is one short row.
    left, right, tag = 0.74, 0.08, 0.13
    gap_x = 0.09
    col_w = (WIDTH_IN - left - right - (len(order) - 1) * gap_x) / len(order)
    head, label_h, blank_h = 0.44, 0.24, 0.4
    # Simulations have their own dates, so their rows share an x axis in
    # weeks from each row's cut-off, which is labelled.
    ticks_h = 0.4 if relative else 0.24
    block_gap, score_top, score_gap, foot = 0.12, 0.5, 0.46, 0.14
    score_of = {c: blank_h if parts[c].empty else 1.0 for c in chunks}
    fixed = (
        head
        + sum(
            len(r) * label_h + ticks_h if r else label_h + blank_h
            for r in rows_of.values()
        )
        + block_gap
        + score_top
        + sum(score_of.values())
        + score_gap * len(chunks)
        + foot
    )
    panel_h = min(1.1, (HEIGHT_IN - 0.02 - fixed) / max(n_rows, 1))
    height = fixed + n_rows * panel_h
    fig = plt.figure(figsize=(WIDTH_IN, height))

    def axes_at(x: float, top: float, w: float, h: float) -> Axes:
        return fig.add_axes(
            (
                x / WIDTH_IN,
                (height - top - h) / height,
                w / WIDTH_IN,
                h / height,
            )
        )

    def name_models(ax: Axes, model: str) -> None:
        ax.annotate(
            _wrap(model_label(model)),
            (0.5, 1),
            xycoords="axes fraction",
            xytext=(0, label_h * 72 + 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=_TEXT,
            color=_colour(model, order),
            linespacing=1.05,
            annotation_clip=False,
            gid="model",
        )

    y = head
    for c, chunk in enumerate(chunks):
        rows = rows_of[chunk]
        top_of = y + label_h
        for r, row in enumerate(rows or [None]):
            y += label_h
            h = panel_h if row is not None else blank_h
            tops: list[list[float]] = []
            drawn: list[Axes] = []
            for j, model in enumerate(order):
                ax = axes_at(left + j * (col_w + gap_x), y, col_w, h)
                ax.set_gid(f"forecast:{chunk}:{r}:{model}")
                if c == 0 and r == 0:
                    name_models(ax, model)
                if row is None:
                    _blank(ax)
                    continue
                fc = _of_series(forecasts, row.location, row.stratum)
                fc = fc.loc[fc["origin_date"].isin(row.origins)]
                tr = _of_series(truth, row.location, row.stratum)
                obs = _of_series(observations, row.location, row.stratum)
                ref = max(row.origins)

                def x_of(dates: pd.Series, ref: pd.Timestamp = ref):
                    if relative:
                        return ((dates - ref).dt.days / 7).to_numpy()
                    return dates.to_numpy()

                tops.append(
                    _fans(
                        ax,
                        fc,
                        tr,
                        obs,
                        model,
                        row.origins,
                        widths,
                        _colour(model, order),
                        x_of,
                        _BACK if relative else None,
                    )
                )
                _frame(ax)
                _count_axis(ax)
                ax.margins(x=0.02)
                if relative:
                    ax.set_xlim(-_BACK.days / 7 - 0.3, ahead + 0.3)
                    ax.xaxis.set_major_locator(MultipleLocator(2))
                    ax.xaxis.set_major_formatter(
                        FuncFormatter(
                            lambda v, _: f"{v:g}".replace("-", _MINUS)
                        )
                    )
                else:
                    locator = mdates.AutoDateLocator(minticks=2, maxticks=3)
                    ax.xaxis.set_major_locator(locator)
                    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
                if j:
                    ax.tick_params(axis="y", labelleft=False)
                if r < len(rows) - 1:
                    ax.tick_params(axis="x", labelbottom=False)
                drawn.append(ax)
            if drawn:
                assert row is not None
                core = max(t[0] for t in tops)
                top = min(max(t[1] for t in tops), _CLIP * core) * 1.08
                for ax in drawn:
                    ax.set_ylim(0, top)
                drawn[0].annotate(
                    row.label,
                    (0, 1),
                    xycoords="axes fraction",
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=_TEXT,
                    color=INK["text"],
                    annotation_clip=False,
                    gid="series",
                )
                if relative and r == len(rows) - 1:
                    drawn[len(drawn) // 2].set_xlabel(
                        "Weeks from the cut-off",
                        fontsize=_TEXT,
                        labelpad=1,
                    )
            y += h
        _chunk_tag(fig, tag, height - y, height - top_of, chunk.capitalize())
        y += (ticks_h if rows else 0.0) + (block_gap if c == 0 else 0.0)
    fig.text(
        0.02 / WIDTH_IN,
        (height - 0.06) / height,
        "A",
        fontsize=_LETTER,
        fontweight="bold",
        color=INK["ink"],
        va="top",
        ha="left",
    )
    # The comparison: a row of panels per chunk.
    y += score_top
    name = "WIS"
    scored = [p for p in parts.values() if not p.empty]
    if scored:
        name = metric_of(scored[0]).upper()
    shares = {"rel": 1.45, "coverage": 1.05, "horizon": 1.5, "level": 1.65}
    gaps = {"rel": 0.14, "coverage": 0.5, "horizon": 0.14, "level": 0.0}
    room = WIDTH_IN - left - right - sum(gaps.values())
    unit = room / sum(shares.values())
    labels = {
        "rel": f"Relative {name}",
        "coverage": "Coverage",
        "horizon": f"Relative {name} by horizon",
        "level": f"Relative {name} by level",
    }
    for c, chunk in enumerate(chunks):
        x = left
        row_axes: dict[str, Axes] = {}
        for k, key in enumerate(SCORE_PANELS):
            ax = axes_at(x, y, shares[key] * unit, score_of[chunk])
            ax.set_gid(f"score:{chunk}:{key}")
            row_axes[key] = ax
            x += shares[key] * unit + gaps[key]
            if c == 0:
                _letter(ax, "BCDE"[k], labels[key])
        if parts[chunk].empty:
            for ax in row_axes.values():
                _blank(ax)
        else:
            _score_row(row_axes, parts[chunk], order, study)
            unit_name = _horizons(parts[chunk], study)[1]
            row_axes["horizon"].set_xlabel(
                f"Horizon ({unit_name})", fontsize=_TEXT, labelpad=1
            )
        _chunk_tag(
            fig,
            tag,
            height - y - score_of[chunk],
            height - y,
            chunk.capitalize(),
        )
        y += score_of[chunk] + score_gap
    wide, narrow = widths[-1], widths[0]
    grey = INK["text"]
    handles = [
        Line2D([], [], color=_TRUTH, lw=0.9, marker="o", ms=1.8, label="Truth"),
        Line2D([], [], color=_DATA, lw=0.8, label="Data at the forecast date"),
        Patch(fc=_tint(grey, 0.75), ec="none", label=f"{narrow:.0%} interval"),
        Patch(fc=_tint(grey, 0.3), ec="none", label=f"{wide:.0%} interval"),
        *[
            Patch(**_part_style(grey, p), label=p.capitalize())
            for p in WIS_PART_STACK
        ],
    ]
    if any(ln.get_gid() == "latest" for ax in fig.axes for ln in ax.lines):
        handles.insert(1, Line2D([], [], **_LATEST, label="Latest data"))
    _legend_below(fig, handles, ncol=4)
    return fig


# --------------------------------------------------------------------------
# Against the hub


def _hub_colours(order: Sequence[str], drawn: Sequence[str]) -> dict[str, str]:
    """Return each row's colour: its own, or one of `_DRAWN` if drawn.

    A drawn model without a colour of its own (a hub's model under its
    hub id) takes a spare one, so its forecasts can be told apart.
    """
    out = {m: _colour(m, order) for m in order}
    spare = (c for c in _DRAWN if c not in set(out.values()))
    for m in drawn:
        if out.get(m, NEUTRAL) == NEUTRAL:
            out[m] = next(spare)
    return out


def _dodged(
    ax: Axes,
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    models: Sequence[str],
    colours: Mapping[str, str],
    widths: Sequence[float],
    step: float,
    observations: pd.DataFrame | None = None,
) -> None:
    """Draw each model's forecast of each date as dodged nested intervals."""
    n = len(models)
    dates = np.sort(forecasts["target_date"].unique())
    for k, model in enumerate(models):
        q = _bands(forecasts.loc[forecasts["model"] == model], widths)
        if q.empty:
            continue
        shift = pd.Timedelta(days=(k - (n - 1) / 2) * step * 0.2)
        x = (pd.Series(q.index) + shift).to_numpy()
        colour = colours[model]
        sizes = np.linspace(1.0, 2.6, len(widths))
        for w, lw in zip(sorted(widths, reverse=True), sizes, strict=True):
            lo, hi = q[f"lo_{w:g}"], q[f"hi_{w:g}"]
            ax.vlines(
                x,
                lo,
                hi,
                color=colour if lw > 1.0 else _tint(colour, 0.55),
                lw=lw,
                zorder=3,
                gid=f"interval:{model}:{w:g}",
            )
        ax.plot(
            x,
            q["median"],
            ls="none",
            marker="o",
            ms=2.8,
            mfc="white",
            mec=colour,
            mew=0.9,
            zorder=4,
            gid=f"median:{model}",
        )
    if len(dates):
        tr = truth.loc[truth["target_date"].between(dates[0], dates[-1])]
        tr = tr.dropna(subset=["truth"]).sort_values("target_date")
        ax.plot(
            tr["target_date"],
            tr["truth"],
            color=_TRUTH,
            lw=0.9,
            marker="s",
            ms=2.4,
            zorder=5,
            gid="truth",
        )
        if observations is not None and len(observations):
            late = _latest(observations, tr, dates[0], dates[-1])
            if len(late):
                ax.plot(late["target_date"], late["value"], **_LATEST)


def _drop_bare_ticks(fig: Figure) -> None:
    """Remove x ticks whose labels `_clear_ticks` hid."""
    for ax in fig.axes:
        ticks = ax.xaxis.get_major_ticks()
        kept = [t.get_loc() for t in ticks if t.label1.get_visible()]
        if 0 < len(kept) < len(ticks):
            ax.xaxis.set_major_locator(FixedLocator(kept))
            # Ticks are reused by position, with their labels' state.
            for t in ticks:
                t.label1.set_visible(True)


def _hub_parts(
    scores: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None,
    held_out_run: bool,
    method: str,
) -> dict[str, pd.DataFrame]:
    """Return each chunk's compared rows, empty without the reference."""
    sc = _chunked(hub_rows(scores), study, split, held_out_run)
    out = {}
    for chunk in CHUNKS[study]:
        p = sc.loc[sc["chunk"] == chunk]
        if not (p["model"] == REFERENCE).any():
            p = p.iloc[:0]
        elif method == "common":
            # As the German hub: at each level, the forecasts every model
            # forecasting that level made.
            levels = _levels(p, study)["level"]
            p = pd.concat(
                [common_rows(g)[0] for _, g in p.groupby(levels, sort=False)],
                ignore_index=True,
            )
        out[chunk] = p
    return out


def hub_results(
    scores: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    truth: pd.DataFrame | None = None,
    *,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    method: str | None = None,
    places: Sequence[tuple[str, str, str]] = (),
    drawn: Sequence[str] = (),
    horizon: int | None = None,
    rounds: Mapping[str, pd.Timestamp] | None = None,
    observations: pd.DataFrame | None = None,
) -> Figure:
    """Plot every hub model with ours, scored as the study's hub did.

    One row per model (`paperfigs.rows.hub_models`), named once at the
    left and ranked by the relative score over both chunks. Each chunk is
    a marker on the row, the first filled and the second open: the score
    relative to the random walk nowcast overall and at each location
    level on log axes, and coverage of the study's two intervals. At the
    right, the relative score by horizon for each chunk, the hub's models
    grey and ours and the `drawn` models in their colours. By `method`
    (default `HUB_METHODS[study]`): `common` scores every panel on the
    forecasts every model made, as ratios of mean scores; `pairwise` uses
    pairwise relative skill on shared forecasts.

    With `forecasts`, `truth` and `places`, a top row draws the `drawn`
    models' forecasts against the truth, one panel per place and chunk:
    nested central intervals and medians, dodged by model, in the colours
    of the models' row names. They are each chunk's forecasts of one round
    (`rounds`), else every round's forecast at `horizon`. Dates without
    truth yet show the latest release of `observations`, hollow.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target, with the
        hub's models, by WIS or by the fair CRPS.
    forecasts, truth : pandas.DataFrame, optional
        The study's forecasts and `rolling_truth` output, for the top
        row.
    study : str
        The study, for its chunks, coverage levels and horizons.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk.
    held_out_run : bool
        Whether the run is the paper run.
    method : str, optional
        `common` or `pairwise`.
    places : sequence of tuple
        `(location, stratum, label)` of each forecast panel.
    drawn : sequence of str
        The models drawn in the forecast panels.
    horizon : int, optional
        The horizon drawn. Defaults to the first at or after zero.
    rounds : mapping, optional
        Each chunk's origin date whose forecasts are drawn, at every
        horizon, in place of one horizon of every round.
    observations : pandas.DataFrame, optional
        The study's observations, for dates without truth yet.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    method = method or HUB_METHODS[study]
    if method not in ("common", "pairwise"):
        raise ValueError(f"Unknown hub scoring method {method}.")
    how = "pairwise" if method == "pairwise" else "ratio"
    chunks = CHUNKS[study]
    parts = _hub_parts(scores, study, split, held_out_run, method)
    scored = [p for p in parts.values() if not p.empty]
    if scored:
        pooled = pd.concat(scored, ignore_index=True)
        models = hub_models(list(pooled["model"].unique()))
        rank = _relative(pooled, how).set_index("model")["value"]
        order = row_order(rank, models)
        name = metric_of(pooled).upper()
    else:
        order, name = list(HUB_OURS)[::-1], "WIS"
    # Only models with a row are drawn, so each is named by its row.
    drawn = [m for m in drawn if m in order]
    marked = [m for m in dict.fromkeys([*HUB_OURS, *drawn]) if m in order]
    colours = _hub_colours(order, marked)
    widths = sorted(STUDY_COVERAGE[study])
    with_levels = [_levels(p, study) for p in scored]
    cats = [
        lv
        for lv in _LEVEL_ORDER
        if any(lv in set(p["level"]) for p in with_levels)
    ]
    cats = cats if len(cats) > 1 else []
    strip = (
        forecasts is not None
        and truth is not None
        and bool(places)
        and bool(drawn)
    )
    # Layout, in inches.
    n = max(len(order), 1)
    names = [model_label(m) for m in order]
    name_in = max(
        [
            _text_in(s, _TEXT, "bold" if m in marked else "normal")
            for s, m in zip(names, order, strict=True)
        ]
        or [0.5]
    )
    left = 0.06 + name_in + 0.1
    right, gap = 0.2, 0.13
    hz_w, hz_gap = 1.5, 0.52
    row_in = min(0.3, max(0.2, 3.4 / n))
    body = max(n * row_in, 1.9)
    strip_h = 1.45 if strip else 0.0
    top = 0.5 + (strip_h + 0.9 if strip else 0.0)
    bottom = 0.42 + 0.34
    height = top + body + bottom
    fig = plt.figure(figsize=(WIDTH_IN, height))
    shares = [1.5, *[1.0] * len(cats), 1.0, 1.0]
    room = WIDTH_IN - left - right - hz_w - hz_gap - gap * (len(shares) - 1)
    unit = room / sum(shares)

    def axes_at(x: float, top_in: float, w: float, h: float) -> Axes:
        return fig.add_axes(
            (
                x / WIDTH_IN,
                (height - top_in - h) / height,
                w / WIDTH_IN,
                h / height,
            )
        )

    letters = iter("ABCDEFGH")
    if strip:
        assert forecasts is not None
        assert truth is not None
        fc = _chunked(
            forecasts.loc[forecasts["model"].isin(drawn)],
            study,
            split,
            held_out_run,
        )
        if rounds is not None:
            at_round = fc["chunk"].map(dict(rounds))
            fc = fc.loc[fc["origin_date"] == at_round]
        else:
            hs = sorted(fc["horizon"].unique())
            at = (
                horizon
                if horizon is not None
                else min([h for h in hs if h >= 0] or hs or [0])
            )
            fc = fc.loc[fc["horizon"] == at]
        dates = {
            c: np.sort(fc.loc[fc["chunk"] == c, "target_date"].unique())
            for c in chunks
        }
        step = 7.0
        every = np.sort(fc["target_date"].unique())
        if len(every) > 1:
            step = float(np.diff(every).min() / np.timedelta64(1, "D"))
        most = max(len(d) for d in dates.values())
        weights = [len(dates[c]) or max(0.25 * most, 1.0) for c in chunks]
        p_gap, c_gap = 0.5, 0.07
        p_left = 0.5
        p_room = WIDTH_IN - p_left - right - (len(places) - 1) * p_gap
        p_w = p_room / len(places)
        for i, (location, stratum, label) in enumerate(places):
            x = p_left + i * (p_w + p_gap)
            one = _of_series(fc, location, stratum)
            tr = _of_series(truth, location, stratum)
            pair: list[Axes] = []
            high = [1.0]
            for c, chunk in enumerate(chunks):
                w = (p_w - c_gap) * weights[c] / sum(weights)
                ax = axes_at(x, 0.5, w, strip_h)
                x += w + c_gap
                ax.set_gid(f"forecast:{i}:{chunk}")
                rows = one.loc[one["chunk"] == chunk]
                if c == 0:
                    _letter(ax, next(letters), label)
                if i == 0:
                    ax.annotate(
                        chunk.capitalize(),
                        (0.5, 0),
                        xycoords="axes fraction",
                        xytext=(0, -24),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=_TEXT,
                        color=INK["ink"],
                        annotation_clip=False,
                        gid="chunk",
                    )
                if rows.empty:
                    _blank(ax)
                    continue
                obs = (
                    None
                    if observations is None
                    else _of_series(observations, location, stratum)
                )
                _dodged(
                    ax,
                    rows,
                    tr,
                    [m for m in drawn if m in set(rows["model"])],
                    colours,
                    widths,
                    step,
                    obs,
                )
                _frame(ax)
                _count_axis(ax)
                pad = pd.Timedelta(days=step * 0.6)
                ax.set_xlim(dates[chunk][0] - pad, dates[chunk][-1] + pad)
                locator = mdates.AutoDateLocator(minticks=2, maxticks=4)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
                if pair:
                    ax.tick_params(axis="y", labelleft=False)
                trv = tr.loc[tr["target_date"].isin(dates[chunk]), "truth"]
                core = float(np.nanmax([1.0, *trv.dropna()]))
                tops = [
                    float(v)
                    for m in drawn
                    for v in _bands(rows.loc[rows["model"] == m], widths)[
                        f"hi_{widths[-1]:g}"
                    ].dropna()
                ]
                high.append(min(max([core, *tops]), 3.0 * core))
                pair.append(ax)
            for ax in pair:
                ax.set_ylim(0, max(high) * 1.08)
    # The rows.
    x = left
    tables = [_relative(p, how).set_index("model")["value"] for p in scored]
    first: Axes | None = None

    def rows_axis(key: str, w: float, label: str) -> Axes:
        nonlocal x, first
        ax = axes_at(x, top, w, body)
        x += w + gap
        ax.set_gid("rows" if first is None else key)
        ax.grid(False)
        for i in range(n):
            ax.axhline(i, color=INK["grid"], lw=0.5, zorder=0, gid="grid")
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels(names if first is None else [])
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", labelsize=_TEXT, width=0.5, length=2.5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.set_xlabel(label, fontsize=_TEXT, labelpad=2)
        if first is None:
            for tick, m in zip(ax.get_yticklabels(), order, strict=True):
                tick.set_color(colours[m] if m in marked else INK["ink"])
                tick.set_fontsize(_TEXT)
                tick.set_fontweight("bold" if m in marked else "normal")
        first = first or ax
        return ax

    def recolour(ax: Axes) -> None:
        # `_dots` colours by the models' own styles: use the rows' colours.
        for line in ax.lines:
            ys = np.atleast_1d(line.get_ydata())
            if line.get_gid() in ("reference", "grid") or not len(ys):
                continue
            m = order[int(np.clip(round(float(np.mean(ys))), 0, n - 1))]
            colour = colours[m]
            line.set_color(colour)
            if line.get_marker() == "o":
                filled = mpl.colors.same_color(
                    line.get_markerfacecolor(), line.get_markeredgecolor()
                )
                line.set_markeredgecolor(colour)
                line.set_markerfacecolor(colour if filled else "white")

    present = [c for c in chunks if not parts[c].empty]

    def dots(ax: Axes, values: Sequence[pd.Series], **kw) -> None:
        # Keep each chunk's marker: filled for the first, open the second.
        full = []
        for c in chunks:
            if c in present:
                full.append(values[present.index(c)])
            else:
                full.append(pd.Series(dtype=float))
        _dots(ax, full, order, **kw)
        recolour(ax)

    ax = rows_axis("rel", shares[0] * unit, "Overall")
    _letter(ax, next(letters), f"Relative {name}", dy=17)
    if order:
        dots(ax, tables, at=1.0, log=True)
    ratio_axes = [ax]
    for lv in cats:
        ax = rows_axis(f"level:{lv}", unit, lv.capitalize())
        ratio_axes.append(ax)
        values = [
            _relative(p.loc[p["level"] == lv], how).set_index("model")["value"]
            if (p.loc[p["level"] == lv, "model"] == REFERENCE).any()
            else pd.Series(dtype=float)
            for p in with_levels
        ]
        dots(ax, values, at=1.0, log=True)
    if scored:
        # One log scale for the overall and level panels, on round ratios.
        limits = [a.get_xlim() for a in ratio_axes if a.get_xscale() == "log"]
        low = min(lo for lo, _ in limits)
        high = max(hi for _, hi in limits)
        # Reach the next round ratio where it is close, so it is a tick.
        low = min([low, *[0.93 * t for t in _RATIOS if low / 1.6 < t < low]])
        high = max(
            [high, *[1.07 * t for t in _RATIOS if high < t < high * 1.6]]
        )
        for a in ratio_axes:
            a.set_xscale("log")
            a.set_xlim(low, high)
            a.xaxis.set_major_locator(
                FixedLocator([t for t in _RATIOS if low <= t <= high])
            )
            a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            a.xaxis.set_minor_locator(NullLocator())
    summaries = [summarise_scores(p).set_index("model") for p in scored]
    for k, w in enumerate(widths[:: len(widths) - 1 or 1][:2]):
        col = coverage_column(w)
        ax = rows_axis(col, unit, f"{w:.0%}")
        if k == 0:
            _letter(ax, next(letters), "Coverage", dy=17)
        dots(
            ax,
            [s[col] if col in s else pd.Series(dtype=float) for s in summaries],
            at=w,
            within=(0.0, 1.0),
        )
        # The whole scale, with the nominal level its one inner tick.
        ax.set_xlim(-0.04, 1.04)
        ax.xaxis.set_major_locator(FixedLocator([0.0, w]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # The relative score by horizon, a panel per chunk.
    hz_x = WIDTH_IN - right - hz_w
    hz_gap_y = 0.3
    # An empty chunk's panel is a third of the height of one with scores.
    hz_share = [0.33 if parts[c].empty else 1.0 for c in chunks]
    hz_unit = (body - hz_gap_y * (len(chunks) - 1)) / sum(hz_share)
    unit_name = "weeks" if study == "ebola" else "days"
    hz_top = top
    for c, chunk in enumerate(chunks):
        hz_h = hz_share[c] * hz_unit
        ax = axes_at(hz_x, hz_top, hz_w, hz_h)
        hz_top += hz_h + hz_gap_y
        ax.set_gid(f"horizon:{chunk}")
        if c == 0:
            _letter(ax, next(letters), f"Relative {name} by horizon", dy=17)
        ax.annotate(
            chunk.capitalize(),
            (1, 0.5),
            xycoords="axes fraction",
            xytext=(4, 0),
            textcoords="offset points",
            rotation=90,
            ha="left",
            va="center",
            fontsize=_TEXT,
            color=INK["ink"],
            annotation_clip=False,
            gid="chunk",
        )
        p = parts[chunk]
        if p.empty:
            _blank(ax)
            continue
        hz, unit_name = _horizons(p, study)
        by_h = _relative(p.assign(hz=hz), how, ["hz"])
        seen: list[float] = []
        for m in order[::-1]:
            one = by_h.loc[by_h["model"] == m].sort_values("hz")
            strong = m in marked
            ax.plot(
                one["hz"],
                one["value"],
                color=colours[m] if strong else _tint(NEUTRAL, 0.55),
                lw=1.2 if strong else 0.7,
                marker="o" if len(one) <= 9 else None,
                ms=2.6 if strong else 1.8,
                zorder=3 if strong else 2,
                gid=f"line:{m}",
            )
            seen += list(one["value"])
        _ratio_y(ax, seen)
        _frame(ax)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        last = [k for k in chunks if not parts[k].empty][-1]
        if chunk == last:
            ax.set_xlabel(f"Horizon ({unit_name})", fontsize=_TEXT, labelpad=1)
    _clear_ticks(fig)
    _drop_bare_ticks(fig)
    grey = INK["text"]
    handles: list = [
        Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=4.2,
            mec=grey,
            mfc=grey if k == 0 else "white",
            label=chunk.capitalize(),
        )
        for k, chunk in enumerate(chunks)
        if chunk in present
    ]
    if strip:
        handles += [
            Line2D(
                [], [], color=_TRUTH, lw=0.9, marker="s", ms=2.4, label="Truth"
            ),
            Line2D(
                [], [], color=grey, lw=2.6, label=f"{widths[0]:.0%} interval"
            ),
            Line2D(
                [],
                [],
                color=_tint(grey, 0.55),
                lw=1.0,
                label=f"{widths[-1]:.0%} interval",
            ),
        ]
        if any(ln.get_gid() == "latest" for ax in fig.axes for ln in ax.lines):
            after = [h.get_label() for h in handles].index("Truth") + 1
            handles.insert(
                after, Line2D([], [], **_LATEST, label="Latest data")
            )
    if handles:
        _legend_below(fig, handles, ncol=len(handles))
    return fig
