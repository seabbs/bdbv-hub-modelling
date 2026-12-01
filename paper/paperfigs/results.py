"""Main results figures: forecasts against the truth over the scores.

Two figures, each showing both of a study's chunks
(`paperfigs.rows.CHUNKS`: validation and test simulations, the German
development and test periods, the Ebola development and test rounds). A
chunk without forecasts or scores keeps its panels, empty and grey, so a
development build shows where the held-out part will go.

Both start with the same forecast panels (`_forecast_block`): one row
per series of `pick_shown` and one column per chunk, every model
overlaid on the one time series at several forecast dates, as its
median and light central intervals, against the truth and the data as
of each date. Models are told apart by colour and dash.

Both split their scores into `PARTS`: every horizon, the nowcast
horizons and the forecast horizons (`horizon_part`). A part the study
does not target, or has no truth for yet, keeps its place, grey.

Below the forecasts, both give a group of rows per chunk, one named row
per model (`_row_groups`): the score as a bar by part, a number beside
it, and coverage as interval bars.

- `ours_results`: our models, keyed once in the figure's legend. The
  bars are the WIS relative to the random walk nowcast, stacked from its
  parts. Under the rows, relative WIS by horizon, a panel per chunk.
- `hub_results`: the hub's models with ours, the forecast panels showing
  the models in `drawn` (the hub's ensemble and ours), scored as the
  study's hub did (`paperfigs.rows.HUB_METHODS`): mean WIS stacked from
  its parts with the relative WIS written beside it, or pairwise
  relative skill. Where the hub targets one part of the horizons
  (`_HUB_TARGETS`), that part alone is scored, in one column. A model of
  ours without scores in a chunk the hub's models have scores for is
  held out there: its row is grey.

Nothing is written inside a figure but panel letters, short panel and
axis labels and the chunk names.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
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

from paperfigs.plots import STUDY_HORIZON_BIN, _part_style, _tint
from paperfigs.rows import (
    _LEVEL_ORDER,
    _MINUS,
    CHUNKS,
    HUB_METHODS,
    HUB_OURS,
    OURS,
    REFERENCE,
    _colour,
    _horizons,
    _is_ours,
    _level,
    _levels,
    _relative,
    _text_in,
    hub_models,
    hub_rows,
    label_chunks,
    row_order,
)
from paperfigs.scores import (
    STUDY_COVERAGE,
    WIS_PARTS,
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
    "PARTS",
    "Shown",
    "horizon_part",
    "hub_results",
    "ours_results",
    "pick_shown",
    "shared_origins",
]

HEIGHT_IN: Final = 8.75
"""The tallest figure PLOS takes, in inches."""

PARTS: Final = ("overall", "nowcast", "forecast")
"""The parts of the horizons every score is given for."""

_FORECAST_FROM: Final[dict[str, int]] = {"ebola": 0}
"""The first forecast horizon of a study, 1 unless given here. Daily
horizons up to the nowcast date (0) are nowcasts, as the held-out loss
splits them (`paperpipe.validation.HORIZON_PARTS`). An Ebola round
closes before the week of its reference date ends, so that week (0) is
a forecast."""

_HUB_TARGETS: Final[dict[str, str]] = {"germany": "nowcast"}
"""The part of the horizons a study's hub targets, where not every part.
The German hub's models only nowcast (horizons of 0 to 28 days back), so
the figure against it scores those horizons alone, as one Overall
column, though our models also forecast past the nowcast date."""

_BANDED: Final[dict[str, tuple[str, ...]]] = {
    "ebola": ("foundation", REFERENCE),
}
"""The models whose intervals a study's forecast panels of our models
shade, where not every model's. Weekly Ebola rounds forecast many weeks,
so the rounds of a panel overlap: the other models are their medians."""

_TEXT: Final = TYPE["text"]
_LETTER: Final = TYPE["letter"]
_TRUTH: Final = "#111111"
_DATA: Final = "#9a9892"
_EMPTY: Final = "#f3f2ee"
"""Face of a panel whose chunk has nothing yet."""

_HELD: Final = "#e4e3dd"
"""Band over a row whose model is held out of a chunk."""

_DRAWN: Final = ("#eda100", "#6250d6", "#008300")
"""Colours of drawn models that have none of their own (a hub's ensemble
under its hub id)."""

_SHADES: Final = (0.1, 0.2)
"""Opacity of the wide and the narrow interval of an overlaid forecast,
light so that overlapping models stay readable."""

_CLIP: Final = 2.2
"""How far above the truth and the data a forecast panel's y axis may run
to hold the intervals."""

_OFF_SCALE: Final = 3.0
"""A bar more than this many times the median bar of its panel runs off
the scale, so one poor model does not flatten the others."""

_RATIOS: Final = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)
"""The ticks of every log axis of relative scores."""

_BACK: Final = pd.Timedelta(weeks=8)
"""How long before its first cut-off a synthetic forecast panel starts."""

_NARROW_PART: Final = 0.52
"""Width of the column of a part of the horizons without scores, in
inches."""

_NARROW: Final = 0.7
"""Width of an empty chunk's column of forecast panels, in inches."""


@dataclass(frozen=True)
class Shown:
    """One series of the forecast panels and the dates it is drawn at."""

    location: str
    stratum: str
    label: str
    origins: tuple[pd.Timestamp, ...]


def horizon_part(scores: pd.DataFrame, study: str) -> pd.Series:
    """Return each row's part of the horizons, `nowcast` or `forecast`.

    Parameters
    ----------
    scores : pandas.DataFrame
        Rows with a `horizon`, in the study's unit (days, or weeks for
        Ebola).
    study : str
        The study (`_FORECAST_FROM`).

    Returns
    -------
    pandas.Series
        The part of each row.
    """
    late = scores["horizon"].astype(int) >= _FORECAST_FROM.get(study, 1)
    return late.map({False: "nowcast", True: "forecast"})


def _by_part(scores: pd.DataFrame, study: str) -> dict[str, pd.DataFrame]:
    """Return the scores of each of `PARTS`."""
    part = horizon_part(scores, study)
    return {
        "overall": scores,
        "nowcast": scores.loc[part == "nowcast"],
        "forecast": scores.loc[part == "forecast"],
    }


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


def _spread(forecasts: pd.DataFrame, n: int) -> tuple[pd.Timestamp, ...]:
    """Return up to `n` origins for one panel.

    Origins whose forecasts do not overlap, evenly spread, where at least
    two are that far apart (`_spaced`). Else two whose forecasts overlap
    (weekly rounds forecasting many weeks): the latest of those the most
    models forecast, and the one furthest from it.
    """
    apart = _spaced(forecasts, n)
    made = forecasts.groupby("origin_date")["model"].nunique()
    if len(apart) >= min(2, n, len(made)):
        return apart
    best = made.index[made == made.max()].max()
    far = max(made.index, key=lambda o: (abs(o - best), o))
    return tuple(sorted({pd.Timestamp(best), pd.Timestamp(far)}))


def shared_origins(
    forecasts: pd.DataFrame, reference: str = REFERENCE
) -> pd.DataFrame:
    """Keep the forecasts from origins the models share, to pick dates from.

    The origins every model forecast from where there are at least two.
    Else those the reference forecast from (a model with a single round
    would leave one date), else every origin.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        The forecasts of the models to draw.
    reference : str
        The model whose origins are kept where the models share too few.

    Returns
    -------
    pandas.DataFrame
        The rows of `forecasts` from those origins.
    """
    by_model = forecasts.groupby("model", observed=True)["origin_date"].agg(set)
    if by_model.empty:
        return forecasts
    common = set.intersection(*by_model)
    if len(common) < 2:
        common = by_model.get(reference, set()) or common
    if not common:
        return forecasts
    return forecasts.loc[forecasts["origin_date"].isin(common)]


_ONE_OF: Final = {
    "places": "place",
    "age groups": "age group",
    "places by age": "place by age",
}
"""How a simulation's series below the national one is named in a row."""


def _pick_simulations(
    rows: pd.DataFrame,
    places: pd.DataFrame,
    seed: int,
    n_series: int,
    n_origins: int,
) -> list[Shown]:
    """Pick the synthetic rows: one simulation each, at several cut-offs.

    A simulation is drawn at its highest series (the national one first,
    then the largest of each lower level) that every model forecast at
    some cut-off, at the cut-offs the models share, far enough apart
    that their forecasts do not overlap. Those simulations come first,
    the ones drawn at their national series leading, in an order drawn
    with the seed, before a simulation some model did not forecast.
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
    for k in (int(k) for k in rng.permutation(len(names))):
        mine = series.loc[series["sim"] == names[k]]
        for row in mine.itertuples():
            by_origin = made.loc[row.location]
            shared = sorted(by_origin.index[by_origin == n_models])
            if shared:
                full.append((row, shared))
                break
        else:
            row = next(mine.itertuples())
            part.append((row, sorted(made.loc[row.location].index)))
    # Simulations drawn at their national series lead.
    full.sort(key=lambda sim: sim[0].rank)
    out = []
    for k, (row, origins) in enumerate([*full, *part][:n_series]):
        label = f"Simulation {k + 1}"
        if row.level in _ONE_OF:
            label += f" ({_ONE_OF[row.level]})"
        mine = rows.loc[
            (rows["location"] == row.location)
            & rows["origin_date"].isin(origins)
        ]
        out.append(
            Shown(
                str(row.location),
                str(row.stratum),
                label,
                _spaced(mine, n_origins),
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
    enough apart that their forecasts do not overlap where they can be
    (`_spread`). The synthetic study shows simulations drawn with `seed`,
    one per row at several cut-offs (`_pick_simulations`).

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
        The most series per chunk and dates per series.
    names : mapping, optional
        Display names of locations; the others keep their codes.

    Returns
    -------
    dict
        Each chunk's `Shown` series, empty for a chunk without forecasts.
    """
    fc = _chunked(forecasts, study, split, held_out_run)
    out: dict[str, list[Shown]] = {}
    places = fc[["location", "stratum"]].drop_duplicates()
    pairs = list(zip(places["location"], places["stratum"], strict=True))
    places = places.assign(
        level=[_level(study, str(loc), str(st)) for loc, st in pairs]
    )
    if study == "synthetic":
        for chunk in CHUNKS[study]:
            rows = fc.loc[fc["chunk"] == chunk]
            here = places.loc[places["location"].isin(rows["location"])]
            out[chunk] = (
                _pick_simulations(rows, here, seed, n_series, n_origins)
                if len(rows)
                else []
            )
        return out
    # One set of places for both chunks, so their rows line up.
    size = fc.groupby(["location", "stratum"], observed=True)["value"].mean()
    places = places.assign(
        size=[float(size.get(pair, 0.0)) for pair in pairs]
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
    for chunk in CHUNKS[study]:
        rows = fc.loc[fc["chunk"] == chunk]
        series = [
            (str(places.loc[i, "location"]), str(places.loc[i, "stratum"]))
            for i in chosen
        ]
        of = {pair: _of_series(rows, *pair) for pair in series}
        series = [pair for pair in series if len(of[pair])]
        if not series:
            out[chunk] = []
            continue
        dates = _spread(of[series[0]], n_origins)
        out[chunk] = [
            Shown(loc, st, _place_label(study, loc, st, names or {}), dates)
            for loc, st in series
        ]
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


def _overlay(
    ax: Axes,
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    observations: pd.DataFrame,
    models: Sequence[str],
    origins: Sequence[pd.Timestamp],
    widths: Sequence[float],
    styles: Mapping[str, tuple[str, str]],
    x_of: Callable,
    back: pd.Timedelta | None = None,
    banded: Sequence[str] | None = None,
) -> tuple[list[float], pd.Timestamp | None, pd.Timestamp | None]:
    """Draw every model's forecasts of one series at each origin.

    Each forecast is its median (a line in the model's colour and dash)
    and, for the models in `banded` (every model by default), its
    central intervals (light bands), over the truth and the data as of
    each origin, which run over the forecasts' dates or from `back`
    before the first origin. Returns the values the panel's y axis should
    hold (the truth and the data, and the forecasts' medians and upper
    bounds, capped) and the first and last date drawn.
    """
    core: list[float] = [1.0]
    edge: list[float] = []
    lo_date, hi_date = None, None
    # Lighter with more models, so that overlapping bands stay readable.
    light = min(1.0, 3 / max(len(models), 1))
    shades = dict(
        zip(
            sorted(widths, reverse=True),
            [light * a for a in _SHADES],
            strict=False,
        )
    )
    for origin in origins:
        one = forecasts.loc[forecasts["origin_date"] == origin]
        span = one["target_date"]
        if span.empty:
            continue
        first, last = span.min(), span.max()
        if back is not None:
            first = min(first, min(origins) - back)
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
        for model in models:
            q = _bands(one.loc[one["model"] == model], widths)
            if q.empty:
                continue
            colour, dash = styles[model]
            x = x_of(pd.Series(q.index))
            for w, alpha in shades.items():
                if banded is not None and model not in banded:
                    break
                lo, hi = q[f"lo_{w:g}"], q[f"hi_{w:g}"]
                if lo.notna().all() and hi.notna().all():
                    band = ax.fill_between(
                        x, lo, hi, color=colour, alpha=alpha, lw=0, zorder=2
                    )
                    band.set_gid(f"interval:{model}:{w:g}")
                    edge += list(hi)
            ax.plot(
                x,
                q["median"],
                color=colour,
                lw=1.1,
                ls=_DASHES[dash],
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
            lw=1.0,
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
    return [high, min(max([high, *edge]), _CLIP * high)], lo_date, hi_date


def _date_ticks(ax: Axes) -> None:
    """Label a date axis by day and month, the year under each first."""
    low, high = ax.get_xlim()
    locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
    every = locator.tick_values(mdates.num2date(low), mdates.num2date(high))
    ticks = [t for t in every if low <= t <= high]
    labels, year = [], None
    for t in ticks:
        date = mdates.num2date(t)
        text = f"{date:%-d %b}"
        if date.year != year:
            text += f"\n{date:%Y}"
            year = date.year
        labels.append(text)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(labels)


def _forecast_block(
    fig: Figure,
    axes_at: Callable[[float, float, float, float], Axes],
    top: float,
    shown: Mapping[str, Sequence[Shown]],
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    study: str,
    models: Sequence[str],
    styles: Mapping[str, tuple[str, str]],
    panel_h: float,
    left: float,
    right: float,
    banded: Sequence[str] | None = None,
) -> float:
    """Draw the forecast panels and return where they end, in inches.

    One row per series and one column per chunk, the chunk named above
    its column. A chunk with no series is a narrow grey column. The
    panels of a row share a y axis where they show the same series; a
    case study's column shares its dates, and a synthetic row runs in
    weeks from its first cut-off.
    """
    chunks = CHUNKS[study]
    widths = sorted(STUDY_COVERAGE[study])
    relative = study == "synthetic"
    rows_of = {c: list(shown.get(c, ())) for c in chunks}
    n_rows = max([len(r) for r in rows_of.values()] + [1])
    full = [c for c in chunks if rows_of[c]]
    days = forecasts["target_date"] - forecasts["origin_date"]
    ahead = 0.0 if forecasts.empty else days.max().days / 7
    same = len(full) == 2 and all(
        (a.location, a.stratum) == (b.location, b.stratum)
        for a, b in zip(*rows_of.values(), strict=False)
    )
    gap = 0.14 if same or len(full) < 2 else 0.52
    room = WIDTH_IN - left - right - gap * (len(chunks) - 1)
    if len(full) == 1:
        width = {c: room - _NARROW if rows_of[c] else _NARROW for c in chunks}
    else:
        width = dict.fromkeys(chunks, room / len(chunks))
    x0, x = {}, left
    for c in chunks:
        x0[c] = x
        x += width[c] + gap
    for r in range(n_rows):
        top += _LABEL_H
        tops: list[list[float]] = []
        drawn: dict[str, Axes] = {}
        for chunk in chunks:
            rows = rows_of[chunk]
            if rows and r >= len(rows):
                continue
            ax = axes_at(x0[chunk], top, width[chunk], panel_h)
            ax.set_gid(f"forecast:{chunk}:{r}")
            if r == 0:
                ax.annotate(
                    chunk.capitalize(),
                    (0.5, 1),
                    xycoords="axes fraction",
                    xytext=(0, _LABEL_H * 72 + 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=_TEXT,
                    color=INK["ink"],
                    annotation_clip=False,
                    gid="chunk",
                )
            if not rows:
                _blank(ax)
                continue
            row = rows[r]
            fc = _of_series(forecasts, row.location, row.stratum)
            fc = fc.loc[fc["origin_date"].isin(row.origins)]
            tr = _of_series(truth, row.location, row.stratum)
            obs = _of_series(observations, row.location, row.stratum)
            ref = min(row.origins)

            def x_of(dates: pd.Series, ref: pd.Timestamp = ref):
                if relative:
                    return ((dates - ref).dt.days / 7).to_numpy()
                return dates.to_numpy()

            high, _, _ = _overlay(
                ax,
                fc,
                tr,
                obs,
                models,
                row.origins,
                widths,
                styles,
                x_of,
                _BACK if relative else None,
                banded,
            )
            _frame(ax)
            _count_axis(ax)
            last = r == len(rows) - 1
            if relative:
                reach = (max(row.origins) - ref).days / 7 + ahead
                ax.set_xlim(-_BACK.days / 7 - 0.3, reach + 0.3)
                ax.xaxis.set_major_locator(
                    MultipleLocator(2 if reach < 22 else 4)
                )
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{v:g}".replace("-", _MINUS))
                )
                if last:
                    ax.set_xlabel(
                        "Weeks from the first cut-off",
                        fontsize=_TEXT,
                        labelpad=1,
                    )
            else:
                ax.margins(x=0.015)
                if not last:
                    ax.tick_params(axis="x", labelbottom=False)
            if not same or chunk == full[0]:
                ax.annotate(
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
            if same and chunk != full[0]:
                ax.tick_params(axis="y", labelleft=False)
            tops.append(high)
            drawn[chunk] = ax
        limits = [min(max(t), _CLIP * t[0]) * 1.08 for t in tops]
        for ax, limit in zip(drawn.values(), limits, strict=True):
            ax.set_ylim(0, max(limits) if same else limit)
        top += panel_h + (_TICKS_H if relative else 0.12)
    if not relative:
        # A case study's rows share their dates: line the columns up.
        for chunk in full:
            axes = [
                ax
                for ax in fig.axes
                if str(ax.get_gid()).startswith(f"forecast:{chunk}:")
            ]
            low = min(ax.get_xlim()[0] for ax in axes)
            high = max(ax.get_xlim()[1] for ax in axes)
            for ax in axes:
                ax.set_xlim(low, high)
                _date_ticks(ax)
    return top + (0.16 if relative else 0.3)


_LABEL_H: Final = 0.2
"""Room above a forecast panel for its series' name, in inches."""

_TICKS_H: Final = 0.3
"""Room below a forecast panel with its own x tick labels, in inches."""


def _legend_below(fig: Figure, handles: Sequence, ncol: int) -> None:
    """Draw the figure's one legend at its foot."""
    fig.legend(
        handles=list(handles),
        loc="lower center",
        ncol=ncol,
        fontsize=_TEXT,
        handlelength=1.8,
        handleheight=0.8,
        columnspacing=1.3,
        labelspacing=0.3,
        borderaxespad=0.25,
    )


def _legend_rows(n: int, ncol: int) -> float:
    """Return the height of a legend of `n` entries, in inches."""
    return 0.14 + 0.155 * int(np.ceil(n / ncol))


def _key(fig: Figure, widths: Sequence[float], stacked: bool) -> list:
    """Return the legend entries of what the panels draw, less the models."""
    wide, narrow = widths[-1], widths[0]
    grey = INK["text"]
    handles: list = [
        Line2D([], [], color=_TRUTH, lw=1.0, marker="o", ms=1.8, label="Truth"),
    ]
    lines = {ln.get_gid() for ax in fig.axes for ln in ax.lines}
    if "latest" in lines:
        handles.append(Line2D([], [], **_LATEST, label="Latest data"))
    if "data" in lines:
        handles.append(
            Line2D(
                [], [], color=_DATA, lw=0.8, label="Data at the forecast date"
            )
        )
    handles += [
        Patch(fc=_tint(grey, 0.75), ec="none", label=f"{narrow:.0%} interval"),
        Patch(fc=_tint(grey, 0.3), ec="none", label=f"{wide:.0%} interval"),
    ]
    if stacked:
        handles += [
            Patch(**_part_style(grey, p), label=p.capitalize())
            for p in WIS_PART_STACK
        ]
    return handles


def _figure(height: float) -> tuple[Figure, Callable]:
    """Return a figure and a function placing axes on it in inches."""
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

    return fig, axes_at


def _fit(
    fixed: float, sizes: Sequence[tuple[float, float, float]]
) -> list[float]:
    """Return the size of each kind of panel that fills the page.

    `sizes` are `(count, least, most)` of each kind, and the figure is
    `fixed` tall without them. The kinds grow together from their least
    towards their most while the page (`HEIGHT_IN`) has room, and shrink
    together below their least where it has not.
    """
    least = sum(n * lo for n, lo, _ in sizes)
    grow = sum(n * (hi - lo) for n, lo, hi in sizes)
    spare = HEIGHT_IN - 0.02 - fixed - least
    if spare < 0 and least:
        return [lo * (least + spare) / least for _, lo, _ in sizes]
    share = float(np.clip(spare / grow, 0.0, 1.0)) if grow else 0.0
    return [lo + share * (hi - lo) for _, lo, hi in sizes]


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


def _stacked(
    ax: Axes,
    y: float,
    total: float,
    parts: Sequence[float],
    colour: str,
    height: float = 0.74,
) -> None:
    """Draw one bar: stacked from its WIS parts where it has them."""
    if len(parts) and np.all(np.isfinite(parts)):
        left = 0.0
        for part, width in zip(WIS_PART_STACK, parts, strict=True):
            style = _part_style(colour, part) | {"linewidth": 0.5}
            ax.barh(y, width, left=left, height=height, zorder=2, **style)
            left += width
    else:
        ax.barh(y, total, height=height, color=colour, zorder=2)


def _cover(
    ax: Axes,
    y: float,
    row: pd.Series | None,
    widths: Sequence[float],
    colour: str,
) -> None:
    """Draw one model's coverage: the wide interval pale, the narrow solid."""
    if row is None:
        return
    for w, share, height in zip(
        sorted(widths, reverse=True), (0.3, 1.0), (0.74, 0.4), strict=False
    ):
        value = row.get(coverage_column(w), np.nan)
        if pd.notna(value):
            ax.barh(
                y,
                value,
                height=height,
                color=_tint(colour, share),
                zorder=2 + share,
            )


def _cover_axis(ax: Axes, widths: Sequence[float]) -> None:
    """Mark the nominal levels on a coverage axis from 0 to 1."""
    for w in widths:
        ax.axvline(w, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=4)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_locator(FixedLocator([0, *widths]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # Keep the last label clear of the next column's first.
    ax.get_xticklabels()[-1].set_horizontalalignment("right")


def _has_reference(scores: pd.DataFrame) -> bool:
    return bool((scores["model"] == REFERENCE).any())


def _horizon_panel(
    ax: Axes, scores: pd.DataFrame, order: Sequence[str], study: str
) -> None:
    """Draw one chunk's relative WIS by horizon, a line per model."""
    hz, unit = _horizons(scores, study)
    by_h = _relative(scores.assign(hz=hz), "ratio", ["hz"])
    seen: list[float] = []
    for m in order:
        one = by_h.loc[by_h["model"] == m].sort_values("hz")
        style = point_style(m, order) if len(one) <= 9 else {}
        ax.plot(
            one["hz"],
            one["value"],
            lw=1.1,
            ms=2.6,
            mew=0.8,
            zorder=3 if m != REFERENCE else 2,
            gid=f"line:{m}",
            **({"color": _colour(m, order)} | style),
            ls=_DASHES[model_style(m, order)[1]],
        )
        seen += list(one["value"])
    _ratio_y(ax, seen)
    _frame(ax)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}".replace("-", _MINUS))
    )
    ax.set_xlabel(f"Horizon ({unit})", fontsize=_TEXT, labelpad=1)
    parts = horizon_part(scores, study)
    if len(set(parts)) > 1:
        # Where the forecast horizons start: before the first forecast
        # horizon, or before the week it falls in.
        start = int(scores.loc[parts == "forecast", "horizon"].min())
        binned = STUDY_HORIZON_BIN.get(study)
        edge = start // binned - 0.5 if binned else start - 0.5
        ax.axvline(edge, color=INK["axis"], lw=0.6, zorder=1, gid="split")


_ROWS_HEAD: Final = 0.66
"""Room above the first group of rows for its letters and the parts'
names, in inches."""

_ROW_TICKS: Final = 0.24
"""Room below a group of rows for its tick labels, in inches."""

_ROWS_BLANK: Final = 0.4
"""Height of the strip of a chunk without scores, in inches."""

_ROWS_GAP: Final = 0.16
"""Room between the chunks' groups of rows, in inches."""


def _rows_fixed(chunks: Sequence[str], scored: Sequence[str]) -> float:
    """Return the height of `_row_groups` without its rows, in inches."""
    strips = sum(_ROW_TICKS if c in scored else _ROWS_BLANK for c in chunks)
    return _ROWS_HEAD + strips + _ROWS_GAP * len(chunks)


def _row_groups(
    fig: Figure,
    axes_at: Callable[[float, float, float, float], Axes],
    top: float,
    *,
    study: str,
    order: Sequence[str],
    colours: Mapping[str, str],
    marked: Sequence[str],
    bold: bool,
    by_part: Mapping[str, Mapping[str, pd.DataFrame]],
    tables: Mapping[tuple[str, str], pd.DataFrame | None],
    held: Mapping[str, Sequence[str]],
    parts: Sequence[str],
    heads: Mapping[str, str],
    at: float | None,
    letters: Sequence[str],
    pitch: float,
    right: float,
) -> float:
    """Draw a group of named rows per chunk and return where they end.

    One row per model of `order`, named at the left, those in `marked`
    in their colour (and `bold`). Columns: the score of each of `parts`
    as a bar (`tables`, `_score_bars`), then the coverage of the study's
    two intervals for each (`by_part`). A chunk not in `by_part` is a
    grey strip, a part without scores in any chunk a narrow grey
    column, and the row of a model in `held` a grey band.
    """
    chunks = CHUNKS[study]
    scored = [c for c in chunks if c in by_part]
    height = fig.get_figheight()
    n = max(len(order), 1)
    names = [model_label(m) for m in order]
    weight = "bold" if bold else "normal"
    name_in = max(
        [
            _text_in(s, _TEXT, weight if m in marked else "normal")
            for s, m in zip(names, order, strict=True)
        ]
        or [0.5]
    )
    left = 0.3 + name_in + 0.08
    gap, block_gap = 0.2, 0.3
    widths = sorted(STUDY_COVERAGE[study])
    live = [p for p in parts if any(len(by_part[c][p]) for c in scored)]
    columns = [(metric, p) for metric in ("score", "coverage") for p in parts]
    # A part without scores is a narrow column, wide enough for its name.
    narrow = [p for p in parts if live and p not in live]
    share = {
        (metric, p): 0.0 if p in narrow else 1.3 if metric == "score" else 1.0
        for metric, p in columns
    }
    room = (
        WIDTH_IN
        - left
        - right
        - gap * (len(columns) - 2)
        - block_gap
        - 2 * len(narrow) * _NARROW_PART
    )
    unit = room / sum(share.values())
    wide = {
        k: _NARROW_PART if k[1] in narrow else v * unit
        for k, v in share.items()
    }
    x_of: dict[tuple[str, str], float] = {}
    x = left
    for metric, p in columns:
        x_of[metric, p] = x
        x += wide[metric, p] + (block_gap if p == parts[-1] else gap)
    letter_of = dict(zip(("score", "coverage"), letters, strict=True))
    y = top + _ROWS_HEAD
    for c, chunk in enumerate(chunks):
        h = n * pitch if chunk in scored else _ROWS_BLANK
        for metric, p in columns:
            ax = axes_at(x_of[metric, p], y, wide[metric, p], h)
            first = (metric, p) == columns[0]
            ax.set_gid(f"{metric}:{chunk}:{p}")
            if c == 0:
                if p == parts[0]:
                    _letter(ax, letter_of[metric], heads[metric], dy=29)
                ax.annotate(
                    p.capitalize(),
                    (0, 1),
                    xycoords="axes fraction",
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    fontsize=_TEXT,
                    color=INK["text"],
                    annotation_clip=False,
                    gid="part",
                )
            if chunk not in scored or p not in live:
                _blank(ax)
                continue
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks(range(n))
            ax.set_yticklabels(names if first else [])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_linewidth(0.6)
            ax.tick_params(labelsize=_TEXT, width=0.5, length=2.5, pad=2)
            ax.tick_params(axis="y", length=0, pad=5)
            if first:
                ax.set_gid(f"rows:{chunk}")
                for tick, m in zip(ax.get_yticklabels(), order, strict=True):
                    out = m in held[chunk]
                    own = colours[m] if m in marked else INK["ink"]
                    tick.set_color(INK["muted"] if out else own)
                    tick.set_fontweight(weight if m in marked else "normal")
            for m in held[chunk]:
                i = list(order).index(m)
                ax.axhspan(
                    i - 0.5,
                    i + 0.5,
                    color=_HELD,
                    lw=0,
                    zorder=0,
                    gid=f"heldout:{m}",
                )
            table = tables[chunk, p]
            if metric == "score":
                if table is not None:
                    _score_bars(ax, table, order, colours, at=at)
                continue
            cover = summarise_scores(by_part[chunk][p]).set_index("model")
            for i, m in enumerate(order):
                if m in cover.index:
                    _cover(ax, i, cover.loc[m], widths, colours[m])
            _cover_axis(ax, widths)
        _chunk_tag(fig, 0.13, height - y - h, height - y, chunk.capitalize())
        y += h + (_ROW_TICKS if chunk in scored else 0.0) + _ROWS_GAP
    return y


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

    On top (A), a row per series of `shown` and a column per chunk, with
    every model overlaid on the one time series: at each of the series'
    dates (dotted lines), each model's median (a line in its colour and
    dash) and its central intervals of the study's coverage widths
    (light bands; for a study in `_BANDED`, of those models alone), with
    the truth (black) and the data as of each date (grey). A synthetic
    row is one simulation, in weeks from its first cut-off and from
    eight weeks before it. Below, a group of rows per chunk, one row per
    model named at the left in its colour: WIS relative to the random
    walk nowcast stacked from its parts, the value beside the bar (B),
    and coverage of the two intervals against their nominal levels (C),
    each over every horizon, the nowcast horizons and the forecast
    horizons (`horizon_part`). Under them, relative WIS by horizon on a
    log axis, a panel per chunk (D), a line marking where the forecast
    horizons start. A chunk with nothing to show keeps its panels,
    empty, and a part of the horizons without scores is a grey column.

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
        The models, in legend order; those without scores or forecasts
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
        c: p if _has_reference(p) else p.iloc[:0] for c, p in parts.items()
    }
    have = set(sc["model"]) | set(forecasts["model"])
    order = [m for m in models if m in have] or list(models)
    styles = {m: model_style(m, order) for m in order}
    widths = sorted(STUDY_COVERAGE[study])
    relative = study == "synthetic"
    n = len(order)
    n_rows = max([len(shown.get(c, ())) for c in chunks] + [1])
    scored = [c for c in chunks if not parts[c].empty]
    stacked = any(
        p[list(WIS_PARTS)].notna().all().all() for p in parts.values() if len(p)
    )
    by_part = {c: _by_part(parts[c], study) for c in scored}
    tables = {
        (c, p): _bar_table(by_part[c][p], "ratio", absolute=False)
        if _has_reference(by_part[c][p])
        else None
        for c in scored
        for p in PARTS
    }
    # Layout, in inches from the top. The forecast panels, the rows and
    # the panels by horizon grow to fill the page.
    left, right = 0.62, 0.08
    head, d_head, d_foot = 0.4, 0.5, 0.42
    n_key = n + 5 + 3 * stacked
    foot = _legend_rows(n_key, 4)
    fixed = (
        head
        + n_rows * (_LABEL_H + (_TICKS_H if relative else 0.12))
        + (0.16 if relative else 0.3)
        + _rows_fixed(chunks, scored)
        + d_head
        + d_foot
        + foot
    )
    panel_h, pitch, d_h = _fit(
        fixed,
        [(n_rows, 0.85, 1.4), (len(scored) * n, 0.145, 0.2), (1, 0.9, 1.3)],
    )
    height = fixed + n_rows * panel_h + len(scored) * n * pitch + d_h
    fig, axes_at = _figure(height)
    y = _forecast_block(
        fig,
        axes_at,
        head,
        shown,
        forecasts,
        observations,
        truth,
        study=study,
        models=order,
        styles=styles,
        panel_h=panel_h,
        left=left,
        right=right,
        banded=_BANDED.get(study),
    )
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
    name = metric_of(parts[scored[0]]).upper() if scored else "WIS"
    y = _row_groups(
        fig,
        axes_at,
        y,
        study=study,
        order=order,
        colours={m: styles[m][0] for m in order},
        marked=order,
        bold=False,
        by_part=by_part,
        tables=tables,
        held={c: [] for c in scored},
        parts=PARTS,
        heads={"score": f"Relative {name}", "coverage": "Coverage"},
        at=1.0,
        letters="BC",
        pitch=pitch,
        right=right,
    )
    # Relative WIS by horizon: a panel per chunk, side by side.
    y += d_head
    gap = 0.5
    room = WIDTH_IN - left - right - gap * (len(chunks) - 1)
    narrow = [c for c in chunks if scored and c not in scored]
    wide = (room - _D_BLANK * len(narrow)) / max(len(chunks) - len(narrow), 1)
    x = left
    for c, chunk in enumerate(chunks):
        w = _D_BLANK if chunk in narrow else wide
        ax = axes_at(x, y, w, d_h)
        ax.set_gid(f"horizon:{chunk}")
        x += w + gap
        if c == 0:
            _letter(ax, "D", f"Relative {name} by horizon", dy=29)
        ax.annotate(
            chunk.capitalize(),
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=_TEXT,
            color=INK["ink"],
            annotation_clip=False,
            gid="chunk",
        )
        if chunk in scored:
            _horizon_panel(ax, parts[chunk], order, study)
        else:
            _blank(ax)
    handles = [
        Line2D(
            [],
            [],
            color=styles[m][0],
            ls=_DASHES[styles[m][1]],
            lw=1.6,
            label=model_label(m),
        )
        for m in order
    ]
    _legend_below(fig, [*handles, *_key(fig, widths, stacked)], ncol=4)
    return fig


_D_BLANK: Final = 1.0
"""Width of the panel by horizon of a chunk without scores, in inches."""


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


def _hub_parts(
    scores: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None,
    held_out_run: bool,
    method: str,
) -> dict[str, pd.DataFrame]:
    """Return each chunk's compared rows.

    For `common`, as the German hub: at each level, the forecasts every
    model forecasting that level in the chunk made.
    """
    sc = _chunked(hub_rows(scores), study, split, held_out_run)
    out = {}
    for chunk in CHUNKS[study]:
        p = sc.loc[sc["chunk"] == chunk]
        if method == "common" and not p.empty:
            levels = _levels(p, study)["level"]
            p = pd.concat(
                [common_rows(g)[0] for _, g in p.groupby(levels, sort=False)],
                ignore_index=True,
            )
        out[chunk] = p
    return out


def _score_bars(
    ax: Axes,
    table: pd.DataFrame,
    order: Sequence[str],
    colours: Mapping[str, str],
    at: float | None = None,
) -> None:
    """Draw each model's score as a bar on its row, a number beside it.

    `table` has the bar's length (`total`), the WIS parts it is stacked
    from where it has them, and the number written beside it (`label`).
    A bar more than `_OFF_SCALE` times the panel's median bar runs off
    the scale, its number at the edge. `at` is a reference value, dashed.
    """
    t = table.reindex(list(order))
    total = t["total"].to_numpy(dtype=float)
    finite = total[np.isfinite(total)]
    if not len(finite):
        return
    on_scale = finite[finite <= _OFF_SCALE * np.median(finite)]
    limit = max([float(on_scale.max()), at or 0.0]) * 1.55
    stack = [c for c in WIS_PART_STACK if c in t]
    for i, m in enumerate(order):
        if not np.isfinite(total[i]):
            continue
        parts = [t[c].iloc[i] for c in stack]
        _stacked(ax, i, total[i], parts, colours[m], height=0.66)
        off = total[i] > limit
        label = t["label"].iloc[i]
        if pd.notna(label):
            ax.annotate(
                f"{label:.2f}",
                (limit if off else total[i], i),
                xytext=(-1.5 if off else 2.5, 0),
                textcoords="offset points",
                ha="right" if off else "left",
                va="center",
                fontsize=_TEXT,
                color=INK["text"],
                bbox={"fc": "white", "ec": "none", "pad": 0.5},
                zorder=5,
                gid="off-scale" if off else "relative",
            )
    if at is not None:
        ax.axvline(
            at,
            color=INK["muted"],
            ls=(0, (3, 2)),
            lw=0.7,
            zorder=4,
            gid="reference",
        )
    ax.set_xlim(0, limit)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))


def _bar_table(
    scores: pd.DataFrame, how: str, absolute: bool = True
) -> pd.DataFrame | None:
    """Return each model's bar and the number beside it, for one panel.

    By ratios of means (`ratio`), with the reference scored: the WIS
    relative to the random walk nowcast (the number), and that times the
    reference's mean WIS (the bar, with its parts), which is the model's
    own mean WIS where it made every forecast the reference did and puts
    a model that forecast fewer places on the same scale. Unless
    `absolute`, the bar is the relative WIS itself. Without the
    reference (held out), each model's mean WIS and no number. By
    `pairwise`: the pairwise relative skill, which needs the reference.
    """
    if scores.empty:
        return None
    if not _has_reference(scores):
        if how == "pairwise":
            return None
        parts = [p for p in WIS_PARTS if scores[p].notna().all()]
        by_model = scores.groupby("model", observed=True)
        table = by_model[["score", *parts]].mean()
        return table.rename(columns={"score": "total"}).assign(label=np.nan)
    rel = _relative(scores, how).set_index("model")
    if how == "pairwise":
        return pd.DataFrame({"total": rel["value"], "label": rel["value"]})
    unit = 1.0
    if absolute:
        ref = scores.loc[scores["model"] == REFERENCE, "score"]
        unit = float(ref.mean())
    table = pd.DataFrame({"total": rel["value"] * unit, "label": rel["value"]})
    for part in WIS_PARTS:
        if f"rel_{part}" in rel:
            table[part] = rel[f"rel_{part}"] * unit
    return table


def hub_results(
    scores: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    truth: pd.DataFrame | None = None,
    *,
    study: str,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
    method: str | None = None,
    shown: Mapping[str, Sequence[Shown]] | None = None,
    drawn: Sequence[str] = (),
    observations: pd.DataFrame | None = None,
) -> Figure:
    """Plot the hub's models with ours, scored as the study's hub did.

    With `forecasts`, `truth` and `shown`, the top block draws the
    `drawn` models (the hub's ensemble and ours) overlaid on one time
    series per place at several forecast dates, as `ours_results` does,
    in the colours of the models' row names below.

    Below, a group of rows per chunk, one row per model
    (`paperfigs.rows.hub_models`) named at the left and ranked by the
    relative score over both chunks, ours and the drawn models in their
    colours and the hub's other models grey. Each group gives the score
    and coverage of the study's two intervals (the wide interval pale,
    the narrow solid, the nominal levels dashed) over every horizon, the
    nowcast horizons and the forecast horizons (`horizon_part`), or for a
    hub that targets one of the two (`_HUB_TARGETS`) over that part
    alone, as one Overall column. By
    `method` (default `HUB_METHODS[study]`): `common` draws the mean WIS
    on the forecasts every model made, stacked from its parts, with the
    WIS relative to the random walk nowcast written beside each bar;
    `pairwise` draws the pairwise relative skill on shared forecasts,
    with 1 dashed. A bar far beyond the others runs off the scale.

    A chunk without scores is a grey strip, and a part of the horizons
    without scores a grey column. A model of ours without scores in a
    chunk the hub's models are scored in is held out there: its row is
    a grey band and its name grey.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_forecasts` output for one study and target, with the
        hub's models, by WIS or by the fair CRPS.
    forecasts, truth : pandas.DataFrame, optional
        The study's forecasts and `rolling_truth` output, for the top
        block.
    study : str
        The study, for its chunks, coverage levels and horizons.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk.
    held_out_run : bool
        Whether the run is the paper run.
    method : str, optional
        `common` or `pairwise`.
    shown : mapping, optional
        Each chunk's series and dates of the top block (`pick_shown`).
    drawn : sequence of str
        The models drawn in the top block.
    observations : pandas.DataFrame, optional
        The study's observations: the data as of each forecast date, and
        the latest release for dates without truth yet.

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
    shown_parts: tuple[str, ...] = PARTS
    if study in _HUB_TARGETS:
        # The hub targets one part of the horizons: score it alone.
        targeted = horizon_part(scores, study) == _HUB_TARGETS[study]
        scores, shown_parts = scores.loc[targeted], PARTS[:1]
    parts = _hub_parts(scores, study, split, held_out_run, method)
    scored = [c for c in chunks if not parts[c].empty]
    ranked = [parts[c] for c in scored if _has_reference(parts[c])]
    if scored:
        pooled = pd.concat([parts[c] for c in scored], ignore_index=True)
        models = hub_models(list(pooled["model"].unique()))
        rank = pd.Series(dtype=float)
        if ranked:
            both = pd.concat(ranked, ignore_index=True)
            rank = _relative(both, how).set_index("model")["value"]
        order = row_order(rank, models)
        name = metric_of(pooled).upper()
    else:
        order, name = list(HUB_OURS)[::-1], "WIS"
    # Only models with a row are drawn, so each is named by its row.
    drawn = [m for m in drawn if m in order]
    marked = [m for m in dict.fromkeys([*HUB_OURS, *drawn]) if m in order]
    colours = _hub_colours(order, marked)
    widths = sorted(STUDY_COVERAGE[study])
    by_part = {c: _by_part(parts[c], study) for c in scored}
    tables = {
        (c, p): _bar_table(by_part[c][p], how)
        for c in scored
        for p in shown_parts
    }
    held = {
        c: [m for m in order if _is_ours(m) and m not in set(parts[c]["model"])]
        for c in scored
    }
    stacked = any(
        t is not None and any(c in t for c in WIS_PART_STACK)
        for t in tables.values()
    )
    strip = (
        forecasts is not None
        and truth is not None
        and observations is not None
        and shown is not None
        and bool(drawn)
    )
    # Layout, in inches. The forecast panels and the rows grow to fill
    # the page.
    n = max(len(order), 1)
    right, head = 0.14, 0.4
    n_rows = max([len(shown.get(c, ())) for c in chunks] + [1]) if shown else 0
    n_key = 5 + 3 * stacked + bool(any(held.values()))
    foot = _legend_rows(n_key, 5)
    fixed = (
        (head + n_rows * (_LABEL_H + 0.12) + 0.3 if strip else 0.0)
        + _rows_fixed(chunks, scored)
        + foot
    )
    panel_h, pitch = _fit(
        fixed,
        [(n_rows if strip else 0, 0.8, 1.3), (len(scored) * n, 0.145, 0.2)],
    )
    height = (
        fixed + (n_rows * panel_h if strip else 0.0) + len(scored) * n * pitch
    )
    fig, axes_at = _figure(height)
    letters = iter("ABCDEFGH")
    y = 0.0
    if strip:
        assert forecasts is not None
        assert truth is not None
        assert observations is not None
        assert shown is not None
        y = _forecast_block(
            fig,
            axes_at,
            head,
            shown,
            forecasts.loc[forecasts["model"].isin(drawn)],
            observations,
            truth,
            study=study,
            models=drawn,
            styles={m: (colours[m], "solid") for m in drawn},
            panel_h=panel_h,
            left=0.62,
            right=right,
        )
        fig.text(
            0.02 / WIDTH_IN,
            (height - 0.06) / height,
            next(letters),
            fontsize=_LETTER,
            fontweight="bold",
            color=INK["ink"],
            va="top",
            ha="left",
        )
    _row_groups(
        fig,
        axes_at,
        y,
        study=study,
        order=order,
        colours=colours,
        marked=marked,
        bold=True,
        by_part=by_part,
        tables=tables,
        held=held,
        parts=shown_parts,
        heads={
            "score": name if method == "common" else f"Relative {name}",
            "coverage": "Coverage",
        },
        at=1.0 if method == "pairwise" else None,
        letters=[next(letters), next(letters)],
        pitch=pitch,
        right=right,
    )
    handles = _key(fig, widths, stacked) if strip else []
    if not strip and stacked:
        handles = [
            Patch(**_part_style(INK["text"], p), label=p.capitalize())
            for p in WIS_PART_STACK
        ]
    if any(held.values()):
        handles.append(Patch(fc=_HELD, ec="none", label="Held out"))
    if handles:
        _legend_below(fig, handles, ncol=5)
    return fig
