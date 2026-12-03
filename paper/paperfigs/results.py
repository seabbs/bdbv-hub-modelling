"""Main results figures: forecasts against the truth over the scores.

Two figures, each showing both of a study's chunks
(`paperfigs.rows.CHUNKS`: validation and test simulations, the German
development and test periods, the Ebola retrospective and prospective
rounds), the second given the same room as the first. In a development
build a second chunk with nothing yet is drawn from the first chunk's
data in greys on a grey face (`_stand_ins`), a stand-in that shows the
room it will take. The paper run never draws a stand-in.

Both start with the same forecast panels (`_forecast_block`): one row
per series of `pick_shown` and one column per chunk, every model
overlaid on the one time series at several forecast dates, as its
median and light central intervals, against the truth and the data as
of each date. Models are told apart by colour and dash. Each y axis
holds the truth and every drawn model's narrowest interval in full, and
wider intervals are cut at its edge. `COUNT_SCALE` switches the count
axes between linear and log(1 + x).

Below, both give one row of four score panels sharing the model names
(`_score_block`, `SCORE_PANELS`): the relative score on the natural
scale and on log(1 + x) counts (log axes about 1), coverage of the
study's two intervals and the forecast bias, a group of rows per chunk
and a bar per group within each model's row, keyed above the panels.
No number is written on a bar. In a study of
`paperfigs.rows.ROW_GROUPS` (Ebola) each chunk's rows are grouped by
forecast type, real time first, each group named above its rows, and the
forecast panels mark each submitted model's first round (`_starts`).

- `ours_results`: our models, keyed once in the figure's legend, scores
  pooled over levels. A model's bars are every horizon, the nowcast
  horizons and the forecast horizons (`PARTS`, `horizon_part`). Under
  the rows, relative WIS by horizon on both scales, a panel per chunk.
- `hub_results`: the hub's models with ours, the forecast panels showing
  the models in `drawn` (the hub's ensemble and ours), scored as the
  study's hub did (`paperfigs.rows.HUB_METHODS`). A model's bars are the
  levels of the study's hierarchy, each scored on its own. Where the hub
  targets one part of the horizons (`_HUB_TARGETS`), that part alone is
  scored. Beside the rows, the relative score by horizon at the national
  level on both scales.

Nothing is written inside a figure but panel letters, the series' names,
axis labels and keys.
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
    AutoMinorLocator,
    FixedLocator,
    FuncFormatter,
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
    NullLocator,
)
from nowcasteval.labels import NEUTRAL, model_label

from paperfigs.overlay import data_as_of, forecast_quantiles
from paperfigs.plots import tint
from paperfigs.rows import (
    CHUNKS,
    DEVELOPMENT,
    HIERARCHY_ORDER,
    HUB_METHODS,
    HUB_OURS,
    LATER,
    MINUS,
    OURS,
    REFERENCE,
    categories,
    drawn_horizons,
    group_rows,
    hub_models,
    hub_rows,
    is_ours,
    is_submitted,
    label_chunks,
    relative_to_reference,
    row_colour,
    row_order,
    series_level,
    text_width_in,
    with_levels,
)
from paperfigs.scores import (
    STUDY_COVERAGE,
    common_rows,
    coverage_column,
    metric_of,
)
from paperfigs.style import (
    DASHES,
    INK,
    TRUTH,
    TYPE,
    WIDTH_IN,
    line_style,
    model_style,
    point_style,
)

__all__ = [
    "COUNT_SCALE",
    "HEIGHT_IN",
    "PARTS",
    "SCORE_PANELS",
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

COUNT_SCALE: Final = "linear"
"""Scale of the forecast panels' count axes: `linear`, or `log` for
log(1 + x) with ticks at 0, 1, 10, 100 and so on. The one switch between
the two; `ours_results` and `hub_results` also take it as `count_scale`."""

_UNITS: Final[dict[str, str]] = {
    "synthetic": "Weekly cases",
    "germany": "Hospitalisations (7-day sum)",
    "ebola": "Weekly cases",
}
"""Each study's count axis label."""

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
_DATA: Final = "#9a9892"
"""Colour of the data as of each forecast date, a thin solid line."""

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

_CAP: Final = 30.0
"""How far from 1 a log axis of relative scores runs at most; a value
beyond is marked by an arrow at the axis's edge."""

_LINE_CAP: Final = 200.0
"""How far from 1 a log axis of relative scores by horizon runs at most."""

_RATIOS: Final = (
    *(0.01, 0.02, 0.05, 0.1, 0.2, 0.5),
    *(1, 2, 5, 10, 20, 50, 100, 200),
)
"""The ticks of every log axis of relative scores."""

_RATIO_ORDER: Final = (
    *(1, 10, 0.1, 100, 2, 0.5, 5, 0.2, 20, 0.05),
    *(0.01, 50, 0.02, 200),
)
"""The order ratio ticks are labelled in where not all labels fit."""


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
    forecasts: pd.DataFrame,
    reference: str = REFERENCE,
    *,
    study: str | None = None,
    split: pd.Timestamp | None = None,
    held_out_run: bool = False,
) -> pd.DataFrame:
    """Keep the forecasts from origins the models share, to pick dates from.

    The origins every model forecast from where there are at least two.
    Else those the reference forecast from (a model with a single round
    would leave one date), else every origin. Given `study`, origins are
    chosen within each chunk of `paperfigs.rows.label_chunks`.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        The forecasts of the models to draw.
    reference : str
        The model whose origins are kept where the models share too few.
    study, split, held_out_run
        As `paperfigs.rows.label_chunks` takes them.

    Returns
    -------
    pandas.DataFrame
        The rows of `forecasts` from those origins.
    """
    if study is not None and not forecasts.empty:
        # A model of one chunk alone (the fine-tuned model as submitted)
        # then takes no dates from the other.
        chunk = label_chunks(forecasts, study, split, held_out_run)["chunk"]
        return pd.concat(
            [
                shared_origins(forecasts.loc[chunk == c], reference)
                for c in CHUNKS[study]
            ]
        )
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
) -> list[Shown]:
    """Pick the synthetic rows: one simulation each, at every cut-off.

    A simulation is drawn at the series most models forecast, the
    highest first (the national one, then the largest of each lower
    level), at every cut-off any model forecast it from, so a panel is
    forecasts along the whole series. The simulations the most models
    forecast come first, those drawn at their national series leading,
    in an order drawn with the seed.
    """
    made = rows.groupby("location", observed=True)["model"].nunique()
    size = rows.groupby("location", observed=True)["value"].mean()
    series = places.assign(
        sim=places["location"].str.split("_").str[0],
        rank=[HIERARCHY_ORDER.index(lv) for lv in places["level"]],
        size=[-float(size.get(loc, 0.0)) for loc in places["location"]],
        made=[-int(made.get(loc, 0)) for loc in places["location"]],
    ).sort_values(["made", "rank", "size"], kind="stable")
    names = sorted(series["sim"].unique())
    rng = np.random.default_rng(seed)
    picked = [
        next(series.loc[series["sim"] == names[int(k)]].itertuples())
        for k in rng.permutation(len(names))
    ]
    picked.sort(key=lambda row: (row.made, row.rank))
    out = []
    for k, row in enumerate(picked[:n_series]):
        label = f"Simulation {k + 1}"
        if row.level in _ONE_OF:
            label += f" ({_ONE_OF[row.level]})"
        mine = rows.loc[rows["location"] == row.location, "origin_date"]
        origins = tuple(pd.Timestamp(o) for o in np.sort(mine.unique()))
        out.append(Shown(str(row.location), str(row.stratum), label, origins))
    return out


def _place_label(
    study: str, location: str, stratum: str, names: Mapping[str, str]
) -> str:
    if stratum != "all":
        return f"Ages {stratum}"
    if series_level(study, location, stratum) == "national":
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
    one per row at every cut-off (`_pick_simulations`).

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
        The most series per chunk and dates per series of a case study.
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
        level=[series_level(study, str(loc), str(st)) for loc, st in pairs]
    )
    if study == "synthetic":
        for chunk in CHUNKS[study]:
            rows = fc.loc[fc["chunk"] == chunk]
            here = places.loc[places["location"].isin(rows["location"])]
            out[chunk] = (
                _pick_simulations(rows, here, seed, n_series)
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
    levels = [lv for lv in HIERARCHY_ORDER if lv in set(rest["level"])]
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


def _greyed(colour) -> tuple[float, float, float]:
    """Return a colour's grey, lightened: how a stand-in panel draws it."""
    rgb = np.asarray(mpl.colors.to_rgb(colour))
    grey = float(rgb @ np.array([0.299, 0.587, 0.114]))
    return tint((grey, grey, grey), 0.55)


def _stand_ins(
    study: str, have: Sequence[str], held_out_run: bool
) -> dict[str, str]:
    """Return each later chunk with nothing, drawn from the first's data.

    In a development build a study's second chunk may have nothing yet
    (the held-out part, or the prospective Ebola rounds before they have
    truth), so its panels are drawn in their final layout from the first
    chunk, greyed, to show the room they take. The paper run never draws
    one.
    """
    if held_out_run:
        return {}
    source = next((c for c in DEVELOPMENT[study] if c in have), None)
    if source is None:
        return {}
    return {c: source for c in LATER[study] if c not in have}


def _bands(one: pd.DataFrame, widths: Sequence[float]) -> pd.DataFrame:
    """Return a forecast's median and central intervals by target date.

    Columns `median` and, for each width, `lo_<width>` and `hi_<width>`.
    """
    levels = {"median": 0.5}
    for w in widths:
        levels[f"lo_{w:g}"] = round((1 - w) / 2, 4)
        levels[f"hi_{w:g}"] = round(1 - (1 - w) / 2, 4)
    return forecast_quantiles(one, levels)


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
    "color": TRUTH,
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
    """Leave a panel empty and grey: its chunk has nothing to draw."""
    ax.set_facecolor(_EMPTY)
    ax.grid(False)
    ax.xaxis.set_major_locator(NullLocator())
    ax.yaxis.set_major_locator(NullLocator())
    for spine in ax.spines.values():
        spine.set_visible(False)


def _stand_in(ax: Axes) -> None:
    """Mark a panel as a stand-in by its styling: a grey face."""
    ax.set_facecolor(_EMPTY)
    ax.patch.set_gid("placeholder")
    ax.tick_params(colors=INK["muted"])


def _frame(ax: Axes) -> None:
    """Style a panel's frame, ticks and grid."""
    ax.grid(axis="both", which="major", color=INK["grid"], lw=0.5)
    ax.grid(visible=False, which="minor")
    ax.tick_params(labelsize=_TEXT, width=0.5, length=2.5, pad=2)
    ax.tick_params(which="minor", width=0.4, length=1.5)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_axisbelow(True)


def _letter(ax: Axes, letter: str, dy: float = 4) -> None:
    """Write a panel's bold letter above its left corner."""
    ax.annotate(
        letter,
        (0, 1),
        xycoords="axes fraction",
        xytext=(-1, dy),
        textcoords="offset points",
        va="bottom",
        ha="left",
        fontsize=_LETTER,
        fontweight="bold",
        color=INK["ink"],
        annotation_clip=False,
        gid="letter",
    )


def _series_label(ax: Axes, text: str, muted: bool) -> None:
    """Name a forecast panel's series above its left corner."""
    ax.annotate(
        text,
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 2.5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=_TEXT,
        color=INK["muted" if muted else "text"],
        annotation_clip=False,
        gid="series",
    )


def _count_axis(ax: Axes, low: float, high: float, scale: str) -> None:
    """Set a count axis to hold `low` to `high`, with labelled ticks.

    Linear from zero with four to six ticks, or on log(1 + x) with ticks
    at 0, 1, 10, 100 and so on (`COUNT_SCALE`).
    """
    plain = FuncFormatter(lambda v, _: f"{v:,.0f}")
    if scale == "log":
        ax.set_yscale("function", functions=(np.log1p, np.expm1))
        pad = 0.05 * (np.log1p(high) - np.log1p(low)) or 0.1
        ax.set_ylim(
            np.expm1(max(np.log1p(low) - pad, 0.0)),
            np.expm1(np.log1p(high) + pad),
        )
        bottom, top = ax.get_ylim()
        decades = range(int(np.ceil(np.log10(max(top, 1.0)))) + 1)
        # Decades, or their 2s and 5s where the axis spans few of them,
        # or round counts where it spans less than that.
        ticks: list[float] = []
        for steps in ((1,), (1, 2, 5)):
            ticks = [0.0, *[m * 10.0**k for k in decades for m in steps]]
            if sum(bottom <= t <= top for t in ticks) >= 3:
                break
        else:
            ticks = list(MaxNLocator(nbins=4).tick_values(bottom, top))
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        between = [m * 10.0**k for k in decades for m in range(2, 10)]
        ax.yaxis.set_minor_locator(
            FixedLocator([t for t in between if t not in ticks])
        )
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(0, high * 1.04 if high > 0 else 1.0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_major_formatter(plain)


def _ratio_axis(
    ax: Axes,
    axis: str,
    values: Sequence[float],
    length_in: float,
    gap_in: float,
    cap: float = _CAP,
) -> tuple[float, float]:
    """Put relative scores on a log axis about 1 and return its limits.

    The axis holds 0.5 to 2 and the values, to at most `cap` either way
    (a bar beyond is marked at the edge, a line leaves the panel).
    Round ratios (`_RATIOS`) are labelled where their labels are at
    least `gap_in` inches apart on an axis `length_in` inches long, 1
    first; the others are minor ticks. Gridlines run at the labelled
    ticks and 1 is dashed.
    """
    v = [float(x) for x in values if np.isfinite(x) and x > 0]
    low = max(min([0.5, *v]), 1 / cap) / 1.2
    high = min(max([2.0, *v]), cap) * 1.2
    span = np.log(high / low)
    inside = [float(t) for t in _RATIOS if low <= t <= high]
    kept = [1.0]
    for t in sorted(inside, key=_RATIO_ORDER.index):
        if all(abs(np.log(t / k)) / span * length_in >= gap_in for k in kept):
            kept.append(t)
    which = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    (ax.set_ylim if axis == "y" else ax.set_xlim)(low, high)
    which.set_major_locator(FixedLocator(sorted(kept)))
    which.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    which.set_minor_locator(FixedLocator([t for t in inside if t not in kept]))
    which.set_minor_formatter(NullFormatter())
    rule = ax.axhline if axis == "y" else ax.axvline
    rule(1, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=1.5)
    return low, high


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
    banded: Sequence[str] | None = None,
    grey: bool = False,
) -> tuple[float, float]:
    """Draw every model's forecasts of one series at each origin.

    Each forecast is its median (a line in the model's colour and dash)
    and, for the models in `banded` (every model by default), its
    central intervals (light bands), over the truth and the data as of
    each origin. `grey` draws a stand-in: everything in greys. Returns
    the lowest and highest value the panel's y axis must hold: the truth
    (and the latest data of dates without truth) and every drawn model's
    narrowest interval, whether shaded or not.
    """
    held: list[float] = []
    lo_date, hi_date = None, None
    tone = _greyed if grey else (lambda c: c)
    # Lighter with more models, so that overlapping bands stay readable.
    light = min(1.0, 3 / max(len(models), 1))
    shades = dict(
        zip(
            sorted(widths, reverse=True),
            [light * a for a in _SHADES],
            strict=False,
        )
    )
    narrow = min(widths)
    for origin in origins:
        one = forecasts.loc[forecasts["origin_date"] == origin]
        span = one["target_date"]
        if span.empty:
            continue
        first, last = span.min(), span.max()
        lo_date = first if lo_date is None else min(lo_date, first)
        hi_date = last if hi_date is None else max(hi_date, last)
        seen = data_as_of(observations, origin, first, origin)
        ax.plot(
            x_of(seen["target_date"]),
            seen["value"],
            color=_DATA,
            lw=0.8,
            zorder=3,
            gid="data",
        )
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
            shaded = banded is None or model in banded
            for w, alpha in shades.items() if shaded else ():
                lo, hi = q[f"lo_{w:g}"], q[f"hi_{w:g}"]
                if lo.notna().all() and hi.notna().all():
                    band = ax.fill_between(
                        x,
                        lo,
                        hi,
                        color=tone(colour),
                        alpha=alpha,
                        lw=0,
                        zorder=2,
                    )
                    band.set_gid(f"interval:{model}:{w:g}")
            ax.plot(
                x,
                q["median"],
                color=tone(colour),
                lw=1.1,
                ls=DASHES[dash],
                zorder=4,
                gid=f"median:{model}",
            )
            inner = q[[f"lo_{narrow:g}", f"hi_{narrow:g}", "median"]]
            held += list(inner.to_numpy(dtype=float).ravel())
    if lo_date is not None:
        tr = truth.loc[truth["target_date"].between(lo_date, hi_date)]
        tr = tr.dropna(subset=["truth"]).sort_values("target_date")
        ax.plot(
            x_of(tr["target_date"]),
            tr["truth"],
            color=tone(TRUTH),
            lw=1.0,
            marker="o" if len(tr) <= 30 else None,
            ms=1.8,
            zorder=5,
            gid="truth",
        )
        held += list(tr["truth"])
        late = _latest(observations, tr, lo_date, hi_date)
        if len(late):
            style = _LATEST | {"color": tone(TRUTH)}
            ax.plot(x_of(late["target_date"]), late["value"], **style)
            held += list(late["value"].dropna())
    finite = [v for v in held if np.isfinite(v)] or [0.0, 1.0]
    return min(finite), max(finite)


def _date_ticks(ax: Axes, width_in: float) -> None:
    """Tick a date axis at regular Mondays, labelled by day and month.

    Every two weeks where the labels fit a panel `width_in` inches wide,
    else every four or eight, with minor ticks between. The year goes
    under the first label and under the first of each year.
    """
    low, high = ax.get_xlim()
    step = next(
        (s for s in (14, 28) if width_in * s / (high - low) >= _DATE_IN), 56
    )
    start = np.ceil(low)
    start += (-mdates.num2date(start).weekday()) % 7
    # A label too near the right edge would run past its panel.
    room = _DATE_IN / 2 * (high - low) / width_in
    ticks = [t for t in np.arange(start, high, step) if t <= high - room]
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
    ax.xaxis.set_minor_locator(
        FixedLocator(list(np.arange(start - 56, high, step // 2)))
    )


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
    banded: Sequence[str] | None = None,
    stand_ins: Mapping[str, str],
    scale: str,
    starts: Mapping[str, pd.Timestamp] | None = None,
) -> float:
    """Draw the forecast panels and return where they end, in inches.

    One row per series and one column per chunk, the columns the same
    width. A chunk in `stand_ins` is drawn from its source chunk's
    series, in greys on a grey face; a chunk with nothing is blank. Each
    panel's y axis holds the truth and every drawn model's narrowest
    interval in full and no more, so wider intervals are cut at its edge.
    A case study's column shares its dates; a synthetic row runs in weeks
    from its first cut-off, over its cut-offs alone. A tick at the top of
    a case study's panel, in a model's colour, marks its first round in
    `starts` where it falls in the panel's dates.
    """
    chunks = CHUNKS[study]
    widths = sorted(STUDY_COVERAGE[study])
    relative = study == "synthetic"
    rows_of = {c: list(shown.get(stand_ins.get(c, c), ())) for c in chunks}
    n_rows = max([len(r) for r in rows_of.values()] + [1])
    days = forecasts["target_date"] - forecasts["origin_date"]
    reach = (0.0, 0.0)
    if not forecasts.empty:
        reach = (days.min().days / 7, days.max().days / 7)
    width = (WIDTH_IN - _LEFT - _RIGHT - _COLUMN_GAP * (len(chunks) - 1)) / len(
        chunks
    )
    start = top
    for r in range(n_rows):
        top += _LABEL_H
        for c, chunk in enumerate(chunks):
            rows = rows_of[chunk]
            if rows and r >= len(rows):
                continue
            x0 = _LEFT + c * (width + _COLUMN_GAP)
            ax = axes_at(x0, top, width, panel_h)
            ax.set_gid(f"forecast:{chunk}:{r}")
            if not rows:
                _blank(ax)
                continue
            row = rows[r]
            grey = chunk in stand_ins
            fc = _of_series(forecasts, row.location, row.stratum)
            fc = fc.loc[fc["origin_date"].isin(row.origins)]
            tr = _of_series(truth, row.location, row.stratum)
            obs = _of_series(observations, row.location, row.stratum)
            ref = min(row.origins)

            def x_of(dates: pd.Series, ref: pd.Timestamp = ref):
                if relative:
                    return ((dates - ref).dt.days / 7).to_numpy()
                return dates.to_numpy()

            low, high = _overlay(
                ax,
                fc,
                tr,
                obs,
                models,
                row.origins,
                widths,
                styles,
                x_of,
                banded,
                grey,
            )
            _frame(ax)
            if grey:
                _stand_in(ax)
            _count_axis(ax, low, high, scale)
            last = r == len(rows) - 1
            if relative:
                weeks = (max(row.origins) - ref).days / 7
                ax.set_xlim(reach[0] - 0.5, weeks + reach[1] + 0.5)
                span = weeks + reach[1] - reach[0]
                ax.xaxis.set_major_locator(
                    MultipleLocator(2 if span <= 30 else 4)
                )
                ax.xaxis.set_minor_locator(MultipleLocator(1))
                ax.xaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS))
                )
                if last:
                    ax.set_xlabel(
                        "Weeks from the first cut-off",
                        fontsize=_TEXT,
                        labelpad=1,
                        color=INK["muted" if grey else "text"],
                    )
            else:
                ax.margins(x=0.015)
                if not last:
                    ax.tick_params(axis="x", labelbottom=False)
            if relative or c == 0:
                _series_label(ax, row.label, grey)
        top += panel_h + (_TICKS_H if relative else _ROW_GAP)
    if not relative:
        # A case study's rows share their dates: line the columns up.
        for chunk in chunks:
            axes = [
                ax
                for ax in fig.axes
                if str(ax.get_gid()).startswith(f"forecast:{chunk}:")
                and ax.lines
            ]
            if not axes:
                continue
            low = min(ax.get_xlim()[0] for ax in axes)
            high = max(ax.get_xlim()[1] for ax in axes)
            for ax in axes:
                ax.set_xlim(low, high)
                _date_ticks(ax, width)
                _mark_starts(ax, starts or {}, styles, chunk in stand_ins)
    height = fig.get_figheight()
    fig.text(
        0.09 / WIDTH_IN,
        (height - (start + top) / 2) / height,
        _UNITS[study],
        rotation=90,
        ha="center",
        va="center",
        fontsize=_TEXT,
        color=INK["text"],
        gid="unit",
    )
    return top + (_X_LABEL if relative else _DATE_FOOT)


def _mark_starts(
    ax: Axes,
    starts: Mapping[str, pd.Timestamp],
    styles: Mapping[str, tuple[str, str]],
    grey: bool,
) -> None:
    """Tick the top of a date axis at each model's first round."""
    low, high = ax.get_xlim()
    for model, day in starts.items():
        x = mdates.date2num(pd.Timestamp(day))
        if model not in styles or not low <= x <= high:
            continue
        colour = styles[model][0]
        ax.axvline(
            x,
            ymin=0.86,
            ymax=1.0,
            color=_greyed(colour) if grey else colour,
            lw=1.6,
            zorder=6,
            gid=f"start:{model}",
        )


def _starts(forecasts: pd.DataFrame, models: Sequence[str]) -> dict:
    """Return each submitted row's first round."""
    sent = forecasts.loc[
        forecasts["model"].isin([m for m in models if is_submitted(m)])
    ]
    return sent.groupby("model", observed=True)["origin_date"].min().to_dict()


def _row_places(
    sections: Sequence[str] | None, n: int
) -> tuple[list, list, int]:
    """Return each row's place, each group's name and place, and the span."""
    rows, heads, k, last = [], [], 0, None
    for i in range(max(n, 1)):
        group = sections[i] if sections and i < len(sections) else None
        if group is not None and group != last:
            heads.append((k, group))
            k += 1
            last = group
        rows.append(k)
        k += 1
    return rows, heads, k


_LEFT: Final = 0.62
"""Room left of the forecast panels for their ticks and unit, in inches."""

_RIGHT: Final = 0.08
"""Margin right of every block, in inches."""

_COLUMN_GAP: Final = 0.5
"""Room between the chunks' columns of forecast panels, for the second
column's tick labels, in inches."""

_LABEL_H: Final = 0.16
"""Room above a forecast panel for its series' name, in inches."""

_TICKS_H: Final = 0.2
"""Room below a forecast panel with its own x tick labels, in inches."""

_ROW_GAP: Final = 0.05
"""Room below a forecast panel that shares its dates, in inches."""

_X_LABEL: Final = 0.2
"""Room below the last synthetic row for its axis label, in inches."""

_DATE_FOOT: Final = 0.36
"""Room below the last row of a case study for its dates, in inches."""

_DATE_IN: Final = 0.5
"""Room a date label needs along its axis, in inches."""


def _forecast_fixed(study: str, n_rows: int) -> float:
    """Return the height of `_forecast_block` without its panels."""
    if study == "synthetic":
        return n_rows * (_LABEL_H + _TICKS_H) + _X_LABEL
    return n_rows * (_LABEL_H + _ROW_GAP) + _DATE_FOOT


def _legend_below(fig: Figure, handles: Sequence, ncol: int) -> None:
    """Draw the figure's one legend of models and lines at its foot."""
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
    return 0.14 + 0.155 * int(np.ceil(n / ncol)) if n else 0.0


def _key(fig: Figure, widths: Sequence[float]) -> list:
    """Return the legend entries of what the forecast panels draw."""
    wide, narrow = widths[-1], widths[0]
    grey = INK["text"]
    handles: list = [
        Line2D([], [], color=TRUTH, lw=1.0, marker="o", ms=1.8, label="Truth"),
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
        Patch(fc=tint(grey, 0.75), ec="none", label=f"{narrow:.0%} interval"),
        Patch(fc=tint(grey, 0.3), ec="none", label=f"{wide:.0%} interval"),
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


@dataclass(frozen=True)
class _Page:
    """A results figure's height and its panels' sizes, in inches."""

    height: float
    rows: float
    sizes: tuple[float, ...]


def _page(
    study: str,
    sections: Sequence[str] | None,
    n: int,
    labels: Mapping[str, str],
    *,
    top: float,
    below: Sequence[float],
    forecast: tuple[float, float, float],
    pitch: tuple[float, float],
    more: Sequence[tuple[float, float, float]] = (),
) -> _Page:
    """Lay out a results figure to fill the page.

    The figure is `top` tall above the score panels, then their head and
    foot (`labels`), then each of `below`, plus its panels, which grow
    together (`_fit`). `forecast` is the count, least and most height of
    the forecast panels, `pitch` the least and most height of a score
    row (`n` models in `sections`, `rows` of them in a chunk with their
    groups' names), and `more` any other kind of panel. `sizes` are the
    forecast panels', the rows' and those of `more`.
    """
    rows = _block_height(study, _row_places(sections, n)[2], 1.0)
    kinds = [forecast, (rows, *pitch), *more]
    fixed = top + _BLOCK_HEAD + _block_foot(labels)
    for extra in below:
        fixed += extra
    sizes = _fit(fixed, kinds)
    height = fixed
    for (count, _, _), size in zip(kinds, sizes, strict=True):
        height += count * size
    return _Page(height, rows, tuple(sizes))


def _empty_rows(
    scored: Mapping[str, set[str]],
    order: Sequence[str],
    every: set[str],
    stand_ins: Mapping[str, str],
    drawn: Sequence[str],
) -> dict[str, dict[str, str]]:
    """Return each chunk's grey-band rows, mapped to `heldout` or `pending`.

    A drawn chunk with no scores has every row `pending`.
    """
    out: dict[str, dict[str, str]] = {}
    for c in dict.fromkeys([*scored, *stand_ins, *drawn]):
        source = stand_ins.get(c, c)
        if source in scored:
            out[c] = {
                m: "pending" if m not in every else "heldout"
                for m in order
                if m not in scored[source]
            }
        elif c in drawn:
            out[c] = dict.fromkeys(order, "pending")
    return out


def _has_reference(scores: pd.DataFrame) -> bool:
    return bool((scores["model"] == REFERENCE).any())


# --------------------------------------------------------------------------
# Scores

SCORE_PANELS: Final = ("natural", "log", "coverage", "bias")
"""The score panels, in order: the relative score on the natural scale
and on log(1 + x) counts, coverage of the study's two intervals and the
forecast bias."""

_GROUP_SHADES: Final = (1.0, 0.58, 0.3)
"""Share of a model's colour in the bar of each group of its row."""

_GROUP_GAP: Final = 0.9
"""Rows left between the chunks' groups of rows."""

_BLOCK_HEAD: Final = 0.42
"""Room above the score panels for their key and letters, in inches."""

_BLOCK_FOOT: Final = 0.3
"""Room below the score panels for their ticks, in inches."""

_LINE_IN: Final = 0.13
"""Height of a line of an axis label, in inches."""


def _block_foot(labels: Mapping[str, str]) -> float:
    """Return the room below the score panels for ticks and labels."""
    lines = max(label.count("\n") + 1 for label in labels.values())
    return _BLOCK_FOOT + lines * _LINE_IN


def _table(scores: pd.DataFrame, how: str, study: str) -> pd.DataFrame:
    """Return each model's scores over `scores`, one row per model.

    `natural` and `log`: the score relative to the random walk nowcast
    on the natural scale and on log(1 + x) counts, by `how` (`ratio` of
    means on the forecasts shared with it, or `pairwise` relative
    skill), missing without the reference. `narrow` and `wide`: coverage
    of the study's two intervals. `bias`: the mean forecast bias.
    """
    columns = ["natural", "log", "narrow", "wide", "bias"]
    if scores.empty:
        return pd.DataFrame(columns=columns, dtype=float)
    narrow, wide = sorted(STUDY_COVERAGE[study])
    cover = {coverage_column(narrow): "narrow", coverage_column(wide): "wide"}
    have = ["bias", *[c for c in cover if c in scores]]
    out = scores.groupby("model", observed=True)[have].mean()
    out = out.rename(columns=cover)
    if _has_reference(scores):
        rel = relative_to_reference(scores, how).set_index("model")
        out["natural"] = rel["value"]
        out["log"] = rel["value_log"]
    return out.reindex(columns=columns)


def _by_horizon(scores: pd.DataFrame, how: str, study: str) -> pd.DataFrame:
    """Return the relative score by horizon as drawn (`drawn_horizons`).

    Columns `model`, `hz`, `value` (natural scale) and `value_log`.
    Empty without the reference.
    """
    if scores.empty or not _has_reference(scores):
        return pd.DataFrame(columns=["model", "hz", "value", "value_log"])
    hz, _ = drawn_horizons(scores, study)
    return relative_to_reference(scores.assign(hz=hz), how, ["hz"])


def _score_labels(study: str, name: str, how: str) -> dict[str, str]:
    """Return each score panel's axis label."""
    narrow, wide = sorted(STUDY_COVERAGE[study])
    if how == "pairwise":
        natural = f"Pairwise relative\n{name} (log axis)"
        logged = f"Pairwise relative\n{name} of log counts\n(log axis)"
    else:
        natural = f"Relative {name}\n(log axis)"
        logged = f"Relative {name} of\nlog counts (log axis)"
    return {
        "natural": natural,
        "log": logged,
        "coverage": f"Coverage (bar {narrow:.0%},\noutline {wide:.0%})",
        "bias": "Forecast bias",
    }


def _linear_axis(
    ax: Axes,
    limits: tuple[float, float],
    steps: tuple[float, float, float],
    width_in: float,
    lines: Sequence[float],
) -> None:
    """Set a coverage or bias axis: labelled ticks, `lines` dashed.

    `steps` are the labelled step where the labels fit `width_in`
    inches, the labelled step where they do not, and the minor step.
    """
    ax.set_xlim(*limits)
    fine, coarse, minor = steps
    step = fine if width_in >= _WIDE_PANEL else coarse
    low, high = limits
    for which, by in (
        (ax.xaxis.set_major_locator, step),
        (ax.xaxis.set_minor_locator, minor),
    ):
        ticks = low + by * np.arange(round((high - low) / by) + 1)
        which(FixedLocator([round(float(t), 6) for t in ticks]))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS))
    )
    for x in lines:
        ax.axvline(x, color=INK["muted"], ls=(0, (3, 2)), lw=0.7, zorder=1.5)


_WIDE_PANEL: Final = 1.15
"""Width from which a score panel labels every tick, in inches."""


def _group_key(
    fig: Figure, x: float, top: float, labels: Sequence[str]
) -> None:
    """Draw the key of a row's bars, its left top corner at (`x`, `top`)."""
    height = fig.get_figheight()
    handles = [
        Patch(fc=tint(INK["text"], share), ec="none", label=label)
        for share, label in zip(
            _GROUP_SHADES[: len(labels)], labels, strict=True
        )
    ]
    key = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(x / WIDTH_IN, (height - top) / height),
        ncol=len(handles),
        fontsize=_TEXT,
        frameon=False,
        handlelength=1.1,
        handleheight=0.7,
        handletextpad=0.4,
        columnspacing=1.1,
        borderaxespad=0.0,
        borderpad=0.0,
    )
    key.set_gid("group-key")


def _score_block(
    fig: Figure,
    axes_at: Callable[[float, float, float, float], Axes],
    top: float,
    *,
    study: str,
    order: Sequence[str],
    colours: Mapping[str, str],
    marked: Sequence[str],
    bold: bool,
    tables: Mapping[str, Mapping[str, pd.DataFrame]],
    groups: Sequence[str],
    labels: Mapping[str, str],
    stand_ins: Mapping[str, str],
    empty: Mapping[str, Mapping[str, str]],
    letters: Sequence[str],
    pitch: float,
    x0: float,
    x1: float,
    sections: Sequence[str] | None = None,
) -> dict[str, tuple[float, float]]:
    """Draw the score panels and return each chunk's rows, in inches.

    Four panels side by side (`SCORE_PANELS`) between `x0` and `x1`,
    sharing one axis of model names at the left. Each chunk is a group
    of rows, one row per model of `order`, the first chunk on top. A
    row holds a bar per group of `groups` (parts of the horizons, or
    levels), in shades of the model's colour, keyed once above the
    panels. Relative scores run from 1 on a log axis, a value beyond the
    axis marked by an arrow at its edge; coverage is a bar (the narrow
    interval) inside an outline (the wide one), the nominal levels
    dashed; bias runs from 0 on an axis from -1 to 1. `tables` gives
    each chunk's and group's `_table`. A chunk in `stand_ins` draws its
    source chunk's scores in greys on a grey band. `empty` names, by
    chunk, the models whose row is a grey band and why (`heldout` or
    `pending`). `sections` gives each row's group
    (`paperfigs.rows.group_rows`), named in a row of its own above the
    group. Nothing is written on a bar: the axes carry the values.
    """
    if len(groups) > len(_GROUP_SHADES):
        raise ValueError(f"A row holds at most {len(_GROUP_SHADES)} bars.")
    chunks = CHUNKS[study]
    n = max(len(order), 1)
    k = len(groups)
    names = [model_label(m, study) for m in order]
    weight = "bold" if bold else "normal"
    place, heads, span = _row_places(sections, len(order))
    name_in = max(
        [
            text_width_in(s, _TEXT, weight if m in marked else "normal")
            for s, m in zip(names, order, strict=True)
        ]
        + [text_width_in(h, _TEXT, "bold") for _, h in heads]
        or [0.5]
    )
    left = x0 + name_in + 0.1
    gap = 0.14
    width = (x1 - left - gap * (len(SCORE_PANELS) - 1)) / len(SCORE_PANELS)
    total = len(chunks) * span + _GROUP_GAP * (len(chunks) - 1)
    height = total * pitch
    start = {c: i * (span + _GROUP_GAP) for i, c in enumerate(chunks)}
    centres = [start[c] + place[i] for c in chunks for i in range(n)]
    bar = 0.8 / k
    nominal = sorted(STUDY_COVERAGE[study])
    _group_key(fig, left, top + 0.02, [g.capitalize() for g in groups])
    y = top + _BLOCK_HEAD
    for p, panel in enumerate(SCORE_PANELS):
        ax = axes_at(left + p * (width + gap), y, width, height)
        ax.set_gid(f"score:{panel}")
        _letter(ax, letters[p])
        _frame(ax)
        ax.grid(axis="y", visible=False, which="both")
        ax.spines["left"].set_visible(False)
        ax.set_ylim(total - 0.5, -0.5)
        ax.set_yticks(centres)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_yticklabels(names * len(chunks) if p == 0 else [])
        ax.set_xlabel(labels[panel], fontsize=_TEXT, labelpad=2)
        seen: list[float] = []
        for chunk in chunks:
            source = stand_ins.get(chunk, chunk)
            by_group = tables.get(source, {})
            grey = chunk in stand_ins
            if grey:
                ax.axhspan(
                    start[chunk] - 0.5,
                    start[chunk] + span - 0.5,
                    color=_EMPTY,
                    lw=0,
                    zorder=0,
                    gid="placeholder",
                )
            gone = empty.get(chunk, {})
            if p == 0:
                for k_head, head in heads:
                    ax.annotate(
                        head,
                        (0, start[chunk] + k_head),
                        xycoords=ax.get_yaxis_transform(),
                        xytext=(-5, 0),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=_TEXT,
                        fontweight="bold",
                        color=INK["muted" if grey else "text"],
                        annotation_clip=False,
                        gid=f"group:{chunk}:{head}",
                    )
            for i, m in enumerate(order):
                row = start[chunk] + place[i]
                if i and place[i] == place[i - 1] + 1:
                    ax.axhline(row - 0.5, color=INK["grid"], lw=0.4, zorder=0.5)
                if m in gone:
                    ax.axhspan(
                        row - 0.5,
                        row + 0.5,
                        color=_HELD,
                        lw=0,
                        zorder=0.2,
                        gid=f"{gone[m]}:{m}",
                    )
                for g, group in enumerate(groups):
                    table = by_group.get(group)
                    if table is None or m not in table.index:
                        continue
                    at = row + (g - (k - 1) / 2) * bar
                    shade = tint(colours[m], _GROUP_SHADES[g])
                    edge = colours[m]
                    if grey:
                        shade, edge = _greyed(shade), _greyed(edge)
                    one = table.loc[m]
                    gid = f"bar:{chunk}:{group}:{m}"
                    if panel in ("natural", "log"):
                        if pd.notna(one[panel]):
                            seen.append(float(one[panel]))
                            ax.barh(
                                at,
                                one[panel] - 1,
                                left=1,
                                height=bar,
                                color=shade,
                                zorder=2,
                                gid=gid,
                            )
                    elif panel == "coverage":
                        if pd.notna(one["narrow"]):
                            ax.barh(
                                at,
                                one["narrow"],
                                height=bar,
                                color=shade,
                                zorder=2,
                                gid=gid,
                            )
                        if pd.notna(one["wide"]):
                            ax.barh(
                                at,
                                one["wide"],
                                height=bar * 0.86,
                                facecolor="none",
                                edgecolor=edge,
                                linewidth=0.5,
                                zorder=2.2,
                                gid=f"outline:{chunk}:{group}:{m}",
                            )
                    elif pd.notna(one["bias"]):
                        ax.barh(
                            at,
                            one["bias"],
                            height=bar,
                            color=shade,
                            zorder=2,
                            gid=gid,
                        )
        if panel in ("natural", "log"):
            low, high = _ratio_axis(ax, "x", seen, width, 0.16)
            _mark_off_axis(ax, low, high)
        elif panel == "coverage":
            _linear_axis(ax, (0.0, 1.0), (0.2, 0.5, 0.1), width, nominal)
        else:
            _linear_axis(ax, (-1.0, 1.0), (0.5, 1.0, 0.25), width, [0.0])
        if p == 0:
            ticks = ax.get_yticklabels()
            for j, tick in enumerate(ticks):
                chunk, m = chunks[j // n], order[j % n]
                out = chunk in stand_ins or m in empty.get(chunk, {})
                own = colours[m] if m in marked else INK["ink"]
                tick.set_color(INK["muted"] if out else own)
                tick.set_fontweight(weight if m in marked else "normal")
    return {
        c: (y + start[c] * pitch, y + (start[c] + span) * pitch) for c in chunks
    }


def _mark_off_axis(ax: Axes, low: float, high: float) -> None:
    """Cut bars beyond a ratio axis at its edge, an arrow marking each."""
    for patch in ax.patches:
        if not str(patch.get_gid()).startswith("bar:"):
            continue
        value = patch.get_x() + patch.get_width()
        if low <= value <= high:
            continue
        over = value > high
        edge = high if over else low
        patch.set_width(edge - patch.get_x())
        ax.plot(
            [edge],
            [patch.get_y() + patch.get_height() / 2],
            marker=">" if over else "<",
            ms=3.4,
            mew=0,
            color=INK["ink"],
            ls="none",
            clip_on=False,
            zorder=6,
            gid="off-axis",
        )


def _block_height(study: str, n: int, pitch: float) -> float:
    """Return the height of `_score_block`'s rows, in inches.

    `n` is a chunk's rows with its groups' names (`_row_places`).
    """
    chunks = CHUNKS[study]
    rows = len(chunks) * max(n, 1) + _GROUP_GAP * (len(chunks) - 1)
    return rows * pitch


def _horizon_panel(
    ax: Axes,
    by_h: pd.DataFrame,
    column: str,
    order: Sequence[str],
    look: Mapping[str, Mapping],
    *,
    height_in: float,
    edge: float | None,
    grey: bool,
) -> None:
    """Draw the relative score by horizon on a log axis, a line a model.

    `look` gives each model's line keywords. `edge` is where the
    forecast horizons start, marked by a line. `grey` draws a stand-in.
    """
    seen: list[float] = []
    for m in order:
        one = by_h.loc[by_h["model"] == m].sort_values("hz")
        one = one.dropna(subset=[column])
        if one.empty:
            continue
        style = dict(look[m])
        if len(one) > 9:
            style.pop("marker", None)
        if grey:
            style["color"] = _greyed(style["color"])
            if style.get("markerfacecolor", "white") != "white":
                style["markerfacecolor"] = style["color"]
        ax.plot(
            one["hz"], one[column], ms=2.4, mew=0.7, gid=f"line:{m}", **style
        )
        seen += list(one[column])
    _frame(ax)
    _ratio_axis(ax, "y", seen, height_in, 0.13, cap=_LINE_CAP)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:g}".replace("-", MINUS))
    )
    if grey:
        _stand_in(ax)
    if edge is not None:
        ax.axvline(edge, color=INK["axis"], lw=0.8, zorder=1, gid="split")


def _split_edge(scores: pd.DataFrame, study: str) -> float | None:
    """Return where the forecast horizons start on a horizon axis."""
    if scores.empty:
        return None
    parts = horizon_part(scores, study)
    if len(set(parts)) < 2:
        return None
    hz, _ = drawn_horizons(scores, study)
    # Before the first forecast horizon as drawn (binned or not).
    return float(hz.loc[parts == "forecast"].min()) - 0.5


def _figure_letter(fig: Figure, letter: str, top: float) -> None:
    """Write a block's letter at the figure's left edge."""
    height = fig.get_figheight()
    fig.text(
        0.02 / WIDTH_IN,
        (height - top) / height,
        letter,
        fontsize=_LETTER,
        fontweight="bold",
        color=INK["ink"],
        va="top",
        ha="left",
        gid="letter",
    )


def _ours_look(order: Sequence[str]) -> dict[str, dict]:
    """Return each of our models' line keywords by horizon."""
    return {
        m: line_style(m, order)
        | {"lw": 1.1, "zorder": 2 if m == REFERENCE else 3}
        | {k: v for k, v in point_style(m, order).items() if k != "color"}
        for m in order
    }


def _horizon_row(
    axes_at: Callable[[float, float, float, float], Axes],
    top: float,
    *,
    study: str,
    order: Sequence[str],
    by_h: Mapping[str, pd.DataFrame],
    edges: Mapping[str, float | None],
    stand_ins: Mapping[str, str],
    name: str,
    unit: str,
    height_in: float,
) -> None:
    """Draw our relative scores by horizon: on each scale, a panel per chunk.

    The natural scale (F) beside log counts (G), each a panel per chunk
    of `by_h`, a line at `edges` marking where the forecast horizons
    start. A chunk without scores is blank.
    """
    chunks = CHUNKS[study]
    look = _ours_look(order)
    pair_gap, gap = 0.34, 0.62
    width = (
        WIDTH_IN - _LEFT - _RIGHT - gap - pair_gap * 2 * (len(chunks) - 1)
    ) / (2 * len(chunks))
    x = _LEFT
    for column, letter, scale in [
        ("value", "F", name),
        ("value_log", "G", f"{name}\nof log counts"),
    ]:
        for c, chunk in enumerate(chunks):
            ax = axes_at(x, top, width, height_in)
            ax.set_gid(f"horizon:{column}:{chunk}")
            x += width + (pair_gap if c < len(chunks) - 1 else gap)
            if c == 0:
                _letter(ax, letter)
                ax.set_ylabel(f"Relative {scale}", fontsize=_TEXT, labelpad=2)
            source = stand_ins.get(chunk, chunk)
            if source not in by_h:
                _blank(ax)
                continue
            _horizon_panel(
                ax,
                by_h[source],
                column,
                order,
                look,
                height_in=height_in,
                edge=edges[source],
                grey=chunk in stand_ins,
            )
            ax.set_xlabel(f"Horizon ({unit})", fontsize=_TEXT, labelpad=1)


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
    count_scale: str = COUNT_SCALE,
) -> Figure:
    """Plot our models' forecasts against the truth over their scores.

    On top (A), a row per series of `shown` and a column per chunk, with
    every model overlaid on the one time series: at each of the series'
    dates (dotted lines), each model's median (a line in its colour and
    dash) and its central intervals of the study's coverage widths
    (light bands; for a study in `_BANDED`, of those models alone), with
    the truth (black) and the data as of each date (grey). Each y axis
    holds the truth and every model's narrowest interval in full; wider
    intervals are cut at its edge. A synthetic row is one simulation at
    every cut-off, in weeks from the first.

    Below, four panels side by side sharing the model names at the left
    (`_score_block`), a group of rows per chunk, each model's row
    holding a bar for every horizon, the nowcast horizons and the
    forecast horizons (`horizon_part`), scores pooled over levels: WIS
    relative to the random walk nowcast on the natural scale (B) and on
    log(1 + x) counts (C), coverage of the two intervals (D) and the
    forecast bias (E). Under them, relative WIS by horizon on a log
    axis, on the natural scale (F) and on log counts (G), a panel per
    chunk, a line marking where the forecast horizons start.

    Every model of `models` has a row: one without scores is a grey
    band (pending). In a development build a held-out chunk is drawn
    from the development chunk's data, in greys on a grey face
    (`_stand_ins`), to show the room it takes; the paper run never draws
    that, and a chunk it has nothing for is blank. A chunk with forecasts
    but no scores keeps every row as a pending band.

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
        The models, in row and legend order.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk.
    held_out_run : bool
        Whether the run is the paper run.
    count_scale : str
        Scale of the forecast panels' count axes (`COUNT_SCALE`).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    chunks = CHUNKS[study]
    order, sections = group_rows(models, study)
    sc = _chunked(
        scores.loc[scores["model"].isin([REFERENCE, *order])],
        study,
        split,
        held_out_run,
    )
    parts = {c: sc.loc[sc["chunk"] == c] for c in chunks}
    scored = [c for c in chunks if not parts[c].empty]
    drawn = [c for c in chunks if shown.get(c)]
    have = [c for c in chunks if c in scored or c in drawn]
    stand_ins = _stand_ins(study, have, held_out_run)
    styles = {m: model_style(m, order) for m in order}
    colours = {m: styles[m][0] for m in order}
    widths = sorted(STUDY_COVERAGE[study])
    tables = {
        c: {
            p: _table(rows, "ratio", study)
            for p, rows in _by_part(parts[c], study).items()
        }
        for c in scored
    }
    by_h = {c: _by_horizon(parts[c], "ratio", study) for c in scored}
    every = set(sc["model"])
    empty = _empty_rows(
        {c: set(parts[c]["model"]) for c in scored},
        order,
        every,
        stand_ins,
        drawn,
    )
    name = metric_of(parts[scored[0]]).upper() if scored else "WIS"
    # Layout, in inches from the top. The forecast panels, the rows and
    # the panels by horizon grow to fill the page.
    n_rows = max([len(shown.get(c, ())) for c in chunks] + [1])
    labels = _score_labels(study, name, "ratio")
    head, h_head, h_foot = 0.1, 0.24, 0.38
    page = _page(
        study,
        sections,
        len(order),
        labels,
        top=head + _forecast_fixed(study, n_rows),
        below=(h_head, h_foot, _legend_rows(len(order) + 5, 4)),
        forecast=(n_rows, 0.8, 1.3),
        pitch=(0.18, 0.27),
        more=[(1, 0.85, 1.2)],
    )
    panel_h, pitch, h_h = page.sizes
    fig, axes_at = _figure(page.height)
    _figure_letter(fig, "A", 0.02)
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
        banded=_BANDED.get(study),
        stand_ins=stand_ins,
        scale=count_scale,
        starts=_starts(forecasts, order),
    )
    _score_block(
        fig,
        axes_at,
        y,
        study=study,
        order=order,
        colours=colours,
        marked=order,
        bold=False,
        tables=tables,
        groups=PARTS,
        labels=labels,
        stand_ins=stand_ins,
        empty=empty,
        letters="BCDE",
        pitch=pitch,
        x0=0.06,
        x1=WIDTH_IN - _RIGHT,
        sections=sections,
    )
    y += _BLOCK_HEAD + page.rows * pitch + _block_foot(labels) + h_head
    _horizon_row(
        axes_at,
        y,
        study=study,
        order=order,
        by_h=by_h,
        edges={c: _split_edge(parts[c], study) for c in scored},
        stand_ins=stand_ins,
        name=name,
        unit=drawn_horizons(sc, study)[1],
        height_in=h_h,
    )
    handles = [
        Line2D(
            [], [], **line_style(m, order), lw=1.6, label=model_label(m, study)
        )
        for m in order
    ]
    _legend_below(fig, [*handles, *_key(fig, widths)], ncol=4)
    return fig


# --------------------------------------------------------------------------
# Against the hub


def _dash(model: str) -> str:
    """Return a drawn model's dash: its own if it has one, else solid."""
    return model_style(model, [model])[1] if is_ours(model) else "solid"


def _hub_colours(order: Sequence[str], drawn: Sequence[str]) -> dict[str, str]:
    """Return each row's colour: its own, or one of `_DRAWN` if drawn.

    A drawn model without a colour of its own (a hub's model under its
    hub id) takes a spare one, so its forecasts can be told apart.
    """
    out = {m: row_colour(m, order) for m in order}
    spare = (c for c in _DRAWN if c not in set(out.values()))
    for m in drawn:
        if out.get(m, NEUTRAL) == NEUTRAL:
            out[m] = next(spare)
    return out


def _hub_levels(
    scores: pd.DataFrame, study: str, method: str
) -> dict[str, pd.DataFrame]:
    """Return one chunk's compared rows at each level of the hierarchy.

    The hubs' models cover different places, so each level is scored on
    its own. For `common`, as the German hub: at each level, the
    forecasts every model forecasting that level made.
    """
    if scores.empty:
        return {}
    levelled = with_levels(scores, study)
    out = {}
    for level in categories([levelled], "level"):
        rows = levelled.loc[levelled["level"] == level]
        if method == "common":
            rows = common_rows(rows)[0]
        out[level] = rows
    return out


_SIDE_IN: Final = 1.12
"""Width of the panels by horizon beside the hub's rows, in inches."""


def _hub_scores(
    scores: pd.DataFrame,
    study: str,
    split: pd.Timestamp | None,
    held_out_run: bool,
    method: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    """Return the hub figure's rows by chunk and each chunk's levels.

    Where the hub targets one part of the horizons (`_HUB_TARGETS`),
    that part alone is kept. Each chunk's levels are `_hub_levels`.
    """
    if study in _HUB_TARGETS:
        targeted = horizon_part(scores, study) == _HUB_TARGETS[study]
        scores = scores.loc[targeted]
    sc = _chunked(hub_rows(scores), study, split, held_out_run)
    levels = {
        c: _hub_levels(sc.loc[sc["chunk"] == c], study, method)
        for c in CHUNKS[study]
    }
    return sc, levels


def _hub_order(
    compared: Mapping[str, pd.DataFrame],
    expected: Sequence[str],
    how: str,
) -> tuple[list[str], str]:
    """Return the hub figure's rows and the name of its score.

    Every model scored and of `expected` (`paperfigs.rows.hub_models`),
    ranked by the relative score over the levels and chunks of
    `compared`. Without scores, the rows are `expected` (or
    `paperfigs.rows.HUB_OURS`) under WIS.
    """
    if not compared:
        return list(expected or HUB_OURS)[::-1], "WIS"
    pooled = pd.concat(list(compared.values()), ignore_index=True)
    models = hub_models([*pooled["model"].unique(), *expected])
    ranked = [rows for rows in compared.values() if _has_reference(rows)]
    rank = pd.Series(dtype=float)
    if ranked:
        both = pd.concat(ranked, ignore_index=True)
        rank = relative_to_reference(both, how).set_index("model")["value"]
    return row_order(rank, models), metric_of(pooled).upper()


def _hub_look(
    order: Sequence[str],
    marked: Sequence[str],
    drawn: Sequence[str],
    colours: Mapping[str, str],
) -> dict[str, dict]:
    """Return each row's line keywords by horizon.

    The hub's teams grey and thin, ours and the drawn models in their
    colours, the first of `drawn` (the hub's ensemble) heaviest.
    """
    return {
        m: {
            "color": colours[m],
            "lw": 1.9 if m == (drawn or [None])[0] else 1.2,
            "zorder": 4 if m in marked else 2,
        }
        if m in marked
        else {"color": NEUTRAL, "lw": 0.7, "alpha": 0.75, "zorder": 2}
        for m in order
    }


def _hub_horizons(
    axes_at: Callable[[float, float, float, float], Axes],
    spans: Mapping[str, tuple[float, float]],
    *,
    study: str,
    order: Sequence[str],
    look: Mapping[str, Mapping],
    national: Mapping[str, pd.DataFrame],
    stand_ins: Mapping[str, str],
    name: str,
    unit: str,
    letters: tuple[str, str],
) -> None:
    """Draw the national relative score by horizon beside each chunk's rows.

    Within each chunk's `spans`, the natural scale over the log counts.
    A chunk without scores is blank.
    """
    chunks = CHUNKS[study]
    x = WIDTH_IN - _RIGHT - _SIDE_IN
    scales = [("value", name), ("value_log", f"{name},\nlog counts")]
    for c, chunk in enumerate(chunks):
        y0, y1 = spans[chunk]
        each = (y1 - y0 - 0.2) / 2
        for s, (column, scale) in enumerate(scales):
            ax = axes_at(x, y0 + s * (each + 0.2), _SIDE_IN, each)
            ax.set_gid(f"horizon:{column}:{chunk}")
            if c == 0:
                _letter(ax, letters[s], dy=1)
            source = stand_ins.get(chunk, chunk)
            if source not in national:
                _blank(ax)
                continue
            _horizon_panel(
                ax,
                national[source],
                column,
                order,
                look,
                height_in=each,
                edge=None,
                grey=chunk in stand_ins,
            )
            ax.set_ylabel(f"Relative {scale}", fontsize=_TEXT, labelpad=2)
            last = c == len(chunks) - 1 and s == 1
            ax.tick_params(axis="x", labelbottom=last)
            if last:
                ax.set_xlabel(f"Horizon ({unit})", fontsize=_TEXT, labelpad=1)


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
    expected: Sequence[str] = (),
    count_scale: str = COUNT_SCALE,
) -> Figure:
    """Plot the hub's models with ours, each level scored on its own.

    With `forecasts`, `truth` and `shown`, the top block (A) draws the
    `drawn` models (the hub's ensemble and ours) overlaid on one time
    series per place at several forecast dates, as `ours_results` does,
    in the colours of the models' row names below.

    Below, the four score panels of `ours_results` (`_score_block`), a
    group of rows per chunk, one row per model
    (`paperfigs.rows.hub_models`) named at the left and ranked by the
    relative score over the levels and chunks, ours and the drawn
    models in their colours and the hub's other models grey. A row
    holds a bar per level of the study's hierarchy (national, then
    states and age groups, or provinces and zones), each level scored
    on its own (`_hub_levels`): the relative score on the natural scale
    (B) and on log(1 + x) counts (C), coverage of the two intervals (D)
    and the forecast bias (E). By `method` (default
    `HUB_METHODS[study]`): `common` is the ratio of mean WIS to the
    random walk nowcast's on the forecasts every model made at that
    level, as the German hub scored; `pairwise` the pairwise relative
    skill on shared forecasts. A model without forecasts at a level has
    an empty slot there. Where the hub targets one part of the horizons
    (`_HUB_TARGETS`), that part alone is scored.

    Beside each group, the relative score by horizon at the national
    level on the natural scale (F) and on log counts (G): the hub's
    teams grey, ours and the drawn models in their colours, the first of
    `drawn` (the hub's ensemble) heaviest.

    A model of ours without scores in a chunk the hub's models are
    scored in is held out there, and a model of `expected` without any
    scores is pending: its row is a grey band and its name grey. In a
    development build a held-out chunk without any scores is drawn from
    the development chunk's, in greys (`_stand_ins`); the paper run
    never draws that. A chunk with forecasts but no scores keeps every
    row of ours as a pending band.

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
        The models drawn in the top block, the hub's ensemble first.
    observations : pandas.DataFrame, optional
        The study's observations: the data as of each forecast date, and
        the latest release for dates without truth yet.
    expected : sequence of str
        Models of ours given a row even without scores (pending).
    count_scale : str
        Scale of the forecast panels' count axes (`COUNT_SCALE`).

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
    sc, levels = _hub_scores(scores, study, split, held_out_run, method)
    scored = [c for c in chunks if levels[c]]
    groups = (
        categories([with_levels(sc, study)], "level")
        if scored
        else ["national"]
    )
    compared = {
        c: pd.concat(list(levels[c].values()), ignore_index=True)
        for c in scored
    }
    order, name = _hub_order(compared, expected, how)
    # In a study of `ROW_GROUPS`, the real-time rows over the
    # retrospective ones, each group ranked on the same cells.
    order, sections = group_rows(order, study)
    # Only models with a row are drawn, so each is named by its row.
    drawn = [m for m in drawn if m in order]
    marked = [m for m in dict.fromkeys([*HUB_OURS, *drawn]) if m in order]
    colours = _hub_colours(order, marked)
    widths = sorted(STUDY_COVERAGE[study])
    strip = (
        forecasts is not None
        and truth is not None
        and observations is not None
        and shown is not None
        and bool(drawn)
    )
    shown = shown if strip and shown is not None else {}
    have = [c for c in chunks if c in scored or shown.get(c)]
    stand_ins = _stand_ins(study, have, held_out_run)
    tables = {
        c: {lv: _table(rows, how, study) for lv, rows in levels[c].items()}
        for c in scored
    }
    empty = _empty_rows(
        {c: set(compared[c]["model"]) for c in scored},
        [m for m in order if is_ours(m) or m in expected],
        set(sc["model"]),
        stand_ins,
        [c for c in chunks if shown.get(c)],
    )
    # Layout, in inches. The forecast panels and the rows grow to fill
    # the page.
    head = 0.1
    labels = _score_labels(study, name, how)
    n_rows = max([len(shown.get(c, ())) for c in chunks] + [1]) if strip else 0
    page = _page(
        study,
        sections,
        len(order),
        labels,
        top=head + _forecast_fixed(study, n_rows) if strip else 0.0,
        below=(_legend_rows(5 if strip else 0, 5),),
        forecast=(n_rows, 0.7, 1.2),
        pitch=(0.142, 0.2),
    )
    panel_h, pitch = page.sizes
    fig, axes_at = _figure(page.height)
    letters = iter("ABCDEFG")
    y = 0.0
    if strip:
        assert forecasts is not None
        assert truth is not None
        assert observations is not None
        _figure_letter(fig, next(letters), 0.02)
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
            styles={m: (colours[m], _dash(m)) for m in drawn},
            panel_h=panel_h,
            stand_ins=stand_ins,
            scale=count_scale,
            starts=_starts(forecasts, drawn),
        )
    spans = _score_block(
        fig,
        axes_at,
        y,
        study=study,
        order=order,
        colours=colours,
        marked=marked,
        bold=True,
        tables=tables,
        groups=groups,
        labels=labels,
        stand_ins=stand_ins,
        empty=empty,
        letters=[next(letters) for _ in SCORE_PANELS],
        pitch=pitch,
        x0=0.06,
        x1=WIDTH_IN - _RIGHT - _SIDE_IN - 0.56,
        sections=sections,
    )
    _hub_horizons(
        axes_at,
        spans,
        study=study,
        order=order,
        look=_hub_look(order, marked, drawn, colours),
        national={
            c: _by_horizon(levels[c].get("national", sc.iloc[:0]), how, study)
            for c in scored
        },
        stand_ins=stand_ins,
        name=name,
        unit=drawn_horizons(sc, study)[1],
        letters=(next(letters), next(letters)),
    )
    if strip:
        _legend_below(fig, _key(fig, widths), ncol=5)
    return fig
