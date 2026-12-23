"""Plot the counts with each nowcast and forecast over them."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from math import ceil

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from score import NAMES
from triangle import ONE_PLACE, Triangle, said

BLUE_PITTA = (
    *("#2D43AB", "#EFCC48", "#E2682A"),
    *("#D4301F", "#866929", "#070708"),
)
"""The Blue_Pitta palette of the R package birdcolors 1.0.1 (MIT licence,
Benjamin Tonelli). Of its palettes, the one whose two main hues hold apart
best with every common colour blindness."""

NOWCAST, _, FORECAST, ALERT, BEFORE, INK = BLUE_PITTA
COMPLETE = "#B0479B"
MUTED, GRID, LINE, SURFACE = "#5b606b", "#eceef1", "#c9ccd3", "#ffffff"
SO_FAR = "#777c87"
"""The page's colours, all here. The counts and the random walk nowcast are
neutral, told apart by their marks. `BEFORE` is Chronos-3 before fine-tuning,
whose medians are dotted, as brown and orange can look alike. `COMPLETE` is it
given complete counts alone, a purple that holds apart from the others."""

UNTUNED = {
    "complete": ("complete: ", COMPLETE, "dashdot", "7 2 2 2"),
    "base": ("before: ", BEFORE, "dot", "2 3"),
}
"""How Chronos-3 as published is drawn, by its input: the tag of its traces,
its colour, and its line's dash in the plot and in the key."""

KINDS = {"nowcast": NOWCAST, "forecast": FORECAST}
OTHERS = {"simple": ("Random walk nowcast", "dash")}
"""The names and line styles of models drawn as a median alone."""

HISTORY = 30
"""Fewest steps shown before the first nowcast date."""

Runs = Sequence["pd.DataFrame | None"]


def _rgba(colour: str, alpha: float) -> str:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def grid(n: int, narrow: bool = False) -> tuple[int, int]:
    """Return the rows and columns of `n` panels."""
    if narrow:
        return n, 1
    columns = n if n <= 3 else 2 if n == 4 else 3 if n <= 9 else 4
    columns = 5 if n > 16 else columns
    return ceil(n / columns), columns


def _unsettled(tri: Triangle, dates: pd.DatetimeIndex) -> np.ndarray:
    """Return which dates had not settled on the nowcast date."""
    if tri.settles is None:
        return np.ones(len(dates), dtype=bool)
    return np.asarray(dates + pd.Timedelta(days=tri.settles) > tri.cutoff)


def _finals(tris: Sequence[Triangle]) -> pd.DataFrame:
    """Return the final counts known, over every triangle's dates."""
    known = pd.DataFrame()
    for tri in tris:
        if tri.final is not None:
            known = known.combine_first(tri.final)
    return known


def _wide(table: pd.DataFrame, place: str) -> pd.DataFrame:
    return table[table["location"] == place].pivot(
        index="reference_date", columns="quantile_level", values="value"
    )


def _run(
    figure: go.Figure,
    tri: Triangle,
    wide: pd.DataFrame,
    one: bool,
    at: dict,
    model: str = "ours",
) -> None:
    """Draw one nowcast date's nowcast and forecast on a panel.

    `model` is whose they are, a key of `NAMES`.
    """
    tag, own, dash, _ = UNTUNED.get(model, ("", "", "solid", ""))
    last = tri.dates[-1]
    wide = wide[_unsettled(tri, wide.index)]
    parts = {
        "nowcast": wide[wide.index <= last],
        # From the last nowcast, so the two meet.
        "forecast": wide[wide.index >= last],
    }
    # Lighter where several dates' bands meet.
    wide_alpha = 0.16 if one else 0.1
    bands = ((0.05, 0.95, wide_alpha), (0.25, 0.75, 0.3))
    for kind, part in parts.items():
        colour = own or KINDS[kind]
        for low, high, alpha in bands if one else bands[:1]:
            figure.add_scatter(
                x=part.index.append(part.index[::-1]),
                y=np.r_[part[high], part[low][::-1]],
                fill="toself",
                fillcolor=_rgba(colour, alpha),
                line={"width": 0},
                mode="lines",
                hoverinfo="skip",
                name=f"{tag}{kind} {high - low:.0%}",
                **at,
            )
        # The nowcast date itself is the nowcast's to describe.
        told = part.index != last if kind == "forecast" else part.index <= last
        name = kind.capitalize()
        if own:
            name = f"{NAMES[model]}, {kind}"
        if not one:
            name += f" from {said(tri.cutoff, short=True)}"
        figure.add_scatter(
            x=part.index,
            y=part[0.5],
            mode="lines",
            line={
                "color": colour,
                "width": 2,
                "dash": dash,
            },
            customdata=[
                f"{name}: {q[0.5]:,.0f} (90% interval "
                f"{q[0.05]:,.0f} to {q[0.95]:,.0f})"
                if t
                else ""
                for t, (_, q) in zip(told, part.iterrows(), strict=True)
            ],
            hovertemplate="%{customdata}<extra></extra>",
            name=f"{tag}{kind} median",
            **at,
        )


def _dots(
    figure: go.Figure,
    counts: pd.Series,
    name: str,
    final: bool,
    size: int,
    at: dict,
) -> None:
    """Draw counts: final ones filled and joined, others hollow."""
    figure.add_scatter(
        x=counts.index,
        y=counts,
        mode="lines+markers" if final else "markers",
        line={"color": INK, "width": 1},
        marker={
            "color": INK if final else SURFACE,
            "symbol": "circle" if final else "diamond",
            "size": size if final else size + 2,
            "line": {
                "color": INK if final else SO_FAR,
                "width": 1.2 if size > 3 else 1,
            },
        },
        hovertemplate=f"{name}: %{{y:,.0f}}<extra></extra>",
        name=name,
        **at,
    )


def draw(
    tris: Sequence[Triangle],
    tables: Runs,
    others: dict[str, Runs] | None = None,
    narrow: bool = False,
    main: str = "ours",
) -> go.Figure:
    """Return the plot: a panel per location on one time axis.

    Parameters
    ----------
    tris : sequence of Triangle
        The triangle at each nowcast date, oldest first, of the same
        places.
    tables : sequence of pandas.DataFrame or None
        `model.forecast`'s output for each, None before a run.
    others : dict, optional
        Other models' output to draw: `simple`'s medians, and those of
        `UNTUNED`, with their bands.
    narrow : bool
        Whether the panels go one under another, as on a phone.
    main : str
        Whose output `tables` is, a key of `NAMES`.
    """
    others = dict(others or {})
    layers = [(others.pop(k), k, False) for k in UNTUNED if k in others]
    one = len(tris) == 1
    newest = tris[-1]
    places = newest.places
    rows, columns = grid(len(places), narrow)
    figure = make_subplots(
        rows=rows,
        cols=columns,
        shared_xaxes="all",
        subplot_titles=None
        if places == [ONE_PLACE]
        else [escape(p[:40]) for p in places],
        horizontal_spacing=0.12 / columns if columns > 1 else 0,
        vertical_spacing=(0.2 if rows > 3 else 0.14) / rows if rows > 1 else 0,
    )
    done = [t for t in tables if t is not None]
    ahead = max((t["steps_ahead"].max() for t in done), default=0)
    freq = pd.Timedelta(days=7 if newest.step == "week" else 1)
    begin = min(t.dates[-1] - freq * max(2 * ahead, HISTORY) for t in tris)
    begin = max(begin, tris[0].dates[0])
    end = max([t["reference_date"].max() for t in done] or [newest.dates[-1]])
    settled = _finals(tris)
    # Smaller where the points would run into each other.
    dot = 4 if (end - begin) / freq * columns < 200 and not narrow else 2
    for i, place in enumerate(places):
        at = {"row": i // columns + 1, "col": i % columns + 1}
        final = settled.get(place, pd.Series(dtype=float)).dropna()
        final = final[(final.index >= begin) & (final.index <= end)]
        top = [float(final.max()) if len(final) else 0.0, 1.0]
        for tri in tris:
            figure.add_vline(
                x=tri.dates[-1], line={"color": MUTED, "width": 1}, **at
            )
        for runs, model, inner in [*layers, (tables, main, one)]:
            for tri, table in zip(tris, runs, strict=True):
                if table is None or place not in tri.places:
                    continue
                wide = _wide(table, place)
                _run(figure, tri, wide, inner, at, model)
                top.append(wide.loc[_unsettled(tri, wide.index), 0.95].max())
        for key, runs in others.items():
            name, dash = OTHERS[key]
            for tri, table in zip(tris, runs, strict=True):
                if table is None or place not in tri.places:
                    continue
                median = _wide(table, place)[0.5]
                median = median[_unsettled(tri, median.index)]
                figure.add_scatter(
                    x=median.index,
                    y=median,
                    mode="lines",
                    line={"color": INK, "width": 1.5, "dash": dash},
                    hovertemplate=f"{name}: %{{y:,.0f}}<extra></extra>",
                    name=name,
                    **at,
                )
        _dots(figure, final, "Final count", True, dot, at)
        for tri in tris:
            if place not in tri.places:
                continue
            at_place = tri.places.index(place)
            counts = pd.Series(tri.reported[at_place], tri.dates)
            counts = counts[_unsettled(tri, counts.index)]
            counts = counts[counts.index >= begin]
            by = said(tri.cutoff, short=True)
            _dots(figure, counts, f"Reported by {by}", False, dot, at)
            top.append(counts.max() if len(counts) else 0)
        figure.update_yaxes(range=[0, max(top) * 1.05], **at)
    small = columns > 1 or narrow
    axis = {
        "showline": False,
        "ticks": "outside",
        "tickcolor": GRID,
        "gridcolor": GRID,
        "zeroline": False,
        "tickfont": {"size": 11 if small else 12},
    }
    pad = freq * 0.7
    figure.update_xaxes(
        **axis,
        range=[begin - pad, end + pad],
        nticks=max(4, 12 // columns) if not narrow else 5,
        tickformat="%-d %b\n%Y",
        showgrid=False,
        hoverformat="%-d %b %Y",
    )
    if newest.step == "week":
        # On the weeks' own ends: Plotly's fall on Sundays.
        most = 4 if columns > 1 or narrow else 12
        every = ceil(((end - begin) / freq + 1) / most)
        figure.update_xaxes(
            tick0=newest.dates[-1], dtick=every * 7 * 86_400_000
        )
    figure.update_yaxes(
        **axis, nticks=max(4, 9 - 2 * rows) if rows > 1 else 8, tickformat=","
    )
    for row in range(1, rows + 1):
        figure.update_yaxes(
            title_text=f"Count per {newest.step}", row=row, col=1
        )
    figure.update_annotations(
        font={"size": 13, "color": INK}, yshift=2 if rows > 1 else 4
    )
    figure.update_layout(
        autosize=True,
        height=max(340, 210 * rows) if narrow else None,
        showlegend=False,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": MUTED, "size": 12, "family": "system-ui, sans-serif"},
        hovermode="x unified",
        hoverlabel={
            "bgcolor": SURFACE,
            "bordercolor": GRID,
            "font": {"color": INK, "size": 12},
        },
        modebar={
            "remove": ["select", "lasso", "zoomIn", "zoomOut", "autoScale"]
        },
        margin={
            "l": 60,
            "r": 12,
            "t": 12 if places == [ONE_PLACE] else 28,
            "b": 44,
        },
    )
    return figure


def key(one: bool, others: Sequence[str] = (), main: str = "ours") -> str:
    """Return the plot's key, as HTML."""

    def band(colour: str, dash: str = "") -> str:
        fill = _rgba(colour, 0.2)
        return (
            f'<rect x="0" y="1" width="22" height="12" fill="{fill}"/>'
            f'<path d="M0 7H22" stroke="{colour}" stroke-width="2"'
            f"{dash}/>"
        )

    untuned = {
        k: band(colour, f' stroke-dasharray="{dash}"')
        for k, (_, colour, _, dash) in UNTUNED.items()
    }
    what = "median, 50% and 90%" if one else "median and 90%"
    plural = "s" if one else ""
    beside = set(others) & set(UNTUNED)
    ours = f"{NAMES['ours']}, nowcast" if beside else "Nowcast"
    items = [
        (
            f'<path d="M0 7H22" stroke="{INK}"/>'
            f'<circle cx="11" cy="7" r="3" fill="{INK}"/>',
            "Final count",
        ),
        (
            f'<path d="M11 2L16 7L11 12L6 7Z" fill="{SURFACE}" '
            f'stroke="{SO_FAR}" stroke-width="1.5"/>',
            "Reported by the nowcast date",
        ),
        *((untuned[k], NAMES[k]) for k in UNTUNED if k in others),
        *(
            [(untuned[main], f"{NAMES[main]}, {what} interval{plural}")]
            if main in UNTUNED
            else [
                (band(NOWCAST), f"{ours}, {what} interval{plural}"),
                (band(FORECAST), "Forecast"),
            ]
        ),
        (
            f'<path d="M11 0V14" stroke="{MUTED}"/>',
            "Nowcast date",
        ),
    ]
    for other in set(others) & set(OTHERS):
        name, _ = OTHERS[other]
        items.append(
            (
                f'<path d="M0 7H22" stroke="{INK}" stroke-width="1.5" '
                'stroke-dasharray="6 4"/>',
                f"{name}, median",
            )
        )
    return "".join(
        f'<span><svg width="22" height="14" aria-hidden="true">{mark}</svg>'
        f"{name}</span>"
        for mark, name in items
    )
