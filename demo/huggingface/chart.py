"""Plot the counts so far with the nowcast and the forecast."""

from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from triangle import ONE_PLACE, Triangle, said

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
COLOURS = {"nowcast": "#2a78d6", "forecast": "#eb6834"}
"""The first two slots of the repository's categorical palette."""

LATER = "#1baf7a"
"""Counts reported after the nowcast date, the palette's third slot."""

BANDS = ((0.05, 0.95, "90% interval", 0.18), (0.25, 0.75, "50% interval", 0.38))
PANEL = 380
"""Height of one panel, pixels; several are shorter."""


def _rgba(colour: str, alpha: float) -> str:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _hover(
    date: pd.Timestamp,
    counts: dict[pd.Timestamp, float],
    wide: pd.DataFrame,
    last: pd.Timestamp,
    later: pd.Series,
    name: str,
) -> str:
    """Return what is known and estimated of one date."""
    lines = [f"<b>{said(date)}</b>"]
    if date in counts:
        so_far = " so far" if date in wide.index else ""
        lines.append(f"Reported{so_far}: {counts[date]:,.0f}")
    if date in wide.index:
        q = wide.loc[date]
        lines += [
            f"{'Forecast' if date > last else 'Nowcast'}: {q[0.5]:,.0f}",
            f"50% interval: {q[0.25]:,.0f} to {q[0.75]:,.0f}",
            f"90% interval: {q[0.05]:,.0f} to {q[0.95]:,.0f}",
        ]
    if date in later.index:
        lines.append(f"{name}: {later[date]:,.0f}")
    return "<br>".join(lines)


def _place(
    figure: go.Figure, tri: Triangle, i: int, wide: pd.DataFrame, first: int
) -> None:
    """Draw one location's panel; `first` is its first step in view."""
    key = {"showlegend": i == 0}
    at = {"row": i + 1, "col": 1}
    last = tri.dates[-1]
    parts = {
        "nowcast": wide[wide.index <= last],
        # From the last nowcast, so the two bands meet.
        "forecast": wide[wide.index >= last],
    }
    for kind, part in parts.items():
        name, colour = kind.capitalize(), COLOURS[kind]
        for low, high, label, alpha in BANDS:
            figure.add_scatter(
                x=part.index.append(part.index[::-1]),
                y=np.r_[part[high], part[low][::-1]],
                fill="toself",
                fillcolor=_rgba(colour, alpha),
                line={"width": 0},
                mode="lines",
                hoverinfo="skip",
                name=f"{name}, {label}",
                legendgroup=f"{kind}{label}",
                **key,
                **at,
            )
        figure.add_scatter(
            x=part.index,
            y=part[0.5],
            mode="lines",
            line={"color": colour, "width": 2},
            hoverinfo="skip",
            name=f"{name}, median",
            legendgroup=f"{kind}median",
            **key,
            **at,
        )
    dates = tri.dates[first:]
    counts = tri.reported[i, first:]
    settled = dates < wide.index[0]
    for mask, label, fill in (
        (settled, "Reported, settled", INK),
        (~settled, "Reported so far, still filling in", SURFACE),
    ):
        figure.add_scatter(
            x=dates[mask],
            y=counts[mask],
            mode="markers+lines" if fill == INK else "markers",
            line={"color": INK, "width": 1},
            marker={
                "color": fill,
                "size": 5,
                "line": {"color": INK, "width": 1},
            },
            hoverinfo="skip",
            name=label,
            legendgroup=label,
            **key,
            **at,
        )
    later, name = pd.Series(dtype=float), ""
    if tri.later is not None:
        later = tri.later[tri.places[i]]
        later = later[later.index.isin(wide.index)]
        name = f"Reported by {said(tri.latest)}"
        figure.add_scatter(
            x=later.index,
            y=later,
            mode="markers",
            marker={
                "color": LATER,
                "symbol": "diamond",
                "size": 7,
                "line": {"color": SURFACE, "width": 1},
            },
            hoverinfo="skip",
            name=name,
            legendgroup="later",
            **key,
            **at,
        )
    shown = dates.union(wide.index)
    known = dict(zip(dates, counts, strict=True))
    figure.add_scatter(
        x=shown,
        y=wide[0.5].reindex(shown).fillna(pd.Series(counts, dates)),
        mode="markers",
        marker={"opacity": 0, "size": 12},
        customdata=[_hover(d, known, wide, last, later, name) for d in shown],
        hovertemplate="%{customdata}<extra></extra>",
        showlegend=False,
        **at,
    )
    top = max(counts.max(), wide[0.95].max(), later.max() if name else 0, 1)
    title = f"Count per {tri.step}"
    if tri.places != [ONE_PLACE]:
        title = f"{escape(tri.places[i][:40])}<br>{title}"
    figure.update_yaxes(range=[0, top * 1.05], title_text=title, **at)


def draw(tri: Triangle, table: pd.DataFrame) -> go.Figure:
    """Return the plot, a panel per location on one time axis.

    Parameters
    ----------
    tri : Triangle
        The triangle.
    table : pandas.DataFrame
        `model.forecast`'s output.
    """
    n = len(tri.places)
    height = PANEL if n == 1 else 260
    total = height * n + 130
    figure = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.03, 0.5 / n),
    )
    ahead = table["reference_date"].nunique()
    # The nowcast and forecast fill a third or more of the axis.
    settled = len(tri.dates) - int((table["steps_ahead"] <= 0).sum()) // (
        n * table["quantile_level"].nunique()
    )
    first = max(0, settled - max(2 * ahead, 30))
    for i, place in enumerate(tri.places):
        wide = table[table["location"] == place].pivot(
            index="reference_date", columns="quantile_level", values="value"
        )
        _place(figure, tri, i, wide, first)
    axis = {
        "showline": True,
        "linecolor": MUTED,
        "ticks": "outside",
        "tickcolor": MUTED,
        "gridcolor": GRID,
        "zeroline": False,
        "minor": {"ticks": "outside", "ticklen": 3, "tickcolor": MUTED},
    }
    figure.update_xaxes(**axis, nticks=14, tickformat="%-d %b\n%Y")
    figure.update_yaxes(**axis, nticks=9, tickformat=",")
    figure.update_xaxes(title_text="Reference date", row=n, col=1)
    figure.update_layout(
        height=total,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": MUTED, "size": 13, "family": "system-ui, sans-serif"},
        hovermode="x",
        modebar={
            "remove": ["select", "lasso", "zoomIn", "zoomOut", "autoScale"]
        },
        hoverlabel={"bgcolor": SURFACE, "font": {"color": INK}},
        margin={"l": 80, "r": 20, "t": 10, "b": 60},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1 + 12 / (height * n),
            "x": 0,
            "traceorder": "normal",
        },
    )
    return figure
