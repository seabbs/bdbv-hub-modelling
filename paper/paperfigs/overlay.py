"""Nowcast figures: every model overlaid on one series per panel.

Each panel is one series at one origin (`nowcast_overlay`): the truth,
the data as of the origin, and every model's median and central interval
on the same axes, so models are compared on the same data. Models keep
their colours and dashes (`paperfigs.style.model_style`) and are named
once, in a compact key above the panels in the order given. Nothing else
is written inside the figure but panel letters and each panel's short
label (its origin or place).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from matplotlib.ticker import FuncFormatter, MaxNLocator
from nowcasteval.labels import model_label

from paperfigs.style import DASHES, INK, TRUTH, TYPE, WIDTH_IN, model_style

__all__ = [
    "INTERVAL",
    "data_as_of",
    "forecast_quantiles",
    "nowcast_overlay",
    "overlay_quantiles",
]

INTERVAL: Final = (0.05, 0.95)
"""The central interval drawn around each median: 90%."""

_WIDTH_IN: Final = WIDTH_IN
_PANEL_IN: Final = 1.75
_SIZE: Final = {
    "tick": TYPE["text"],
    "head": TYPE["text"],
    "letter": TYPE["letter"],
}
_DATA: Final = "#8a8984"
"""Colour of the data as of the origin, a dashed line."""

_KEY_COLUMNS: Final = 3
"""Columns of the key: as many as the longest model names fit the page."""

_CLIP: Final = 2.0
"""How far above the truth and the data a panel's y axis may run to hold
the nowcasts."""


def forecast_quantiles(
    one: pd.DataFrame, levels: Mapping[str, float]
) -> pd.DataFrame:
    """Return a forecast's quantiles at named levels by target date.

    Parameters
    ----------
    one : pandas.DataFrame
        One model's forecast of one series at one origin, as samples or
        quantiles.
    levels : Mapping[str, float]
        Column name to quantile level.

    Returns
    -------
    pandas.DataFrame
        Indexed by target date, a column per level; a quantile forecast
        without a level leaves it missing.
    """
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
        {name: wide.get(round(q, 4), np.nan) for name, q in levels.items()},
        index=wide.index,
    )


def data_as_of(
    observations: pd.DataFrame,
    origin: pd.Timestamp,
    first: pd.Timestamp,
    last: pd.Timestamp,
) -> pd.DataFrame:
    """Return the latest release on or before `origin`, `first` to `last`.

    Parameters
    ----------
    observations : pandas.DataFrame
        One series' releases, with `as_of_date` and `target_date`.
    origin : pandas.Timestamp
        The forecast date.
    first, last : pandas.Timestamp
        The target dates kept.

    Returns
    -------
    pandas.DataFrame
        The release's rows of those dates, by target date.
    """
    before = observations.loc[observations["as_of_date"] <= origin]
    seen = before.loc[before["as_of_date"] == before["as_of_date"].max()]
    seen = seen.loc[seen["target_date"].between(first, last)]
    return seen.sort_values("target_date")


def overlay_quantiles(one: pd.DataFrame) -> pd.DataFrame:
    """Return a forecast's median and `INTERVAL` bounds by target date.

    Columns `lower`, `median` and `upper` (see `forecast_quantiles`).
    """
    return forecast_quantiles(
        one,
        {"lower": INTERVAL[0], "median": 0.5, "upper": INTERVAL[1]},
    )


def _series(
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    origin: pd.Timestamp,
    location: str,
    stratum: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return a panel's forecasts, truth and data as of its origin."""
    fc = forecasts.loc[
        (forecasts["location"] == location)
        & (forecasts["stratum"] == stratum)
        & (forecasts["origin_date"] == origin)
    ]
    obs = observations.loc[observations["location"] == location]
    if "stratum" in obs.columns:
        obs = obs.loc[obs["stratum"] == stratum]
    tr = truth.loc[
        (truth["location"] == location) & (truth["stratum"] == stratum)
    ].dropna(subset=["truth"])
    span = fc["target_date"] if not fc.empty else pd.Series([origin])
    lo, hi = span.min(), span.max()
    seen = data_as_of(obs, origin, lo, hi)
    tr = tr.loc[tr["target_date"].between(lo, hi)]
    return fc, tr.sort_values("target_date"), seen


def _draw(
    ax: Axes,
    fc: pd.DataFrame,
    tr: pd.DataFrame,
    seen: pd.DataFrame,
    models: Sequence[str],
) -> float:
    """Draw a panel and return the top of its y axis.

    The axis holds the truth and the data, and the nowcasts up to
    `_CLIP` times those, so one wide interval does not flatten the panel.
    """
    core = [1.0, *tr["truth"], *seen["value"]]
    edge = []
    for k, model in enumerate(models):
        q = overlay_quantiles(fc.loc[fc["model"] == model])
        if q.empty:
            continue
        edge += [*q["median"].dropna(), *q["upper"].dropna()]
        colour, dash = model_style(model, models)
        if q[["lower", "upper"]].notna().all().all():
            ax.fill_between(
                q.index,
                q["lower"],
                q["upper"],
                color=colour,
                alpha=0.09,
                lw=0,
                zorder=2 + 0.01 * k,
            )
            for bound in ("lower", "upper"):
                ax.plot(
                    q.index,
                    q[bound],
                    color=colour,
                    lw=0.4,
                    alpha=0.5,
                    zorder=3 + 0.01 * k,
                )
        ax.plot(
            q.index,
            q["median"],
            color=colour,
            lw=1.1,
            ls=DASHES[dash],
            zorder=4 + 0.01 * k,
            gid=f"median:{model}",
        )
    ax.plot(
        seen["target_date"],
        seen["value"],
        color=_DATA,
        lw=0.9,
        ls=(0, (3, 1.5)),
        zorder=5,
        gid="data",
    )
    ax.plot(
        tr["target_date"],
        tr["truth"],
        color=TRUTH,
        lw=1.1,
        zorder=6,
        gid="truth",
    )
    high = float(np.nanmax(core))
    return 1.08 * min(max([high, *edge]), _CLIP * high)


def _key(fig: Figure, models: Sequence[str]) -> None:
    """Name the truth, the data and each model once, above the panels."""
    handles = [
        Line2D([], [], color=TRUTH, lw=1.1, label="Truth"),
        Line2D(
            [],
            [],
            color=_DATA,
            lw=0.9,
            ls=(0, (3, 1.5)),
            label="Data as of the origin",
        ),
    ]
    for model in models:
        colour, dash = model_style(model, models)
        handles.append(
            Line2D(
                [],
                [],
                color=colour,
                lw=1.3,
                ls=DASHES[dash],
                label=model_label(model),
            )
        )
    height = fig.get_figheight()
    legend = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.045, 1 - 0.04 / height),
        ncol=_KEY_COLUMNS,
        fontsize=_SIZE["tick"],
        handlelength=2.0,
        columnspacing=1.4,
        labelspacing=0.3,
        borderaxespad=0.0,
        borderpad=0.0,
    )
    legend.set_gid("key")
    for text, handle in zip(legend.get_texts(), handles, strict=True):
        if handle.get_label() in {model_label(m) for m in models}:
            text.set_color(handle.get_color())


def nowcast_overlay(
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    models: Sequence[str],
    rows: Sequence[tuple[pd.Timestamp, str, str, str]],
    *,
    ncol: int = 3,
    sharey: bool = False,
) -> Figure:
    """Draw one panel per series and origin, with every model overlaid.

    Each panel shows the truth (black), the data as of the origin
    (grey, dashed) and each model's median with its 90% interval, in the
    model's colour and dash, in the order of `models`. The models are
    named once, in a key above the panels.

    Parameters
    ----------
    forecasts, observations : pandas.DataFrame
        One study's forecasts (quantiles or samples) and observations.
    truth : pandas.DataFrame
        `rolling_truth` output.
    models : sequence of str
        The models to overlay, in a fixed order.
    rows : sequence of tuple
        `(origin, location, stratum, label)` of each panel.
    ncol : int
        Panels in a row.
    sharey : bool
        Whether the panels share a y axis (panels of one series).

    Returns
    -------
    matplotlib.figure.Figure
        The panels.
    """
    n = len(rows)
    ncol = max(1, min(ncol, n))
    nrow = -(-n // ncol)
    key_rows = -(-(len(models) + 2) // _KEY_COLUMNS)
    top = 0.1 + 0.15 * key_rows + 0.3
    bottom, left, right = 0.32, 0.5, 0.1
    gap_x, gap_y = (0.16 if sharey else 0.42), 0.62
    height = top + nrow * _PANEL_IN + (nrow - 1) * gap_y + bottom
    width = (_WIDTH_IN - left - right - (ncol - 1) * gap_x) / ncol
    fig = plt.figure(figsize=(_WIDTH_IN, height))
    first: Axes | None = None
    tops: list[float] = []
    for k, (origin, location, stratum, label) in enumerate(rows):
        r, c = divmod(k, ncol)
        x = left + c * (width + gap_x)
        y = bottom + (nrow - 1 - r) * (_PANEL_IN + gap_y)
        ax = fig.add_axes(
            (x / _WIDTH_IN, y / height, width / _WIDTH_IN, _PANEL_IN / height),
            sharey=first if sharey else None,
        )
        first = first or ax
        ax.set_gid(f"panel:{k}")
        fc, tr, seen = _series(
            forecasts, observations, truth, origin, location, stratum
        )
        top_of = _draw(ax, fc, tr, seen, models)
        tops.append(top_of)
        ax.axvline(origin, color=INK["muted"], lw=0.5, ls=(0, (1, 2)), zorder=1)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=INK["grid"], lw=0.5)
        ax.set_ylim(0, max(tops) if sharey else top_of)
        ax.margins(x=0.02)
        ax.tick_params(labelsize=_SIZE["tick"], width=0.5, length=2.5)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.xaxis.set_major_locator(
            mdates.AutoDateLocator(minticks=2, maxticks=4)
        )
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        if sharey and c:
            ax.tick_params(axis="y", labelleft=False)
        ax.annotate(
            "ABCDEFGHIJKLMNOP"[k],
            (0, 1),
            xycoords="axes fraction",
            xytext=(-1, 15),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=_SIZE["letter"],
            fontweight="bold",
            color=INK["ink"],
            annotation_clip=False,
        )
        ax.annotate(
            label,
            (0, 1),
            xycoords="axes fraction",
            xytext=(10, 14),
            textcoords="offset points",
            va="top",
            ha="left",
            fontsize=_SIZE["head"],
            color=INK["text"],
            annotation_clip=False,
            gid="panel-label",
        )
    _key(fig, models)
    return fig
