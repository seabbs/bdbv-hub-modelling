"""Summaries of the grid's training simulations against the German data.

`summary_figure` is the main text's simulation figure: one example
simulation (its reporting triangle, and its final counts against the
counts reported by several nowcast dates) and the distributions across
the training simulations of four groups of summaries (`SUMMARY_PANELS`),
with the German development half's values marked. `layer_figure` draws
one SI figure per layer of the simulator (`LAYERS`): a histogram of each
numeric summary and the shares of each setting's levels.

The simulations are the training rounds' per-outbreak summaries joined
with their settings (`paperpipe realism`), and the German values the
realism step's reference table (`paperpipe.evidence.realism_reference`).

Usage: python -m paperfigs.sim_figures [--sims CSV] [--reference CSV]
    [--counts CSV...] [--example SIM] --out PNG
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from paperfigs.sim_examples import RELEASES, as_of
from paperfigs.style import INK, theme

__all__ = [
    "GERMANY",
    "LAYERS",
    "QUANTILES",
    "SUMMARY_PANELS",
    "german_values",
    "layer_figure",
    "main",
    "quantiles",
    "shares",
    "summary_figure",
    "triangle",
    "waiting_figure",
]

GERMANY: Final[dict[str, dict[str, Any]]] = {
    "Germany national": {"color": "#b8461b", "linestyle": "-", "lw": 1.6},
    "Germany states": {
        "color": "#6250d6",
        "linestyle": (0, (4, 2)),
        "lw": 1.6,
    },
    "Germany ages": {
        "color": "#008300",
        "linestyle": (0, (1.2, 1.4)),
        "lw": 1.8,
    },
}
"""Line style of each German development half series."""

QUANTILES: Final = (0.05, 0.25, 0.5, 0.75, 0.95)
"""The simulations' quantiles each distribution panel shows."""

SIM_COLOUR: Final = "#2a78d6"
"""Colour of the simulations' distributions."""

SUMMARY_PANELS: Final[
    tuple[tuple[str, tuple[tuple[str, str], ...], str, bool], ...]
] = (
    (
        "Growth",
        (
            ("weekly_growth_max", "Largest"),
            ("weekly_growth_sd", "SD"),
        ),
        "Weekly log growth of reported counts",
        False,
    ),
    (
        "Reporting delay",
        (
            ("delay_q50", "Median"),
            ("delay_q90", "90%"),
            ("delay_q99", "99%"),
        ),
        "Delay (days)",
        True,
    ),
    (
        "Share reported by delay",
        (
            ("day0_share", "Day 0"),
            ("after_80_share", "After day 80"),
        ),
        "Share of the final count",
        False,
    ),
    (
        "Revisions",
        (
            ("negative_share", "Negative updates"),
            ("withdrawn", "Withdrawn"),
        ),
        "Share",
        False,
    ),
)
"""The main figure's distribution panels, in order: title, the summaries
(column and row label), the x label and whether the axis is log."""

LAYERS: Final[
    dict[
        str,
        tuple[tuple[tuple[str, str, bool], ...], tuple[tuple[str, str], ...]],
    ]
] = {
    "infections": (
        (
            ("gt_mean", "Generation time mean (days)", True),
            ("r_q05", "R, 5% over days", False),
            ("r_q95", "R, 95% over days", True),
            ("max_growth_14d", "Fastest 14-day growth of onsets (/day)", False),
            ("weekly_growth_max", "Largest weekly log growth, reported", False),
            ("weekly_growth_sd", "SD of weekly log growth, reported", False),
            ("attack_max", "Attack rate, largest stratum", True),
            ("n_peaks", "Major peaks", False),
            ("peak_share", "Peak timing (share of series)", False),
            ("weeks", "Series length (weeks)", False),
        ),
        (
            ("window", "Window"),
            ("path", "R path"),
            ("pattern", "Pattern of onsets"),
            ("gt_family", "Generation time family"),
            ("imports", "Imports"),
            ("mixing", "Mixing"),
        ),
    ),
    "observation": (
        (
            ("incubation_mean", "Infection to reference, mean (days)", True),
            ("incubation_cv", "Infection to reference, CV", False),
            ("ascertainment", "Ascertainment", False),
            ("mean_daily", "Mean daily count, reported", True),
            ("zero_share", "Share of zero days", False),
        ),
        (
            ("observation", "Observation model"),
            ("incubation_family", "Incubation family"),
            ("observation_strata", "Observation by stratum"),
            ("ascertainment_change", "Ascertainment change"),
        ),
    ),
    "delays": (
        (
            ("delay_q50", "Delay median (days)", True),
            ("delay_q90", "Delay 90% (days)", True),
            ("delay_q99", "Delay 99% (days)", True),
            ("delay_mean", "Drawn delay mean (days)", True),
            ("mean_delay", "Mean delay, reported (days)", True),
            ("day0_share", "Share reported on day 0", False),
            ("reported_7d", "Share reported within 7 days", False),
            ("after_80_share", "Share reported after day 80", False),
            ("total_q50", "Infection to report, median (days)", True),
        ),
        (
            ("delay_change", "Delay change"),
            ("delay_family", "Delay family"),
            ("delay_dow", "Delay by weekday"),
            ("delay_form", "Delay form"),
        ),
    ),
    "reporting": (
        (
            ("weekday_amplitude", "Reference weekday amplitude", True),
            ("negative_share", "Share of updates that are negative", False),
            ("withdrawn", "Share of the final count withdrawn", False),
        ),
        (
            ("report_days", "Report days"),
            ("reference_dow", "Reference weekday effect"),
            ("report_dow", "Report weekday effect"),
            ("revisions", "Revisions"),
            ("shocks", "Reporting shocks"),
            ("bursts", "Reporting bursts"),
        ),
    ),
    "strata": (
        (
            ("strata", "Strata", True),
            ("n_places", "Places", True),
            ("n_ages", "Age groups", False),
        ),
        (
            ("layout", "Strata layout"),
            ("strata_link", "Strata link"),
            ("reporting_strata", "Reporting by stratum"),
            ("spread", "Spread between places"),
            ("place_rt", "Place R relation"),
            ("regions", "Regions"),
        ),
    ),
}
"""Each layer's summaries: numeric (column, title, log axis) and factor
(column, title) entries, over the columns the grid's summaries and
settings record."""

MAX_LEVELS: Final = 8
"""Levels a factor panel shows; the rarest beyond are pooled as other."""


def triangle(counts: pd.DataFrame, sim: str) -> pd.DataFrame:
    """Return a simulation's counts by reference week and delay week.

    Parameters
    ----------
    counts : pandas.DataFrame
        The simulator's counts: `outbreak` (`<simulation>-<draw>`),
        `reference_date`, `report_date` and `count`.
    sim : str
        The simulation, `<seed>-<n>`; its first draw is read.

    Returns
    -------
    pandas.DataFrame
        Counts summed over strata, one row per week since the first
        reference date (`reference_week`) and one column per week of
        delay (`delay_week`), zero where nothing is reported.
    """
    one = counts.loc[counts["outbreak"] == f"{sim}-1"]
    ref = pd.to_datetime(one["reference_date"])
    rep = pd.to_datetime(one["report_date"])
    weeks = pd.DataFrame(
        {
            "reference_week": (ref - ref.min()).dt.days // 7,
            "delay_week": (rep - ref).dt.days // 7,
            "count": one["count"].to_numpy(),
        }
    )
    return weeks.pivot_table(
        index="reference_week",
        columns="delay_week",
        values="count",
        aggfunc="sum",
        fill_value=0,
    )


def quantiles(values: pd.Series) -> pd.Series:
    """Return the 5%, 25%, 50%, 75% and 95% points, leaving out missing."""
    return (
        pd.to_numeric(values, errors="coerce")
        .dropna()
        .quantile(list(QUANTILES))
    )


def german_values(reference: pd.DataFrame | None, name: str) -> dict:
    """Return each German series' value of a summary, where it has one."""
    if reference is None or name not in reference.index:
        return {}
    row = reference.loc[name]
    return {
        series: float(row[series])
        for series in GERMANY
        if series in row and pd.notna(row[series])
    }


def shares(values: pd.Series) -> pd.Series:
    """Return each level's share of the simulations, missing as `none`."""
    return (
        values.astype("object")
        .fillna("none")
        .astype(str)
        .value_counts(normalize=True)
    )


def _mark(ax: Axes, value: float, series: str, ys: tuple[float, float]):
    ax.plot([value, value], ys, label=series, **GERMANY[series])


def _german_handles(marked: set[str]) -> list[Line2D]:
    return [
        Line2D([], [], label=s, **GERMANY[s]) for s in GERMANY if s in marked
    ]


def _distribution_panel(
    ax: Axes,
    sims: pd.DataFrame,
    reference: pd.DataFrame | None,
    rows: Sequence[tuple[str, str]],
    xlabel: str,
    log: bool,
) -> set[str]:
    """Draw each summary's quantiles as a row, the German values across."""
    marked: set[str] = set()
    present = [(c, label) for c, label in rows if c in sims]
    for y, (col, _) in enumerate(present):
        q = quantiles(sims[col])
        if log:
            q = q.clip(lower=0.5)
        ax.plot([q[0.05], q[0.95]], [y, y], color=SIM_COLOUR, lw=1.2, alpha=0.7)
        ax.plot(
            [q[0.25], q[0.75]],
            [y, y],
            color=SIM_COLOUR,
            lw=5,
            solid_capstyle="butt",
        )
        ax.plot(
            [q[0.5]],
            [y],
            marker="o",
            ms=5,
            color="white",
            markeredgecolor=SIM_COLOUR,
            ls="none",
        )
        for series, value in german_values(reference, col).items():
            _mark(ax, value, series, (y - 0.3, y + 0.3))
            marked.add(series)
    ax.set_yticks(range(len(present)), [label for _, label in present])
    ax.set_ylim(len(present) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    return marked


def _example_panels(
    ax_tri: Axes, ax_rel: Axes, counts: pd.DataFrame, sim: str
) -> None:
    """Draw the example's reporting triangle and its releases."""
    tri = triangle(counts, sim)
    shown = tri.T.to_numpy().astype(float)
    shown[shown <= 0] = np.nan
    finite = shown[np.isfinite(shown)]
    image = ax_tri.imshow(
        shown,
        origin="lower",
        aspect="auto",
        cmap="Blues",
        norm=LogNorm(vmin=max(finite.min(), 1), vmax=finite.max()),
        extent=(
            -0.5,
            tri.shape[0] - 0.5,
            -0.5,
            tri.shape[1] - 0.5,
        ),
        interpolation="nearest",
    )
    image.set_rasterized(True)
    ax_tri.grid(visible=False)
    ax_tri.set_xlabel("Onset week")
    ax_tri.set_ylabel("Delay (weeks)")
    ax_tri.text(
        0.98,
        0.96,
        "Shade: cases (log scale)",
        transform=ax_tri.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=INK["text"],
    )
    one = counts.loc[counts["outbreak"] == f"{sim}-1"]
    final = as_of(one, None)
    ax_rel.plot(
        final.index, final.to_numpy(), color=INK["ink"], lw=1.1, label="Final"
    )
    start, end = final.index.min(), final.index.max()
    blues = ("#9ecae1", "#4292c6", "#08519c")
    for share, colour in zip(RELEASES, blues, strict=True):
        release = start + (end - start) * share
        known = as_of(one, release)
        ax_rel.plot(
            known.index,
            known.to_numpy(),
            color=colour,
            lw=1.1,
            ls=(0, (4, 2)),
            label=f"Reported by {share:.0%} of the series",
        )
        ax_rel.axvline(release, color=colour, lw=0.6, alpha=0.6)
    positive = final[final > 0]
    if len(positive) and positive.max() / positive.min() > 100:
        ax_rel.set_yscale("log")
    ax_rel.set_ylabel("Daily cases")
    ax_rel.set_xlabel("Onset date")
    ax_rel.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=5))
    ax_rel.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax_rel.xaxis.get_major_locator())
    )
    ax_rel.legend(
        loc="lower left", fontsize=7, handlelength=2.2, framealpha=0.95
    )


def summary_figure(
    sims: pd.DataFrame,
    reference: pd.DataFrame | None,
    counts: pd.DataFrame | None,
    example: str | None,
) -> Figure:
    """Plot an example simulation and the summaries across simulations.

    Parameters
    ----------
    sims : pandas.DataFrame
        One row per training simulation, one column per summary.
    reference : pandas.DataFrame or None
        The German values by summary (index) and series (`GERMANY`
        columns); None marks nothing.
    counts : pandas.DataFrame or None
        The example's counts (`triangle`); None leaves the example out.
    example : str or None
        The example simulation, `<seed>-<n>`.

    Returns
    -------
    matplotlib.figure.Figure
        With an example, A its reporting triangle and B its final counts
        against those reported by three nowcast dates; then one panel per
        group of `SUMMARY_PANELS`, each summary's 5% to 95% and 25% to
        75% ranges and median, with the German values marked.
    """
    with_example = counts is not None and example is not None
    with theme():
        fig = plt.figure(
            figsize=(7.5, 7.6 if with_example else 5.2), layout="constrained"
        )
        rows = 3 if with_example else 2
        grid = fig.add_gridspec(
            rows, 2, height_ratios=[1.15, 1, 1][:rows] if with_example else None
        )
        letters = iter("ABCDEF")
        if with_example:
            ax_tri = fig.add_subplot(grid[0, 0])
            ax_rel = fig.add_subplot(grid[0, 1])
            _example_panels(ax_tri, ax_rel, counts, example)
            ax_tri.set_title(f"{next(letters)}  Reporting triangle", loc="left")
            ax_rel.set_title(
                f"{next(letters)}  Final against reported", loc="left"
            )
        first = 1 if with_example else 0
        marked: set[str] = set()
        for i, (title, panel_rows, xlabel, log) in enumerate(SUMMARY_PANELS):
            ax = fig.add_subplot(grid[first + i // 2, i % 2])
            marked |= _distribution_panel(
                ax, sims, reference, panel_rows, xlabel, log
            )
            ax.set_title(f"{next(letters)}  {title}", loc="left")
        sim_key = [
            Line2D(
                [], [], color=SIM_COLOUR, lw=5, label="Simulations, 25% to 75%"
            ),
            Line2D(
                [],
                [],
                color=SIM_COLOUR,
                lw=1.2,
                alpha=0.7,
                label="5% to 95%",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ms=5,
                color="white",
                markeredgecolor=SIM_COLOUR,
                ls="none",
                label="Median",
            ),
        ]
        handles = sim_key + _german_handles(marked)
        fig.legend(
            handles=handles,
            loc="outside lower center",
            ncol=3,
            fontsize=8,
            handlelength=2.4,
        )
    return fig


def _hist_panel(
    ax: Axes,
    values: pd.Series,
    marks: Mapping[str, float],
    title: str,
    log: bool,
) -> None:
    x = pd.to_numeric(values, errors="coerce").dropna()
    if log:
        x = x.loc[x > 0]
    if x.empty:
        ax.set_visible(False)
        return
    if log and x.max() > x.min():
        bins = np.geomspace(x.min(), x.max(), 31)
        ax.set_xscale("log")
    else:
        bins = 30
    ax.hist(x, bins=bins, color=SIM_COLOUR, alpha=0.55, histtype="stepfilled")
    for series, value in marks.items():
        if log and value <= 0:
            continue
        ax.axvline(value, label=series, **GERMANY[series])
    ax.set_title(title, fontsize=8.5)
    ax.set_yticks([])
    ax.grid(axis="y", visible=False)


def _factor_panel(ax: Axes, values: pd.Series, title: str) -> None:
    share = shares(values)
    if len(share) > MAX_LEVELS:
        kept = share.iloc[: MAX_LEVELS - 1]
        share = pd.concat(
            [kept, pd.Series({"other": share.iloc[MAX_LEVELS - 1 :].sum()})]
        )
    labels = [str(level).replace("_", " ") for level in share.index]
    ax.barh(range(len(share)), share.to_numpy(), color=SIM_COLOUR, alpha=0.8)
    ax.set_yticks(range(len(share)), labels, fontsize=7)
    ax.set_ylim(len(share) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of simulations", fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, fontsize=8.5)


def layer_figure(
    sims: pd.DataFrame, reference: pd.DataFrame | None, layer: str
) -> Figure:
    """Plot one layer's summaries across the training simulations.

    Parameters
    ----------
    sims : pandas.DataFrame
        One row per training simulation, its summaries and settings.
    reference : pandas.DataFrame or None
        The German values (`summary_figure`); a summary with one is
        marked.
    layer : str
        A `LAYERS` key.

    Returns
    -------
    matplotlib.figure.Figure
        A histogram per numeric summary and the shares of each factor's
        levels, for those the simulations record.
    """
    numeric, factors = LAYERS[layer]
    panels = [("numeric", entry) for entry in numeric if entry[0] in sims] + [
        ("factor", entry) for entry in factors if entry[0] in sims
    ]
    if not panels:
        return waiting_figure(f"the {layer} layer's summaries")
    ncol = 3
    nrow = -(-len(panels) // ncol)
    marked: set[str] = set()
    with theme():
        fig, axes = plt.subplots(
            nrow,
            ncol,
            figsize=(7.5, 1.9 * nrow + 0.4),
            layout="constrained",
            squeeze=False,
        )
        for ax, (kind, entry) in zip(axes.ravel(), panels, strict=False):
            if kind == "numeric":
                col, title, log = entry
                marks = german_values(reference, col)
                _hist_panel(ax, sims[col], marks, title, log)
                marked |= set(marks)
            else:
                col, title = entry
                _factor_panel(ax, sims[col], title)
        for ax in axes.ravel()[len(panels) :]:
            ax.set_visible(False)
        if marked:
            fig.legend(
                handles=_german_handles(marked),
                loc="outside lower center",
                ncol=3,
                fontsize=8,
                handlelength=2.4,
            )
    return fig


def waiting_figure(
    what: str = "the grid's training rounds' summaries",
) -> Figure:
    """Return the note a figure shows until its inputs exist."""
    fig, ax = plt.subplots(figsize=(6, 1.2))
    ax.axis("off")
    ax.text(
        0.5,
        0.5,
        f"Not yet available: waits on {what}.",
        ha="center",
        va="center",
    )
    return fig


def _rows_of(counts: pd.DataFrame, outbreak: str) -> pd.DataFrame:
    return counts.loc[counts["outbreak"] == outbreak]


def main(argv: Sequence[str] | None = None) -> None:
    """Draw the main simulation figure, or a note of what it waits on."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--counts", type=Path, nargs="*", default=[])
    parser.add_argument("--example")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.sims is None:
        fig = waiting_figure()
    else:
        sims = pd.read_csv(args.sims, low_memory=False)
        reference = (
            pd.read_csv(args.reference, index_col=0)
            if args.reference is not None
            else None
        )
        counts = None
        if args.counts and args.example:
            wanted = f"{args.example}-1"
            counts = pd.concat(
                _rows_of(pd.read_csv(p), wanted) for p in args.counts
            )
        fig = summary_figure(sims, reference, counts, args.example)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
