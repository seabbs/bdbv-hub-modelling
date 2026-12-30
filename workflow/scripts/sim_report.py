"""A self-contained HTML report on the science of simulated rounds.

From the batches themselves (`sims/`), the per-outbreak summaries
(`grid_summaries.py outbreaks`), the German development half and the
paper's reference values (`paper/data/reference-values.csv`):

1. a gallery of example outbreaks across the grid's regimes, each with
   infections, R and effective R by stratum, expected onsets and reported
   cases, the counts as known at three cut-offs against the final counts,
   the reporting triangle and the delay distribution over time;
2. by layer, the drawn settings and the outcomes, each against the German
   national value (development half) and the reference values where one
   exists;
3. the structure of the reporting delays (`flowlib.delay_structure`):
   over time, by weekday, between strata and with the release cadence,
   each stratum's delays week by week (how they move together, follow
   the counts and burst, and the delay's noise by part),
   against the German development half's, the BDBV releases' and the
   Sierra Leone Ebola line list's onset to test delays
   (`delays`, written by the `delay_reference` rule);
4. flags: attack rates above 1, redrawn draws and why, and the sim-realism
   audit's odd combinations.

    uv run python workflow/scripts/sim_report.py germany \
        <COVID-19_hospitalizations.csv> <split_date> <out.csv>
    uv run python workflow/scripts/sim_report.py diseases <out.csv> \
        <reference-values.csv> <outbreaks.csv> [...]
    uv run python workflow/scripts/sim_report.py delays \
        <COVID-19_hospitalizations.csv> <split_date> <daily.csv> \
        <max_delay> <out.json> [<sierra_leone_ebola_data.csv>]
    uv run python workflow/scripts/sim_report.py render <out.html> <title> \
        <reference-values.csv> <germany.csv> <delays.json> \
        <name>=<sims_dir>:<outbreaks.csv> [...]
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bdbvhub.sierra_leone_blocks import (
    check_sha256,
    read_linelist,
    realdata_sierra_leone,
)
from nowcastgermany.data import hub_changes
from nowcastutils.releases import cumulative_first_release

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
import grid_summaries as gs
from flowlib import delay_structure as ds

DEV_FIRST = "2021-04-06"
"""The first German reference date used, as the sim-realism audit."""

INK = "#1f2933"
MUTED = "#8a94a0"
DE_COLOUR = "#c2410c"
SIM_COLOUR = "#2a78d6"
REF_COLOUR = "#1baf7a"
BDBV_COLOUR = "#7c3aed"
SL_COLOUR = "#0f766e"

# --- Germany ---------------------------------------------------------------


def german_series(wide: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """Return each German series as changes by reference and report date.

    Changes after 80 days are at 81 days (`hub_changes`).
    """
    long = hub_changes(wide).rename(columns={"change": "count"})
    ref = pd.to_datetime(long["date"])
    long = long.assign(
        reference_date=ref,
        report_date=ref + pd.to_timedelta(long["delay"], unit="D"),
    )
    return dict(tuple(long.groupby(["location", "age_group"])))


def germany(triangle: Path, split: str) -> pd.DataFrame:
    """Return the German development half's series statistics.

    Reference dates from `DEV_FIRST` to the day before `split`. Delay
    quantiles are within 80 days; `after_80_share` (`gs.series_stats`,
    read for the simulations too) is the rest. One row
    per statistic: the national series, and the medians over states and
    over age groups.
    """
    wide = pd.read_csv(triangle)
    wide = wide.loc[(wide["date"] >= DEV_FIRST) & (wide["date"] < split)]
    rows = []
    for (loc, age), c in german_series(wide).items():
        within = c.loc[c["delay"] <= 80]
        s = gs.series_stats(c)
        s |= {
            k: v
            for k, v in gs.series_stats(within).items()
            if k.startswith("delay_q")
        }
        if loc == "DE" and age == "00+":
            kind = "national"
        elif age == "00+":
            kind = "states"
        elif loc == "DE":
            kind = "ages"
        else:
            continue
        rows += [
            {"kind": kind, "statistic": k, "value": v} for k, v in s.items()
        ]
    long = pd.DataFrame(rows)
    return long.groupby(["kind", "statistic"], as_index=False)["value"].median()


def germany_delay_rows(wide: pd.DataFrame, split: str) -> pd.DataFrame:
    """Return the German states' changes in the development half.

    As `flowlib.delay_structure` reads them: `stratum` (the state),
    `ref`, `rep` and `count`, for reference dates from `DEV_FIRST` to the
    day before `split`. The states are the national series' children.
    """
    wide = wide.loc[(wide["date"] >= DEV_FIRST) & (wide["date"] < split)]
    parts = [
        pd.DataFrame(
            {
                "stratum": loc,
                "ref": c["reference_date"],
                "rep": c["report_date"],
                "count": c["count"],
            }
        )
        for (loc, age), c in german_series(wide).items()
        if age == "00+" and loc != "DE"
    ]
    return pd.concat(parts, ignore_index=True)


def bdbv_delay_rows(daily: pd.DataFrame, max_delay: int) -> pd.DataFrame:
    """Return the BDBV provinces' changes from one release to the next.

    From the hub's daily onsets by release (`daily.csv`, with `cutoff`):
    each province and onset date's count at each release less its count
    at the one before, as `stratum`, `ref` (onset date), `rep` (release)
    and `count`. The usable releases are those the backtests use: a
    cumulative first release (more than `max_delay` days before the next
    release's cut-off, `nowcastutils.releases.cumulative_first_release`)
    is left out. The country is the provinces' total, not a stratum.
    Onset dates before the first usable release are left out, as their
    delays are not seen.
    """
    dump = cumulative_first_release(daily, max_delay)
    d = daily.loc[(daily["location"] != "CD") & (daily["vintage"] != dump)]
    wide = d.pivot_table(
        index=["location", "onset_date"],
        columns="vintage",
        values="observed",
        aggfunc="sum",
    ).fillna(0)
    change = wide.diff(axis=1)
    change.iloc[:, 0] = wide.iloc[:, 0]
    long = change.reset_index().melt(
        id_vars=["location", "onset_date"],
        var_name="vintage",
        value_name="count",
    )
    long = long.loc[
        (long["count"] != 0) & (long["onset_date"] >= wide.columns[0])
    ]
    return pd.DataFrame(
        {
            "stratum": long["location"],
            "ref": pd.to_datetime(long["onset_date"]),
            "rep": pd.to_datetime(long["vintage"]),
            "count": long["count"],
        }
    ).reset_index(drop=True)


def sierra_leone_delay_rows(linelist: Path) -> pd.DataFrame:
    """Return the Sierra Leone line list's cases by district.

    Fang et al.'s line list (`bdbvhub.sierra_leone_blocks.read_linelist`):
    each district, onset date and sample test date's cases, as
    `stratum`, `ref` (onset date), `rep` (test date) and `count`. The
    country is the districts' total, not a stratum.
    """
    lines = read_linelist(linelist)
    keys = ["district", "onset_date", "report_date"]
    n = lines.groupby(keys).size().rename("count").reset_index()
    return pd.DataFrame(
        {
            "stratum": n["district"],
            "ref": pd.to_datetime(n["onset_date"]),
            "rep": pd.to_datetime(n["report_date"]),
            "count": n["count"],
        }
    )


def _entry(short: str, label: str, rows: pd.DataFrame) -> dict:
    s = ds.structure(rows)
    return {
        "short": short,
        "label": label,
        "structure": s,
        "scalars": ds.scalars(s),
        "curves": ds.curves(s),
    }


def delay_reference(
    triangle: Path,
    split: str,
    daily: Path,
    max_delay: int,
    linelist: Path | None = None,
) -> dict:
    """Return the German, BDBV and Sierra Leone delays to compare with.

    Germany: the hub's triangle in the development half, the states as
    the national series' children (`germany_delay_rows`). BDBV: the
    hub's usable releases (a cumulative first release left out, with
    the backtests' `max_delay`), the provinces as the country's children
    (`bdbv_delay_rows`). Sierra Leone, given its `linelist`: onset to
    sample test, the districts as the country's children
    (`sierra_leone_delay_rows`). Each as `flowlib.delay_structure` gives
    it.
    """
    wide = pd.read_csv(triangle)
    out = {
        "germany": _entry(
            "Germany",
            "Germany (development half, states)",
            germany_delay_rows(wide, split),
        ),
        "bdbv": _entry(
            "BDBV",
            "BDBV (hub releases, provinces)",
            bdbv_delay_rows(pd.read_csv(daily), max_delay),
        ),
    }
    if linelist is not None:
        out["sierra_leone"] = _entry(
            "SL",
            "Sierra Leone Ebola (onset to test, districts)",
            sierra_leone_delay_rows(linelist),
        )
    return out


# --- Reading the rounds ----------------------------------------------------


def read_sources(args: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return the outbreaks, their failed draws and each round's folder.

    The outbreaks are the summaries joined to their settings.
    """
    outs, fails, dirs = [], [], {}
    for arg in args:
        name, paths = arg.split("=", 1)
        sims, summary = paths.split(":", 1)
        sims = Path(sims)
        dirs[name] = sims
        summ = pd.read_csv(summary)
        settings = pd.concat(
            [pd.read_csv(p) for p in sorted(sims.glob("settings-*.csv"))],
            ignore_index=True,
        )
        settings = settings.loc[:, ~settings.columns.duplicated()]
        keep = [c for c in settings.columns if c not in summ.columns]
        d = summ.merge(
            settings[["outbreak", *keep]].rename(columns={"strata": "layout"}),
            on="outbreak",
            how="left",
        )
        if "strata" in settings and "layout" not in d:
            d = d.merge(
                settings[["outbreak", "strata"]].rename(
                    columns={"strata": "layout"}
                ),
                on="outbreak",
            )
        outs.append(d.assign(round=name))
        for p in sorted(sims.glob("failures-*.csv")):
            f = pd.read_csv(p, usecols=lambda c: c in FAILURE_COLUMNS)
            fails.append(f.assign(round=name))
    out = derived(pd.concat(outs, ignore_index=True).copy())
    failures = (
        pd.concat(fails, ignore_index=True)
        if fails
        else pd.DataFrame(columns=[*FAILURE_COLUMNS, "round"])
    )
    return out, failures, dirs


FAILURE_COLUMNS = ("outbreak", "try", "reason", "window", "path")


def _sum(x: object) -> float:
    if isinstance(x, str):
        return float(sum(float(p) for p in x.split(";") if p not in ("", "NA")))
    return float(x)


def report_weekdays_n(d: pd.DataFrame) -> pd.Series:
    """Return each outbreak's weekdays with reports.

    Independent strata that report on different days are `mixed`: the
    outbreak reports on as many weekdays as its most frequent stratum
    (`stratum_report_weekdays`, strata `|` separated).
    """
    days = d.get("report_weekdays", pd.Series("all", index=d.index)).astype(str)
    own = d.get("stratum_report_weekdays", pd.Series("", index=d.index))
    days = days.where(days != "mixed", own.astype(str))
    return days.map(
        lambda x: max(
            7 if s in ("all", "nan", "") else len(s.split(";"))
            for s in x.split("|")
        )
    )


def derived(d: pd.DataFrame) -> pd.DataFrame:
    """Add the columns the report reads that the summaries do not have."""
    d = d.copy()
    d["variants"] = d.get(
        "variant_at", pd.Series(np.nan, index=d.index)
    ).notna()
    d["population_total"] = d.get(
        "population", pd.Series(np.nan, index=d.index)
    ).map(_sum)
    d["report_weekdays_n"] = report_weekdays_n(d)
    d["sparse_reporting"] = d["report_weekdays_n"] <= 2
    d["max_delay_days"] = pd.to_numeric(d.get("max_delay"), errors="coerce")
    d["leaves"] = d.get("n_places", 1) * d.get("n_ages", 1)
    d["nesting_depth"] = d.get("layout", pd.Series("", index=d.index)).map(
        {"single": 0, "places": 1, "ages": 1, "places_ages": 2}
    )
    d["waves_per_year"] = d["n_peaks"] / (d["weeks"] / 52)
    return d


# --- Figures ---------------------------------------------------------------


def png(fig) -> str:
    """Return a figure as an <img> with the PNG inline."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img alt="" src="data:image/png;base64,{data}">'


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=7, colors=INK)
    ax.title.set_fontsize(9)


def outbreak_figure(counts: pd.DataFrame, latent: pd.DataFrame):
    """Return the six panels of one example outbreak."""
    fig, axes = plt.subplots(3, 3, figsize=(14, 9.6))
    latent = latent.assign(date=pd.to_datetime(latent["date"]))
    c = counts.assign(
        reference_date=pd.to_datetime(counts["reference_date"]),
        report_date=pd.to_datetime(counts["report_date"]),
    )
    strata = sorted(latent["location"].unique())
    many = len(strata) > 8
    colours = plt.get_cmap("tab10")
    inf = latent.pivot_table(
        index="date", columns="location", values="infections", aggfunc="sum"
    )
    ax = axes[0, 0]
    for i, s in enumerate(strata):
        ax.plot(
            inf.index,
            inf[s],
            lw=0.8 if many else 1.3,
            color=MUTED if many else colours(i % 10),
            label=None if many else s,
        )
    if many:
        ax.plot(inf.index, inf.sum(axis=1), color=INK, lw=1.5, label="all")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_title(f"Infections by stratum ({len(strata)})")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    ax = axes[0, 1]
    for col, ls in (("r", "-"), ("reff", "--")):
        p = latent.pivot_table(
            index="date", columns="location", values=col, aggfunc="mean"
        )
        for i, s in enumerate(strata[:8]):
            if s in p:
                ax.plot(
                    p.index,
                    p[s],
                    ls=ls,
                    lw=1,
                    color=MUTED if many else colours(i % 10),
                )
    ax.axhline(1, color=INK, lw=0.6)
    ax.set_ylim(0, min(4, max(1.5, float(latent["r"].max(skipna=True)) + 0.2)))
    ax.set_title("R (solid) and effective R (dashed)")
    ax = axes[0, 2]
    daily = latent.groupby("date")["onsets"].sum()
    final = c.groupby("reference_date")["count"].sum()
    ax.plot(daily.index, daily, color=MUTED, lw=1.2, label="expected onsets")
    ax.plot(final.index, final, color=SIM_COLOUR, lw=1, label="reported, final")
    ax.set_title("Expected onsets and reported cases by reference date")
    ax.legend(fontsize=6, frameon=False)
    ax = axes[1, 0]
    ax.plot(final.index, final, color=INK, lw=1.4, label="final")
    lo, hi = c["reference_date"].min(), c["reference_date"].max()
    for i, share in enumerate((0.4, 0.65, 0.9)):
        cut = lo + (hi - lo) * share
        known = c.loc[c["report_date"] <= cut]
        known = known.groupby("reference_date")["count"].sum()
        ax.plot(
            known.index,
            known,
            lw=1,
            color=plt.get_cmap("Blues")(0.45 + 0.2 * i),
            label=f"known at {cut:%d %b}",
        )
        ax.axvline(cut, color=MUTED, lw=0.5, ls=":")
    ax.set_title("Counts as known at three cut-offs")
    ax.legend(fontsize=6, frameon=False)
    ax = axes[1, 1]
    delay = (c["report_date"] - c["reference_date"]).dt.days
    tri = (
        c.assign(delay=delay)
        .pivot_table(
            index="delay",
            columns="reference_date",
            values="count",
            aggfunc="sum",
        )
        .fillna(0)
    )
    ax.imshow(
        np.log1p(tri.clip(lower=0).to_numpy()),
        aspect="auto",
        origin="lower",
        cmap="viridis",
        interpolation="nearest",
        extent=(0, tri.shape[1], tri.index.min() - 0.5, tri.index.max() + 0.5),
    )
    ax.set_xlabel("reference day", fontsize=7)
    ax.set_ylabel("delay (days)", fontsize=7)
    ax.set_title("Reporting triangle, log(1 + count)")
    ax = axes[1, 2]
    block = (c["reference_date"] - lo).dt.days // 28
    cmap = plt.get_cmap("Blues")
    nb = int(block.max()) + 1
    top = 0
    for b, part in c.assign(delay=delay).groupby(block):
        by = part.groupby("delay")["count"].sum()
        if by.sum() <= 0:
            continue
        cum = by.sort_index().cumsum() / by.sum()
        top = max(top, gs.delay_quantile(by, 0.99))
        ax.step(
            cum.index,
            cum,
            where="post",
            lw=1,
            color=cmap(0.3 + 0.7 * b / max(nb - 1, 1)),
        )
    ax.set_xlim(0, max(top, 7))
    ax.set_title("Delay CDF by 4-week reference block (darker later)")
    structure = ds.structure(
        c.rename(
            columns={
                "location": "stratum",
                "reference_date": "ref",
                "report_date": "rep",
            }
        ),
        parent=ds.sim_parent,
    )
    if structure is not None:
        weekly_delay_panel(
            axes[2, 0], structure["by_ref"], "Delay by reference week"
        )
        weekly_delay_panel(
            axes[2, 1], structure["by_rel"], "Delay by release week"
        )
        strata_panel(axes[2, 2], structure["strata"])
    for a in axes.flat:
        _style(a)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def weekly_delay_panel(ax, weekly: dict, title: str) -> None:
    """Draw a weekly delay summary: its mean, median and 10 to 90%."""
    x = pd.to_datetime(pd.Series(weekly["week"]))
    num = {
        k: pd.to_numeric(pd.Series(weekly[k]), errors="coerce")
        for k in ("mean", "q10", "q50", "q90")
    }
    ax.fill_between(
        x, num["q10"], num["q90"], color=SIM_COLOUR, alpha=0.18, lw=0,
        step="mid", label="10 to 90%",
    )  # fmt: skip
    ax.step(x, num["q50"], where="mid", color=SIM_COLOUR, lw=1, label="median")
    ax.plot(x, num["mean"], color=INK, lw=1.4, label="mean")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("delay (days)", fontsize=7)
    ax.set_title(title)
    ax.legend(fontsize=6, frameon=False)


def strata_panel(ax, strata: list[dict], top: int = 12) -> None:
    """Draw each stratum's 10 to 90% delay, median and mean.

    The total first, then each parent with its children (the `top`
    first).
    """
    rows = [r for r in strata if r["mean"] is not None][:top]
    for i, r in enumerate(rows):
        colour = INK if r["level"] != "child" else SIM_COLOUR
        ax.plot([r["q10"], r["q90"]], [i, i], color=colour, lw=1.2, alpha=0.6)
        ax.plot(r["q50"], i, "|", color=colour, ms=8)
        ax.plot(r["mean"], i, "o", color=colour, ms=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(
        [("  " if r["level"] == "child" else "") + r["name"] for r in rows]
    )
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("delay (days): 10 to 90%, median |, mean o", fontsize=7)
    ax.set_title("Delay by stratum (total, parents, children)")


def bands_of(
    refs: pd.DataFrame, quantity: str
) -> list[tuple[str, float, float]]:
    """Return (disease, low, high) of a quantity, in the summaries' units.

    One band per disease, from the lowest to the highest of its rows' low,
    central and high values. A `*` marks a disease with a median or a
    serial interval among its rows.
    """
    r = refs.loc[refs["quantity"] == quantity]
    out = []
    for disease, rows in r.groupby("disease", sort=False):
        vals, starred = [], False
        for _, row in rows.iterrows():
            v = pd.to_numeric(
                pd.Series([row.get(k) for k in ("low", "central", "high")]),
                errors="coerce",
            ).dropna()
            if not len(v):
                continue
            if quantity == "growth_rate":
                if row["unit"] == "days":
                    v = np.log(2) / v
                elif row["unit"] == "per week":
                    v = v / 7
            measure = str(row.get("measure", ""))
            starred |= (
                "median" in measure.lower() or "serial" in measure.lower()
            )
            vals += list(v)
        if vals:
            label = f"{disease}{'*' if starred else ''}"
            out.append((label, float(min(vals)), float(max(vals))))
    return out


def hist_panel(ax, values, title, de=None, bands=(), log=False, clip=None):
    """Draw a statistic's histogram, with Germany and the reference bands."""
    v = pd.to_numeric(values, errors="coerce").dropna()
    if clip is not None:
        v = v.clip(*clip)
    if log:
        v = v[v > 0]
        bins = (
            np.logspace(np.log10(v.min()), np.log10(v.max()), 40)
            if len(v)
            else 10
        )
        ax.set_xscale("log")
    else:
        bins = 40
    full = v
    if len(v):
        hidden = ""
        if not log:
            # The middle 99%, so a few extremes do not squash the rest.
            lo, hi = np.quantile(v, [0.005, 0.995])
            pad = 0.05 * (hi - lo) if hi > lo else 1
            ax.set_xlim(lo - pad, hi + pad)
            out = (v < lo) | (v > hi)
            if out.any():
                hidden = f" ({int(out.sum())} outside)"
            v = v[~out]
        ax.hist(v, bins=bins, color=SIM_COLOUR, alpha=0.75)
        title += hidden
    ymax = ax.get_ylim()[1]
    xmax = ax.get_xlim()[1]
    note = ""
    if de is not None and np.isfinite(de):
        pct = 100 * (full < de).mean() if len(full) else np.nan
        ax.axvline(de, color=DE_COLOUR, lw=1.6)
        note = f"  DE {de:.3g} (p{pct:.0f})"
    for i, (label, lo, hi) in enumerate(bands):
        y = ymax * (1.02 + 0.07 * i)
        ax.plot(
            [lo, hi] if hi > lo else [lo],
            [y, y] if hi > lo else [y],
            color=REF_COLOUR,
            lw=2.5,
            marker="|" if hi > lo else "o",
            ms=4,
        )
        ax.text(
            min(hi, xmax), y, f" {label}", fontsize=6, va="center", color=INK
        )
    if bands:
        ax.set_ylim(0, ymax * (1.1 + 0.07 * len(bands)))
    ax.set_title(title + note)
    _style(ax)


def bar_panel(ax, values, title):
    """Draw the shares of a categorical setting or outcome."""
    s = values.astype(str).value_counts(normalize=True).sort_index()
    ax.barh(s.index, s.to_numpy(), color=SIM_COLOUR)
    ax.set_title(title)
    ax.set_xlim(0, 1)
    _style(ax)


# --- Sections --------------------------------------------------------------

REGIMES = [
    ("early window", lambda d: d["window"] == "early"),
    ("endemic window", lambda d: d["window"] == "endemic"),
    ("established window", lambda d: d["window"] == "established"),
    ("multi-wave", lambda d: d["pattern"] == "multi-wave"),
    ("oscillating path", lambda d: d["path"] == "oscillating"),
    ("sharp rise and fall", lambda d: d["path"] == "rise_fall_sharp"),
    ("controlled", lambda d: d["path"] == "controlled"),
    ("decline", lambda d: d["path"] == "decline"),
    ("variants", lambda d: d["variants"]),
    ("attack rate above 1", lambda d: d["attack_max"] > 1),
    ("backlog shock", lambda d: d.get("shocks") == "backlog"),
    ("outage shock", lambda d: d.get("shocks") == "outage"),
    (
        "slow delays (top 10% mean delay)",
        lambda d: d["delay_mean"] >= d["delay_mean"].quantile(0.9),
    ),
    (
        "longest delay window",
        lambda d: d["max_delay_days"] == d["max_delay_days"].max(),
    ),
    (
        "delay that varies smoothly",
        lambda d: d["delay_change"].astype(str).str.contains("smooth"),
    ),
    (
        "step change in delay",
        lambda d: d["delay_change"].astype(str).str.contains("steps"),
    ),
    ("large nested system", lambda d: d["leaves"] == d["leaves"].max()),
    (
        "places, independent",
        lambda d: (
            (d["layout"] == "places") & (d.get("strata_link") == "independent")
        ),
    ),
    (
        "ages, linked",
        lambda d: (d["layout"] == "ages") & (d.get("strata_link") == "linked"),
    ),
    ("weekly reporting", lambda d: d["report_days"] == "weekly"),
    ("fixed report days", lambda d: d["report_days"] == "fixed_days"),
    ("revisions", lambda d: d["revisions"] == "yes"),
    (
        "strong reference weekday effect",
        lambda d: (
            d["weekday_amplitude"] >= d["weekday_amplitude"].quantile(0.95)
        ),
    ),
    ("fewer than 100 cases", lambda d: d["reported"] < 100),
]


def pick_gallery(d: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """One outbreak per regime: the lowest id that matches, none twice."""
    seen, out = set(), []
    for label, rule in REGIMES:
        try:
            m = d.loc[rule(d).fillna(False).astype(bool)]
        except (KeyError, TypeError):
            continue
        m = m.loc[~m["outbreak"].isin(seen)].sort_values("outbreak")
        if len(m):
            o = m.iloc[0]
            seen.add(o["outbreak"])
            out.append((label, o))
    return out


RANDOM_SEED = 20261122
"""The random gallery's seed, so reruns show the same outbreaks."""


def pick_random(d: pd.DataFrame, k: int = 24) -> list[tuple[str, pd.Series]]:
    """`k` outbreaks drawn at random (seeded), not chosen by regime."""
    d = d.sort_values(["round", "outbreak"]).reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_SEED)
    rows = sorted(rng.choice(len(d), size=min(k, len(d)), replace=False))
    return [(f"random {i + 1}", d.iloc[r]) for i, r in enumerate(rows)]


def _n_items(x: object) -> int:
    """Return how many values a settings cell holds (`;`-separated)."""
    if isinstance(x, str):
        return sum(p not in ("", "NA") for p in x.split(";"))
    return 0 if pd.isna(x) else 1


def _any_true(x: object) -> bool:
    """Return whether any of a settings cell's values is true."""
    return any(
        p.strip().upper() in ("TRUE", "1", "1.0") for p in str(x).split(";")
    )


SHARES = [
    ("R path", lambda d: d["path"]),
    ("window", lambda d: d["window"]),
    ("place R relation", lambda d: d["place_rt"]),
    ("strata link", lambda d: d["strata_link"]),
    ("spread", lambda d: d["spread"]),
    (
        "R shifts",
        lambda d: (
            d["shift_at"]
            .map(_n_items)
            .clip(upper=3)
            .map({0: "0", 1: "1", 2: "2", 3: "3+"})
        ),
    ),
    (
        "a reactive shift",
        lambda d: (
            d["shift_reactive"].map(_any_true).map({True: "yes", False: "no"})
        ),
    ),
    ("variants", lambda d: d["variants"].map({True: "yes", False: "no"})),
    ("reporting shocks", lambda d: d["shocks"]),
    (
        "R at its 95% over days",
        lambda d: pd.cut(
            d["r_q95"],
            [0, 1.5, 3, 6, np.inf],
            labels=["below 1.5", "1.5 to 3", "3 to 6", "above 6"],
        ).astype(str),
    ),
]
"""The round-wide shares: what each outbreak's R path is made of."""


def shares(d: pd.DataFrame) -> str:
    """Return the shares of R path kinds, shifts, shocks and relations."""
    rows = []
    for name, of in SHARES:
        try:
            x = of(d)
        except KeyError:
            continue
        counts = x.fillna("none").astype(str).value_counts()
        for level, n in counts.items():
            rows.append(
                f"<tr><td>{html.escape(name)}</td><td>{html.escape(level)}</td>"
                f"<td>{n}</td><td>{n / len(d):.0%}</td></tr>"
            )
            name = ""
    return (
        "<table><tr><th>setting</th><th>level</th><th>outbreaks</th>"
        "<th>share</th></tr>" + "".join(rows) + "</table>"
    )


def gallery(picks: list[tuple[str, pd.Series]], dirs: dict) -> str:
    """Return the figures of the outbreaks in `picks`."""
    parts = []
    cache: dict = {}
    for label, o in picks:
        seed = o["outbreak"].split("-")[0]
        sims = dirs[o["round"]]
        if (sims, seed) not in cache:
            counts = pd.read_csv(sims / f"counts-{seed}.csv.gz")
            counts = counts.loc[counts["outbreak"].str.endswith("-1")]
            counts = counts.assign(outbreak=counts["outbreak"].str[:-2])
            cache = {
                (sims, seed): (
                    dict(tuple(counts.groupby("outbreak"))),
                    dict(
                        tuple(
                            pd.read_csv(sims / f"latent-{seed}.csv.gz").groupby(
                                "outbreak"
                            )
                        )
                    ),
                )
            }
        counts, latent = cache[(sims, seed)]
        if o["outbreak"] not in counts or o["outbreak"] not in latent:
            continue
        fig = outbreak_figure(counts[o["outbreak"]], latent[o["outbreak"]])
        facts = (
            f"{o['window']} window, {o['path']} path, {o['pattern']}; "
            f"{o.get('layout')} ({int(o['leaves'])} strata, "
            f"{o.get('strata_link')}); {o['weeks']:.0f} weeks; "
            f"GT mean {o['gt_mean']:.1f} d; attack {o['attack_max']:.2f}; "
            f"reporting {o['report_days']}, "
            f"delay mean {o['delay_mean']:.1f} d, "
            f"max delay {o['max_delay_days']:.0f} d, "
            f"change {o['delay_change']}; "
            f"shocks {o.get('shocks')}; revisions {o['revisions']}; "
            f"withdrawals {o.get('withdrawals')}; "
            f"bursts {o.get('bursts')}; ascertainment "
            f"{o.get('ascertainment_change')} "
            f"({o.get('ascertainment_change_strata')}, counts "
            f"{o.get('ascertainment_counts')}); R change "
            f"{o.get('rt_change')}; incubation change "
            f"{o.get('incubation_change')}; "
            f"{o['reported']:.0f} cases"
        )
        parts.append(
            f"<h3>{html.escape(label)}: {o['outbreak']} ({o['round']})</h3>"
            f"<p class=facts>{html.escape(facts)}</p>{png(fig)}"
        )
    return "\n".join(parts)


LAYERS = [
    (
        "Layer 1: infections",
        [
            (
                "gt_mean",
                "Generation time mean (days)",
                "generation_time",
                False,
            ),
            ("r_q95", "R, 95% over days", "R", False),
            ("r_q05", "R, 5% over days", None, False),
            (
                "max_growth_14d",
                "Fastest 14-day growth of onsets (/day)",
                "growth_rate",
                False,
            ),
            (
                "weekly_growth_max",
                "Largest weekly log growth, reported",
                None,
                False,
            ),
            ("weekly_growth_sd", "Weekly log growth sd, reported", None, False),
            ("attack_max", "Attack rate, largest stratum", None, True),
            ("waves_per_year", "Major peaks per year", None, False),
            ("peak_share", "Peak timing (share of series)", None, False),
        ],
        [
            "window",
            "path",
            "pattern",
            "gt_family",
            "variants",
            "imports",
            "mixing",
        ],
    ),
    (
        "Layer 2: observation",
        [
            (
                "incubation_mean",
                "Infection to reference, mean (days)",
                "incubation",
                False,
            ),
            ("incubation_cv", "Infection to reference, CV", None, False),
            ("ascertainment", "Ascertainment", None, False),
            ("mean_daily", "Mean daily count, reported", None, True),
            ("zero_share", "Share of zero days", None, False),
        ],
        [
            "observation",
            "incubation_family",
            "obs_strata",
            "observation_strata",
            "ascertainment_change",
            "ascertainment_change_switch",
            "ascertainment_counts",
            "incubation_change",
            "incubation_change_strata",
        ],
    ),
    (
        "Layer 3: reporting delays",
        [
            (
                "delay_mean",
                "Drawn reporting delay mean (days)",
                "reporting_delay",
                False,
            ),
            ("delay_q50", "Delay median (days)", None, False),
            ("delay_q90", "Delay 90% (days)", None, False),
            ("delay_q99", "Delay 99% (days)", None, False),
            ("day0_share", "Share reported on day 0", None, False),
            ("mean_delay", "Mean delay, reported (days)", None, False),
            ("total_q50", "Infection to report, median (days)", None, False),
            ("total_q90", "Infection to report, 90% (days)", None, False),
            ("total_q99", "Infection to report, 99% (days)", None, False),
        ],
        [
            "delay_change",
            "max_delay_days",
            "delay_family",
            "delay_dow",
            "delay_places",
            "delay_jitter",
            "delay_change_switch",
            "delay_counts",
            "delay_strata_noise",
        ],
    ),
    (
        "Layer 4: reporting system",
        [
            ("weekday_amplitude", "Reference weekday amplitude", None, True),
            (
                "negative_share",
                "Share of updates that are negative",
                None,
                False,
            ),
            ("withdrawn", "Share of the final count withdrawn", None, False),
        ],
        [
            "report_days",
            "report_weekdays_n",
            "reference_dow",
            "report_dow",
            "revisions",
            "withdrawals",
            "correction_release",
            "one_offs",
            "problem_spread",
            "quality_change",
            "shocks",
            "bursts",
        ],
    ),
    (
        "Layer 5: strata and aggregation",
        [
            ("leaves", "Strata (leaves)", None, False),
            ("nesting_depth", "Nesting depth", None, False),
        ],
        [
            "layout",
            "strata_link",
            "reporting_strata",
            "spread",
            "place_rt",
            "delay_change_strata",
            "ascertainment_change_strata",
            "quality_change_strata",
        ],
    ),
]


def layers(d: pd.DataFrame, de: pd.DataFrame, refs: pd.DataFrame) -> str:
    """Return the settings and outcomes by layer."""
    national = de.loc[de["kind"] == "national"].set_index("statistic")["value"]
    parts = []
    for title, numeric, factors in LAYERS:
        n = len(numeric)
        cols = 3
        rows = -(-n // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3.1 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, (col, label, ref, log) in zip(axes, numeric, strict=False):
            if col not in d:
                ax.set_visible(False)
                continue
            bands = bands_of(refs, ref) if ref else ()
            hist_panel(
                ax, d[col], label, de=national.get(col), bands=bands, log=log
            )
        for ax in axes[n:]:
            ax.set_visible(False)
        fig.tight_layout()
        present = [f for f in factors if f in d]
        fig2, axes2 = plt.subplots(
            -(-len(present) // 4), 4, figsize=(14, 2.4 * -(-len(present) // 4))
        )
        axes2 = np.atleast_1d(axes2).ravel()
        for ax, f in zip(axes2, present, strict=False):
            bar_panel(ax, d[f], f)
        for ax in axes2[len(present) :]:
            ax.set_visible(False)
        fig2.tight_layout()
        parts.append(f"<h3>{title}</h3>{png(fig)}{png(fig2)}")
    return "\n".join(parts)


DISEASE_SUMMARIES = [
    (col, label, ref)
    for _, numeric, _ in LAYERS
    for col, label, ref, _ in numeric
    if ref
]
"""The summaries with published values, as (column, label, quantity)."""


def diseases(d: pd.DataFrame, refs: pd.DataFrame) -> pd.DataFrame:
    """Return each summary's simulated range against published values.

    One row per summary of `DISEASE_SUMMARIES` in `d`: its label, its
    5%, 50% and 95% points over the outbreaks, each disease's band
    (`bands_of`) and the sources' DOIs, for the SI's disease table.
    """
    rows = []
    for col, label, quantity in DISEASE_SUMMARIES:
        v = pd.to_numeric(d.get(col), errors="coerce")
        v = pd.Series(v).dropna()
        if not len(v):
            continue
        q5, q50, q95 = np.quantile(v, [0.05, 0.5, 0.95])
        bands = bands_of(refs, quantity)
        dois = refs.loc[refs["quantity"] == quantity, "source_doi"]
        rows.append(
            {
                "summary": label,
                "sim_q5": q5,
                "sim_q50": q50,
                "sim_q95": q95,
                "published": "; ".join(
                    f"{name} {lo:.3g} to {hi:.3g}" for name, lo, hi in bands
                ),
                "sources": "; ".join(dict.fromkeys(dois.dropna().astype(str))),
            }
        )
    return pd.DataFrame(rows)


def _fmt(x: float) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:.3g}"


def germany_table(de: pd.DataFrame, d: pd.DataFrame) -> str:
    """Return the table of Germany's statistics against the simulations'."""
    wide = de.pivot(index="statistic", columns="kind", values="value")
    rows = []
    for stat, r in wide.iterrows():
        v = (
            pd.to_numeric(d[stat], errors="coerce").dropna()
            if stat in d
            else pd.Series(dtype=float)
        )
        q = np.quantile(v, [0.05, 0.5, 0.95]) if len(v) else [np.nan] * 3
        pct = 100 * (v < r.get("national")).mean() if len(v) else np.nan
        rows.append(
            f"<tr><td>{stat}</td>"
            + "".join(
                f"<td>{_fmt(r.get(k, np.nan))}</td>"
                for k in ("national", "states", "ages")
            )
            + f"<td>{' / '.join(_fmt(x) for x in q)}</td>"
            + f"<td>{'—' if np.isnan(pct) else f'p{pct:.0f}'}</td></tr>"
        )
    return (
        "<table><tr><th>Statistic</th><th>DE national</th>"
        "<th>DE states, median</th><th>DE ages, median</th>"
        "<th>Sims 5 / 50 / 95%</th><th>DE national's percentile</th></tr>"
        + "".join(rows)
        + "</table>"
    )


ODD = [
    (
        "Reporting on 1 or 2 days a week and a reference-day weekday effect",
        lambda d: d["sparse_reporting"] & (d["reference_dow"] == "yes"),
    ),
    (
        "Infections above 50% of the population (largest stratum)",
        lambda d: d["attack_max"] > 0.5,
    ),
    (
        "Shocks in an endemic window",
        lambda d: (d["shocks"] != "none") & (d["window"] == "endemic"),
    ),
    (
        "Revisions and reporting on 1 or 2 days a week",
        lambda d: (d["revisions"] == "yes") & d["sparse_reporting"],
    ),
    (
        "Early window and an oscillating or multi-wave path",
        lambda d: (
            (d["window"] == "early")
            & d["path"].isin(["oscillating", "multi_wave"])
        ),
    ),
    (
        "Fewer than 100 cases in the whole outbreak",
        lambda d: d["reported"] < 100,
    ),
    ("More than 1 million cases", lambda d: d["reported"] > 1e6),
    (
        "Maximum delay longer than half the series",
        lambda d: d["max_delay_days"] > d["weeks"] * 7 / 2,
    ),
    (
        "Population under 50,000 and ascertainment above 0.5",
        lambda d: (d["population_total"] < 5e4) & (d["ascertainment"] > 0.5),
    ),
    ("Mean delay above 21 days", lambda d: d["delay_mean"] > 21),
    (
        "Mean delay above 14 days and series under 12 weeks",
        lambda d: (d["delay_mean"] > 14) & (d["weeks"] < 12),
    ),
    (
        "Delay change on a series under 10 weeks",
        lambda d: (d["delay_change"] != "static") & (d["weeks"] < 10),
    ),
    (
        "Variant on a series under 16 weeks",
        lambda d: d["variants"] & (d["weeks"] < 16),
    ),
    ("R above 10 (95% over days)", lambda d: d["r_q95"] > 10),
    ("Effective R above 3 (95% over days)", lambda d: d["reff_q95"] > 3),
]


def _ids(d: pd.DataFrame, k: int = 5) -> str:
    return ", ".join(sorted(d["outbreak"])[:k])


def flags(d: pd.DataFrame, failures: pd.DataFrame) -> str:
    """Return the flags: attack rates above 1, redraws, odd combinations."""
    out = []
    high = d.loc[d["attack_max"] > 1]
    novar = high.loc[~high["variants"]]
    tab = pd.crosstab(
        high["window"],
        high["variants"].map({True: "variants", False: "no variants"}),
    )
    out.append(
        "<h3>Attack rate above 1</h3>"
        f"<p>{len(high)} of {len(d)} outbreaks "
        f"({len(high) / len(d):.1%}) infect "
        "more than their population in at least one stratum. "
        "Infections count every infection in the series, from the latent "
        "step's start, over the stratum's population. "
        "Immune-escape variants return immune people to the susceptible pool, "
        "so an outbreak with variants can pass 1 by reinfection. "
        f"Without variants it should not: {len(novar)} do "
        f"({_ids(novar, 10) or 'none'}).</p>" + tab.to_html(border=0)
    )
    draws = len(d) + len(failures)
    reasons = (
        failures["reason"]
        .astype(str)
        .str.replace(r":.*", ":", regex=True)
        .value_counts()
    )
    rows = "".join(
        f"<tr><td>{html.escape(r)}</td><td>{n}</td>"
        f"<td>{n / max(draws, 1):.1%}</td></tr>"
        for r, n in reasons.items()
    )
    tries = (
        d["tries"].value_counts().sort_index() if "tries" in d else pd.Series()
    )
    designs = (
        d["designs"].value_counts().sort_index()
        if "designs" in d
        else pd.Series()
    )
    out.append(
        "<h3>Redrawn draws</h3>"
        f"<p>{len(failures)} draws were redrawn, of {draws} drawn. "
        "Rounds simulated before the redraw fix also redrew draws with fewer "
        "than 10 cases; since it, only failed or empty draws are redrawn.</p>"
        "<table><tr><th>Reason</th><th>Draws</th><th>Share of draws</th></tr>"
        f"{rows}</table>"
        f"<p>Tries of the kept draw: {tries.to_dict()}. "
        f"Designs: {designs.to_dict()}.</p>"
    )
    rows = []
    for label, rule in ODD:
        try:
            m = d.loc[rule(d).fillna(False).astype(bool)]
        except KeyError:
            continue
        rows.append(
            f"<tr><td>{html.escape(label)}</td><td>{len(m)}</td>"
            f"<td>{len(m) / len(d):.1%}</td><td>{_ids(m)}</td></tr>"
        )
    out.append(
        "<h3>Odd combinations</h3>"
        "<table><tr><th>Combination</th><th>n</th><th>Share</th>"
        "<th>First outbreaks</th></tr>" + "".join(rows) + "</table>"
    )
    return "\n".join(out)


# --- The structure of the delays -------------------------------------------


def sim_structures(dirs: dict) -> list[dict]:
    """Return each outbreak's delay scalars and curves, first draw.

    `flowlib.delay_structure` of every outbreak in each round's batches,
    strata nested by `delay_structure.sim_parent`.
    """
    out = []
    for name, sims in dirs.items():
        for path in sorted(Path(sims).glob("counts-*.csv.gz")):
            counts = pd.read_csv(path)
            counts = counts.loc[counts["outbreak"].str.endswith("-1")]
            counts = counts.rename(
                columns={
                    "location": "stratum",
                    "reference_date": "ref",
                    "report_date": "rep",
                }
            )
            for oid, rows in counts.groupby("outbreak"):
                st = ds.structure(rows, parent=ds.sim_parent)
                if st is None:
                    continue
                out.append(
                    {
                        "round": name,
                        "outbreak": oid[:-2],
                        "mean": st["overall"]["mean"],
                        "scalars": ds.scalars(st),
                        "curves": ds.curves(st),
                    }
                )
    return out


CURVES = [
    ("cdf", "Share reported by delay", "delay (days)", ds.DELAY_POINTS),
    (
        "delay_time",
        "Mean delay over the series, over its mean",
        "tenth of the series",
        range(1, ds.TIME_BINS + 1),
    ),
    (
        "ref_delay",
        "Mean delay by reference weekday, less the mean (days)",
        "weekday of reference",
        WEEKDAYS := ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"),
    ),
    ("refdow", "Counts by reference weekday, over the mean", "weekday",
     WEEKDAYS),
    ("repdow", "Counts by report weekday, over the mean", "weekday",
     WEEKDAYS),
    ("release_days", "Share of releases on each weekday", "weekday",
     WEEKDAYS),
    (
        "gaps",
        "Share of gaps between releases",
        "days between releases (8 is 8 or more)",
        range(1, ds.GAP_BINS + 1),
    ),
]  # fmt: skip
"""The delay curves the report compares: key, title, x label, x."""

SCALARS = [
    ("mean", "Mean delay (days)"),
    ("delay_drift", "Week-to-week variation of the mean delay (CV)"),
    ("delay_trend", "Mean delay, last third less first (days)"),
    ("dow_delay", "Range of the mean delay over weekdays (days)"),
    ("release_weekdays", "Weekdays with releases"),
    ("wait", "Days waiting for the next release"),
    ("wait_share", "Share of the delay waiting for a release"),
    ("strata_spread", "Spread of the strata's mean delays (sd, days)"),
    ("strata_corr", "Strata's weekly mean delays, mean correlation"),
    ("strata_corr_min", "Lowest stratum's mean correlation"),
    ("share7_sd", "Largest stratum's sd of weekly share by day 7"),
    ("counts_slope", "Mean delay on log daily count (days)"),
    ("counts_corr", "Mean delay with log daily count (r)"),
    ("share1_counts_corr", "Share by day 1 with log daily count (r)"),
    ("burst_ratio", "Largest weekly first report over final"),
    ("withdrawn_share", "Share of final cases ever withdrawn"),
    ("withdrawn_max", "Largest stratum's share withdrawn"),
    ("noise_time", "Delay noise: share common to strata"),
    ("noise_strata", "Delay noise: share fixed by stratum"),
    ("noise_residual", "Delay noise: share by stratum and week"),
    ("strata_count_corr", "Strata's log weekly counts (r)"),
    ("count_share_sd", "Sd of strata's log shares of the count"),
]
"""The delay numbers the report compares: key and title."""

REF_STYLES = {
    "germany": (DE_COLOUR, "-"),
    "bdbv": (BDBV_COLOUR, "--"),
    "sierra_leone": (SL_COLOUR, ":"),
}


def curves_figure(structs: list[dict], reference: dict):
    """Return the delay curves against the reference data sets'.

    The simulations' median, 50% and 90%, one panel each on an even grid.
    """
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.8))
    axes = axes.ravel()
    for ax, (key, title, xlab, xs) in zip(axes, CURVES, strict=False):
        m = np.array(
            [
                [np.nan if v is None else v for v in s["curves"][key]]
                for s in structs
            ],
            dtype=float,
        ).reshape(len(structs), len(xs))
        x = np.arange(len(xs))
        if len(structs):
            with warnings.catch_warnings():
                # A point no outbreak has is left empty.
                warnings.simplefilter("ignore", RuntimeWarning)
                q = np.nanquantile(m, [0.05, 0.25, 0.5, 0.75, 0.95], 0)
            ax.fill_between(
                x,
                q[0],
                q[4],
                color=SIM_COLOUR,
                alpha=0.12,
                lw=0,
                label="simulations, 90%",
            )
            ax.fill_between(
                x,
                q[1],
                q[3],
                color=SIM_COLOUR,
                alpha=0.25,
                lw=0,
                label="simulations, 50%",
            )
            ax.plot(x, q[2], color=SIM_COLOUR, lw=1.6,
                    label="simulations, median")  # fmt: skip
        for name, (colour, ls) in REF_STYLES.items():
            entry = reference.get(name)
            if not entry or not entry.get("curves"):
                continue
            y = [np.nan if v is None else v for v in entry["curves"][key]]
            ax.plot(x, y, color=colour, ls=ls, lw=1.6,
                    label=entry["label"])  # fmt: skip
        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in xs], fontsize=6)
        ax.set_xlabel(xlab, fontsize=7)
        ax.set_title(title)
        _style(ax)
    for ax in axes[len(CURVES) :]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", fontsize=8,
               frameon=False, bbox_to_anchor=(0.98, 0.08))  # fmt: skip
    fig.tight_layout()
    return fig


def scalars_figure(structs: list[dict], reference: dict):
    """Return the delay numbers' histograms with the reference data sets'."""
    rows = -(-len(SCALARS) // 4)
    fig, axes = plt.subplots(rows, 4, figsize=(14, 2.6 * rows))
    axes = axes.ravel()
    for ax in axes[len(SCALARS) :]:
        ax.set_visible(False)
    for ax, (key, title) in zip(axes, SCALARS, strict=False):
        v = pd.Series(
            [s["mean"] if key == "mean" else s["scalars"].get(key)
             for s in structs], dtype=float,
        ).dropna()  # fmt: skip
        if len(v):
            lo, hi = np.quantile(v, [0.005, 0.995])
            ax.hist(v.clip(lo, hi), bins=30, color=SIM_COLOUR, alpha=0.75)
        notes = []
        for name, (colour, ls) in REF_STYLES.items():
            entry = reference.get(name)
            if not entry or not entry.get("structure"):
                continue
            ref = (
                entry["structure"]["overall"]["mean"]
                if key == "mean"
                else (entry.get("scalars") or {}).get(key)
            )
            if ref is None:
                continue
            ax.axvline(ref, color=colour, ls=ls, lw=1.6)
            pct = 100 * (v < ref).mean() if len(v) else np.nan
            short = entry.get("short", name)
            notes.append(f"{short} {ref:.3g} (p{pct:.0f})")
        ax.set_title(title + ("\n" + ", ".join(notes) if notes else ""))
        _style(ax)
    fig.tight_layout()
    return fig


STRATA_PANELS = [
    ("mean", "Mean delay by stratum (days)"),
    ("share7", "Share reported by day 7"),
    ("counts", "Mean delay against log daily count"),
    ("first_ratio", "First report over final count"),
    ("rel_count", "Weekly count over the stratum's mean"),
]
"""The panels of each data set's strata, week by week: key and title."""


def strata_figure(reference: dict):
    """Return each data set's strata's delays week by week.

    A row per data set (`structure`'s `by_stratum`): each stratum's mean
    delay, share by day 7, first-report-to-final ratio and count a day
    over its mean by reference week, and its weekly mean delay against
    its log daily count. None
    with no data set's strata.
    """
    sets = [
        e
        for e in reference.values()
        if e and (e.get("structure") or {}).get("by_stratum")
    ]
    if not sets:
        return None
    fig, axes = plt.subplots(
        len(sets), len(STRATA_PANELS), figsize=(16, 3.2 * len(sets))
    )
    axes = np.atleast_2d(axes)
    for row, entry in zip(axes, sets, strict=True):
        by = entry["structure"]["by_stratum"]
        weeks = pd.to_datetime(by["week"])
        colours = plt.cm.tab20(np.linspace(0, 1, max(len(by["strata"]), 2)))
        for ax, (key, title) in zip(row, STRATA_PANELS, strict=True):
            for line, colour in zip(by["strata"], colours, strict=False):
                if key == "counts":
                    x = np.array(line["log_count"], dtype=float)
                    y = np.array(line["mean"], dtype=float)
                    ax.scatter(x, y, s=6, color=colour, alpha=0.6)
                    continue
                y = np.array(line[key], dtype=float)
                ax.plot(weeks, y, color=colour, lw=0.9, alpha=0.8)
            if key != "counts":
                total = np.array(by["total"][key], dtype=float)
                ax.plot(weeks, total, color=INK, lw=1.8)
                ax.tick_params(axis="x", labelrotation=30, labelsize=6)
            if key in ("first_ratio", "rel_count"):
                ax.axhline(1, color=MUTED, lw=0.8, ls=":")
            ax.set_title(f"{entry.get('short', entry['label'])}: {title}")
            _style(ax)
    fig.tight_layout()
    return fig


def delay_section(dirs: dict, reference: dict) -> str:
    """Return the structure of the delays against the reference data sets'."""
    structs = sim_structures(dirs)
    labels = ", ".join(
        f"{e['label']} ({e['structure']['first']} to "
        f"{e['structure']['last_ref']})"
        for e in reference.values()
        if e and e.get("structure")
    )
    return (
        "<p>How the reporting delays are made, outbreak by outbreak "
        f"({len(structs)} outbreaks, first draw), against "
        f"{html.escape(labels) or 'no data (no delay reference)'}. "
        "Delays are of reference dates at least the 95% delay before the "
        "last report, so the series' end does not shorten them. A release "
        "is a report date with any count; the wait is the days from a "
        "reference date to the next release, the part of the delay the "
        "release cadence sets. Strata are the leaves (places, ages or "
        "both; the German states; the BDBV provinces). Each stratum's "
        "delays are also read week by week: how strata's weekly mean "
        "delays correlate, the delay's slope on the log daily count "
        "within strata, the first report over the final count (above 1 "
        "is over-reporting later withdrawn) and the share of the weekly "
        "log mean delay's variation common to strata, fixed by stratum "
        "or by stratum and week. Ascertainment is not told apart from "
        "infections by the counts alone, so each stratum's weekly count "
        "over its mean is shown, with how the strata's counts correlate "
        "and how much their shares move; the drawn ascertainment is in "
        "the observation layer's factors and the gallery.</p>"
        + png(curves_figure(structs, reference))
        + png(scalars_figure(structs, reference))
        + (
            "<h3>Each stratum's delays, week by week</h3>"
            "<p>Each stratum of the data a line (the total in black); "
            "weeks with fewer than "
            f"{ds.MIN_COUNT} cases are left out.</p>" + png(fig)
            if (fig := strata_figure(reference)) is not None
            else ""
        )
    )


CSS = """
:root{--ink:#1f2933;--muted:#5f6b78;--bg:#ffffff;--rule:#d9dee3}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
--ink:#e6e9ec;--muted:#a3adb8;--bg:#15191d;--rule:#2c333a}
img{background:#fff}}
body{font:15px/1.45 system-ui,sans-serif;color:var(--ink);background:var(--bg);
max-width:1200px;margin:2em auto;padding:0 16px}
img{max-width:100%;height:auto;display:block;margin:.4em 0 1.2em}
table{border-collapse:collapse;font-size:13px;margin:.6em 0 1.2em}
td,th{border-bottom:1px solid var(--rule);padding:3px 8px;text-align:left}
.facts{color:var(--muted);font-size:13px;margin:0}
h2{margin-top:2em;border-bottom:1px solid var(--rule)}
"""


R_LEVELS: Final = (2, 3, 5)
"""The R thresholds the report counts days above (`r_levels`)."""


def _latent_r(sims: Path) -> pd.DataFrame:
    """Return a round's latent R on days with at least one infection."""
    frames = [
        pd.read_csv(p, usecols=["outbreak", "location", "r", "infections"])
        for p in sorted(sims.glob("latent-*.csv.gz"))
    ]
    if not frames:
        return pd.DataFrame(columns=["outbreak", "location", "r"])
    d = pd.concat(frames, ignore_index=True)
    return d.loc[(d["infections"] >= 1) & d["r"].notna()]


def r_levels(dirs: dict) -> pd.DataFrame:
    """Return each round's R levels over days with an infection.

    Columns `round`, `days`, `above_<k>` (the share of days with R above
    each of `R_LEVELS`), `p95`, `max` and `outbreaks_above_4`, the share
    of outbreaks whose R passes 4 on some day.
    """
    rows = []
    for name, sims in dirs.items():
        d = _latent_r(Path(sims))
        if d.empty:
            continue
        r = d["r"].to_numpy(dtype=float)
        peak = d.groupby("outbreak")["r"].max()
        rows.append(
            {
                "round": name,
                "days": len(r),
                **{f"above_{k}": float((r > k).mean()) for k in R_LEVELS},
                "p95": float(np.quantile(r, 0.95)),
                "max": float(r.max()),
                "outbreaks_above_4": float((peak > 4).mean()),
            }
        )
    return pd.DataFrame(rows)


def r_section(dirs: dict) -> str:
    """Return the R(t) levels: a table by round and the distribution."""
    table = r_levels(dirs)
    if table.empty:
        return "<h3>R(t)</h3><p>No latent paths.</p>"
    head = "".join(
        f"<th>{h}</th>"
        for h in ["round", "days", *(f"R&gt;{k}" for k in R_LEVELS),
                  "p95", "max", "outbreaks R&gt;4"]
    )  # fmt: skip
    body = "".join(
        "<tr>"
        + f"<td>{html.escape(str(row['round']))}</td><td>{row['days']}</td>"
        + "".join(f"<td>{row[f'above_{k}']:.1%}</td>" for k in R_LEVELS)
        + f"<td>{row['p95']:.2f}</td><td>{row['max']:.1f}</td>"
        + f"<td>{row['outbreaks_above_4']:.1%}</td></tr>"
        for _, row in table.iterrows()
    )
    r = np.concatenate(
        [_latent_r(Path(s))["r"].to_numpy() for s in dirs.values()]
    )
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.hist(np.clip(r, 0, 8), bins=80, color=SIM_COLOUR)
    for k in R_LEVELS:
        ax.axvline(k, color=MUTED, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel(
        "R on a day with an infection (above 8 shown at 8)", fontsize=8
    )
    ax.set_title("R(t) over every outbreak and stratum")
    _style(ax)
    return (
        "<h3>R(t)</h3>"
        "<p>R after shifts and variants on every day with at least one "
        "infection, every outbreak and stratum. Days above 2, 3 and 5, so "
        "implausible R shows in each run.</p>"
        f"<table><tr>{head}</tr>{body}</table>" + png(fig)
    )


def render(
    out: Path,
    title: str,
    refs: Path,
    de_csv: Path,
    delays: Path,
    sources: list[str],
) -> None:
    """Write the report of the rounds in `sources` to `out`.

    `delays` is the reference data sets' delay structure
    (`delay_reference`).
    """
    d, failures, dirs = read_sources(sources)
    reference = json.loads(Path(delays).read_text())
    de = pd.read_csv(de_csv)
    ref = pd.read_csv(refs)
    rounds = ", ".join(dirs)
    body = [
        f"<h1>{html.escape(title)}</h1>",
        f"<p>Rounds {html.escape(rounds)}: {len(d)} outbreaks, "
        f"{len(failures)} redrawn draws. "
        "From the simulated batches (first draw, strata summed). "
        "Germany is the hub's triangle for the development half "
        f"(reference dates {DEV_FIRST} to the split), never the held-out "
        "half or BDBV. Red lines are Germany's national value with its "
        "percentile among the simulations; green bars span the paper's "
        "reference values by disease (`paper/data/reference-values.csv`; "
        "* a disease with a median or serial interval among its rows; R "
        "rows mix R0 and Rt). "
        "Nesting is places crossed with ages (depth 2 at most) until the "
        "nested strata land; aggregates (exact or unallocated) "
        "are made by the trainer, not the simulator, so are not here.</p>",
        "<h2>1. Example outbreaks</h2>",
        "<h3>Shares over the round</h3>",
        shares(d),
        "<h3>At random</h3>",
        f"<p>{min(24, len(d))} outbreaks drawn at random (seed "
        f"{RANDOM_SEED}), as a typical round looks.</p>",
        gallery(pick_random(d), dirs),
        "<h3>By regime</h3>",
        "<p>One outbreak per regime, the lowest id that matches.</p>",
        gallery(pick_gallery(d), dirs),
        "<h2>2. Settings and outcomes by layer</h2>",
        germany_table(de, d),
        layers(d, de, ref),
        r_section(dirs),
        "<h2>3. Structure of the delays</h2>",
        delay_section(dirs, reference),
        "<h2>4. Flags</h2>",
        flags(d, failures),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "<!doctype html><html lang=en><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{CSS}</style><body>"
        + "\n".join(body)
        + "</body></html>"
    )
    print(f"{len(d)} outbreaks -> {out}")


def main(argv: list[str]) -> None:
    """Run `germany`, `diseases` or `render` from the command line."""
    if argv[0] == "germany":
        germany(Path(argv[1]), argv[2]).to_csv(argv[3], index=False)
        print(f"Germany -> {argv[3]}")
    elif argv[0] == "diseases":
        refs = pd.read_csv(argv[2])
        d = pd.concat([pd.read_csv(p) for p in argv[3:]], ignore_index=True)
        diseases(d, refs).to_csv(argv[1], index=False)
        print(f"diseases -> {argv[1]}")
    elif argv[0] == "delays":
        if len(argv) > 6:
            # The committed line list, as the fine-tune checks it.
            sha256 = realdata_sierra_leone().sha256
            check_sha256(Path(argv[6]).read_bytes(), sha256)
        got = delay_reference(
            Path(argv[1]),
            argv[2],
            Path(argv[3]),
            int(argv[4]),
            Path(argv[6]) if len(argv) > 6 else None,
        )
        Path(argv[5]).parent.mkdir(parents=True, exist_ok=True)
        Path(argv[5]).write_text(json.dumps(got))
        print(f"delays -> {argv[5]}")
    elif argv[0] == "render":
        render(
            Path(argv[1]),
            argv[2],
            Path(argv[3]),
            Path(argv[4]),
            Path(argv[5]),
            argv[6:],
        )
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
