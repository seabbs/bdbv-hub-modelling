# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The BDBV fine-tuning check's report, from its forecasts.

Its skill tables, calibration, roughness, explorer data and page, from
the scores of each model's forecasts (`bdbvhub.reporting.ftcheck_scores`).
Only the report reads it, so no backtest does.
"""

from __future__ import annotations

import datetime as dt
import functools
import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from bdbvhub.ftcheck import BACKTEST_CONFIG
from bdbvhub.reporting import pages
from bdbvhub.reporting.ftcheck_scores import TABLES, load, score_folder
from bdbvhub.reporting.pages import html_table
from nowcastbdbv.data.tidy import load_target
from nowcasteval.explorer import (
    explorer_data,
    explorer_html,
    write_explorer,
)
from nowcasteval.labels import model_label
from nowcasteval.nowcast import COMPLETE_WEEKS
from nowcasteval.plots import comparison_colours, location_names
from nowcasteval.scorechart import write_score_chart
from nowcasteval.scoresummary import summary_html, summary_rows
from nowcasteval.scoring import pairwise_skill

__all__ = [
    "LEVELS",
    "MATCH",
    "METRICS",
    "calibration",
    "explorer_quantiles",
    "roughness",
    "skill_tables",
    "summary_lines",
    "write_report",
]


METRICS = ("crps", "log_crps")
"""The scores compared pairwise: the CRPS on counts and on log counts."""


MATCH = ("origin", "target", "truth_vintage", "location", "target_end_date")
"""What makes two models' scores the same forecast."""


_WEEK = ["location", "target_end_date"]
ORDER: Final = {
    "scores": ["truth_vintage", "model", "origin", *_WEEK],
    "quantiles": ["model", "origin", "truth_vintage", *_WEEK],
    "forecasts": ["model", "source", "reference_date", *_WEEK],
}
"""The order of each table's rows, whichever models are joined."""


def _check_distinct(draws: pd.DataFrame) -> None:
    """Stop if two models gave the same draws at a release, naming both."""
    if draws.empty:
        return
    for (origin, _), same in draws.groupby(["origin", "draws"]):
        names = list(dict.fromkeys(same["model"]))
        if len(names) > 1:
            raise ValueError(
                f"{' and '.join(names)} gave identical samples from {origin}."
            )


def skill_tables(
    parts: Sequence[Path | str],
    data: Path | str,
    reference: str,
    config: Path | str = BACKTEST_CONFIG,
) -> dict[str, pd.DataFrame]:
    """Return the report's tables from each model's scores.

    Parameters
    ----------
    parts : sequence of pathlib.Path or str
        Each model's stored tables (`ftcheck_scores.store`), or its
        forecast folder, which is scored here.
    data : pathlib.Path or str
        The tidy hub data.
    reference : str
        The model the relative skills are scaled to.
    config : pathlib.Path or str
        The backtest config, for a folder scored here.

    Returns
    -------
    dict of str to pandas.DataFrame
        `scores` (complete weeks), `overall` and `by_weeks_back` (pairwise
        skill), `quantiles` (scored), `forecasts` (every forecast's
        final-count quantiles) and `blocks` (each Chronos-3 model's block
        sizes by release), `draws` (each model's draws' digests), and the
        `target` table.

    Raises
    ------
    ValueError
        If two models gave the same draws at a release, as where one's
        forecasts stand in another's folder.
    """
    models = [
        score_folder(p, data, config) if Path(p).is_dir() else load(p)
        for p in parts
    ]
    tables = {}
    for name in TABLES:
        found = [m[name] for m in models if len(m[name])]
        tables[name] = (
            pd.concat(found, ignore_index=True) if found else pd.DataFrame()
        )
        if len(tables[name]) and name in ORDER:
            tables[name] = tables[name].sort_values(
                ORDER[name], ignore_index=True
            )
    _check_distinct(tables["draws"])
    skill = functools.partial(
        pairwise_skill,
        tables["scores"],
        reference,
        metrics=METRICS,
        match_on=MATCH,
        rounds="origin",
    )
    return {
        **tables,
        "overall": skill(),
        "by_weeks_back": skill(by=("weeks_back",)),
        "target": load_target(data),
    }


LEVELS = {0: "national", 1: "province"}
"""Place levels by the number of dashes in the code; deeper are zones."""


def _complete(quantiles: pd.DataFrame) -> pd.DataFrame:
    q = quantiles
    if "target" in q:
        q = q.loc[q["target"] == "complete"]
    level = q["location"].str.count("-").map(LEVELS).fillna("zone")
    return q.assign(level=level).dropna(subset=["truth"])


def calibration(quantiles: pd.DataFrame) -> pd.DataFrame:
    """Return each model's medians against truth and what was reported.

    On complete weeks, by model, level and weeks back: the summed medians
    over the summed truth (`median_over_truth`) and over the summed counts
    already reported at the origin (`median_over_reported`), and the
    share of truths inside the 90% interval (`coverage_90`). A nowcast
    that only repeats what was reported has `median_over_reported` 1.

    Parameters
    ----------
    quantiles : pandas.DataFrame
        `ReleaseBacktest.quantiles`.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `level`, `weeks_back`, `n` and the three.
    """
    q = _complete(quantiles)
    inside = (q["q5"] <= q["truth"]) & (q["truth"] <= q["q95"])
    grp = q.assign(_in=inside).groupby(["model", "level", "weeks_back"])
    out = grp.size().rename("n").to_frame()
    out["median_over_truth"] = grp["q50"].sum() / grp["truth"].sum()
    reported = grp["reported"].sum()
    # Weeks after the origin have nothing reported: no ratio.
    out["median_over_reported"] = grp["q50"].sum() / reported.where(
        reported > 0
    )
    out["coverage_90"] = grp["_in"].mean()
    return out.reset_index()


def roughness(quantiles: pd.DataFrame) -> pd.DataFrame:
    """Return how much medians and truth move from one week to the next.

    The mean absolute change of `log1p` from each week to the next within
    a forecast (one origin and place), of the medians (`median`) and of
    the truth (`truth`), by model and level, on complete weeks.

    Parameters
    ----------
    quantiles : pandas.DataFrame
        `ReleaseBacktest.quantiles`.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `level`, `median` and `truth`.
    """
    q = _complete(quantiles).sort_values(
        ["model", "origin", "location", "target_end_date"]
    )
    q = q.drop_duplicates(["model", "origin", "location", "target_end_date"])
    keys = ["model", "origin", "location"]
    steps = q.assign(
        median=np.log1p(q["q50"]).groupby([q[k] for k in keys]).diff().abs(),
        truth=np.log1p(q["truth"]).groupby([q[k] for k in keys]).diff().abs(),
    )
    out = steps.groupby(["model", "level"])[["median", "truth"]].mean()
    return out.reset_index()


def explorer_quantiles(
    forecasts: pd.DataFrame, names: dict[str, str]
) -> pd.DataFrame:
    """Return each model's final-count forecasts as the explorer reads them.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `ftcheck_scores.final_quantiles`.
    names : dict of str to str
        Display name of each model id.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `ours`, `reference_date`, `location`,
        `target_end_date` and `QUANTILE_COLUMNS`.
    """
    return _named(forecasts, names).assign(ours=True)


def _named(frame: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    return frame.assign(model=frame["model"].map(lambda m: names.get(m, m)))


def _by_horizon(frame: pd.DataFrame) -> pd.DataFrame:
    """Return weeks back as the hub's horizon, negative for nowcasts."""
    return frame.assign(horizon=-frame["weeks_back"]).drop(columns="weeks_back")


def _roles(models: Sequence[str]) -> tuple[str, str]:
    """Return the fine-tuned and the zero-shot Chronos-3 model shown."""
    tuned = next((m for m in models if m.endswith("_ft")), "")
    zero = next(
        (m for m in models if m.startswith("fm_") and not m.endswith("_ft")),
        "",
    )
    return tuned, zero


def summary_lines(
    overall: pd.DataFrame,
    cal: pd.DataFrame,
    reference: str,
    checkpoint: str,
    rounds: Sequence[str],
) -> list[str]:
    """Return the page's three-line summary.

    Which checkpoint and rounds; the fine-tuned model's relative CRPS
    against the reference and against zero-shot Chronos-3; and its worst
    calibrated nowcast (lowest 90% coverage at horizon 0 or earlier, at
    the national or province level).
    """
    rel = overall.set_index("model")
    tuned, zero = _roles(list(rel.index))
    lines = [
        f"Fine-tuned checkpoint {checkpoint}, on {len(rounds)} hub rounds "
        f"({rounds[0]} to {rounds[-1]})"
        if rounds
        else f"Fine-tuned checkpoint {checkpoint}, with no scored round yet."
    ]
    if tuned in rel.index:
        nat = rel["relative_crps"].astype(float).to_dict()
        crps = nat[tuned]
        log = rel["relative_log_crps"].astype(float).to_dict()[tuned]
        text = (
            f"Relative CRPS {crps:.2f} (log scale {log:.2f}) against "
            f"{model_label(reference)}, where below 1 is better"
        )
        base = nat.get(zero, np.nan)
        if base > 0:
            ratio = crps / base
            text += f"; {ratio:.2f} times zero-shot Chronos-3's CRPS"
        lines.append(text + ".")
    worst = cal.loc[
        (cal["model"] == tuned)
        & (cal["weeks_back"] >= 0)
        & cal["level"].isin(["national", "province"])
    ].sort_values("coverage_90")
    if len(worst):
        w = worst.iloc[0]
        lines.append(
            f"Weakest nowcast: {w['level']} at horizon "
            f"{-int(w['weeks_back'])}, "
            f"90% intervals cover {w['coverage_90']:.0%} of the truth, "
            f"medians {w['median_over_truth']:.2f} times it."
        )
    return lines


def write_report(
    tables: dict[str, pd.DataFrame],
    out: Path | str,
    reference: str,
    checkpoint: str,
    root: Path | str = ".",
) -> Path:
    """Write the page and its data folder `<stem>-data/`; return the page.

    The data folder also holds `overall.csv`, the relative CRPS of each
    model over every horizon.

    Built from the same parts as the hub rounds and this-round pages
    (`bdbvhub.reporting.pages`): a three-line summary; the score summary
    of relative CRPS by horizon (`nowcasteval.scoresummary`, natural and
    log scale); the forecast explorer (`nowcasteval.explorer`) by
    national, province and zone with each round's data and the later
    truth; calibration and roughness; and the full tables, folded.

    Parameters
    ----------
    tables : dict of str to pandas.DataFrame
        `skill_tables`.
    out : pathlib.Path or str
        The page.
    reference : str
        The reference model.
    checkpoint : str
        The fine-tuned checkpoint shown.
    root : pathlib.Path or str
        The repository root, holding `docs/` (stylesheet and scripts).

    Returns
    -------
    pathlib.Path
        The page.
    """
    out = Path(out)
    data = pages.data_dir(out)
    # The overall skill, which a run's progress figure reads.
    tables["overall"].to_csv(data / "overall.csv", index=False)
    models = list(dict.fromkeys(tables["overall"]["model"]))
    names = {m: model_label(m) for m in models}
    colours = comparison_colours({names[m]: m for m in models}, {}, [])
    target = tables["target"]
    real = target.loc[target["kind"] == "real"]
    places = location_names(real)
    q = explorer_quantiles(tables["forecasts"], names)
    rounds = sorted(set(q["reference_date"].astype(str)))
    asof = real.loc[real["vintage"].astype(str).isin(rounds)]
    asof = asof.assign(reference_date=asof["vintage"].astype(str))
    write_explorer(
        data / "explorer.json",
        explorer_data(
            q,
            real,
            places,
            COMPLETE_WEEKS,
            colours,
            samples=None,
            asof=asof,
        ),
    )
    srcs = {}
    scores = tables.get("scores")
    if scores is not None and len(scores):
        s = _named(scores, names).assign(horizon=-scores["weeks_back"])
        write_score_chart(
            data / "scores.json",
            summary_rows(
                s,
                [names[m] for m in models],
                colours,
                places,
                baseline=names.get(reference, reference),
            ),
        )
        srcs["complete"] = f"{data.name}/scores.json"
    cal = calibration(tables["quantiles"])
    lines = summary_lines(tables["overall"], cal, reference, checkpoint, rounds)
    skill = {
        "model": "Model",
        "relative_crps": "Relative CRPS",
        "relative_log_crps": "Relative CRPS (log scale)",
        "n": "Forecasts",
        "rounds": "Rounds",
    }
    overall = _named(tables["overall"], names).sort_values("relative_crps")
    by = _by_horizon(_named(tables["by_weeks_back"], names)).sort_values(
        ["horizon", "relative_crps"]
    )
    blocks = tables["blocks"]
    active = (
        blocks.loc[blocks["part"] == "joint"]
        .groupby(["model", "origin"])["places"]
        .sum()
        .reset_index()
        if len(blocks)
        else pd.DataFrame()
    )
    parts = [
        "<h1>Ebola (BDBV): fine-tuned Chronos-3, "
        f"{html.escape(checkpoint)}</h1>",
        "<p>" + "<br>".join(html.escape(line) for line in lines) + "</p>",
        f"<p class=mut>Built {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC. "
        "Each hub round forecast from its release; scored on weeks the "
        "latest release reports in full. Cases per week.</p>",
        "<h2>Skill by horizon</h2>",
        "<p class=mut>Pairwise relative CRPS (each pair of models on the "
        "forecasts both made, as scoringutils), scaled so "
        f"{html.escape(model_label(reference))} is 1; below 1 is better. "
        "Horizon in weeks from the round, negative for nowcasts. Pick "
        "the metric for the log scale, the scale and the models.</p>",
        summary_html(srcs, "Skill by horizon", view="horizon")
        if srcs
        else "<p>No scores yet.</p>",
        "<h2>Forecasts</h2>",
        "<p class=mut>Medians with 50% and 90% intervals, against the data "
        "as of each round (line) and the latest release (points; hollow "
        "where not yet complete). Pick the location by national, "
        "province or zone, the rounds and the models.</p>",
        explorer_html(f"{data.name}/explorer.json", "Forecast explorer"),
        "<h2>Calibration</h2>",
        "<p class=mut>National and province nowcasts: summed medians over "
        "the truth and over what was already reported at the round (near 1 "
        "means the nowcast only repeats the reported counts), and the "
        "share of truths inside the 90% interval.</p>",
        html_table(
            _named(
                _by_horizon(
                    cal.loc[
                        cal["level"].isin(["national", "province"])
                        & (cal["weeks_back"] >= 0)
                    ]
                ),
                names,
            ).sort_values(["level", "horizon", "model"]),
            {
                "level": "Level",
                "horizon": "Horizon",
                "model": "Model",
                "median_over_truth": "Median / truth",
                "median_over_reported": "Median / reported",
                "coverage_90": "90% coverage",
                "n": "Forecasts",
            },
        ),
        "<h2>Week-to-week roughness</h2>",
        "<p class=mut>Mean absolute change of log(1 + cases) from one week "
        "to the next within a forecast: the medians against the "
        "truth.</p>",
        html_table(
            _named(roughness(tables["quantiles"]), names),
            {
                "model": "Model",
                "level": "Level",
                "median": "Medians",
                "truth": "Truth",
            },
        ),
        "<h2>Tables</h2>",
        "<details><summary>Relative CRPS over every horizon</summary>",
        html_table(overall, skill),
        "</details>",
        "<details><summary>Relative CRPS by horizon</summary>",
        html_table(by, {"horizon": "Horizon", **skill}),
        "</details>",
        "<details><summary>Calibration at every level and horizon</summary>",
        html_table(
            _named(_by_horizon(cal), names),
            {
                "model": "Model",
                "level": "Level",
                "horizon": "Horizon",
                "median_over_truth": "Median / truth",
                "median_over_reported": "Median / reported",
                "coverage_90": "90% coverage",
                "n": "Forecasts",
            },
        ),
        "</details>",
    ]
    if len(active):
        parts += [
            "<details><summary>Places in the joint block per round</summary>",
            "<p class=mut>The country, every province and the active "
            "zones.</p>",
            html_table(
                _named(active, names),
                {"model": "Model", "origin": "Round", "places": "Places"},
                digits=0,
            ),
            "</details>",
        ]
    (data / "skill.json").write_text(
        json.dumps(
            {
                "overall": tables["overall"].to_dict("records"),
                "by_weeks_back": tables["by_weeks_back"].to_dict("records"),
            },
            default=str,
        )
    )
    title = f"BDBV check {checkpoint}"
    return pages.write_page(
        out, pages.page(title, parts, pages.SCORE_SCRIPTS, root)
    )
