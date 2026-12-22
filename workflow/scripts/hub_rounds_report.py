"""Interactive HTML report of every hub round, our models and the teams'.

Reads the `compare-hub` output over the hub's own files (no model of ours
is run) and writes one page with the docs site's interactive charts
(`docs/javascripts`): the score summary (`scoresummary.js`), scaled to
`seabbs-rwnowcast`, and the forecast explorer (`explorer.js`) with its
location, round and model controls. Every round is shown, and the last
`N_ROUNDS` we submitted are a view of the score summary and the tables.

Weeks ahead (`WEEKS`) and past weeks are scored apart, as the first are
forecasts and the second nowcasts of weeks partly reported. The tables
give each model's pairwise relative WIS by those and by scale, for the
models that share enough cells with `seabbs-rwnowcast` (`MIN_CELLS`).

Our models as the fit store holds them for each round (`fit-store load
--models`) are shown beside our submissions as `<model> (current code)`,
with the size of the fine-tuned model from its stored checkpoint.

The page reads its data from the folder `<OUT stem>-data/` beside it.

    python workflow/scripts/hub_rounds_report.py OUT.html COMPARISON_DIR \
        DATA_DIR SUBMISSIONS_CSV HEAD_FILE N_ROUNDS
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from bdbvhub.compare import CELL, hub_cells, own_hub_ids
from bdbvhub.reporting import pages
from bdbvhub.store.store import (
    CHECKPOINT_FILE,
    STATUS_FILE,
    read_fit,
    store_path,
)
from nowcastbdbv.data.tidy import load_target
from nowcasteval.explorer import (
    explorer_data,
    explorer_html,
    write_explorer,
)
from nowcasteval.plots import (
    comparison_colours,
    comparison_label,
    location_names,
)
from nowcasteval.scorechart import write_score_chart
from nowcasteval.scoresummary import (
    shared_cells,
    summary_html,
    summary_rows,
)
from nowcasteval.scoring import pairwise_skill
from nowcastutils.base import NATIONAL
from nowcastutils.dates import reference_date_for_vintage

ROOT = Path(__file__).parents[2]

OURS = {
    hub: model
    for model, hub in own_hub_ids(
        ROOT / "packages" / "bdbvhub" / "config" / "hub.toml"
    ).items()
}
"""Our hub ids and the model whose colour each takes."""

REFERENCE = "seabbs-rwnowcast"
"""The hub id every relative score is scaled to: its own is 1."""

MATCH = ("reference_date", "truth_vintage", "location", "target_end_date")
"""What makes two models' scores the same cell."""


WEEKS = {"Weeks ahead": (0, None), "Past weeks": (None, -1)}
"""The first and last horizon of the weeks scored apart: the round's own
week and later, and the weeks before it."""

MIN_CELLS = {"national": 10, "provinces": 50, "zones": 50}
"""The cells a model must share with `REFERENCE`, by scale and group of
weeks, to be given a relative score. The nation has one cell a week."""

SCALES = {
    "national": "National",
    "provinces": "Provinces",
    "zones": "Health zones",
}
"""The scales' labels, in order."""

METRICS = (
    ("wis", "WIS", None, True),
    ("log_wis", "WIS on the log scale", None, True),
    ("coverage_50", "50% coverage", 0.5, False),
    ("coverage_90", "90% coverage", 0.9, False),
    ("bias", "Bias", 0.0, False),
)
"""The score summary's metrics (`nowcasteval.scoresummary`)."""


def last_rounds(quantiles: pd.DataFrame, n: int) -> list[str]:
    """Return the last `n` rounds any of our hub ids forecast."""
    ours = quantiles.loc[quantiles["model"].isin(list(OURS))]
    return sorted(set(ours["reference_date"].astype(str)))[-n:]


def as_submitted(frame: pd.DataFrame) -> pd.DataFrame:
    """Our hub ids' rows as `submitted`, whichever copy they came from."""
    ours = frame["model"].isin(list(OURS))
    return frame.assign(source=np.where(ours, "submitted", frame["source"]))


def label(
    model: str, source: str, sizes: Mapping[str, str] | None = None
) -> str:
    """Return a row's model name on the page.

    A hub team's id; `<hub id> (submitted)`; or `<model> (current code)`
    for a model rerun on current code for the round, with its size
    (`sizes_of`) when it has one.
    """
    if source in ("hub", "submitted"):
        return comparison_label(model, source)
    size = (sizes or {}).get(model, "")
    return f"{model}{' ' * bool(size)}{size} (current code)"


def labelled(frame: pd.DataFrame, sizes: Mapping[str, str]) -> pd.DataFrame:
    """Each row's model named as the page shows it."""
    return frame.assign(
        model=[
            label(m, s, sizes)
            for m, s in zip(frame["model"], frame["source"], strict=True)
        ]
    )


def drawn(quantiles: pd.DataFrame) -> pd.DataFrame:
    """Leave out our reruns where no hub team forecast, to keep it small."""
    cells = pd.MultiIndex.from_frame(hub_cells(quantiles))
    on = pd.MultiIndex.from_frame(quantiles[list(CELL)].astype(str)).isin(cells)
    kept = on | quantiles["source"].isin(["hub", "submitted"]).to_numpy()
    return quantiles.loc[kept]


def reruns(comparison: Path) -> pd.DataFrame:
    """Return the stored fit behind each rerun, from what `load` used.

    Returns
    -------
    pandas.DataFrame
        Per model and round: `made` (whether the store has a fit),
        `current` (whether it is of the current code and data) and the
        `size` and `checkpoint` of a fine-tuned one, else empty.
    """
    path = comparison / "results" / STATUS_FILE
    rows = []
    for s in json.loads(path.read_text()) if path.exists() else []:
        made = {}
        if s["used"]:
            fit = store_path(
                comparison / "store", s["model"], s["origin"], s["used"]
            )
            if s["model"].startswith("foundation") and fit.exists():
                raw = read_fit(fit).files.get(CHECKPOINT_FILE)
                made = json.loads(base64.b64decode(raw)) if raw else {}
        rows.append(
            {
                "model": s["model"],
                "round": str(reference_date_for_vintage(s["origin"])),
                "made": bool(s["used"]),
                "current": bool(s["current"]),
                "size": made.get("size", ""),
                "checkpoint": made.get("hash", ""),
            }
        )
    cols = ["model", "round", "made", "current", "size", "checkpoint"]
    return pd.DataFrame(rows, columns=cols)


def sizes_of(runs: pd.DataFrame) -> dict[str, str]:
    """Return each fine-tuned rerun's size, or sizes, by model."""
    sized = runs.loc[runs["size"] != ""]
    return {
        str(m): "/".join(sorted(set(g)))
        for m, g in sized.groupby("model")["size"]
    }


def reruns_text(runs: pd.DataFrame, rounds: Sequence[str]) -> str:
    """Say what the reruns are, and which are missing or of older code."""
    text = (
        "Models marked (current code) are our reruns, not submissions. "
        "Each is today's code on the data of the round. That code was "
        "written after many of these weeks were reported, so its scores "
        "are not what we would have had at the time."
    )
    runs = runs.loc[runs["round"].isin(list(rounds))]
    for (model, size), g in runs.loc[runs["size"] != ""].groupby(
        ["model", "size"]
    ):
        text += (
            f" {model} is the fine-tuned Chronos-3 {size} in "
            f"{count(g['round'].nunique(), 'round')}, checkpoint "
            f"{', '.join(sorted(set(g['checkpoint'])))}."
        )
    for rows, what in (
        (runs.loc[runs["made"] & ~runs["current"]], "Fits of older code"),
        (runs.loc[~runs["made"]], "No fit"),
    ):
        if len(rows):
            each = [f"{r.model} {r.round}" for r in rows.itertuples()]
            text += f" {what}: {', '.join(sorted(each))}."
    return text


def count(n: int, what: str) -> str:
    """Return a number and its noun, plural unless it is 1."""
    return f"{n} {what}{'' if n == 1 else 's'}"


def scale_of(location: str) -> str:
    """Return the scale of a hub location, a key of `SCALES`."""
    if location == NATIONAL:
        return "national"
    return "provinces" if location.count("-") == 1 else "zones"


def in_weeks(horizon: pd.Series, weeks: str) -> pd.Series:
    """Return which horizons are in a group of `WEEKS`."""
    low, high = WEEKS[weeks]
    return (low is None or horizon >= low) & (high is None or horizon <= high)


def pairwise(scores: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Pairwise relative WIS by weeks and scale (the hubs' way).

    `nowcasteval.scoring.pairwise_skill` on the cells of each group of
    `WEEKS` and scale, scaled to `reference`, on the natural and the log
    scale. A model that shares fewer than `MIN_CELLS` with the reference
    is left out before the models are paired, and has no relative score.

    Returns
    -------
    pandas.DataFrame
        Per `weeks`, `scale` and `model`: `relative_wis`,
        `relative_log_wis`, the model's `cells`, those `shared` with the
        reference, its `rounds` and its mean coverage.
    """
    by = ["weeks", "scale"]
    t = scores.assign(scale=scores["location"].map(scale_of), weeks="")
    for w in WEEKS:
        t.loc[in_weeks(t["horizon"], w), "weeks"] = w
    t["shared"] = shared_cells(t, reference, by, MATCH)
    tab = (
        t.groupby([*by, "model"])
        .agg(
            cells=("wis", "size"),
            shared=("shared", "first"),
            rounds=("reference_date", "nunique"),
            coverage_50=("coverage_50", "mean"),
            coverage_90=("coverage_90", "mean"),
        )
        .reset_index()
    )
    enough = t.loc[t["shared"] >= t["scale"].map(MIN_CELLS)]
    relative = ["relative_wis", "relative_log_wis"]
    if enough.empty:
        return tab.assign(**dict.fromkeys(relative, np.nan))
    skill = pairwise_skill(
        enough, reference, by=by, metrics=("wis", "log_wis"), match_on=MATCH
    )
    return tab.merge(
        skill[[*by, "model", *relative]], on=[*by, "model"], how="left"
    ).sort_values([*by, "relative_wis"], ignore_index=True)


def fmt(v: float, n: int = 2) -> str:
    """Return a number for a table cell."""
    return "" if v is None or not np.isfinite(v) else f"{v:.{n}f}"


def is_ours(name: str) -> bool:
    """Return whether a label on the page is one of our models."""
    return name.endswith(("(submitted)", "(current code)"))


def small_table(tab: pd.DataFrame) -> str:
    """Return the ranked models of one group of weeks and scale."""
    heads = ["model", "relative WIS", "relative log WIS", "cells", "shared",
             "rounds", "50% cover, own cells",
             "90% cover, own cells"]  # fmt: skip
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in heads)]
    for r in tab.itertuples():
        name = html.escape(str(r.model))
        if is_ours(str(r.model)):
            name = f"<b>{name}</b>"
        cells = [name, fmt(r.relative_wis), fmt(r.relative_log_wis),
                 str(r.cells), str(r.shared), str(r.rounds), fmt(r.coverage_50),
                 fmt(r.coverage_90)]  # fmt: skip
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells))
    return "\n".join([*out, "</table>"])


def score_tables(tab: pd.DataFrame) -> str:
    """Return a table per group of weeks and scale, best first.

    The models with too few shared cells are listed under each, with
    their cells and rounds and no score.
    """
    out = []
    for w in WEEKS:
        part = tab.loc[tab["weeks"] == w]
        out.append(f"<h3>{w}</h3>")
        if part.empty:
            out.append("<p class=mut>None is complete yet.</p>")
        for scale, title in SCALES.items():
            rows = part.loc[part["scale"] == scale]
            if rows.empty:
                continue
            ranked = rows.dropna(subset=["relative_wis"])
            few = rows.loc[rows["relative_wis"].isna()]
            out.append(f"<h4>{title}</h4>")
            if len(ranked):
                out.append(small_table(ranked))
            if len(few):
                each = ", ".join(
                    f"{r.model} ({count(r.cells, 'cell')}, "
                    f"{r.shared} shared, "
                    f"{count(r.rounds, 'round')})"
                    for r in few.sort_values(
                        "cells", ascending=False
                    ).itertuples()
                )
                out.append(
                    f"<p class=mut>Too few cells for a relative score: "
                    f"{html.escape(each)}.</p>"
                )
    return "\n".join(out)


def rounds_text(table: pd.DataFrame, rounds: Sequence[str], n_ours: int) -> str:
    """Say which rounds are shown and what went out in ours."""
    text = (
        f"The page shows {count(len(rounds), 'hub round')}, {rounds[0]} to "
        f"{rounds[-1]}. We submitted {n_ours} of them."
    )
    if table.empty:
        return text
    t = table.loc[table["reference_date"].isin(list(rounds))]
    sub = t.loc[t["hub_id"] == "seabbs-renewal"]
    swapped = int((sub["substituted"] == "true").sum())
    return (
        f"{text} Under seabbs-renewal the chain submitted "
        f"{', '.join(sorted(set(sub['model']))) or 'nothing'}, "
        + (
            f"with {count(swapped, 'substituted round')}."
            if swapped
            else "never a fallback."
        )
        + " seabbs-rwnowcast is the random walk on a nowcast."
    )


def scored_text(scores: pd.DataFrame, rounds: Sequence[str]) -> str:
    """Say which weeks of the rounds are complete, and so scored."""
    s = scores.loc[scores["reference_date"].astype(str).isin(list(rounds))]
    text = "Only complete weeks are scored."
    for w in WEEKS:
        part = s.loc[in_weeks(s["horizon"], w)]
        if part.empty:
            what = "week ahead" if w == "Weeks ahead" else "past week"
            text += f" No {what} is complete in these rounds yet."
            continue
        n = part["reference_date"].nunique()
        text += (
            f" {w} are scored in {count(n, 'round')}, at horizons "
            f"{part['horizon'].min()} to {part['horizon'].max()}."
        )
    return text


def ours_table(tab: pd.DataFrame) -> str:
    """Return our models' relative WIS, a column per weeks and scale.

    What we submitted first, then the reruns. Each score has its cells and
    rounds, and one with too few shared cells says so.
    """
    names = sorted(
        (m for m in set(tab["model"]) if is_ours(str(m))),
        key=lambda m: ("(submitted)" not in m, m),
    )
    at = tab.set_index(["model", "weeks", "scale"])
    heads = [f"{w}, {s.lower()}" for w in WEEKS for s in SCALES.values()]
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in ["model", *heads])]
    for name in names:
        cells = [html.escape(name)]
        for key in ((name, w, s) for w in WEEKS for s in SCALES):
            if key not in at.index:
                cells.append("none")
                continue
            r = at.loc[key]
            cells.append(
                f"{fmt(r['relative_wis']) or 'too few'}<br><span class=mut>"
                f"{count(int(r['cells']), 'cell')}, "
                f"{count(int(r['rounds']), 'round')}"
                "</span>"
            )
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells))
    return "\n".join([*out, "</table>"])


def build(
    out: Path,
    comparison: Path,
    data_dir: Path,
    submissions: Path,
    head: Path,
    n_rounds: int,
) -> Path:
    """Write the page and its data folder; return the page."""
    meta = json.loads((comparison / "summary.json").read_text())
    quantiles = as_submitted(pd.read_csv(comparison / "quantiles.csv.gz"))
    scores = as_submitted(pd.read_csv(comparison / "scores.csv"))
    table = (
        pd.read_csv(submissions, dtype=str, keep_default_na=False)
        if submissions.exists()
        else pd.DataFrame()
    )
    target = load_target(data_dir)
    names = location_names(target)
    rounds = sorted(set(quantiles["reference_date"].astype(str)))
    submitted = last_rounds(quantiles, len(rounds))
    last = submitted[-n_rounds:]
    runs = reruns(comparison)
    sizes = sizes_of(runs)

    source = quantiles["source"]
    teams = sorted(set(quantiles.loc[source == "hub", "model"]))
    rerun = sorted(
        set(quantiles.loc[~source.isin(["hub", "submitted"]), "model"])
    )
    went = sorted(set(quantiles.loc[source == "submitted", "model"]))
    # A substituted week is `<hub id> [<model>]`, in the hub id's colour.
    ours = {f"{m} (submitted)": OURS[m.split(" [")[0]] for m in went}
    current = {label(m, "real", sizes): m for m in rerun}
    colours = comparison_colours(current, ours, teams)
    reference = f"{REFERENCE} (submitted)"
    models = [*ours, *current, *teams]
    view = f"Last {len(last)} rounds we submitted"

    data = pages.data_dir(out)
    rel = data.name
    srcs = {}
    for key, kind in (("complete", "complete"), ("latest", "reported")):
        s = labelled(scores.loc[scores["target"] == kind], sizes)
        if s.empty or reference not in set(s["model"]):
            continue
        s = s.assign(
            kind="real", vintage=s["origin"], origin=s["reference_date"]
        )
        write_score_chart(
            data / f"scores-{key}.json",
            summary_rows(
                s,
                models,
                colours,
                names,
                baseline=reference,
                metrics=METRICS,
                default_on=models,
                week_groups=WEEKS,
                round_groups={view: last},
                min_cells=MIN_CELLS,
            ),
        )
        srcs[key] = f"{rel}/scores-{key}.json"
    shown = drawn(quantiles)
    write_explorer(
        data / "explorer.json",
        explorer_data(
            labelled(shown, sizes).assign(ours=shown["source"] != "hub"),
            target,
            names,
            int(meta["complete_after_weeks"]),
            colours,
            truth_vintage=meta["truth_vintage"],
            samples=None,
        ),
    )
    complete = labelled(scores.loc[scores["target"] == "complete"], sizes)
    recent = complete.loc[complete["reference_date"].astype(str).isin(last)]
    summary = [rounds_text(table, rounds, len(submitted))]
    tables, ours_now = "<p>Nothing scored yet.</p>", ""
    if len(complete):
        tab = pairwise(complete, reference)
        tables = score_tables(tab)
        summary.append(scored_text(complete, rounds))
        ours_now = (
            "<h2>Our models</h2><p class=mut>Pairwise relative WIS, "
            "scaled so seabbs-rwnowcast is 1. Below 1 is better. Too few "
            f"marks too few shared cells to compare.</p>{ours_table(tab)}"
        )
        if len(recent):
            tables += (
                f"<details><summary>{view}: {last[0]} to {last[-1]}</summary>"
                f"<p>{html.escape(scored_text(recent, last))}</p>"
                f"{score_tables(pairwise(recent, reference))}</details>"
            )
    if rerun:
        summary.append(reruns_text(runs, rounds))
    least = (
        f"at least {MIN_CELLS['national']} national cells, or "
        f"{MIN_CELLS['provinces']} province or health zone cells,"
    )

    commit = html.escape(head.read_text().strip()[:9])
    parts = [
        "<h1>Every hub round, our models and the hub teams</h1>",
        "<p class=mut>Truth: the hub's release of "
        f"{html.escape(meta['truth_vintage'])} (hub data commit {commit}). "
        f"Built {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} UTC, again "
        "whenever the hub's data change.</p>",
        *(f"<p>{html.escape(p)}</p>" for p in summary),
        ours_now,
        "<h2>Scores</h2>",
        "<p class=mut>Weeks ahead are the round's own week and later. Past "
        "weeks ended before it and were partly reported when the forecast "
        "was made. Pick the weeks, the rounds (all, one, or the last "
        f"{len(last)} we submitted), the scale, the metric and the "
        "models.</p>",
        summary_html(srcs, "Scores by model", view="overall")
        if srcs
        else "<p>No round has a score yet.</p>",
        "<h3>By horizon</h3>",
        summary_html(srcs, "Scores by horizon", view="horizon") if srcs else "",
        "<h2>Forecasts</h2>",
        "<p class=mut>Pick a location, the rounds and the models. Bands are "
        "the intervals, against the latest release. Our reruns are drawn "
        "where a hub team also forecast.</p>",
        explorer_html(f"{rel}/explorer.json", "Forecast explorer"),
        "<h2>Pairwise relative WIS</h2>",
        "<p class=mut>As the hubs rank teams (scoringutils' pairwise "
        "comparisons): each pair's mean WIS ratio on the cells both "
        "forecast, a model's geometric mean over every model, itself "
        "included, scaled so seabbs-rwnowcast is 1. A cell is one place "
        "and week of one round, and only complete weeks count. A model "
        f"has a relative score where it shares {least} with "
        "seabbs-rwnowcast (shared). The others are listed under each "
        "table and are in no pair. Coverage is over each model's own "
        "cells, so it is not comparable between models that forecast "
        "different cells.</p>",
        tables,
    ]
    return pages.write_page(
        out,
        pages.page(
            "Hub rounds",
            parts,
            pages.SCORE_SCRIPTS,
            ROOT,
            serve=pages.SERVE_HUB,
        ),
    )


def main(argv: Sequence[str]) -> None:
    """Build the report from the command line."""
    out, comp, data, subs, head, n = argv
    print(
        build(Path(out), Path(comp), Path(data), Path(subs), Path(head), int(n))
    )


if __name__ == "__main__":
    main(sys.argv[1:])
