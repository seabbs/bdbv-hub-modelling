"""Score published checkpoints on development data for their model cards.

    python workflow/scripts/card_scores.py RUN [RUN ...]

Writes `huggingface.scores` in workflow/config.yaml
(`modelcard.SCORE_COLUMNS`) from the stored forecasts of each run's
reported checkpoint and of the reference models. It forecasts nothing and
runs on development data only:

- Germany: the nowcast dates before the held-out half
  (`nowcastgermany.checkpoint.germany_rows`), 7-day sums.
- Ebola: the hub's rounds before the prospective ones
  (`ebola.prospective_from`), weekly counts, the weeks with a truth.

Scores are the mean weighted interval score relative to the random walk
nowcast and to raw Chronos-3 of the run's size, on the forecasts they
share. A reference with no stored forecasts has no rows.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from flowlib import localconfig, runs  # noqa: E402

from bdbvhub.devunit import UNIT, development  # noqa: E402
from nowcasteval.scoring import score_quantiles  # noqa: E402
from nowcastfoundation import selection  # noqa: E402
from nowcastfoundation.modelcard import (  # noqa: E402
    RANDOM_WALK,
    RAW,
    SCORE_COLUMNS,
)
from nowcastgermany.checkpoint import germany_rows  # noqa: E402

COLUMNS = (*SCORE_COLUMNS, "first_origin", "last_origin")
"""The table's columns: the card's, and the first and last date scored."""

MODEL = "foundation_zeroshot"
"""Chronos-3 on the reporting triangle, raw or, by its name in the German
tables, fine-tuned."""

PARTS = ("nowcast", "forecast")
GERMANY = "German COVID-19 hospitalisations"
EBOLA = "Ebola in DR Congo"
LEVELS = {
    "national": "National",
    "states": "States",
    "age": "Age groups",
    "provinces": "Provinces",
}
"""How the card names each level, in its order."""

CELL = ["origin", "location", "target_end_date", "horizon"]


def _rows(means: pd.DataFrame, count: str, log: str) -> pd.DataFrame:
    """Return the checkpoint's mean scores over each reference's.

    `means` has a row per level, part and `who` (`checkpoint` or a
    reference), with the scores `count` and `log` and the dates scored.
    """
    keys = ["level", "part"]
    by = {who: g.set_index(keys) for who, g in means.groupby("who")}
    mine = by.pop("checkpoint")
    out = []
    for reference in (RANDOM_WALK, RAW):
        if reference not in by:
            continue
        for scale, column in (("count", count), ("log", log)):
            out.append(
                mine[["origins", "first_origin", "last_origin"]]
                .assign(
                    reference=reference,
                    scale=scale,
                    relative=mine[column] / by[reference][column],
                )
                .reset_index()
            )
    return pd.concat(out, ignore_index=True)


def germany(unit: Path, reference: Path) -> pd.DataFrame:
    """Return a checkpoint's German scores relative to the references'."""
    parts = []
    for part in PARTS:
        rows = germany_rows(
            {reference.name: reference, "checkpoint": unit}, horizons=part
        )
        parts.append(rows.assign(part=part))
    rows = pd.concat(parts, ignore_index=True)
    mine = rows["checkpoint"] == "checkpoint"
    who = np.where(mine, "checkpoint", rows["model"].replace(MODEL, RAW))
    keep = (rows["model"] == MODEL) | (~mine & (rows["model"] == RANDOM_WALK))
    rows = rows.assign(who=who)[keep]
    # Both are over the random walk nowcast's mean, so their ratio is that
    # of the means.
    return _rows(
        rows.rename(columns={"n_origins": "origins"}), "rel_wis", "rel_log_wis"
    )


def ebola_cells(rows: pd.DataFrame, before: str) -> pd.DataFrame:
    """Return the scores of each Ebola forecast every model made.

    `rows` are stored quantiles (`bdbvhub.devunit.unit_rows`) of the
    checkpoint (`foundation`) and the references. Only releases of rounds
    before `before`, weeks with a truth and forecasts every model made
    count.
    """
    rows = rows.dropna(subset=["truth"])
    rows = rows[rows["origin"].isin(development(rows["origin"], before))]
    who = rows["model"].map({"foundation": "checkpoint", MODEL: RAW})
    rows = rows.assign(who=who.fillna(rows["model"]))
    rows = rows[rows["who"].isin(["checkpoint", RANDOM_WALK, RAW])]
    levels = sorted(rows["quantile"].unique())
    keys = ["who", *CELL[:-1]]
    scored = []
    for scale, f in (("count", np.asarray), ("log", np.log1p)):
        on = rows.assign(
            value=f(rows["value"].clip(lower=0)), truth=f(rows["truth"])
        )
        got = score_quantiles(
            on[[*keys, "horizon", "quantile", "value"]],
            on[[*keys, "truth"]].drop_duplicates(keys),
            keys,
            levels,
        )
        scored.append(got.set_index(["who", *CELL])["wis"].rename(scale))
    cells = pd.concat(scored, axis=1).reset_index()
    made = cells.groupby(CELL)["who"].transform("nunique")
    cells = cells[made == cells["who"].nunique()]
    return cells.assign(
        part=np.where(cells["horizon"] <= 0, *PARTS),
        level=np.where(
            cells["location"].str.contains("-"), "provinces", "national"
        ),
    )


def national_dates(cells: pd.DataFrame) -> str:
    """Return what the national Ebola scores rest on, for the card.

    The scores and releases of each part, and the release with the most of
    the checkpoint's error on the counts.
    """
    mine = cells[
        (cells["who"] == "checkpoint") & (cells["level"] == "national")
    ]
    text = []
    for part, rows in mine.groupby("part"):
        share = rows.groupby("origin")["count"].sum() / rows["count"].sum()
        text.append(
            f"National {part}s are {len(rows)} scores from {len(share)} "
            f"releases, with {share.max():.0%} of this model's error from "
            f"the release of {share.idxmax()}."
        )
    return " ".join(text)


def ebola(cells: pd.DataFrame) -> pd.DataFrame:
    """Return a checkpoint's Ebola scores relative to the references'."""
    means = cells.groupby(["level", "part", "who"], as_index=False).agg(
        count=("count", "mean"),
        log=("log", "mean"),
        origins=("origin", "nunique"),
        first_origin=("origin", "min"),
        last_origin=("origin", "max"),
    )
    return _rows(means, "count", "log")


def _unit(folder: Path) -> pd.DataFrame:
    """Return a stored unit's rows, none if it is not there."""
    files = sorted(folder.glob("*.csv.gz"))
    return pd.concat(map(pd.read_csv, files)) if files else pd.DataFrame()


def _ebola_rows(unit: Path, references: Path, size: str) -> pd.DataFrame:
    """Return the checkpoint's Ebola rows with the references'.

    The random walk nowcast does not depend on Chronos-3's size, so any
    size's stored one serves.
    """
    raw = _unit(references / f"reference-{size}")
    walks = [_unit(f) for f in sorted(references.glob("reference*/"))]
    walk = next(w[w["model"] == RANDOM_WALK] for w in walks if len(w))
    parts = [_unit(unit), walk]
    if len(raw):
        parts.append(raw[raw["model"] == MODEL])
    return pd.concat(parts, ignore_index=True)


def _described(rows: pd.DataFrame, study: str, more: str = "") -> pd.DataFrame:
    """Return a study's rows in the card's order, with what they are.

    `more` is added to the study's description.
    """
    first, last = rows["first_origin"].min(), rows["last_origin"].max()
    text = {
        GERMANY: "7-day sums up to 28 days before and after nowcast dates "
        f"from {first} to {last}, scored on the counts reported 40 days "
        "later.",
        EBOLA: "weekly cases of Bundibugyo virus disease from the "
        f"forecasting hub's releases of {first} to {last}, scored on the "
        "weeks whose counts have had time to settle.",
    }[study]
    order = {level: i for i, level in enumerate(LEVELS)}
    return (
        rows.assign(study=study, description=f"{text} {more}".strip())
        .sort_values(
            ["part", "level"],
            key=lambda c: c.map(order) if c.name == "level" else c,
            kind="stable",
        )
        .assign(level=lambda d: d["level"].map(LEVELS))
    )


def score_run(run: runs.Run, cache: Path, before: str) -> pd.DataFrame:
    """Return the scores of a run's reported checkpoint."""
    where = selection.selected_dir(Path(run.dir) / "train")
    settings = json.loads((where / "settings.json").read_text())
    scores = Path(run.dir) / "scores"
    german = germany(
        scores / "germany-days" / where.name,
        cache / "germany-days" / f"reference-{run.size}",
    )
    cells = ebola_cells(
        _ebola_rows(scores / UNIT / where.name, cache / UNIT, run.size),
        before,
    )
    return pd.concat(
        [
            _described(german, GERMANY),
            _described(ebola(cells), EBOLA, national_dates(cells)),
        ],
        ignore_index=True,
    ).assign(hash=settings["hash"])[list(COLUMNS)]


def main(argv: Sequence[str]) -> int:
    """Write the table of the runs named; return the exit code."""
    config = runs.with_paper_config(runs.load_config())
    local = localconfig.read()
    known = runs.resolve(config, local)
    unknown = [name for name in argv if name not in known]
    if unknown or not argv:
        raise SystemExit(f"name runs of {', '.join(known)}")
    table = pd.concat(
        [
            score_run(
                known[name],
                Path(local["SCORE_CACHE"]),
                config["ebola"]["prospective_from"],
            )
            for name in argv
        ]
    )
    out = ROOT / config["huggingface"]["scores"]
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"{len(table)} rows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
