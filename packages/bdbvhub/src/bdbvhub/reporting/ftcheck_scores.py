# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""One BDBV check model's scores, made once and read by every page.

A model's scores do not depend on which other models are scored with it
(`nowcasteval.nowcast.score_releases`), so each forecast folder of the
check (`bdbvhub.ftcheck`) is scored alone and its tables kept (`store`).
A checkpoint's page (`bdbvhub.reporting.ftcheck_report`) reads the
reference models' tables rather than scoring them again. The folder is
read and scored a release at a time, so one release's draws are held at
once.

Kept apart from `bdbvhub.ftcheck`, so the check's code key
(`flowlib.scoring.ft_check_key`) does not move with it.

- `score_folder`: a folder's tables.
- `store`, `load`: the same, written to and read from a file.
- `final_quantiles`: the quantiles the explorer shows.
- `draw_digests`: what tells two models' draws apart.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pandas as pd

from bdbvhub.compare import forecast_quantiles
from bdbvhub.ftcheck import BACKTEST_CONFIG, RELEASES, read, release_tasks
from nowcasteval.nowcast import (
    ReleaseForecasts,
    resolve_truth_delay,
    rolling_truth,
    score_releases,
)

__all__ = [
    "TABLES",
    "draw_digests",
    "final_quantiles",
    "load",
    "score_folder",
    "store",
]

TABLES: Final = ("scores", "quantiles", "forecasts", "blocks", "draws")
"""A folder's tables: its complete weeks' scores, those weeks' quantiles
with their truth, every forecast's quantiles (`final_quantiles`), a
Chronos-3 model's block sizes by release and its draws' digests
(`draw_digests`)."""


def final_quantiles(samples: pd.DataFrame) -> pd.DataFrame:
    """Return the quantiles of each forecast's final-count draws.

    Of every forecast week, complete or not, once per model and round
    (`compare.forecast_quantiles`, as the this-round page), each origin
    as the round.

    Parameters
    ----------
    samples : pandas.DataFrame
        `ReleaseForecasts.samples`: `model`, `origin`, `location`,
        `target_end_date`, `sample` and `value`.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `source`, `reference_date`, `location`,
        `target_end_date` and the quantiles.
    """
    return forecast_quantiles(
        samples.assign(
            source="real",
            reference_date=samples["origin"].astype(str),
            target_end_date=samples["target_end_date"].astype(str),
        )
    )


def draw_digests(samples: pd.DataFrame) -> pd.DataFrame:
    """Return a digest of each model's draws at each origin.

    Of the values in the order they were written, as
    `nowcasteval.nowcast.score_releases` compares models scored together,
    so two models have one digest where they gave the same draws.
    Chronos-3's draws are seeded from its model's name, so two models with
    the same weights still have their own.

    Parameters
    ----------
    samples : pandas.DataFrame
        `ReleaseForecasts.samples`.

    Returns
    -------
    pandas.DataFrame
        Columns `model`, `origin` and `draws`.
    """
    rows = [
        {
            "model": model,
            "origin": str(origin),
            "draws": hashlib.sha256(
                values.to_numpy(dtype=float).tobytes()
            ).hexdigest(),
        }
        for (model, origin), values in samples.groupby(["model", "origin"])[
            "value"
        ]
    ]
    return pd.DataFrame(rows, columns=["model", "origin", "draws"])


def _by_release(folder: Path) -> Iterator[ReleaseForecasts]:
    """Yield a folder's forecasts a release at a time, by date."""
    if (folder / RELEASES).is_dir():
        for part in sorted((folder / RELEASES).iterdir()):
            if part.is_dir() and not part.name.startswith("."):
                yield read([part])
        return
    whole = read([folder])
    for origin in sorted(set(whole.runs["origin"].astype(str))):
        yield ReleaseForecasts(
            *(
                t.loc[t["origin"].astype(str) == origin] if len(t) else t
                for t in (whole.runs, whole.samples, whole.delays, whole.fits)
            )
        )


def score_folder(
    folder: Path | str,
    data: Path | str,
    config: Path | str = BACKTEST_CONFIG,
) -> dict[str, pd.DataFrame]:
    """Return the `TABLES` of one forecast folder, scored alone.

    Only the complete weeks are scored, so no draw of what a later
    release reports is made (`nowcasteval.nowcast.reported_samples`).

    Parameters
    ----------
    folder : pathlib.Path or str
        A model's forecasts (`bdbvhub.ftcheck.forecast`).
    data : pathlib.Path or str
        The tidy hub data.
    config : pathlib.Path or str
        The backtest config.

    Returns
    -------
    dict of str to pandas.DataFrame
    """
    folder = Path(folder)
    tasks, target, daily, conf = release_tasks(data, config)
    delay = resolve_truth_delay(conf, target)
    week = ["location", "target_end_date"]
    known = rolling_truth(target.loc[target["kind"] == "real"], delay)[week]
    found: dict[str, list[pd.DataFrame]] = {t: [] for t in TABLES}
    for run in _by_release(folder):
        if not len(run.samples):
            continue
        found["draws"].append(draw_digests(run.samples))
        found["forecasts"].append(final_quantiles(run.samples))
        # A release whose weeks have no truth yet has nothing to score.
        weeks = run.samples[week].drop_duplicates()
        if weeks.merge(known, on=week).empty:
            continue
        got = score_releases(
            [t for t in tasks if t.vintage in set(run.runs["origin"])],
            daily,
            target,
            # With no delay summary, only the complete weeks are scored.
            dataclasses.replace(run, delays=run.delays.iloc[:0]),
            truth_delay=delay,
        )
        for name in ("scores", "quantiles"):
            table = getattr(got, name)
            if len(table):
                found[name].append(table.loc[table["target"] == "complete"])
    if (folder / "blocks.csv").exists():
        blocks = pd.read_csv(folder / "blocks.csv")
        found["blocks"].append(blocks.assign(model=folder.name))
    return {
        name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for name, parts in found.items()
    }


def store(
    folder: Path | str,
    data: Path | str,
    out: Path | str,
    config: Path | str = BACKTEST_CONFIG,
) -> Path:
    """Score `folder` (`score_folder`) and write its tables to `out`.

    A gzipped pickle, moved into place, so every value reads back as it
    was made (`load`).
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    with gzip.open(tmp, "wb") as f:
        pickle.dump(score_folder(folder, data, config), f)
    tmp.replace(out)
    return out


def load(path: Path | str) -> dict[str, pd.DataFrame]:
    """Return the tables `store` wrote."""
    with gzip.open(path, "rb") as f:
        tables: dict[str, pd.DataFrame] = pickle.load(f)
    return tables
