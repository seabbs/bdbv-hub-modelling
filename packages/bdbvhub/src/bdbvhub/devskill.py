"""Ebola development skill from reference scores made once.

`bdbvhub.devunit.skill` scores the reference models' folders and the
checkpoints' together. A model's scores do not depend on which other
models are scored with it (`nowcasteval.nowcast.score_releases`), so
the references at a size are scored once (`reference_scores`) and each
checkpoint's skill scores only its own folder and stacks its scores
with theirs (`skill`), giving the table scoring them together gives.

Kept apart from `bdbvhub.devunit`, which the BDBV check's forecasts
import, so the check's code key (`flowlib.scoring.ft_check_key`) does
not move with it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import pandas as pd

from bdbvhub.devunit import (
    MATCH,
    METRICS,
    development_tasks,
    relabel,
    skill_rows,
)
from nowcasteval.nowcast import ReleaseForecasts

__all__ = [
    "SCORED",
    "complete_scores",
    "read_scores",
    "reference_scores",
    "skill",
    "write_scores",
]

SCORED: Final = ("model", *MATCH, *METRICS)
"""The complete-week score columns the skill reads (`skill_rows`)."""
_TEXT: Final = ("model", *MATCH)


def _scored(scores: pd.DataFrame) -> pd.DataFrame:
    """Return `scores` as `SCORED`: the match columns text, metrics floats."""
    out = scores.reindex(columns=list(SCORED))
    typed: pd.DataFrame = out.astype(
        {**dict.fromkeys(_TEXT, str), **dict.fromkeys(METRICS, float)}
    )
    return typed.reset_index(drop=True)


def complete_scores(
    parts: Sequence[Path | str],
    checkpoints: Mapping[str, Path | str],
    data: Path | str,
    before: str | None = None,
    config: Path | str | None = None,
) -> pd.DataFrame:
    """Return the complete-week scores of folders `parts` and `checkpoints`.

    Each checkpoint's folder is named by its key (`relabel`), as
    `bdbvhub.devunit.skill` scores them. Columns are `SCORED`.
    """
    from bdbvhub.ftcheck import BACKTEST_CONFIG, read, release_tasks
    from nowcasteval import nowcast

    folders = ([read(parts)] if parts else []) + [
        relabel(read([p]), name) for name, p in checkpoints.items()
    ]
    if not folders:
        return _scored(pd.DataFrame())
    tasks, target, daily, conf = release_tasks(data, config or BACKTEST_CONFIG)
    run = ReleaseForecasts(
        **{
            n: nowcast.stack_parts([getattr(r, n) for r in folders])
            for n in ReleaseForecasts._NAMES
        }
    )
    scores = nowcast.score_releases(
        development_tasks(tasks, before),
        daily,
        target,
        run,
        truth_delay=nowcast.resolve_truth_delay(conf, target),
    ).scores
    if not scores.empty:
        scores = scores.loc[scores["target"] == "complete"]
    return _scored(scores)


def write_scores(scores: pd.DataFrame, out: Path | str) -> Path:
    """Write `complete_scores` to `out` (gzipped CSV) for `read_scores`."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    _scored(scores).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(out)
    return out


def read_scores(path: Path | str) -> pd.DataFrame:
    """Return the scores `write_scores` wrote, every value as it was."""
    scores = pd.read_csv(
        path, compression="gzip", dtype=dict.fromkeys(_TEXT, str)
    )
    return _scored(scores)


def reference_scores(
    parts: Sequence[Path | str],
    data: Path | str,
    out: Path | str,
    before: str | None = None,
    config: Path | str | None = None,
) -> pd.DataFrame:
    """Score reference folders `parts` once and write them to `out`.

    Returns the scores, which each checkpoint's `skill` reads.
    """
    scores = complete_scores(parts, {}, data, before, config)
    write_scores(scores, out)
    return scores


def skill(
    stored: pd.DataFrame | Path | str,
    checkpoints: Mapping[str, Path | str],
    data: Path | str,
    reference: str = "randomwalknowcast",
    before: str | None = None,
    config: Path | str | None = None,
) -> pd.DataFrame:
    """Return `checkpoints`' skill with references scored once.

    `stored` are the references' scores (`reference_scores`, or the file
    it wrote), made with the same `before` or none. Only the checkpoints
    are scored; the table is `bdbvhub.devunit.skill`'s of the references'
    folders and `checkpoints`.
    """
    if not isinstance(stored, pd.DataFrame):
        stored = read_scores(stored)
    scores = pd.concat(
        [
            _scored(stored),
            complete_scores([], checkpoints, data, before, config),
        ],
        ignore_index=True,
    )
    return skill_rows(scores, reference, before)
