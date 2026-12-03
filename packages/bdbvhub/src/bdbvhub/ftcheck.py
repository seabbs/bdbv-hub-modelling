"""The BDBV foundation-model check: Chronos-2 on every hub release, scored.

Each model forecasts every real release of the hub data that has a later
one (`nowcasteval.nowcast.forecast_releases`), alone, into its own folder,
so the reference models are made once and a new fine-tuned checkpoint
reruns only itself. The Chronos-2 models, zero-shot and fine-tuned alike,
build the fine-tuned models' layout: one joint block of the country,
every province and the active zones, and one block per province of the
province and all its zones (`nowcastfoundation.forecaster.active_views`,
the rule in `packages/nowcastfoundation/config/finetune.toml`).

The report (`bdbvhub.reporting.ftcheck_report`) scores the folders
together (`score_releases`) and gives each model's pairwise relative
skill (`nowcasteval.scoring.pairwise_skill`) on the CRPS and the log
CRPS, scaled to the reference, overall and by weeks back, with each
model's forecasts and rounds; each model's calibration by level and
weeks back (`calibration`: medians against truth and against what was
already reported, 90% coverage) and the week-to-week roughness of its
medians against the truth's (`roughness`); the active zones per release;
and the forecasts with their 50% and 90% intervals. Only the hub's
weekly targets at its locations are scored.

- `release_tasks`: the scored tasks of every release.
- `check_model`: a model as the check runs it.
- `forecast`: one model's forecasts, written to a folder.
- `read`: the forecasts of folders `forecast` wrote.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from bdbvhub.models import get_model
from bdbvhub.store import store
from nowcastbdbv.data.tidy import load_daily, load_delays, load_target
from nowcastbdbv.data.zones import load_zone_data
from nowcasteval import backtest as bt
from nowcasteval.nowcast import (
    ReleaseForecasts,
    forecast_releases,
)
from nowcastfoundation.forecaster import (
    FINETUNED_ENV,
    FoundationModel,
    active_zone_rule,
)
from nowcastutils.base import ForecastModel, ForecastTask

__all__ = [
    "BACKTEST_CONFIG",
    "check_model",
    "forecast",
    "read",
    "release_tasks",
]

BACKTEST_CONFIG = "packages/nowcastbdbv/config/backtest.toml"
"""The backtest config the check reads by default."""


def release_tasks(
    data: Path | str,
    config: Path | str = BACKTEST_CONFIG,
) -> tuple[list[ForecastTask], pd.DataFrame, pd.DataFrame, Any]:
    """Return the scored task of every release, the target, daily, config.

    Parameters
    ----------
    data : pathlib.Path or str
        The tidy hub data (`bdbvhub data`).
    config : pathlib.Path or str
        The backtest config.

    Returns
    -------
    tuple
        The tasks, the target table, the daily onsets and the config.
    """
    conf = bt.load_config(config)
    target, delays, daily = (
        load_target(data),
        load_delays(data),
        load_daily(data),
    )
    tasks = store.origin_tasks(
        target, delays, conf, daily, load_zone_data(data)
    ).values()
    return bt.tasks_for_scoring(list(tasks), conf), target, daily, conf


def check_model(name: str, checkpoint: str | None = None) -> ForecastModel:
    """Return a registered model as the check runs it.

    Parameters
    ----------
    name : str
        A registered model.
    checkpoint : str, optional
        The fine-tuned checkpoint (a settings hash) an `_ft` model loads,
        in place of `packages/nowcastfoundation/config/finetune.toml`'s.

    Returns
    -------
    ForecastModel
        The model; a Chronos-2 model with the active-zone rule.
    """
    if checkpoint:
        os.environ[FINETUNED_ENV] = checkpoint
    model = get_model(name)
    if isinstance(model, FoundationModel):
        cases, weeks, recent = active_zone_rule()
        model = dataclasses.replace(
            model,
            active_zone_cases=cases,
            active_zone_weeks=weeks,
            active_zone_recent_weeks=recent,
        )
    return model


def forecast(
    name: str,
    data: Path | str,
    out: Path | str,
    checkpoint: str | None = None,
    config: Path | str = BACKTEST_CONFIG,
    before: str | None = None,
    shard: tuple[int, int] | None = None,
    hub_only: bool = False,
) -> ReleaseForecasts:
    """Forecast every release with one model and write its folder.

    Each release's forecasts go to their own folder as they are made
    (`RELEASES`), and a run resumes from those there; `read` stacks them.
    Also writes `blocks.csv`, the block sizes of a Chronos-2 model at
    each release (`FoundationModel.block_sizes`).

    Parameters
    ----------
    name : str
        A registered model.
    data : pathlib.Path or str
        The tidy hub data.
    out : pathlib.Path or str
        The folder.
    checkpoint : str, optional
        See `check_model`.
    config : pathlib.Path or str
        The backtest config (`release_tasks`).
    before : str, optional
        The Ebola test part's first round: releases feeding it or a later
        round are not forecast (`bdbvhub.devunit.development`).
    shard : tuple of int, optional
        `(k, n)`: forecast only every `n`th release from the `k`th, by
        date, into the release folders; a run without a shard then
        reuses them.
    hub_only : bool
        Keep only the draws of the hub's places and weeks
        (`bdbvhub.devunit.hub_weeks`), all the Ebola unit and skill read.

    Returns
    -------
    ReleaseForecasts
        The forecasts (the shard's alone with `shard`).
    """
    tasks, target, _, _ = release_tasks(data, config)
    if before is not None:
        from bdbvhub.devunit import development_tasks

        tasks = development_tasks(tasks, before)
    tasks = sorted(tasks, key=lambda t: t.vintage)
    # Only releases with a later one are forecast, so none has an empty
    # folder.
    scored = _scored(tasks, target)
    if shard is not None:
        scored = scored[shard[0] :: shard[1]]
    model = check_model(name, checkpoint)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = [
        _release_part(out / RELEASES / t.vintage, t, target, model, hub_only)
        for t in scored
    ]
    if shard is not None:
        return ReleaseForecasts.read(parts)
    if isinstance(model, FoundationModel):
        sizes = [
            model.block_sizes(t).assign(origin=t.vintage)
            for t in tasks
            if t.kind == "real"
        ]
        pd.concat(sizes, ignore_index=True).to_csv(
            out / "blocks.csv", index=False
        )
    return ReleaseForecasts.read(parts)


def read(folders: Sequence[Path | str]) -> ReleaseForecasts:
    """Return the forecasts of folders `forecast` wrote, stacked in order.

    A folder's forecasts are its release folders (`RELEASES`), by date;
    a folder without them holds its forecasts stacked.
    """
    parts = []
    for folder in map(Path, folders):
        releases = folder / RELEASES
        if releases.is_dir():
            parts += sorted(
                p
                for p in releases.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
        else:
            parts.append(folder)
    return ReleaseForecasts.read(parts)


def _scored(
    tasks: Sequence[ForecastTask], target: pd.DataFrame
) -> list[ForecastTask]:
    """Return the tasks `forecast_releases` forecasts.

    Those of real releases with a later real release, which their
    forecasts are scored against.
    """
    real = target.loc[target["kind"] == "real", "vintage"].astype(str)
    latest = real.max() if len(real) else ""
    return [t for t in tasks if t.kind == "real" and str(t.vintage) < latest]


RELEASES = "releases"
"""Where a check forecast keeps each release's forecasts as it goes, so a
restart resumes from the releases written (`_release_part`)."""


def _release_part(
    where: Path,
    task: ForecastTask,
    target: pd.DataFrame,
    model: ForecastModel,
    hub_only: bool = False,
) -> Path:
    """Return the folder of one release's forecasts, made if missing.

    Written beside it and moved into place, so a folder there is whole;
    one left by a run that stopped part way is made again. The forecast
    folder is named by its code key (`flowlib.scoring.ft_check_key`), so
    a kept release is from the same code. A folder with no model run
    holds no forecasts, so it is made again. With `hub_only`, only the
    draws of the hub's places and weeks are kept (`forecast`).
    """
    if where.is_dir() and len(ReleaseForecasts.read([where]).runs):
        return where
    tmp = where.with_name(f".{where.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    run = forecast_releases([task], target, [model])
    if hub_only and len(run.samples):
        from bdbvhub.devunit import hub_weeks

        run = dataclasses.replace(run, samples=hub_weeks(run.samples))
    run.write(tmp)
    shutil.rmtree(where, ignore_errors=True)
    tmp.rename(where)
    return where
