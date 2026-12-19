# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Score our models and the hub teams on the German nowcast benchmark.

The benchmark is that of Wolffram et al. (2023): nowcasts of the 7-day
hospitalisation incidence by Meldedatum in Germany, made each day from
2021-11-22 to 2022-04-29, for Germany, its states and its age groups.
The hub collected them as quantiles at `QUANTILE_LEVELS` and scored them
by WIS and the coverage of the 50% and 95% intervals. They are scored the
same way here.

The nowcast dates are split in two halves at `GermanyConfig.split_date`.
The first half is for developing and checking our setup; the second is
held out for the paper (`nowcast_dates`).

`germany_forecasts` runs our models on the tasks of each nowcast date,
for the sums ending on every day from 0 to 28 days back (`HORIZONS`, so
one forecast with one context end gives every sum): Chronos-3 on the
date's one joint task (`nowcastgermany.data.joint_task`), the other
models on its states and age groups tasks
(`nowcastgermany.data.nowcast_tasks`). It keeps their
quantiles at
`QUANTILE_LEVELS`: a model's own where it gives them, else those of its
samples (`nowcasteval.marginals.forecast_quantiles`).
`team_forecasts` takes the hub teams' submitted quantiles at the same
horizons.
`with_truth` adds each sum's truth, its count in the data $D$ days after
it ends, the paper's 40-day truth (`rolling_truth`).
`score_germany` scores both by `score_quantiles`, and `relative_scores`
gives each model's pairwise relative skill, scaled to a reference:
`randomwalknowcast` on the page and in the paper.
`paper_forecasts` writes the forecasts as the paper's long table.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import pickle
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.stats import norm

from nowcasteval.marginals import forecast_quantiles
from nowcasteval.nowcast import rolling_truth
from nowcasteval.scoring import pairwise_skill, score_quantiles
from nowcastfoundation.forecaster import (
    BASELINENOWCAST_MODELS,
    FoundationModel,
    nowcast_model,
    prefetch,
)
from nowcastgermany.data import (
    ALL_AGES,
    GERMANY,
    HORIZONS,
    PLACE_NAMES,
    STATES,
    hub_forecasts,
    hub_target,
    is_joint,
    joint_task,
    level,
    nowcast_tasks,
    within_delay,
)
from nowcastutils.base import (
    ForecastModel,
    ForecastTask,
    ModelUnavailableError,
    get_model,
    list_models,
)
from nowcastutils.web import download

log = logging.getLogger(__name__)

__all__ = [
    "FORECAST_LEVELS",
    "OUTER_LEVELS",
    "PAPER_COLUMNS",
    "QUANTILE_LEVELS",
    "SCORE_COLUMNS",
    "TEAM_NAMES",
    "GermanyConfig",
    "asof_sums",
    "fetch_germany",
    "germany_forecasts",
    "load_germany_config",
    "nowcast_dates",
    "paper_forecasts",
    "read_submissions",
    "relative_scores",
    "run_models",
    "score_germany",
    "team_forecasts",
    "with_truth",
]

QUANTILE_LEVELS: Final = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
"""The quantile levels the hub collected."""

OUTER_LEVELS: Final = (0.05, 0.95)
"""The 90% interval's levels, which the hub did not collect."""

FORECAST_LEVELS: Final = tuple(sorted((*QUANTILE_LEVELS, *OUTER_LEVELS)))
"""The levels our models forecast: the hub's, scored with its WIS, and
the 90% interval's, for its coverage."""

SCORE_COLUMNS: Final = (
    "wis",
    "dispersion",
    "overprediction",
    "underprediction",
    "ae_median",
    "coverage_50",
    "coverage_80",
    "coverage_90",
    "coverage_95",
)
"""Scores of each forecast, from its quantiles at `QUANTILE_LEVELS`, and
`coverage_90` from `OUTER_LEVELS` where a forecast has them."""

PAPER_COLUMNS: Final = (
    "study",
    "model",
    "location",
    "stratum",
    "target",
    "origin_date",
    "target_date",
    "horizon",
    "quantile_level",
    "sample_id",
    "value",
    "truth",
)
"""Columns of the paper's long forecast table (`paper/schema.md`)."""

TEAM_NAMES: Final = {
    "Epiforecasts-independent": "Epiforecasts",
    "ILM-prop": "ILM",
    "KIT-frozen_baseline": "KIT-frozen_baseline",
    "KIT-simple_nowcast": "KIT",
    "LMU_StaBLab-GAM_nowcast": "LMU",
    "NowcastHub-MeanEnsemble": "MeanEnsemble",
    "NowcastHub-MedianEnsemble": "MedianEnsemble",
    "RIVM-KEW": "RIVM",
    "RKI-weekly_report": "RKI",
    "SU-hier_bayes": "SU",
    "SZ-hosp_nowcast": "SZ",
}
"""The paper's name of each hub model."""

_SUBMISSION: Final = (
    "model",
    "location",
    "age_group",
    "forecast_date",
    "target_end_date",
    "target",
    "quantile",
    "value",
)
"""Columns of a submission used, besides `type`."""

_RKI_ERROR: Final = 1e6
"""RKI quantiles above this are errors, which the paper replaced."""

TARGETS: Final = ("7day", "daily")
"""The German views: the hub's 7-day rolling sums, and each day's count,
each scored on its truth as reported $D$ days after it ends."""

_KEYS = ("model", "target", "origin", "truth_vintage", "location")
"""Columns that, with the week, identify a scored forecast."""


@dataclass(frozen=True)
class GermanyConfig:
    """The benchmark's source and settings.

    From `packages/nowcastgermany/config/germany.toml`.

    Attributes
    ----------
    repo, commit, triangle : str
        The hub repository, its commit and the reporting triangle's path.
    teams_repo, teams_commit : str
        The paper's evaluation repository and its commit.
    submissions : tuple of str
        Paths there of the hub teams' submissions.
    first_date, last_date : str
        The first and last nowcast date of the hub's evaluation, the dates
        the hub teams are compared on.
    plot_start : str
        The first day of the truth the plots show as context
        (`truth_context`), before the first nowcast date. Scores stay on
        the nowcast dates. Defaults to `first_date`.
    split_date : str
        The first nowcast date of the held-out half. The dates before it
        are for development.
    models : tuple of str
        The models run.
    held_out_models : tuple of str
        Models run on the held-out half only, such as those fine-tuned on
        the development half (`run_models`).
    n_samples, seed : int
        Samples per forecast, and the seed.
    truth_delay : int
        $D$, the days after a sum ends that its truth is reported by.
    baseline : str
        The model the page's relative scores divide by.
    paper_baseline : str
        The model the paper's relative scores divide by.
    daily_baseline : str
        The model the checkpoint comparisons' relative scores on daily
        counts divide by (`nowcastgermany.checkpoint`); the paper's daily
        scores divide by `paper_baseline`.
    hidden : tuple of str
        Models switched off on the page until the reader switches them on.
    plot_every : int
        The nowcast plots show every this many development dates.
    targets : tuple of str
        The views the checkpoint units forecast: `7day`, the hub's 7-day
        rolling sums, and `daily`, each day's count (`TARGETS`).
    horizons : tuple of int
        Days from the nowcast date to the end of each 7-day sum the
        checkpoint units forecast: `forecast_days` ahead down to the hub's
        28 days back (`HORIZONS`).
    """

    repo: str
    commit: str
    triangle: str
    teams_repo: str
    teams_commit: str
    submissions: tuple[str, ...]
    first_date: str
    last_date: str
    split_date: str
    models: tuple[str, ...]
    n_samples: int
    seed: int
    truth_delay: int
    baseline: str
    paper_baseline: str
    hidden: tuple[str, ...]
    plot_every: int
    held_out_models: tuple[str, ...] = ()
    horizons: tuple[int, ...] = HORIZONS
    targets: tuple[str, ...] = ("7day",)
    daily_baseline: str = "foundation_zeroshot"
    plot_start: str = ""

    def __post_init__(self) -> None:
        """Start the plots' truth at the hub's first date unless set."""
        if not self.plot_start:
            object.__setattr__(self, "plot_start", self.first_date)


def run_models(config: GermanyConfig, held_out: bool) -> tuple[str, ...]:
    """Return the models a half runs: `held_out_models` join the held-out.

    A held-out model that is not registered yet, such as one whose
    checkpoint is still pending, is left out with a warning.

    Parameters
    ----------
    config : GermanyConfig
        The settings.
    held_out : bool
        The held-out half rather than the development half.

    Returns
    -------
    tuple of str
    """
    if not held_out:
        return config.models
    known = {s.name for s in list_models()}
    waiting = [m for m in config.held_out_models if m not in known]
    if waiting:
        log.warning(
            "Held-out models not registered yet, left out: %s.",
            ", ".join(waiting),
        )
    extra = tuple(m for m in config.held_out_models if m in known)
    return (*config.models, *extra)


def load_germany_config(
    path: Path | str = "packages/nowcastgermany/config/germany.toml",
) -> GermanyConfig:
    """Read the benchmark settings.

    Parameters
    ----------
    path : pathlib.Path or str
        The TOML file.

    Returns
    -------
    GermanyConfig
        The settings.
    """
    raw = tomllib.loads(Path(path).read_text())
    hub, teams, now = raw["hub"], raw["teams"], raw["nowcast"]
    return GermanyConfig(
        repo=hub["repo"],
        commit=hub["commit"],
        triangle=hub["triangle"],
        teams_repo=teams["repo"],
        teams_commit=teams["commit"],
        submissions=tuple(teams["submissions"]),
        first_date=now["first_date"],
        last_date=now["last_date"],
        split_date=now["split_date"],
        models=tuple(now["models"]),
        n_samples=int(now["n_samples"]),
        seed=int(now["seed"]),
        truth_delay=int(raw["truth"]["delay"]),
        baseline=raw["scoring"]["baseline"],
        paper_baseline=raw["scoring"]["paper_baseline"],
        hidden=tuple(raw["page"]["hidden"]),
        plot_every=int(raw["page"]["plot_every"]),
        held_out_models=tuple(now.get("held_out_models", ())),
        horizons=tuple(
            range(int(now.get("forecast_days", 0)), min(HORIZONS) - 1, -1)
        ),
        targets=tuple(now.get("targets", ("7day",))),
        daily_baseline=raw["scoring"].get(
            "daily_baseline", "foundation_zeroshot"
        ),
        plot_start=now.get("plot_start", ""),
    )


def nowcast_dates(config: GermanyConfig, held_out: bool = False) -> list[str]:
    """Return the nowcast dates of one half, oldest first.

    Parameters
    ----------
    config : GermanyConfig
        Gives the first, last and split date.
    held_out : bool
        The held-out half, from the split date on, rather than the
        development half before it.

    Returns
    -------
    list of str
        ISO dates.
    """
    days = pd.date_range(config.first_date, config.last_date, freq="D")
    dates = [d.date().isoformat() for d in days]
    return [d for d in dates if (d >= config.split_date) == held_out]


def fetch_germany(  # pragma: no cover - network
    config: GermanyConfig, dest: Path | str
) -> dict[str, object]:
    """Download the triangle and the teams' submissions at their commits.

    Parameters
    ----------
    config : GermanyConfig
        The sources.
    dest : pathlib.Path or str
        Directory the files go to, by base name, with `sources.json`.

    Returns
    -------
    dict
        The sources, also written to `dest/sources.json`.
    """
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    files = [(config.repo, config.commit, config.triangle)] + [
        (config.teams_repo, config.teams_commit, path)
        for path in config.submissions
    ]
    for repo, commit, path in files:
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{path}"
        (out / Path(path).name).write_bytes(download(url))
    sources: dict[str, object] = {
        "files": [
            {"repo": repo, "commit": commit, "path": path}
            for repo, commit, path in files
        ],
        "accessed": dt.date.today().isoformat(),
    }
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return sources


def asof_sums(
    triangle: pd.DataFrame,
    dates: Sequence[str],
    weeks: int = 8,
    days: int = 7,
) -> pd.DataFrame:
    """Return the 7-day sums as each nowcast date's data gave them.

    With `days=1`, each day's count instead (`hub_target`).

    Parameters
    ----------
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date.
    dates : sequence of str
        Nowcast dates.
    weeks : int
        How far back the sums go, from each nowcast date.
    days : int
        Days each sum spans: 7 for the hub's target, 1 for daily counts.

    Returns
    -------
    pandas.DataFrame
        Columns `origin` (the nowcast date), `location` (the place),
        `target_end_date`, every day from `weeks` weeks before the
        nowcast date to it, and `total`, the sum reported by the nowcast
        date.
    """
    cols = ["origin", "location", "target_end_date", "total"]
    if not dates:
        return pd.DataFrame(columns=cols)
    first = dt.date.fromisoformat(min(dates)) - dt.timedelta(weeks=weeks)
    ends = pd.date_range(first, max(dates), freq="D").date.astype(str)
    sums = hub_target(triangle, list(ends), days=days)
    sums = sums.loc[sums["vintage"].isin(set(dates))].rename(
        columns={"vintage": "origin"}
    )
    back = pd.to_datetime(sums["origin"]) - pd.to_datetime(
        sums["target_end_date"]
    )
    keep = back.dt.days <= 7 * weeks
    return sums.loc[keep, cols].reset_index(drop=True)


def _tasks(
    triangle: pd.DataFrame,
    date: str,
    n_samples: int,
    seed: int,
    root: Path | None,
    horizons: Sequence[int] = HORIZONS,
    max_delay: int | None = None,
) -> list[ForecastTask]:
    """Return a date's tasks, from the store `root` if it holds them.

    The store holds each date's tasks (states, ages, then the joint task
    `joint_task`) as a gzip-compressed pickle (level 1: about 40 times
    smaller, and fast to read). Tasks of other horizons than the hub's are
    kept in a folder named by them, and tasks with a `max_delay` in a
    folder named by it.
    """

    def build() -> list[ForecastTask]:
        args = (triangle, date, n_samples, seed, horizons)
        return [
            *nowcast_tasks(*args, max_delay=max_delay),
            joint_task(*args, max_delay=max_delay),
        ]

    if root is None:
        return build()
    root = Path(root)
    if tuple(horizons) != tuple(HORIZONS):
        root = root / f"horizons{min(horizons)}_{max(horizons)}-{len(horizons)}"
    if max_delay is not None:
        root = root / f"max_delay{max_delay}"
    path = root / f"{date}.pkl.gz"
    if path.exists():
        return list(pickle.loads(gzip.decompress(path.read_bytes())))
    tasks = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    raw = pickle.dumps(tasks, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.write_bytes(gzip.compress(raw, compresslevel=1))
    tmp.rename(path)
    return tasks


def _german(model: ForecastModel) -> ForecastModel:
    """Return `model` as the German study runs it.

    A Chronos-3 model cuts the German joint block by training's views
    alone (`block_views`), never by the Ebola active-zone rule.
    """
    if (
        isinstance(model, FoundationModel)
        and getattr(model, "active_zone_cases", None) is not None
    ):
        return replace(model, active_zone_cases=None)
    return model


def _timed_prefetch(
    name: str,
    model: FoundationModel,
    tasks: Sequence[ForecastTask],
    timings: list[dict[str, Any]] | None,
) -> FoundationModel:
    """`prefetch` the model, recording its seconds in `timings`."""
    start = time.perf_counter()
    out = prefetch(model, tasks, FORECAST_LEVELS)
    if timings is not None:
        timings.append(
            {
                "model": name,
                "origin": "",
                "stage": "prefetch",
                "seconds": time.perf_counter() - start,
            }
        )
    return out


def germany_nowcasts(
    models: Sequence[str],
    triangle: pd.DataFrame,
    dates: Sequence[str],
    n_samples: int,
    seed: int,
    tasks_dir: Path | None = None,
    horizons: Sequence[int] = HORIZONS,
    max_delay: int | None = None,
) -> None:
    """Fit the baselinenowcast models' nowcasts of `dates` into the cache.

    Of `models`, those forecasting on baselinenowcast's nowcast
    (`BASELINENOWCAST_MODELS`), each as `germany_forecasts` runs it but
    with no Chronos-3 weights (`nowcast_model`), so the forecasts of any
    checkpoint read them (`FoundationModel.prime_nowcast`). The arguments
    are `germany_forecasts`'.
    """
    if max_delay is not None:
        triangle = within_delay(triangle, max_delay)
    # As the German study runs them (`_german`).
    built = [
        replace(nowcast_model(m), active_zone_cases=None)
        for m in models
        if m in BASELINENOWCAST_MODELS
    ]
    if not built:
        return
    for date in dates:
        tasks = _tasks(
            triangle, date, n_samples, seed, tasks_dir, horizons, max_delay
        )
        for task in tasks:
            for model in built:
                if not _takes(model, task):
                    continue
                try:
                    model.prime_nowcast(task)
                except ModelUnavailableError:
                    # The forecast skips it too.
                    continue


def germany_forecasts(
    models: Sequence[str],
    triangle: pd.DataFrame,
    dates: Sequence[str],
    n_samples: int,
    seed: int,
    tasks_dir: Path | None = None,
    horizons: Sequence[int] = HORIZONS,
    max_delay: int | None = None,
    timings: list[dict[str, Any]] | None = None,
    targets: Sequence[str] = ("7day",),
) -> pd.DataFrame:
    """Nowcast each date with each model, as quantiles at the hub's levels.

    Parameters
    ----------
    models : sequence of str
        Registered model names.
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date
        (`nowcastgermany.data.read_triangle`).
    dates : sequence of str
        Nowcast dates.
    n_samples, seed : int
        Samples per forecast where the quantiles come from samples, and
        their seed, the same for every model.
    tasks_dir : pathlib.Path, optional
        A store of each date's tasks (`<date>.pkl`): read where it holds
        one, else built and written to it. The tasks are the same for
        every checkpoint, so they are built once (`checkpoint.german_tasks_dir`
        keys the store on what they are built from).
    horizons : sequence of int
        Days from each nowcast date to the end of each 7-day sum, the
        hub's 0 to -28 (`HORIZONS`) by default; days after it are
        forecasts (`nowcastgermany.data.nowcast_tasks`).
    max_delay : int, optional
        The truth's delay (`GermanyConfig.truth_delay`): the models see
        only the counts reported within it (`nowcastgermany.data.within_delay`),
        so they forecast the count the truth holds, not the eventual one.
        It is also each task's `max_delay`, so Chronos-3 has lags 0 to it
        (`FoundationModel.for_task`). A `tasks_dir` keeps such tasks in
        a folder named by it.
    timings : list, optional
        Given, a row is appended for each model and date: `model`,
        `origin`, `stage` (`forecast`) and `seconds`; and one for each
        Chronos-3 model's batched pass over every date (`stage`
        `prefetch`, `origin` empty).
    targets : sequence of str
        Views of `TARGETS` to forecast. `daily` rows are each day's count,
        from the same forecast as the 7-day sums, as a model's own
        quantiles of its daily count rows
        (`FoundationModel.daily_quantiles`); a model without them gives
        none.

    Returns
    -------
    pandas.DataFrame
        One row per quantile: `model`, `target`, `origin` (the nowcast date),
        `location` (the place), `target_end_date`, `horizon` (days),
        `quantile` and `value`, at `FORECAST_LEVELS`
        (`nowcasteval.marginals.forecast_quantiles`).
    """
    if max_delay is not None:
        triangle = within_delay(triangle, max_delay)
    built = [_german(get_model(m)) for m in models]
    # Chronos-3 is predicted for every date's tasks in a few batched passes,
    # so it needs them all at once. Each task holds its own copy of the
    # release history, so other models build one date's tasks at a time.
    tasks: dict[str, list[ForecastTask]] = {}
    if any(isinstance(m, FoundationModel) for m in built):
        tasks = {
            d: _tasks(
                triangle, d, n_samples, seed, tasks_dir, horizons, max_delay
            )
            for d in dates
        }
        every = [t for ts in tasks.values() for t in ts if is_joint(t)]
        built = [
            _timed_prefetch(name, m, every, timings)
            if isinstance(m, FoundationModel)
            else m
            for name, m in zip(models, built, strict=True)
        ]
        # The loop pops each date's tasks, which frees them only once this
        # list no longer holds them.
        del every
    keys = [
        "model", "target", "origin", "location", "target_end_date", "horizon"
    ]  # fmt: skip
    daily = "daily" in targets
    frames = []
    for date in dates:
        mine = tasks.pop(date, None)
        if mine is None:
            mine = _tasks(
                triangle, date, n_samples, seed, tasks_dir, horizons, max_delay
            )
        spent = dict.fromkeys(models, 0.0)
        for task in mine:
            for name, model in zip(models, built, strict=True):
                if not _takes(model, task):
                    continue
                start = time.perf_counter()
                at = forecast_quantiles(
                    model, task, FORECAST_LEVELS, n_samples, seed
                )
                spent[name] += time.perf_counter() - start
                if at.empty:
                    continue
                # `hub_forecasts` moves rows to the hub's dates and places,
                # carrying each row's level where it carries a sample.
                moved = hub_forecasts(
                    at.rename(columns={"quantile": "sample"}), task, date
                )
                frames.append(
                    moved.rename(
                        columns={
                            "forecast_date": "origin",
                            "sample": "quantile",
                        }
                    ).assign(target="7day")
                )
        if daily:
            frames += _daily_rows(models, built, mine, date)
        if timings is not None:
            timings += [
                {"model": m, "origin": date, "stage": "forecast", "seconds": t}
                for m, t in spent.items()
            ]
    if not frames:
        return pd.DataFrame(columns=[*keys, "quantile", "value"])
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values([*keys, "quantile"], kind="stable")[
        [*keys, "quantile", "value"]
    ].reset_index(drop=True)


def _takes(model: Any, task: ForecastTask) -> bool:
    """Return whether `model` forecasts `task` of a date's tasks.

    Chronos-3 takes the joint task, every other model the states and age
    groups tasks, so each hub place has one forecast of each model.
    """
    return isinstance(model, FoundationModel) == is_joint(task)


def _daily_rows(
    models: Sequence[str],
    built: Sequence[Any],
    tasks: Sequence[ForecastTask],
    date: str,
) -> list[pd.DataFrame]:
    """Return each model's own daily count quantiles of `tasks`."""
    out = []
    for name, model in zip(models, built, strict=True):
        own = getattr(model, "daily_quantiles", None)
        if own is None:
            continue
        for task in tasks:
            if not _takes(model, task):
                continue
            at = own(task, FORECAST_LEVELS)
            if at is None or at.empty:
                continue
            rows = at.rename(
                columns={"date": "target_end_date", "quantile": "sample"}
            ).assign(model=name, as_of=np.nan)
            moved = hub_forecasts(rows, task, date)
            out.append(
                moved.rename(
                    columns={"forecast_date": "origin", "sample": "quantile"}
                ).assign(target="daily")
            )
    return out


def daily_truth(
    triangle: pd.DataFrame, days: Sequence[str], truth_delay: int
) -> pd.DataFrame:
    """Return each place's count of each day as reported $D$ days later.

    Parameters
    ----------
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date.
    days : sequence of str
        The days.
    truth_delay : int
        $D$.

    Returns
    -------
    pandas.DataFrame
        `location` (each place of `PLACE_NAMES`), `target_end_date` (the
        day), `truth` and `truth_vintage` (the day plus $D$); `truth` is
        missing where the data hold no report that late.
    """
    places = triangle["location"].where(
        triangle["age_group"] == ALL_AGES, triangle["age_group"]
    )
    keep = places.isin(set(PLACE_NAMES)) & (
        (triangle["age_group"] == ALL_AGES) | (triangle["location"] == GERMANY)
    )
    rows = within_delay(
        triangle.loc[keep & triangle["reference_date"].isin(set(days))],
        truth_delay,
    )
    last = rows.sort_values("report_date").drop_duplicates(
        ["location", "age_group", "reference_date"], keep="last"
    )
    owner = last["location"].where(
        last["age_group"] == ALL_AGES, last["age_group"]
    )
    counts = dict(
        zip(
            zip(owner, last["reference_date"], strict=True),
            last["confirm"].astype(float),
            strict=True,
        )
    )
    final = str(triangle["report_date"].max())
    out = []
    for place in sorted(set(places.loc[keep])):
        for day in days:
            by = dt.date.fromisoformat(day) + dt.timedelta(days=truth_delay)
            seen = by.isoformat() <= final
            out.append(
                (
                    place,
                    day,
                    counts.get((place, day), 0.0) if seen else np.nan,
                    by.isoformat(),
                )
            )
    return pd.DataFrame(
        out, columns=["location", "target_end_date", "truth", "truth_vintage"]
    )


def with_truth(
    forecasts: pd.DataFrame, triangle: pd.DataFrame, truth_delay: int
) -> pd.DataFrame:
    """Add each forecast's truth: the sum as reported $D$ days after it ends.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `germany_forecasts` or `team_forecasts` output.
    triangle : pandas.DataFrame
        Counts by Meldedatum and report date.
    truth_delay : int
        $D$, the days after a sum ends that its truth is reported by.

    Returns
    -------
    pandas.DataFrame
        `forecasts` with `truth` and `truth_vintage` (the report date of
        the truth), missing for sums with no data $D$ days after them.
    """
    on = ["location", "target_end_date"]
    daily = (
        forecasts["target"] == "daily"
        if "target" in forecasts
        else pd.Series(False, index=forecasts.index)
    )
    parts = []
    sums = forecasts.loc[~daily]
    ends = sorted(set(sums["target_end_date"]))
    if ends:
        truth = rolling_truth(hub_target(triangle, ends), truth_delay)
        parts.append(sums.merge(truth, on=on, how="left"))
    days = forecasts.loc[daily]
    if not days.empty:
        truth = daily_truth(
            triangle, sorted(set(days["target_end_date"])), truth_delay
        )
        parts.append(days.merge(truth, on=on, how="left"))
    if not parts:
        return forecasts.assign(truth=np.nan, truth_vintage=None)
    return pd.concat(parts, ignore_index=True)


def truth_context(
    triangle: pd.DataFrame, config: GermanyConfig
) -> pd.DataFrame:
    """Return the truth the plots show, from `plot_start` on.

    Each place's daily count and 7-day sum of every day from
    `GermanyConfig.plot_start` to the last development nowcast date, as
    reported the truth delay after it, as the scores' truth
    (`with_truth`). Days with no report that late have no row.

    Returns
    -------
    pandas.DataFrame
        `location`, `target` (`7day` or `daily`), `target_end_date`,
        `truth` and `truth_vintage`.
    """
    last = min(
        pd.Timestamp(nowcast_dates(config)[-1]),
        pd.Timestamp(triangle["report_date"].max())
        - pd.Timedelta(days=config.truth_delay),
    )
    days = [
        d.date().isoformat() for d in pd.date_range(config.plot_start, last)
    ]
    week = rolling_truth(hub_target(triangle, days), config.truth_delay)
    day = daily_truth(triangle, days, config.truth_delay)
    cols = ["location", "target", "target_end_date", "truth", "truth_vintage"]
    out = pd.concat(
        [week.assign(target="7day"), day.assign(target="daily")],
        ignore_index=True,
    )[cols]
    return out.loc[out["truth"].notna()].reset_index(drop=True)


def score_germany(forecasts: pd.DataFrame, truth_delay: int) -> pd.DataFrame:
    """Score quantile forecasts on their truth, as the hub scored them.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `with_truth` output.
    truth_delay : int
        $D$, which names the target.

    Returns
    -------
    pandas.DataFrame
        One row per forecast with a truth: `model`, `target`
        (`"<D>-day"`), `origin`, `truth_vintage`, `location`,
        `target_end_date`, `horizon` (days), `truth`, `SCORE_COLUMNS` and
        `pool` (the paper's level, `national`, `states` or `age`).
    """
    cols = [*_KEYS, "target_end_date", "horizon", "truth", *SCORE_COLUMNS]
    # The page scores the hub's 7-day sums; daily counts are the paper's.
    if "target" in forecasts:
        forecasts = forecasts.loc[forecasts["target"].fillna("7day") == "7day"]
    rows = forecasts.dropna(subset=["truth"]).assign(
        target=f"{truth_delay}-day"
    )
    if rows.empty:
        return pd.DataFrame(columns=[*cols, "pool"])
    truth = rows[
        ["location", "target_end_date", "truth_vintage", "truth"]
    ].drop_duplicates()
    keys = [*_KEYS, "target_end_date"]
    level_of = rows["quantile"].round(6)
    scores = score_quantiles(
        rows.loc[level_of.isin(QUANTILE_LEVELS)].drop(columns="truth"),
        truth,
        keys,
        QUANTILE_LEVELS,
    )
    # The 90% interval, where the forecast has its levels (ours do; the
    # hub's teams' do not).
    outer = rows.loc[level_of.isin(OUTER_LEVELS)].pivot_table(
        index=keys, columns="quantile", values="value", aggfunc="first"
    )
    outer = outer.rename(columns=lambda q: round(float(q), 6))
    if set(OUTER_LEVELS) <= set(outer.columns):
        lo, hi = (outer[q] for q in OUTER_LEVELS)
        scores = scores.merge(
            pd.DataFrame({"lo": lo, "hi": hi}).reset_index(),
            on=keys,
            how="left",
        )
        inside = (scores["lo"] <= scores["truth"]) & (
            scores["truth"] <= scores["hi"]
        )
        scores["coverage_90"] = inside.astype(float).where(
            scores["lo"].notna() & scores["hi"].notna()
        )
    else:
        scores["coverage_90"] = np.nan
    scores["pool"] = scores["location"].map(level)
    return scores[[*cols, "pool"]]


def read_submissions(paths: Sequence[Path | str]) -> pd.DataFrame:
    """Read the hub teams' submissions as the paper gathered them.

    Parameters
    ----------
    paths : sequence of pathlib.Path or str
        CSV files with the hub's columns, such as `submissions.csv.gz`
        of the paper's evaluation repository.

    Returns
    -------
    pandas.DataFrame
        The files stacked: `model`, `location`, `age_group`,
        `forecast_date`, `target_end_date`, `target`, `type`, `quantile`
        and `value`.
    """
    cols = [*_SUBMISSION[:6], "type", *_SUBMISSION[6:]]
    return pd.concat(
        [pd.read_csv(p, usecols=cols) for p in paths], ignore_index=True
    )[cols]


def _fix_rki(rows: pd.DataFrame) -> pd.DataFrame:
    """Replace RKI's errors by its -1 day nowcast, as the paper does."""
    bad = (rows["model"] == "RKI") & ~(rows["value"] <= _RKI_ERROR)
    ids = ["model", "location", "age_group", "forecast_date", "quantile"]
    prior = rows.loc[
        (rows["model"] == "RKI") & (rows["target"] == "-1 day ahead inc hosp"),
        [*ids, "value"],
    ]
    fixed = rows.loc[bad].merge(
        prior, on=ids, how="left", suffixes=("", "_prior")
    )
    fixed["value"] = np.fmin(fixed["value"], fixed["value_prior"])
    return pd.concat(
        [rows.loc[~bad], fixed.drop(columns="value_prior")], ignore_index=True
    )


def _fill_tenth(rows: pd.DataFrame) -> pd.DataFrame:
    """Add Epiforecasts' missing 10% quantiles, as the paper does.

    Epiforecasts left out the 10% quantile at times. It is filled from the
    normal through the 2.5% and 25% quantiles, sorted.
    """
    ids = ["model", "location", "age_group", "forecast_date", "target"]
    wide = rows.pivot_table(
        index=[*ids, "target_end_date"],
        columns="quantile",
        values="value",
        aggfunc="first",
    ).reindex(columns=[0.025, 0.1, 0.25])
    epi = wide.index.get_level_values("model") == "Epiforecasts"
    gap = wide.loc[
        epi & wide[0.1].isna() & wide[[0.025, 0.25]].notna().all(axis=1)
    ]
    lo = gap[[0.025, 0.25]].min(axis=1)
    hi = gap[[0.025, 0.25]].max(axis=1)
    z_lo, z_hi = norm.ppf(0.025), norm.ppf(0.25)
    sd = (hi - lo) / (z_hi - z_lo)
    tenth = lo + sd * (norm.ppf(0.1) - z_lo)
    filled = pd.DataFrame(tenth.rename("value")).reset_index()
    filled["quantile"] = 0.1
    return pd.concat([rows, filled[rows.columns]], ignore_index=True)


def team_forecasts(
    submissions: pd.DataFrame, dates: Sequence[str] | None = None
) -> pd.DataFrame:
    """Return the hub teams' quantile nowcasts at our horizons.

    RKI's quantiles above `_RKI_ERROR` are replaced by its -1 day nowcast
    and Epiforecasts' missing 10% quantiles are filled (`_fill_tenth`), as
    the paper does. Nothing else is filled. Quantiles that cross are
    sorted within their forecast.

    Parameters
    ----------
    submissions : pandas.DataFrame
        `read_submissions` output.
    dates : sequence of str, optional
        The nowcast dates kept. All if None.

    Returns
    -------
    pandas.DataFrame
        Columns `model` (the paper's name, `TEAM_NAMES`), `origin` (the
        forecast date), `location` (the place, as in `PLACE_NAMES`),
        `target_end_date`, `horizon` (days, as `HORIZONS`), `quantile` and
        `value`, for the places in `PLACE_NAMES`.

    Raises
    ------
    ValueError
        If a team is not in `TEAM_NAMES`.
    """
    rows = submissions.loc[submissions["type"] == "quantile", list(_SUBMISSION)]
    if dates is not None:
        rows = rows.loc[rows["forecast_date"].isin(set(dates))]
    unknown = set(rows["model"]) - set(TEAM_NAMES)
    if unknown:
        raise ValueError(f"Teams with no name in TEAM_NAMES: {sorted(unknown)}")
    rows = rows.assign(model=rows["model"].map(TEAM_NAMES))
    targets = {f"{h} day ahead inc hosp": h for h in HORIZONS}
    rows = _fix_rki(rows)
    rows = _fill_tenth(rows.loc[rows["target"].isin(set(targets))])
    place = rows["location"].where(
        rows["age_group"] == ALL_AGES, rows["age_group"]
    )
    out = pd.DataFrame(
        {
            "model": rows["model"],
            "origin": rows["forecast_date"],
            "location": place,
            "target_end_date": rows["target_end_date"],
            "horizon": rows["target"].map(targets),
            "quantile": rows["quantile"],
            "value": rows["value"],
        }
    )
    out = out.loc[out["location"].isin(set(PLACE_NAMES))]
    # Under 1% of the submitted forecasts have quantiles that cross. Their
    # values are sorted so each forecast is a distribution.
    ids = ["model", "origin", "location", "target_end_date"]
    out = out.sort_values([*ids, "quantile"])
    out["value"] = out.groupby(ids)["value"].transform(np.sort)
    return out.reset_index(drop=True)


def relative_scores(
    scores: pd.DataFrame, by: Sequence[str], baseline: str
) -> pd.DataFrame:
    """Return each model's pairwise relative scores and its own means.

    The relative scores are `nowcasteval.scoring.pairwise_skill`, so
    models that forecast different nowcasts (hub teams that missed
    dates) compare fairly. The means are over each model's own
    forecasts.

    Parameters
    ----------
    scores : pandas.DataFrame
        `score_germany` output, for our models and the teams.
    by : sequence of str
        Columns of a cell other than `model`.
    baseline : str
        The model the relative scores are scaled to, such as
        `GermanyConfig.baseline`.

    Returns
    -------
    pandas.DataFrame
        One row per cell and model: `n` (its forecasts), `rounds` (its
        nowcast dates), `wis`, `rel_wis`, `ae_median`, `rel_ae_median`,
        and the coverage of the 50% and 95% intervals.
    """
    by = list(by)
    match = ("target", "origin", "truth_vintage", "location", "target_end_date")
    rel = pairwise_skill(
        scores,
        baseline,
        by=by,
        metrics=("wis", "ae_median"),
        match_on=match,
        rounds="origin",
    )
    mean_cols = ["wis", "ae_median", "coverage_50", "coverage_95"]
    means = scores.groupby([*by, "model"])[mean_cols].mean().reset_index()
    rel = rel.merge(means, on=[*by, "model"]).rename(
        columns={
            "relative_wis": "rel_wis",
            "relative_ae_median": "rel_ae_median",
        }
    )
    cols = ["n", "rounds", "wis", "rel_wis", "ae_median", "rel_ae_median"]
    return rel[[*by, "model", *cols, "coverage_50", "coverage_95"]]


def paper_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Return forecasts as the paper's long table (`paper/schema.md`).

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `with_truth` output, for our models and the teams.

    Returns
    -------
    pandas.DataFrame
        `PAPER_COLUMNS`: `study` (`germany`), `model`, `location` (`DE` or
        a state), `stratum` (an age group of Germany, or `all`), `target`
        (`7day`, the default, or `daily`, `TARGETS`), `origin_date`,
        `target_date` (the last day of the 7-day sum, or the day),
        `horizon` (days), `quantile_level`, `sample_id` (empty), `value`
        and `truth`, at the hub's `QUANTILE_LEVELS` only, which the paper
        scores.
    """
    forecasts = forecasts.loc[
        forecasts["quantile"].round(6).isin(QUANTILE_LEVELS)
    ]
    ages = ~forecasts["location"].isin({GERMANY, *STATES})
    target = (
        forecasts["target"].fillna("7day")
        if "target" in forecasts
        else pd.Series("7day", index=forecasts.index)
    )
    return pd.DataFrame(
        {
            "study": "germany",
            "model": forecasts["model"],
            "location": forecasts["location"].where(~ages, GERMANY),
            "stratum": forecasts["location"].where(ages, "all"),
            "target": target,
            "origin_date": forecasts["origin"],
            "target_date": forecasts["target_end_date"],
            "horizon": forecasts["horizon"],
            "quantile_level": forecasts["quantile"],
            "sample_id": pd.array([pd.NA] * len(forecasts), dtype="Int64"),
            "value": forecasts["value"],
            "truth": forecasts["truth"],
        },
        index=forecasts.index,
    )[list(PAPER_COLUMNS)].reset_index(drop=True)
