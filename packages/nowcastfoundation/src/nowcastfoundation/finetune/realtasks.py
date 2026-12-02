# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Training blocks of real data, laid out as the fine-tuned model forecasts.

A real-data block is a forecast task (`ForecastTask`, built by the study's
own task builder) laid out by `FoundationModel` exactly as its forecast
is: the source the task gives (`for_task`), the ragged triangle with each
place's lag series and 7-day rows, and the model's views
(`active_views`, or `block_views` over the block limit). Its lags are
those of the study's maximum delay, as its forecasts fix them, or as
many as the history holds when it is shorter; in a share of blocks the
count is scaled by a draw from Normal(1, sd), as the simulated blocks'
lag jitter (`lag_jitter`). Each block's targets after its context hold
the truth, each step's count as reported the study's truth delay $T$
after it in a later task's releases (`finetune.rolling_counts`, the
rule the simulated blocks and every evaluation use), or its count at the
block's cut-off where $T$ days after it is earlier (`finetune.at_cutoff`,
as the simulated blocks take it), masked step by step after the truth
date.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd

import nowcastfoundation.finetune as finetune
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.forecaster import (
    FINETUNED_CONFIG,
    FROM_DATA,
    FoundationModel,
    _sub,
    active_zone_rule,
    hub_triangle,
    layout_block,
)
from nowcastutils.base import NATIONAL, ForecastTask

RELEASE_LAYER = (
    ft.ROOT / "packages/nowcastfoundation/config/finetune/release-layer.yaml"
)
"""The release layer, whose `lag_jitter` the real blocks' lags take."""


@cache
def lag_jitter() -> tuple[float, float]:
    """Return the share of blocks whose lag count is scaled, and the sd.

    The simulated blocks' `lag_jitter`, 10% of blocks by Normal(1, 0.05),
    read from the release layer on first use rather than on import, as
    an installed package has no repository to read it from.
    """
    raw = ft.read_release_layer(RELEASE_LAYER)["lag_jitter"]
    return float(raw["share"]), float(raw["sd"])


BLOCK_LIMIT = 1000
"""Most series in a block: the workflow's `finetune.block_limit`, over
which the model cuts a block into views."""


def real_model(block_limit: int = BLOCK_LIMIT) -> FoundationModel:
    """Return the fine-tuned model's layout for the real-data blocks.

    Ragged, its source read from each task, its active-zone rule
    (packages/nowcastfoundation/config/finetune.toml) and `block_limit`.
    """
    cases, weeks, recent = active_zone_rule(ft.ROOT / FINETUNED_CONFIG)
    return FoundationModel(
        "realdata",
        FROM_DATA,
        "ragged",
        block_limit=block_limit,
        active_zone_cases=cases,
        active_zone_weeks=weeks,
        active_zone_recent_weeks=recent,
    )


@dataclass(frozen=True)
class Truth:
    """A study's rolling truth, the targets the blocks train on.

    Attributes
    ----------
    places : tuple of str
        The places, the rows of `counts`.
    times : list of str
        The steps, the columns of `counts`.
    counts : numpy.ndarray
        Each place's count of each step as reported the truth delay after
        it, NaN where no release is that late.
    until : str
        The last step a target may hold; later steps are masked.
    sums : numpy.ndarray or None
        Each place's 7-day sum ending on each day as reported the truth
        delay after that day, for daily steps.
    delay_days : int or None
        The truth delay $T$ in days, which `task_blocks` needs.
    """

    places: tuple[str, ...]
    times: list[str]
    counts: np.ndarray
    until: str
    sums: np.ndarray | None = None
    delay_days: int | None = None

    def rows(
        self, places: tuple[str, ...], times: list[str], sums: bool = False
    ) -> np.ndarray:
        """Return the counts (or `sums`) of `places` on `times`.

        NaN where the truth has none.
        """
        values = self.sums if sums else self.counts
        if values is None:
            raise ValueError("the truth has no 7-day sums")
        out = np.full((len(places), len(times)), np.nan)
        row = {p: i for i, p in enumerate(self.places)}
        col = {t: j for j, t in enumerate(self.times)}
        cols = [col.get(t, -1) for t in times]
        have = np.array([c >= 0 for c in cols])
        for i, p in enumerate(places):
            if p in row and have.any():
                out[i, have] = values[row[p], np.array(cols)[have]]
        return out


def truth_of(
    model: FoundationModel,
    task: ForecastTask,
    until: str,
    delay_days: int,
    first_after: bool = False,
) -> Truth:
    """Return the rolling truth of `task`'s releases, as `model` reads them.

    Each step's count as reported `delay_days` ($T$, the study's truth
    delay) after it ends (`finetune.rolling_counts`): in the latest
    release on or before then, or with `first_after` the first on or
    after, as the study's scoring takes its truth. Daily steps also have
    their 7-day sums, as reported $T$ days after each sum's last day.
    """
    run = model.for_task(task)
    rows, places, weeks = run._rows(task)
    tri = hub_triangle(rows, run.source, places, weeks[-1], max_lag=1)
    on = "weekly" if run.source == "weekly" else "daily"
    counts = finetune.rolling_counts(
        rows, on, places, tri.times, delay_days, first_after=first_after
    )
    sums = None
    if on == "daily":
        sums = finetune.rolling_counts(
            rows, on, places, tri.times, delay_days, 7, first_after
        )
    return Truth(
        tuple(places), list(tri.times), counts, until, sums, delay_days
    )


def lag_scale(rng: np.random.Generator, jitter: tuple[float, float]) -> float:
    """Return a block's lag-count scale: 1, or Normal(1, sd) in a share."""
    share, sd = jitter
    return float(rng.normal(1.0, sd)) if rng.random() < share else 1.0


def levels_of(places: tuple[str, ...]) -> tuple[str, ...]:
    """Return each place's level in a block.

    National, intermediate (a total of places in the block) or leaf.
    """
    return tuple(
        "national"
        if p == NATIONAL
        else "intermediate"
        if any(q.startswith(f"{p}-") for q in places)
        else "leaf"
        for p in places
    )


def task_blocks(
    model: FoundationModel,
    task: ForecastTask,
    truth: Truth,
    rng: np.random.Generator,
    max_delay: int,
    jitter: tuple[float, float] | None = None,
    **labels: Any,
) -> list[dict[str, Any]]:
    """Return the training blocks of one task, one per view.

    The task is laid out as `model` forecasts it, at lags 0 to
    `max_delay` days (scaled by `lag_scale`), or as many as its history
    holds (`FoundationModel._triangle`), and each view of its block
    becomes a training block, its targets after the context the truth's,
    or a step's count at the task's cut-off where its truth date is
    earlier (`finetune.at_cutoff`), missing on each step after
    `truth.until`. `labels` (such as `data` and `cut`) are added to each
    block. None if the task has under two steps of context or no truth.

    Raises
    ------
    ValueError
        If `truth` has no truth delay.
    """
    if truth.delay_days is None:
        raise ValueError("the truth has no delay_days")
    run = model.for_task(task)
    rows, places, weeks = run._rows(task)
    cutoff = pd.Timestamp(pd.to_datetime(rows["cutoff"]).max()).date()
    scale = lag_scale(rng, lag_jitter() if jitter is None else jitter)
    run = replace(run, lags=max(1, round((max_delay + 1) * scale)))
    tri = run._triangle(rows, places, weeks[-1])
    lags = int(tri.partial.shape[2])
    start = tri.n_context
    if start < 2 or start >= len(tri.times):
        return []
    late = np.array([t > truth.until for t in tri.times])
    out = []
    for view, mine in run._views(places, tri):
        sub = _sub(tri, places, view)
        period = run._period(sub)
        group = layout_block(sub, run.layout, view, start, period)
        counts = truth.rows(tuple(view), list(tri.times))
        reported = sub.final
        if period is not None:
            sums = truth.rows(tuple(view), list(tri.times), sums=True)
            counts = np.concatenate([counts, sums])
            reported = np.concatenate([reported, period.totals])
        ahead = finetune.at_cutoff(
            counts[:, start:],
            reported[:, start:],
            tri.times[start:],
            cutoff.isoformat(),
            truth.delay_days,
        )
        ahead[:, late[start:]] = np.nan
        if np.isnan(ahead).all():
            continue
        names = list(group["past_covariates"])
        lagged = np.stack(
            [
                np.concatenate(
                    [group["past_covariates"][n], group["future_covariates"][n]]
                )
                for n in names
            ]
        )
        target = np.concatenate([group["target"], ahead], axis=1)
        context = np.concatenate([target, lagged]).astype(np.float32)
        block = {
            "context": context,
            "future_covariates": context[:, start:].copy(),
            "n_targets": len(group["target_places"]),
            "n_covariates": len(names),
            "n_future_covariates": len(names),
            "start": start,
            "horizon": len(tri.times) - start,
            "nowcast": tri.last - start + 1,
        }
        padded = ft._pad(block, ft.CONTEXT)
        levels = levels_of(tuple(view))
        kept = [
            t
            for t, x in zip(tri.times[start:], late[start:], strict=True)
            if not x
        ]
        padded |= {
            "places": tuple(view),
            "target_places": list(group["target_places"]),
            "levels": tuple(levels[k] for k in group["target_places"]),
            "parent": "exact",
            "source": f"{run.source}+rolling7" if period else run.source,
            "view": "joint" if NATIONAL in view else "province",
            "forecasts": tuple(mine),
            "lag": lags,
            "lag_scale": scale,
            "truth_end": max(kept),
            "times": _padded_times(tri.times, start, padded),
            **labels,
        }
        out.append(padded)
    return out


def _padded_times(
    times: list[str], start: int, padded: dict[str, Any]
) -> list[str]:
    """Return the day of each padded column, "" where padded."""
    keep = min(start, ft.CONTEXT)
    width = padded["context"].shape[1]
    days = [""] * (ft.CONTEXT - keep) + list(times[start - keep :])
    return (days + [""] * width)[:width]


def split_cuts(
    cuts: Iterable[str], validation_dates: int
) -> tuple[list[str], list[str]]:
    """Return the training and the validation nowcast dates.

    The last `validation_dates` dates validate and every earlier date
    trains. A training block's targets on the validation targets' days
    are masked (`mask_targets`). Every date trains when
    `validation_dates` is 0.
    """
    ordered = sorted(cuts)
    if validation_dates <= 0:
        return ordered, []
    return ordered[:-validation_dates], ordered[-validation_dates:]


def target_days(block: dict[str, Any]) -> tuple[str, str]:
    """Return the first day a block's targets depend on and its last target.

    The targets are the padded block's days from the context on
    (`times`). A rolling sum's target also depends on the days before
    it in its window (a `+rolling<k>` source).
    """
    days = [d for d in block["times"][ft.CONTEXT :] if d]
    window = re.search(r"rolling(\d+)", block["source"])
    back = int(window.group(1)) - 1 if window else 0
    first = dt.date.fromisoformat(min(days)) - dt.timedelta(days=back)
    return first.isoformat(), max(days)


def validation_span(
    validation: Sequence[dict[str, Any]],
) -> tuple[str, str] | None:
    """Return the first and last day the validation targets depend on.

    From the first day a validation target's window reaches back to, to
    the last validation target (`target_days`). None without validation
    blocks.
    """
    if not validation:
        return None
    days = [target_days(b) for b in validation]
    return min(d[0] for d in days), max(d[1] for d in days)


def _window_back(block: dict[str, Any]) -> int:
    """Return the days before a target its window adds: 6 for 7-day sums."""
    window = re.search(r"rolling(\d+)", block["source"])
    return int(window.group(1)) - 1 if window else 0


def _row_backs(block: dict[str, Any]) -> list[int]:
    """Return each target row's window, in days before its day.

    The count rows, then with a `+rolling<k>` source as many rows of
    k-day sums (`forecaster.layout_block`).
    """
    n = int(block["n_targets"])
    back = _window_back(block)
    if not back:
        return [0] * n
    return [0] * (n // 2) + [back] * (n - n // 2)


def mask_targets(
    block: dict[str, Any], span: tuple[str, str] | None
) -> dict[str, Any]:
    """Return a training block with its targets reaching `span` masked.

    A target cell, a target row on a day from the context on, is set
    missing when any day its value depends on, its day and for a k-day
    sum the k - 1 days before, is in `span`: the days the validation
    targets depend on (`validation_span`). Missing, not zero: the loss
    leaves it out. Inputs, the context and the covariate rows, are kept.
    The block given is unchanged; the copy's `masked_targets` counts the
    cells newly masked.
    """
    context = block["context"].copy()
    before = int(np.isnan(context).sum())
    if span is not None:
        lo, hi = (dt.date.fromisoformat(d) for d in span)
        backs = _row_backs(block)
        for j, day in enumerate(block["times"]):
            if j < ft.CONTEXT or not day:
                continue
            d = dt.date.fromisoformat(day)
            for row, back in enumerate(backs):
                if d >= lo and d - dt.timedelta(days=back) <= hi:
                    context[row, j] = np.nan
    return block | {
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
        "masked_targets": int(np.isnan(context).sum()) - before,
    }


def check_masked(
    train: Sequence[dict[str, Any]], validation: Sequence[dict[str, Any]]
) -> None:
    """Check that no training target left in the loss is a validation one.

    Every training target cell still observed depends on no day a
    validation target depends on (`validation_span`): neither its day
    nor, for a k-day sum, the k - 1 days before it.

    Raises
    ------
    ValueError
        Naming the training cuts with such a target.
    """
    span = validation_span(validation)
    if not train or span is None:
        return
    late = set()
    for b in train:
        rows = int(b["n_targets"])
        n_daily = rows // 2 if _window_back(b) else rows
        days = b["times"]
        for row in range(rows):
            back = 0 if row < n_daily else _window_back(b)
            for j in np.flatnonzero(~np.isnan(b["context"][row])):
                if j < ft.CONTEXT or not days[j]:
                    continue
                first = dt.date.fromisoformat(days[j]) - dt.timedelta(days=back)
                if first.isoformat() <= span[1] and days[j] >= span[0]:
                    late.add(b["cut"])
    if late:
        raise ValueError(
            f"training cuts {sorted(late)} have unmasked targets that depend "
            f"on {span[0]} to {span[1]}, the days validation targets "
            "depend on: mask them (`mask_targets`)"
        )
