# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The random walk baselines.

Both models run on the hub's daily release snapshots (`chain`), from one
random walk (`walk.random_walk`).
The places form a hierarchy read from their codes
(`nowcastutils.hierarchy`), so a task may be one series or places of any
depth below a root, such as provinces and zones or age groups. A place
with no rows of its own is the sum of its children
(`nowcastutils.snapshots.snapshot_arrays`), and a task with no places
gives no samples.

`RandomWalk` (`randomwalk`) starts from the reported count of the latest
week judged complete, $\pi \ge 0.95$, where

$$
\pi(w) = \frac{1}{7} \sum_{t \in w} \frac{\mathbb{1}\{t \le c\}}{G(a(t))}
$$

is the share of the week's final count reported, under the delay
estimate of `chain`.
Weeks up to the start are returned as reported.
Later weeks are walk draws.
A task whose targets are not all hub weeks has 7-day sums ending on each
target date: the weeks are the blocks of 7 days ending on the cut-off's
weekday, sums to the end of a place's start block are as reported, and
later sums walk in daily steps from it (`_day_walks`), as
`randomwalknowcast`'s sums after the cut-off do.

`RandomWalkNowcast` (`randomwalknowcast`) nowcasts each hub week, with
negative binomial new reports on the remaining count (`obs`).
Weeks with data keep their nowcast draws. If the week holding the cut-off
is partial, its days after the cut-off add a Poisson draw from that week's
walk rate, walked by each sample from its own nowcast of the latest full
week at least `Settings.start_share` reported with at least
`Settings.start_count` cases (`_start_weeks`). A week after that start
reported at a share below `Settings.start_share` keeps its reported count
and draws its unreported share from the walk's rate instead
(`_thin_blocks`), as its chain ladder nowcast rests on almost nothing.
Each sample's completed cut-off week is the base the walk goes on from
for the weeks after the cut-off.
Blocks of one day, the daily counts, take the same path. The walk
still steps a week, so each weekday walks from its own anchor
(`walk.phase_walks`), and an unstable anchor moves only its own weekday.
The windows count `walk_weeks` weeks of days, and `Settings.start_count`,
cases a week, is a seventh of it a day.

The spread of the walk is the standard deviation of the weekly changes of
$\log(1 + y)$ in reported counts, over the weeks ending at the start of
`randomwalk`, net of their delta-method Poisson noise
(`walk.walk_variance`). With blocks of one day the changes are those of
each weekday over a week.
A place whose net variance is 0 or below has no own estimate.
The delay, the observation model and the walk spread each use their own
estimate where a place has at least 10 cases a week, and otherwise the
pooled estimate of the nearest parent that does (`pooling`).
A place with no case in the latest `walk_weeks` weeks is silent. It is
exactly 0 until its first introduction, which comes each block with its
pooled probability times the share of the week not yet reported, and then
walks from a count drawn from Poisson(1) given at least 1
(`introductions.silent_trajectories`).
In `randomwalknowcast` a place with no week to start from is quiet
(`_quiet`): it starts at its latest complete week. A silent quiet place
draws introductions from there. One with recent cases walks from its mean
reported count over the `start_window` weeks to that week (`_level`).
National is the sum of provinces by sample.
Each model raises if the task has no snapshots or no pair of releases
within the delay window.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
from dataclasses import dataclass, field, replace
from typing import ClassVar, Final

import jax
import numpy as np
import pandas as pd

from nowcastbaselines.baselinenowcast.delays import (
    DelayFit,
    Settings,
    fit_delay,
)
from nowcastbaselines.baselinenowcast.nowcast import (
    NoCompleteWeek,
    Origin,
    _add_spread,
    build_origin,
    delay_summary,
)
from nowcastbaselines.baselinenowcast.uncertainty import sample_count
from nowcastbaselines.copula import (
    CopulaSettings,
    error_scores,
    estimate_rho,
    pair_walks,
)
from nowcastbaselines.introductions import silent_trajectories
from nowcastbaselines.pooling import pool_matrix, source_index
from nowcastbaselines.walk import (
    DailySteps,
    phase_walks,
    random_walks,
    same_weekday_variance,
    weekday_means,
)
from nowcastutils.base import (
    SAMPLE_COLUMNS,
    ForecastTask,
    MissingSnapshots,
    add_national,
    register_model,
)
from nowcastutils.dates import as_date
from nowcastutils.hierarchy import depth
from nowcastutils.shapes import bucket
from nowcastutils.snapshots import SnapshotArrays, blocks, snapshot_arrays

__all__ = ["RandomWalk", "RandomWalkNowcast"]

logger = logging.getLogger(__name__)


_KEPT_SIZES: Final = 4
"""Snapshot sizes whose compiled programs are kept in memory at once."""

_SIZES: set[tuple[int, ...]] = set()


def _clear_caches(snap: SnapshotArrays, task: ForecastTask) -> None:
    """Drop JAX's compiled programs when a task brings a new size.

    The arrays are padded to a few sizes (`nowcastutils.shapes.bucket`),
    so the programs of one size serve the dates whose places, releases,
    days and draws pad to it. Keeping every size's programs over a long
    run fills `vm.max_map_count` (an LLVM "Cannot allocate memory"
    error), so those of the last `_KEPT_SIZES` sizes are kept.
    """
    size = (
        len(snap.locations),
        bucket(len(snap.releases)),
        bucket(len(snap.days)),
        task.n_samples,
    )
    if size in _SIZES:
        return
    if len(_SIZES) >= _KEPT_SIZES:
        jax.clear_caches()  # type: ignore[no-untyped-call]
        _SIZES.clear()
    _SIZES.add(size)


HUB_WEEKDAY: Final = 5
"""The weekday the hub's weeks end on, Saturday (Monday is 0)."""


def _key(task: ForecastTask) -> jax.Array:
    return jax.random.key(int(task.rng().integers(0, 2**31 - 1)))


def _timeline(origin: Origin, task: ForecastTask) -> list[str]:
    """Return every hub week from the first data week to the last target."""
    weeks = list(origin.snap.week_ends)
    last = as_date(max(task.target_end_dates))
    while as_date(weeks[-1]) < last:
        step = dt.timedelta(days=origin.snap.period)
        weeks.append((as_date(weeks[-1]) + step).isoformat())
    return weeks


def _label(origin: Origin, i: int) -> str:
    n = len(origin.snap.locations)
    kind = "own" if i < n else "pooled"
    return f"{kind}:{origin.snap.locations[i % n]}"


def _daily_steps(
    y: np.ndarray, day0: int, end: np.ndarray, origin: Origin
) -> DailySteps:
    """Return a walk in days' steps, estimated from the daily series `y`.

    Each place's series `y` `[L, T]`, whose day 0 is weekday `day0`, is
    read over the `walk_weeks` weeks to its day `end` `[L]`, from its
    first value that is not NaN. The mean step into each weekday
    (`walk.weekday_means`) is centred to sum to 0 over the week, and the
    spread is that of the changes over 7 days
    (`walk.same_weekday_variance`). A place uses its own estimates where
    it has `min_level` cases a week and, for the spread, an estimate
    above 0, and otherwise the pooled ones of the nearest parent that
    does (`pooling.source_index`, with the pool of `origin`). A place
    with no spread anywhere steps with spread 0, its Poisson counts
    alone.
    """
    settings, snap = origin.settings, origin.snap
    n_loc = y.shape[0]
    first = int(np.argmax(~np.isnan(y).any(axis=0)))
    windows = []
    for n in range(n_loc):
        lo = max(int(end[n]) - 7 * settings.walk_weeks, first)
        windows.append((lo, y[n, lo : int(end[n]) + 1]))

    def moments(members: np.ndarray) -> tuple[np.ndarray, float]:
        if members.size == 0:
            return np.full(7, np.nan), np.nan
        changes, days = [], []
        for m in members:
            lo, own = windows[m]
            changes.append(np.diff(np.log1p(own)))
            days.append((day0 + lo + 1 + np.arange(own.size - 1)) % 7)
        mean = weekday_means(np.concatenate(changes), np.concatenate(days))
        var = same_weekday_variance([windows[m][1] for m in members])
        return mean, var

    pool = pool_matrix(origin.fit.level, snap.parent, settings.min_level) > 0
    own = [moments(np.array([n])) for n in range(n_loc)]
    pooled = [moments(np.flatnonzero(pool[n])) for n in range(n_loc)]
    var_own = np.array([v for _, v in own])
    var_pooled = np.array([v for _, v in pooled])
    source = source_index(
        origin.fit.level,
        snap.parent,
        (var_own > 0).astype(int)[:, None],
        (var_pooled > 0).astype(int)[:, None],
        settings.min_level,
        1,
    )[:, 0]
    var = np.concatenate([var_own, var_pooled])[source]
    means = np.stack([m for m, _ in own] + [m for m, _ in pooled])
    mean = np.nan_to_num(means[source])
    return DailySteps(
        mean - mean.mean(axis=1, keepdims=True),
        np.sqrt(np.where(var > 0, var, 0.0)),
    )


def _rolling_sums(y: np.ndarray) -> np.ndarray:
    """Return the 7-day sums ending each day of daily counts `[L, T]`.

    The first 6 days, with fewer than 7 days to sum, are NaN.
    """
    c = np.concatenate(
        [np.zeros((y.shape[0], 1)), np.cumsum(y, axis=1)], axis=1
    )
    out = np.full(y.shape, np.nan)
    out[:, 6:] = c[:, 7:] - c[:, :-7]
    return out


def _walks(
    key: jax.Array,
    x0: np.ndarray,
    origin: Origin,
    start: np.ndarray,
    h: int,
    quiet: np.ndarray,
    steps: DailySteps | None = None,
    first: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `h` blocks of walk rates and counts after `start` from `x0`.

    Places in `quiet` `[L]` draw their introductions
    (`silent_trajectories`), and the others walk from `x0`, `[L, S]`, or
    from the anchors of each phase, `[L, S, P]`, a week a step with
    `Origin.sigma` (`walk.phase_walks`). The rates `[L, S, h]` are the
    walk's, also for places drawing introductions, whose counts do not
    use them. After an introduction a place walks a block at a time, with
    the spread of a week over the square root of its `P` blocks. A walk
    of 7-day sums in days' steps (`_day_walks`) steps with `steps` from
    the weekday `first` `[L]` of each place's first step's day
    (`DailySteps.at`).
    """
    k_walk, k_silent = jax.random.split(key)
    anchors = x0 if x0.ndim == 3 else x0[:, :, None]
    if steps is None:
        lam, drawn = phase_walks(k_walk, anchors, origin.sigma, h)
    else:
        assert first is not None
        mean, spread = steps.at(first, h)
        lam, drawn = random_walks(
            jax.random.split(k_walk, x0.shape[0]),
            np.asarray(x0, np.float32),
            np.asarray(spread, np.float32),
            h,
            np.asarray(mean, np.float32),
        )
    phases = 7 // origin.snap.period
    silent = silent_trajectories(
        k_silent,
        quiet,
        origin.intro,
        1.0 - np.clip(origin.complete, 0.0, 1.0),
        start,
        origin.sigma / np.sqrt(phases),
        h,
        anchors.shape[1],
    )
    counts = np.where(
        quiet[:, None, None], silent, np.asarray(drawn, np.float64)
    )
    return np.asarray(lam, np.float64), counts


def _day_walks(
    key: jax.Array,
    start: np.ndarray,
    origin: Origin,
    h: int,
    quiet: np.ndarray,
    steps: DailySteps,
    first: int,
) -> np.ndarray:
    r"""Return `h` daily steps of walk counts from `start` `[S, L]`.

    The walk (`_walks`) steps at a 7-day sum's own resolution, a day,
    with `steps` (`_daily_steps`), the first into weekday `first`. A
    place in `quiet` `[L]` draws introductions with the weekly
    probability $q$ of `origin` as $1 - (1 - q)^{1/7}$ a day, every day
    after the start counted as wholly unreported.

    Returns
    -------
    numpy.ndarray
        Counts `[S, L, h]`.
    """
    daily = replace(
        origin,
        sigma=steps.sigma,
        intro=1.0 - (1.0 - origin.intro) ** (1.0 / 7.0),
    )
    n_loc = start.shape[1]
    after = np.full(n_loc, origin.complete.shape[1])
    _, counts = _walks(
        key, start.T, daily, after, h, quiet, steps, np.full(n_loc, first)
    )
    out: np.ndarray = counts.transpose(1, 0, 2)
    return out


def _nowcast_steps(day: Origin, rolling: bool = False) -> DailySteps:
    """Return a walk in days' steps from the daily nowcast of `day`.

    `day` is the fit of blocks of one day. The series is its nowcast
    (`Origin.point`) of each day's count, or with `rolling` of each 7-day
    sum, to the cut-off (`_daily_steps`).
    """
    y = _rolling_sums(day.point) if rolling else day.point
    snap = day.snap
    end = np.full(y.shape[0], snap.cut_week(day.o))
    return _daily_steps(y, as_date(snap.week_ends[0]).weekday(), end, day)


def _complete_start(origin: Origin) -> np.ndarray:
    """Return each place's latest complete week, `[L]`.

    Raises
    ------
    NoCompleteWeek
        If a place has no week at `Settings.completeness`.
    """
    good = origin.complete >= origin.settings.completeness
    if not good.any(axis=1).all():
        has = good.any(axis=1)
        none = [
            x
            for x, ok in zip(origin.snap.locations, has, strict=True)
            if not ok
        ]
        raise NoCompleteWeek(
            f"No week reaches {origin.settings.completeness:.0%} "
            f"complete at {origin.snap.releases[origin.o]} for "
            f"{', '.join(none)}, so the walk has no start week."
        )
    return np.asarray(origin.start)


def _reported_sums(snap: SnapshotArrays, days: list[str]) -> np.ndarray:
    """Return each place's 7-day sum ending on each day, `[L, D]`.

    The sums are of the counts the latest release reports.
    """
    counts = snap.counts[:, -1, :]
    c = np.concatenate(
        [np.zeros((counts.shape[0], 1)), np.cumsum(counts, axis=1)], axis=1
    )
    index = {d.date().isoformat(): i for i, d in enumerate(snap.days)}
    out = np.zeros((counts.shape[0], len(days)))
    for j, d in enumerate(days):
        if d in index:
            i = index[d]
            out[:, j] = c[:, i + 1] - c[:, max(i - 6, 0)]
    return out


def start_window(settings: Settings, period: int = 7) -> int:
    """Return the blocks back from the cut-off block a start may be.

    It is `Settings.history_delay`, the onset days the nowcast's delay is
    fitted on (1.5 D), in whole blocks of `period` days.

    Parameters
    ----------
    settings : Settings
        Settings.
    period : int, default 7
        Days in a block (`SnapshotArrays.period`).

    Returns
    -------
    int
        Blocks, counting the cut-off block.
    """
    return -(-settings.history_delay // period)


def _start_ok(origin: Origin) -> np.ndarray:
    """Return the full weeks a walk can start from, `[L, W]`.

    A week can when its share reported is at least `Settings.start_share`,
    its reported count is at least `Settings.start_count`, and it is within
    `start_window` weeks of the cut-off week. The count is of a week, so
    a block of one day needs a seventh of it.
    """
    settings, full = origin.settings, origin.start_nowcast
    count = settings.start_count * (origin.snap.period / 7)
    ok = (origin.complete[:, : full + 1] >= settings.start_share) & (
        origin.reported[:, : full + 1] >= count
    )
    first = (
        origin.snap.cut_week(origin.o)
        - start_window(settings, origin.snap.period)
        + 1
    )
    ok[:, : max(first, 0)] = False
    return ok


def _quiet(origin: Origin) -> np.ndarray:
    """Return the places that draw introductions instead of a walk, `[L]`.

    These are the silent places and those with no week to start from in
    the `start_window`.
    """
    return origin.silent | ~_start_ok(origin).any(axis=1)


def _level(origin: Origin) -> np.ndarray:
    """Return each place's mean reported count before its walk, `[L]`.

    The mean is over the `start_window` weeks up to the place's latest
    complete week (`Origin.start`).
    """
    weeks = np.arange(origin.reported.shape[1])
    last = np.asarray(origin.start)[:, None]
    first = last - start_window(origin.settings, origin.snap.period) + 1
    mask = (weeks >= first) & (weeks <= last)
    out: np.ndarray = (origin.reported * mask).sum(1) / mask.sum(1)
    return out


def _start_weeks(origin: Origin) -> np.ndarray:
    """Return the week each place's walk starts from, `[L]`.

    It is the latest week a walk can start from (`_start_ok`). A quiet
    place (`_quiet`) starts at its latest complete week, after which its
    introductions are drawn.
    """
    ok = _start_ok(origin)
    latest = origin.start_nowcast - np.argmax(ok[:, ::-1], 1)
    return np.where(_quiet(origin), origin.start, latest)


def frame(
    task: ForecastTask, weeks: list[str], values: np.ndarray, rows: list[int]
) -> pd.DataFrame:
    """Return sample rows from `values` of shape `[S, L, H]`.

    A task with no places gives no rows.
    """
    if not task.locations:
        return pd.DataFrame(columns=list(SAMPLE_COLUMNS))
    col = {w: i for i, w in enumerate(weeks)}
    targets = list(task.target_end_dates)
    n = values.shape[0]
    frames = []
    for loc, row in zip(task.locations, rows, strict=True):
        picked = np.column_stack(
            [
                values[:, row, col[w]] if w in col else np.zeros(n)
                for w in targets
            ]
        )
        frames.append(
            pd.DataFrame(
                {
                    "location": loc,
                    "target_end_date": np.tile(targets, n),
                    "sample": np.repeat(np.arange(1, n + 1), len(targets)),
                    "value": np.maximum(np.round(picked), 0.0).reshape(-1),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)[list(SAMPLE_COLUMNS)]


@dataclass
class RandomWalk:
    """Carry the latest complete week forward with growing noise.

    Attributes
    ----------
    name : str
        Model name.
    settings : Settings
        Delay window, thresholds and the walk's window.
    copula : CopulaSettings
        How rho_p is estimated (`copula.estimate_rho`).
    fit_diagnostics : list of dict
        One row per place from the last forecast: the start week, the
        errors behind the spread and the source of the delay, spread and
        walk.
    keep_variants : bool
        Keep the last forecast's unpaired draws, for `unpaired`.
    copula_fit : dict or None
        The copula of the last forecast: `model`, `origin`, `n_scores` and
        `copula.estimate_rho`'s `rho_provinces`, `n_pairs` and `fallback`,
        with `reason` where it fell back, or None where there are no
        provinces to pair (a zone task).
    """

    name: str = "randomwalk"
    settings: Settings = field(default_factory=Settings)
    copula: CopulaSettings = field(default_factory=CopulaSettings)
    fit_diagnostics: list[dict[str, object]] = field(default_factory=list)
    keep_variants: bool = field(default=False, repr=False)
    copula_fit: dict[str, object] | None = field(
        init=False, default=None, repr=False
    )
    needs_snapshots: ClassVar[bool] = True
    _snap: SnapshotArrays | None = field(init=False, default=None, repr=False)
    _fits: dict[tuple[int, bool], DelayFit | None] = field(
        init=False, default_factory=dict, repr=False
    )

    def pair(
        self,
        origin: Origin,
        task: ForecastTask,
        values: np.ndarray,
    ) -> np.ndarray:
        """Pair the provinces' draws `[S, L, H]` within each week.

        rho_p is estimated from the normal scores of the model's own
        nowcasts at earlier releases (`copula.error_scores`), shrunk to the
        prior (`copula.estimate_rho`), and the draws are paired by it
        (`copula.pair_walks`). A task with no province, a place one level
        below its root, is left unpaired.
        """
        if self.keep_variants:
            self._unpaired = values
            self._kept_origin = origin
        locations = tuple(origin.snap.locations)
        if not any(depth(c) == 1 for c in task.locations):
            self.copula_fit = None
            return values
        scores, reason = self._error_scores(origin, task)
        c = self.copula
        fit = estimate_rho(scores, c.prior, c.weight, max_rho=c.max_rho)
        self.copula_fit = {
            "model": self.name,
            "origin": task.vintage,
            "n_scores": len(scores),
            **fit,
        }
        if fit["fallback"]:
            reason = reason or "no two provinces scored in the same week"
            self.copula_fit["reason"] = reason
            logger.warning(
                "%s at %s: rho_p falls back to the prior %g (%s).",
                self.name,
                task.vintage,
                c.prior,
                reason,
            )
        rng = task.rng(self.name, "copula")
        rho = float(fit["rho_provinces"])
        return pair_walks(values, locations, rho, rng)

    def unpaired(self) -> pd.DataFrame:
        """Return the last forecast's draws before pairing.

        Needs `keep_variants`. The draws are the forecast's own, so only
        their pairing differs.
        """
        weeks, rows, task = self._kept_frame
        return frame(task, weeks, self._unpaired, rows)

    def paired_with(
        self, copula: CopulaSettings
    ) -> tuple[pd.DataFrame, dict[str, object] | None]:
        """Return the last forecast's draws paired under other settings.

        Needs `keep_variants`. The draws are the forecast's own, so only
        their pairing differs, as the release backtest compares them
        (`bdbvhub.pairing.bdbv_candidates`).

        Parameters
        ----------
        copula : CopulaSettings
            The settings to pair by.

        Returns
        -------
        pandas.DataFrame
            The samples.
        dict or None
            The copula record, as `copula_fit`.
        """
        weeks, rows, task = self._kept_frame
        other = replace(self, copula=copula, keep_variants=False)
        values = other.pair(self._kept_origin, task, self._unpaired)
        return frame(task, weeks, values, rows), other.copula_fit

    def _error_scores(
        self, origin: Origin, task: ForecastTask
    ) -> tuple[pd.DataFrame, str | None]:
        """Return the normal scores of the model's own earlier nowcasts.

        With the reason there are none, if so.
        """
        if origin.errors is None:
            try:
                _add_spread(origin)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
                return pd.DataFrame(), f"the earlier nowcasts failed: {e}"
        errors, size = origin.errors, origin.size
        if errors is None or size is None or not errors.releases:
            return pd.DataFrame(), "no earlier release to score"
        snap = origin.snap
        at = {r: i for i, r in enumerate(snap.releases)}
        ages = np.array(
            [snap.cut[origin.o] - snap.cut[at[r]] for r in errors.releases]
        )
        scores = error_scores(
            errors.added,
            errors.remaining,
            errors.valid,
            size,
            list(errors.releases),
            ages,
            tuple(snap.locations),
            self.name,
            task.seed,
            self.copula.window_weeks,
        )
        return scores, None

    def settings_for(self, task: ForecastTask) -> Settings:
        """Return the settings for `task`: its study `max_delay`, if any.

        A task's `max_delay` (`ForecastTask.max_delay`, BDBV's study $D$)
        replaces the settings' own.
        """
        if task.max_delay is None:
            return self.settings
        return dataclasses.replace(self.settings, max_delay=int(task.max_delay))

    def snapshots(self, task: ForecastTask) -> SnapshotArrays:
        """Return the task's release snapshots as arrays.

        Parameters
        ----------
        task : ForecastTask
            The task. Its `daily_history` holds the release snapshots.

        Returns
        -------
        SnapshotArrays
            The snapshots up to the task's vintage.

        Raises
        ------
        MissingSnapshots
            If the task has no release snapshots.
        """
        daily = task.daily_history
        if daily is None or daily.empty:
            raise MissingSnapshots(
                f"{self.name} needs daily release snapshots, and the task "
                f"for {task.vintage} has none."
            )
        snap = snapshot_arrays(daily, task.vintage, task.locations)
        _clear_caches(snap, task)
        return snap

    def origin_at(self, task: ForecastTask, errors: bool) -> Origin:
        """Fit the delays and the walk at the task's vintage.

        Parameters
        ----------
        task : ForecastTask
            The task. Its `daily_history` holds the release snapshots.
        errors : bool
            Also fit the nowcast errors, which `RandomWalkNowcast` needs.

        Returns
        -------
        Origin
            The fit at the task's vintage.

        Raises
        ------
        MissingSnapshots
            If the task has no release snapshots.
        """
        return build_origin(
            self.snapshots(task), self.settings_for(task), errors
        )

    def rows(self, origin: Origin, task: ForecastTask) -> list[int]:
        """Return the origin's row of each of the task's places.

        Parameters
        ----------
        origin : Origin
            The fit, from `origin_at`.
        task : ForecastTask
            The task.

        Returns
        -------
        list of int
            Row indices, in the order of `task.locations`.
        """
        pos = {c: i for i, c in enumerate(origin.snap.locations)}
        return [pos[c] for c in task.locations]

    def _diagnostics(
        self, origin: Origin, task: ForecastTask, start: np.ndarray
    ) -> None:
        rows: list[dict[str, object]] = []
        for loc, i in zip(task.locations, self.rows(origin, task), strict=True):
            n_err = None if origin.obs_n is None else int(origin.obs_n[i, 0])
            obs_src = (
                None
                if origin.obs_source is None
                else _label(origin, int(origin.obs_source[i, 0]))
            )
            rows.append(
                {
                    "location": loc,
                    "start_week": origin.snap.week_ends[int(start[i])],
                    "n_err": n_err,
                    "delay_source": _label(origin, int(origin.fit.source[i])),
                    "obs_source": obs_src,
                    "sigma_source": _label(origin, int(origin.sigma_source[i])),
                }
            )
        self.fit_diagnostics = rows

    def forecast(self, task: ForecastTask) -> pd.DataFrame:
        """Return random walk trajectories for a task.

        Parameters
        ----------
        task : ForecastTask
            The data and weeks to forecast. Its `daily_history` holds the
            release snapshots.

        Returns
        -------
        pandas.DataFrame
            Columns `location`, `target_end_date`, `sample`, `value`.

        Raises
        ------
        ModelUnavailableError
            If the task has no snapshots, no pair of releases within
            the delay window, or a place with no week that is 95 per cent
            complete (`NoCompleteWeek`).

        Examples
        --------
        >>> from bdbvhub.models import get_model
        >>> samples = get_model("randomwalk").forecast(task)
        >>> samples.groupby(["location", "target_end_date"])["value"].median()
        """
        if not task.locations:
            return frame(task, [], np.zeros((task.n_samples, 0, 0)), [])
        ends = pd.to_datetime(list(task.target_end_dates))
        if (ends.day_of_week != HUB_WEEKDAY).any():
            return self._rolling(task)
        origin = self.origin_at(task, errors=False)
        weeks = _timeline(origin, task)
        n_all, n = len(weeks), task.n_samples
        n_loc = len(origin.snap.locations)
        start = _complete_start(origin)
        x0 = origin.reported[np.arange(n_loc), start]
        _, y = _walks(
            _key(task),
            np.repeat(x0[:, None], n, axis=1),
            origin,
            start,
            n_all,
            origin.silent,
        )
        values = np.zeros((n, n_loc, n_all))
        for loc in range(n_loc):
            for u in range(n_all):
                if u <= start[loc]:
                    values[:, loc, u] = origin.reported[loc, u]
                else:
                    values[:, loc, u] = y[loc, :, u - start[loc] - 1]
        values = self.pair(origin, task, values)
        self._diagnostics(origin, task, start)
        self._kept_frame = (weeks, self.rows(origin, task), task)
        return frame(task, weeks, values, self.rows(origin, task))

    def _block_origin(
        self, task: ForecastTask, period: int, end: int, errors: bool
    ) -> Origin:
        """Return the fit of the blocks of `period` days ending `end`."""
        snap = self._snap
        assert snap is not None
        return build_origin(
            blocks(snap, period, end),
            self.settings_for(task),
            errors,
            self._shared_delay,
        )

    def _shared_delay(
        self,
        snap: SnapshotArrays,  # noqa: ARG002 - the blocks, as `DelayFn` gives
        r: int,
        settings: Settings,
        longer: bool = False,
    ) -> DelayFit | None:
        """Fit the delay on the hub weeks' snapshots, once per release."""
        key = (r, longer)
        if key not in self._fits:
            assert self._snap is not None
            self._fits[key] = fit_delay(self._snap, r, settings, longer)
        return self._fits[key]

    def _start(self, task: ForecastTask) -> None:
        """Hold the task's snapshots and clear the delay fits."""
        self._snap = self.snapshots(task)
        self._fits = {}

    def _rolling(self, task: ForecastTask) -> pd.DataFrame:
        """Return draws of the 7-day sums ending on each target date.

        The weeks are the blocks of 7 days ending on the cut-off's weekday,
        with the delay fitted on the hub weeks (`_shared_delay`). A sum
        ending on or before the end of a place's latest complete block is
        as reported. Later sums walk in daily steps from that block's
        reported sum (`_day_walks`), with the steps of the reported 7-day
        sums ending each day to each place's start (`_daily_steps`).
        """
        self._start(task)
        snap = self._snap
        assert snap is not None
        cut = snap.days[snap.cut[-1]].date()
        origin = self._block_origin(task, 7, cut.weekday(), False)
        start = _complete_start(origin)
        n_loc, n = len(snap.locations), task.n_samples
        targets = list(task.target_end_dates)
        x0 = origin.reported[np.arange(n_loc), start]
        lag = np.array(
            [
                [(as_date(d) - as_date(origin.snap.week_ends[s])).days
                 for d in targets]
                for s in start
            ]
        )  # fmt: skip
        days = origin.snap.days
        ends = np.array(
            [(as_date(origin.snap.week_ends[s]) - days[0].date()).days
             for s in start]
        )  # fmt: skip
        sums = _rolling_sums(origin.snap.counts[:, origin.o, :])
        steps = _daily_steps(sums, days[0].weekday(), ends, origin)
        y = _day_walks(
            _key(task),
            np.repeat(x0[None, :], n, axis=0),
            origin,
            max(int(lag.max()), 1),
            origin.silent,
            steps,
            (cut.weekday() + 1) % 7,
        )
        sums = _reported_sums(snap, targets)
        values = np.empty((n, n_loc, len(targets)))
        for loc in range(n_loc):
            for j, k in enumerate(lag[loc]):
                values[:, loc, j] = sums[loc, j] if k <= 0 else y[:, loc, k - 1]
        values = self.pair(origin, task, values)
        self._diagnostics(origin, task, start)
        rows = self.rows(origin, task)
        self._kept_frame = (targets, rows, task)
        return frame(task, targets, values, rows)


@dataclass
class RandomWalkNowcast(RandomWalk):
    """The random walk run forward from a daily nowcast of the recent weeks.

    Attributes
    ----------
    name : str
        Model name.
    error_days : int, default 7
        Days in a block of the observation model. With 7, a task of hub
        weeks is nowcast by week and one whose targets are other days by
        blocks of 7 days ending on each, each with its own observation
        model (baselinenowcast's 7-day rolling `ref_time_aggregator`).
        With 1, the observation model is fitted on daily counts and the
        7-day sums are sums of daily draws.
    sum_days : int, default 7
        Days each target date's count sums: 7 for hub weeks and 7-day
        sums. Other sums, such as 3-day ones, are sums of the daily
        draws, as with `error_days` 1.
    delay_summary : pandas.DataFrame or None
        The delay of the last forecast
        (`baselinenowcast.nowcast.delay_summary`), which maps its final
        counts to what later releases show.
    """

    name: str = "randomwalknowcast"
    error_days: int = 7
    sum_days: int = 7
    delay_summary: pd.DataFrame | None = field(
        init=False, default=None, repr=False
    )

    def forecast(self, task: ForecastTask) -> pd.DataFrame:
        """Return random walk trajectories from a nowcast for a task.

        Parameters
        ----------
        task : ForecastTask
            The data and weeks to forecast. Its `daily_history` holds the
            release snapshots.

        Returns
        -------
        pandas.DataFrame
            Columns `location`, `target_end_date`, `sample`, `value`.

        Raises
        ------
        ModelUnavailableError
            If the task has no snapshots, or no pair of releases within
            the delay window.
        """
        if not task.locations:
            return frame(task, [], np.zeros((task.n_samples, 0, 0)), [])
        ends = pd.to_datetime(list(task.target_end_dates))
        rolling = self.error_days != 7 or self._daily_draws
        if rolling or (ends.weekday != HUB_WEEKDAY).any():
            return self._rolling(task)
        origin = self.origin_at(task, errors=True)
        values, weeks = self.trajectories(origin, task, origin.point)
        values = self.pair(origin, task, values)
        self.delay_summary = delay_summary(origin, self.name, task.vintage)
        self._diagnostics(
            origin,
            task,
            _start_weeks(origin),
        )
        self._kept_frame = (weeks, self.rows(origin, task), task)
        return frame(task, weeks, values, self.rows(origin, task))

    @property
    def _daily_draws(self) -> bool:
        """Whether the sums are of daily draws, fitted on days.

        With `error_days` 1, or sums other than 7 days.
        """
        return self.error_days == 1 or self.sum_days != 7

    def _block_draws(
        self,
        task: ForecastTask,
        period: int,
        end: int = HUB_WEEKDAY,
    ) -> tuple[Origin, dict[str, np.ndarray]]:
        """Return the draws of each block of `period` days ending `end`.

        The delay is fitted once, on the hub weeks' snapshots, and shared
        by every block (`_shared_delay`); the observation model, the walk
        and the copula are fitted on the blocks (`trajectories`).
        """
        origin = self._block_origin(task, period, end, True)
        values, labels = self.trajectories(origin, task, origin.point)
        values = self.pair(origin, task, values)
        return origin, {w: values[:, :, i] for i, w in enumerate(labels)}

    def rolling_nowcast(
        self, task: ForecastTask
    ) -> tuple[list[str], np.ndarray]:
        """Return draws of the 7-day sums ending on each day to the cut-off.

        Each sum is the block of 7 days ending on its weekday, with its
        own observation model (`_block_draws`), as `_rolling` nowcasts a
        target date to the cut-off.

        Parameters
        ----------
        task : ForecastTask
            The task. Its `daily_history` holds the release snapshots.

        Returns
        -------
        tuple
            The days, ISO format, and the draws `[S, L, D]`, the places
            in the order of `task.locations`.
        """
        self._start(task)
        snap = self._snap
        assert snap is not None
        cut = snap.days[snap.cut[-1]].date()
        draws: dict[str, np.ndarray] = {}
        rows: list[int] = []
        for end in range(7):
            origin, got = self._block_draws(task, 7, end)
            rows = self.rows(origin, task)
            draws.update(
                {d: v[:, rows] for d, v in got.items() if as_date(d) <= cut}
            )
        days = sorted(draws)
        return days, np.stack([draws[d] for d in days], axis=-1)

    def daily_nowcast(self, task: ForecastTask) -> tuple[list[str], np.ndarray]:
        """Return draws of each day's count to the cut-off.

        The blocks are of one day, with the observation model fitted on
        daily counts and the delay on the hub weeks (`_block_draws`), as
        `daily_quantiles` draws them.

        Parameters
        ----------
        task : ForecastTask
            The task. Its `daily_history` holds the release snapshots.

        Returns
        -------
        tuple
            The days, ISO format, and the draws `[S, L, D]`, the places
            in the order of `task.locations`.
        """
        self._start(task)
        snap = self._snap
        assert snap is not None
        cut = snap.days[snap.cut[-1]].date()
        origin, got = self._block_draws(task, 1)
        rows = self.rows(origin, task)
        days = sorted(d for d in got if as_date(d) <= cut)
        return days, np.stack([got[d][:, rows] for d in days], axis=-1)

    def weekly_nowcast(
        self, task: ForecastTask
    ) -> tuple[list[str], np.ndarray]:
        """Return the draws of each hub week, as `forecast` makes them.

        The weeks to the cut-off are the nowcast of hub weeks that
        `forecast` gives a task of hub weeks, unrounded.

        Parameters
        ----------
        task : ForecastTask
            The task. Its `daily_history` holds the release snapshots.

        Returns
        -------
        tuple
            The hub weeks, ISO format, and the draws `[S, L, W]`, the
            places in the order of `task.locations`.
        """
        origin = self.origin_at(task, errors=True)
        values, weeks = self.trajectories(origin, task, origin.point)
        values = self.pair(origin, task, values)
        return weeks, values[:, self.rows(origin, task)]

    def _rolling(self, task: ForecastTask) -> pd.DataFrame:
        """Return draws of the `sum_days`-day sums ending on each target date.

        With `error_days` 7 each 7-day sum to the cut-off is a block of 7
        days ending on its weekday, with its own observation model, as
        baselinenowcast's `ref_time_aggregator` of 7-day rolling sums.
        The sums after the cut-off walk on in daily steps from each
        sample's sum ending on the cut-off (`_walk_days`), so they carry
        no weekday cycle. With 1, or other `sum_days`, the
        sums are of draws of daily counts, whose observation model is
        fitted on days.
        """
        self._start(task)
        targets = list(task.target_end_dates)
        draws: dict[str, np.ndarray] = {}
        if self._daily_draws:
            k = self.sum_days
            origin, days = self._block_draws(task, 1)
            labels = list(days)
            x = np.stack([days[d] for d in labels], axis=-1)
            c = np.concatenate(
                [np.zeros((*x.shape[:2], 1)), np.cumsum(x, axis=-1)], axis=-1
            )
            sums = c[..., k:] - c[..., :-k]
            draws = {d: sums[..., i] for i, d in enumerate(labels[k - 1 :])}
        else:
            snap = self._snap
            assert snap is not None
            cut = snap.days[snap.cut[-1]].date()
            past = [d for d in targets if as_date(d) <= cut]
            ends = {as_date(d).weekday() for d in past} - {cut.weekday()}
            for end in sorted(ends):
                _, got = self._block_draws(task, 7, end)
                draws.update({d: got[d] for d in past if d in got})
            origin, walk = self._block_draws(task, 7, cut.weekday())
            draws.update({d: walk[d] for d in past if d in walk})
            ahead = [d for d in targets if as_date(d) > cut]
            if ahead:
                draws.update(
                    self._walk_days(
                        origin, task, walk[cut.isoformat()], cut, ahead
                    )
                )
        self.delay_summary = delay_summary(origin, self.name, task.vintage)
        rows = self.rows(origin, task)
        n = task.n_samples
        values = np.stack(
            [draws.get(d, np.zeros((n, len(origin.snap.locations))))
             for d in targets],
            axis=-1,
        )  # fmt: skip
        self._kept_frame = (targets, rows, task)
        return frame(task, targets, values, rows)

    def _walk_days(
        self,
        origin: Origin,
        task: ForecastTask,
        start: np.ndarray,
        cut: dt.date,
        days: list[str],
    ) -> dict[str, np.ndarray]:
        """Walk each sample's 7-day sum ending on the cut-off in daily steps.

        The walk is `_day_walks`, and the draws are paired as the weekly
        ones (`pair`).

        Parameters
        ----------
        origin : Origin
            The fit of the 7-day blocks ending on the cut-off's weekday.
        task : ForecastTask
            The task.
        start : numpy.ndarray
            Each sample's sum ending on the cut-off, `[S, L]`.
        cut : datetime.date
            The cut-off.
        days : list of str
            The days after the cut-off to return, ISO format.

        Returns
        -------
        dict
            Each day's draws, `[S, L]`.
        """
        h = max((as_date(d) - cut).days for d in days)
        day = self._block_origin(task, 1, HUB_WEEKDAY, False)
        counts = _day_walks(
            jax.random.fold_in(_key(task), 7),
            start,
            origin,
            h,
            _quiet(origin),
            _nowcast_steps(day, rolling=True),
            (cut.weekday() + 1) % 7,
        )
        values = self.pair(origin, task, counts)
        return {d: values[:, :, (as_date(d) - cut).days - 1] for d in days}

    def daily_quantiles(
        self, task: ForecastTask, levels: tuple[float, ...]
    ) -> pd.DataFrame:
        """Return quantiles of each target date's count, by place.

        The draws are of blocks of one day, with the observation model
        fitted on daily counts. After the cut-off each weekday walks a
        week at a time from the sample's nowcast of its latest day to
        the cut-off (`trajectories`). The country is the sum of
        the provinces by sample (`add_national`).

        Parameters
        ----------
        task : ForecastTask
            The task.
        levels : tuple of float
            Quantile levels.

        Returns
        -------
        pandas.DataFrame
            Columns `location`, `date`, `quantile` and `value`.
        """
        self._start(task)
        origin, days = self._block_draws(task, 1)
        targets = list(task.target_end_dates)
        n = task.n_samples
        values = np.stack(
            [days.get(d, np.zeros((n, len(origin.snap.locations))))
             for d in targets],
            axis=-1,
        )  # fmt: skip
        draws = add_national(
            frame(task, targets, values, self.rows(origin, task))
        )
        q = (
            draws.groupby(["location", "target_end_date"])["value"]
            .quantile(np.asarray(levels))
            .rename("value")
            .reset_index()
        )
        return q.rename(
            columns={"target_end_date": "date", "level_2": "quantile"}
        )[["location", "date", "quantile", "value"]]

    def trajectories(
        self, origin: Origin, task: ForecastTask, point: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        """Return trajectories from a nowcast with mean `point`.

        Parameters
        ----------
        origin : Origin
            The fit at the task's vintage, with its observation model.
        task : ForecastTask
            The task.
        point : numpy.ndarray
            Mean weekly nowcast, `[L, W]`. The model's own is
            `origin.point`. A later release's expected count gives the
            prediction scored in the backtest.

        Returns
        -------
        tuple
            Samples `[S, L, H]` for every hub week from the first data
            week to the last target, and those weeks. With blocks of one
            day the blocks are days, and those after the cut-off are each
            weekday's latest day to the cut-off walked in weeks.
        """
        snap = origin.snap
        assert origin.size is not None
        weeks = _timeline(origin, task)
        n_data, n_all, n = snap.n_weeks, len(weeks), task.n_samples
        n_loc = len(snap.locations)
        k_n = origin.size.shape[1]
        back = snap.cut_week(origin.o) - np.arange(n_data)
        # Weeks older than the fitted ones have nothing to come.
        k = np.clip(back, 0, k_n - 1)
        key_x, key_walk, key_part, key_ahead = jax.random.split(_key(task), 4)
        reported = np.asarray(origin.reported, np.float32)
        nowcast = np.asarray(
            sample_count(
                key_x,
                reported,
                np.maximum(np.asarray(point, np.float32) - reported, 0.0),
                np.asarray(origin.size[:, k], np.float32),
                n,
            ),
            np.float64,
        )
        # A walk step is a week, `phases` blocks: each phase, a weekday
        # for blocks of one day, walks from its own anchor.
        phases = 7 // snap.period
        cw = snap.cut_week(origin.o)
        w0 = _start_weeks(origin)
        quiet = _quiet(origin)
        rows = np.arange(n_loc)
        # Each sample walks on from its own nowcast of the blocks to the
        # start. Only silent places draw introductions: one with recent
        # cases has a level to walk from.
        x0 = _anchors(nowcast, w0, phases)
        low = quiet & ~origin.silent
        x0[low] = _level(origin)[low, None, None]
        lam, y = _walks(key_walk, x0, origin, w0, n_all, origin.silent)
        # A block after the start reported at a share below the start
        # rule's has a chain ladder nowcast resting on almost nothing, so
        # its unreported share is drawn from the walk's rate.
        thin = _thin_blocks(origin, w0, quiet)
        if thin.any():
            lag = np.clip(np.arange(n_data)[None, :] - w0[:, None] - 1, 0, None)
            rate = np.take_along_axis(lam, lag[:, None, :], axis=2)
            unreported = 1.0 - np.clip(origin.complete, 0.0, 1.0)
            walked = origin.reported[:, None, :] + np.asarray(
                jax.random.poisson(
                    jax.random.fold_in(key_part, 1),
                    np.asarray(rate * unreported[:, None, :], np.float32),
                ),
                np.float64,
            )
            nowcast = np.where(thin[None], walked.transpose(1, 0, 2), nowcast)
        # Days of the cut-off week after the cut-off are drawn from the
        # walk's rate that week, unless the whole week's unreported share
        # was. A partial cut-off week's start week is the
        # week before it when that week meets the start rule, so the rate
        # is one step from each sample's nowcast of the week before, and
        # otherwise steps on from the latest earlier week that meets it.
        cut = int(snap.cut[origin.o])
        miss = int(np.flatnonzero(snap.week == cw).max()) - cut
        at_cw = np.clip(cw - w0 - 1, 0, n_all - 1)
        part = np.asarray(
            jax.random.poisson(
                key_part,
                np.asarray(
                    lam[rows, :, at_cw] * miss / snap.period, np.float32
                ),
            ),
            dtype=np.float64,
        )  # [L, S]
        # Each sample's completed cut-off week is the base for the weeks
        # after it, from which the walk goes on: each phase from its
        # latest block to the cut-off.
        add = (miss > 0) & ~thin[:, cw]
        nowcast[:, rows, cw] += np.where(add[:, None], part, 0.0).T
        h = n_all - cw - 1
        _, ahead = phase_walks(
            key_ahead,
            _anchors(nowcast, np.full(n_loc, cw), phases),
            origin.sigma,
            max(h, 1),
        )
        values = np.zeros((n, n_loc, n_all))
        for loc in range(n_loc):
            s = int(w0[loc])
            if quiet[loc]:
                # A quiet place is its reported counts, then its walk or
                # introductions.
                values[:, loc, : s + 1] = origin.reported[loc, : s + 1]
                values[:, loc, s + 1 :] = y[loc, :, : n_all - s - 1]
                continue
            values[:, loc, : cw + 1] = nowcast[:, loc, : cw + 1]
            values[:, loc, cw + 1 :] = ahead[loc, :, :h]
        return values, weeks


def _anchors(nowcast: np.ndarray, end: np.ndarray, phases: int) -> np.ndarray:
    """Return each place's draws of the `phases` blocks to `end`, `[L, S, P]`.

    `nowcast` is `[S, L, W]` and `end` `[L]`. Blocks before the first are
    the first's.
    """
    at = np.clip(end[:, None] - np.arange(phases)[::-1][None, :], 0, None)
    rows = np.arange(nowcast.shape[1])[:, None]
    out: np.ndarray = nowcast[:, rows, at].transpose(1, 0, 2).copy()
    return out


def _thin_blocks(
    origin: Origin, w0: np.ndarray, quiet: np.ndarray
) -> np.ndarray:
    """Return the blocks after the start below the start share, `[L, W]`.

    These are each walking place's blocks after its start block
    (`_start_weeks`), to the cut-off block, whose share reported is below
    `Settings.start_share`, the share the start rule asks of a block to
    walk from its nowcast. A partial cut-off block's share counts its
    days after the cut-off as unreported.
    """
    blocks = np.arange(origin.snap.n_weeks)[None, :]
    cw = origin.snap.cut_week(origin.o)
    after = (blocks > w0[:, None]) & (blocks <= cw)
    low = origin.complete < origin.settings.start_share
    out: np.ndarray = after & low & ~quiet[:, None]
    return out


register_model(
    "randomwalk",
    RandomWalk,
    "Latest complete week carried forward, with log-scale random walk noise.",
    baseline=True,
)
register_model(
    "randomwalknowcast",
    RandomWalkNowcast,
    "Random walk carried forward from a daily nowcast of the recent weeks.",
)
