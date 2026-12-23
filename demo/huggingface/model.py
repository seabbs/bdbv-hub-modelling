"""Nowcast and forecast a reporting triangle with fine-tuned Chronos-3.

The block is laid out as the hub's `foundation` model lays out its own:
one lag count for the triangle, from its own reporting delays
(`lag_count`), the settled counts as context and the count reported by
each lag as covariates (`layout_block`). The forecast runs through
`_predict`, which gives the model each row's place, as the adapters'
learned attention biases need.
`checkpoints.forecast_triangle` keeps every delay it is given as a lag and
forecasts at upstream's options, so it is not used here.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from typing import Any

ZERO = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
"""Whether this is a ZeroGPU Space, by the flag the `spaces` package reads."""

if ZERO:
    # Before torch, which it patches so models can be placed on a GPU that
    # is only lent for each call.
    import spaces

# The package never guesses the device.
os.environ.setdefault("DEVICE", "cuda" if ZERO else "cpu")
if ZERO:
    # As on the CPU, so both kinds of Space give the same numbers.
    os.environ.setdefault("PRECISION", "fp32")
# A Space names its share of the host's cores, which torch does not read.
if os.environ.get("CPU_CORES", "").isdigit():
    os.environ.setdefault("TORCH_THREADS", os.environ["CPU_CORES"])

import numpy as np
import pandas as pd

import baseline
from nowcastfoundation import checkpoints, forecaster
from nowcastfoundation.backends import chronos3
from nowcastfoundation.backends.runtime import _predict
from triangle import SettingError, Triangle

log = logging.getLogger(__name__)

LEVELS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
"""Quantile levels given."""

COLUMNS = (
    "location",
    "reference_date",
    "type",
    "steps_ahead",
    "quantile_level",
    "value",
)
"""Columns of `forecast`'s output."""

MAX_WEEKS = 4
"""Most weeks to forecast, as in training (`finetune.AHEAD_WEEKS`)."""

MAX_DELAY = {"day": 126, "week": 18}
"""Longest delay to choose, by step: the simulated reports' longest
(`max_delay_days` in packages/nowcastfoundation/config/finetune/grid.yaml)."""

MAX_SERIES = 16 * 127
"""Most series of one block: each location's count and its lags.

16 locations at the longest delay. Mini then peaks at about 5 GB on a CPU,
of the 16 GB that a free Space has."""


GPU_SECONDS = (10, 5)
"""GPU time asked of ZeroGPU: to start, and for each block."""

MOST_SECONDS = 60
"""Most GPU time asked for at once, `spaces`' own default. ZeroGPU refuses a
visitor with less than this left, however little a call would use."""


class RunError(RuntimeError):
    """The model failed; the message is the error's type, never its text."""


CHECKPOINTS = checkpoints.PUBLISHED
"""Each size's adapter on the Hugging Face Hub, at one commit."""


def _placed(load: Callable[[], Any]) -> Any:
    """Load a pipeline onto the device, by way of the CPU on ZeroGPU.

    Its card is lent for each call alone, so weights cannot be read straight
    onto it. `spaces` keeps a model moved there until a call.
    """
    device = os.environ["DEVICE"]
    with checkpoints._settings("cpu" if ZERO else device):
        loaded = load()
    if ZERO:
        loaded.model.to(device)
    return loaded


@cache
def pipeline(size: str) -> Any:
    """Return a size's fine-tuned pipeline, loaded once and checked.

    It forecasts without symmetric averaging, which mixes in the forecast
    of the negated series and makes the medians too low.
    """
    found = checkpoints.load(size)
    loaded = _placed(lambda: checkpoints._pipeline(found.checkpoint))
    loaded.options = replace(loaded.options, symmetric_averaging=False)
    return loaded


@cache
def base_pipeline(size: str) -> Any:
    """Return Chronos-3 of a size as published, with no adapter.

    Its weights and options are those of the repository's
    `foundation_zeroshot` and `foundation_zeroshot_complete`. The first is
    given the block the fine-tuned model is (`forecast`), and the second
    counts alone (`complete`).
    """
    return _placed(lambda: chronos3.load(chronos3.weights_of(size=size)))


def gpu_seconds(size: str, blocks: Sequence[Any], *_: Any) -> int:
    """Return the GPU time to ask for a call of `_quantiles`."""
    del size
    start, each = GPU_SECONDS
    return min(start + each * len(blocks), MOST_SECONDS)


def _on_gpu(task: Callable[..., Any]) -> Callable[..., Any]:
    """Run a function on ZeroGPU's card, or as it is on any other host."""
    return spaces.GPU(duration=gpu_seconds)(task) if ZERO else task


@_on_gpu
def _quantiles(
    size: str,
    blocks: Sequence[Any],
    horizons: Sequence[int],
    tuned: Sequence[bool],
) -> list[np.ndarray] | str:
    """Return each block's quantiles, or the type of the error met.

    ZeroGPU runs this in a process of its own, which logs the traceback of
    an error that leaves it. It is given counts and place codes, not names.
    The blocks are forecast one by one, so a date's numbers do not depend
    on which others are asked for. `tuned` says which of them are for our
    fine-tuned model.
    """
    out = []
    start = time.perf_counter()
    try:
        for block, horizon, ours in zip(blocks, horizons, tuned, strict=True):
            loaded = pipeline(size) if ours else base_pipeline(size)
            steps, given = horizon, block
            if not ours:
                # Its context upsampling depends on the horizon, so it is
                # given the repository's: whole output patches, then cut.
                steps = forecaster._whole_patches(loaded, horizon)
                given = forecaster._widened(block, steps)
            (q,) = _predict(loaded, [given], steps, np.array(LEVELS))
            q = q.float().cpu().numpy() if hasattr(q, "cpu") else np.asarray(q)
            out.append(np.sort(q[:, :horizon], axis=-1))
    except Exception as err:
        return type(err).__name__
    took = time.perf_counter() - start
    print(f"forecast {len(out)} blocks, {size}: {took:.2f} s", flush=True)
    return out


RETRY_AFTER = 2
"""Seconds to wait before asking ZeroGPU again."""


def _asked(*given: Any) -> list[np.ndarray] | str:
    """Return `_quantiles`, asking once more if ZeroGPU drops the call.

    It can refuse a worker when calls come close together. The model's own
    errors come back as text, and quota and queue errors have other types,
    so neither is tried again.
    """
    try:
        return _quantiles(*given)
    except Exception as err:
        if type(err).__name__ != "ZeroGPUTaskException":
            raise
    time.sleep(RETRY_AFTER)
    return _quantiles(*given)


def preload() -> None:
    """Load every size, as ZeroGPU needs before the first call."""
    for size in CHECKPOINTS:
        pipeline(size)
        base_pipeline(size)


def _lags(tri: Triangle, delay: int | None) -> int:
    """Return the lag count: the longest delay given, or the data's own."""
    n, n_places = len(tri.dates), len(tri.places)
    if delay is not None:
        most = min(
            MAX_DELAY[tri.step], n - 2, max(1, MAX_SERIES // n_places - 1)
        )
        if not 1 <= delay <= most:
            raise SettingError(
                f"The longest delay can be from 1 to {most} {tri.step}s "
                "with these data. Leave it blank to work it out from them."
            )
        return delay
    whole = forecaster.HubTriangle(
        [str(d.date()) for d in tri.dates], tri.reported, tri.partial, n - 1
    )
    source = "weekly" if tri.step == "week" else "daily"
    return forecaster.lag_count(whole, source)


Laid = tuple[Any, int, pd.DatetimeIndex]
"""A model's input, its first step forecast and every date."""


def _block(tri: Triangle, ahead: int, delay: int | None) -> Laid:
    """Lay out a triangle as settled counts and the reports of each delay."""
    n_places = len(tri.places)
    lags = _lags(tri, delay)
    if n_places * (lags + 1) > MAX_SERIES:
        raise SettingError(
            f"Reports take up to {lags} {tri.step}s to come in, which with "
            f"{n_places} locations is more than the model takes here. Set a "
            f"longest delay of up to {MAX_SERIES // n_places - 1} under "
            "Options, or use fewer locations."
        )
    return _laid(tri, ahead, "ragged", lags)


def _laid(
    tri: Triangle, ahead: int, layout: str, lags: int, start: int | None = None
) -> Laid:
    """Lay out a triangle as the repository does, `ahead` steps longer.

    The forecast starts at step `start`, or `lags` before the last.
    """
    n = len(tri.dates)
    partial = np.pad(
        tri.partial[:, :, :lags],
        ((0, 0), (0, ahead), (0, 0)),
        constant_values=np.nan,
    )
    freq = pd.Timedelta(days=7 if tri.step == "week" else 1)
    dates = tri.dates.union(tri.dates[-1] + freq * np.arange(1, ahead + 1))
    padded = forecaster.HubTriangle(
        [str(d.date()) for d in dates],
        np.pad(tri.reported, ((0, 0), (0, ahead))),
        partial,
        n - 1,
    )
    start = padded.n_context if start is None else start
    # Codes, not names: the model reads a hierarchy from names like CD-NK.
    codes = [f"P{i + 1}" for i in range(len(tri.places))]
    return forecaster.layout_block(padded, layout, codes, start), start, dates


def _complete_steps(tri: Triangle) -> int | None:
    """Return how many steps have complete counts, None if under two.

    As the repository's: up to the date the random walk starts from, the
    last that it judges 95% reported in every location.
    """
    given, moved = baseline.task(tri, 1)
    try:
        walk = pd.Timestamp(forecaster._walk_start(given)) - moved
    except Exception as err:
        # Its text can hold the data.
        log.warning("no complete counts: %s", type(err).__name__)
        return None
    steps = int(np.searchsorted(tri.dates, walk, side="right"))
    return steps if steps >= 2 else None


def forecast(
    tris: Sequence[Triangle],
    ahead: int,
    size: str,
    delay: int | None = None,
    tuned: bool = True,
) -> list[pd.DataFrame]:
    """Nowcast the steps still filling in and forecast `ahead` more.

    Parameters
    ----------
    tris : sequence of Triangle
        The triangle at each nowcast date (`triangle.read`). Each is
        forecast from itself alone.
    ahead : int
        Days or weeks to forecast past each nowcast date.
    size : str
        One of `CHECKPOINTS`.
    delay : int, optional
        The longest reporting delay, in days or weeks: counts this old
        are taken as settled. Worked out from the data by default.
    tuned : bool
        Whether to use our fine-tuned model, not Chronos-3 as published.

    Returns
    -------
    list of pandas.DataFrame
        For each triangle, `COLUMNS`, one row per location, date and
        quantile level. `steps_ahead` is 0 at the nowcast date.

    Raises
    ------
    SettingError
        If the model cannot take the settings with these data.
    RunError
        If the model fails.
    """
    what = "ours" if tuned else "base"
    return run({what: tris}, ahead, size, delay)[what]


def complete(
    tris: Sequence[Triangle], ahead: int, size: str, delay: int | None = None
) -> list[pd.DataFrame | None]:
    """Forecast from the complete data alone, with Chronos-3 as published.

    As the repository's `foundation_zeroshot_complete`: it is given the
    counts to the last complete date, and no delay, and forecasts every date
    after it. Complete dates among those `forecast` gives have the count
    reported at every level.

    Parameters
    ----------
    tris, ahead, size, delay
        As `forecast`, whose dates these are.

    Returns
    -------
    list of pandas.DataFrame or None
        As `forecast`, None for a triangle with under two complete dates.

    Raises
    ------
    SettingError, RunError
        As `forecast`.
    """
    return run({"complete": tris}, ahead, size, delay)["complete"]


def run(
    wanted: dict[str, Sequence[Triangle]],
    ahead: int,
    size: str,
    delay: int | None = None,
) -> dict[str, list[pd.DataFrame | None]]:
    """Forecast with several models in one call for the GPU.

    Parameters
    ----------
    wanted : dict
        The triangles for each model: `ours`, `base` for Chronos-3 as
        published, and `complete` for it given the complete data alone.
    ahead, size, delay
        As `forecast`.

    Returns
    -------
    dict
        Each model's tables, as `forecast` and `complete` give them.
    """
    jobs = []
    for what, tris in wanted.items():
        for tri in tris:
            first = len(tri.dates) - _lags(tri, delay)
            if what != "complete":
                laid = _block(tri, ahead, delay)
            elif start := _complete_steps(tri):
                laid = _laid(tri, ahead, "complete", 1, start)
            else:
                laid = None
            jobs.append((what, tri, first, laid))
    able = [(what, laid) for what, _, _, laid in jobs if laid]
    got = able and _asked(
        size,
        [block for _, (block, _, _) in able],
        [len(dates) - start for _, (_, start, dates) in able],
        [what == "ours" for what, _ in able],
    )
    if isinstance(got, str):
        raise RunError(got)
    left = iter(got)
    out: dict[str, list[pd.DataFrame | None]] = {what: [] for what in wanted}
    for what, tri, first, laid in jobs:
        out[what].append(
            _table(tri, next(left), laid[1], laid[2], first) if laid else None
        )
    return out


def _table(
    tri: Triangle,
    q: np.ndarray,
    start: int,
    dates: pd.DatetimeIndex,
    first: int,
) -> pd.DataFrame:
    """Return a block's quantiles from step `first`, as `forecast` gives them.

    Steps before the forecast's `start` have the count reported at every
    level, as the repository gives them.
    """
    last = len(tri.dates) - 1
    known = np.repeat(tri.reported[:, first:start, None], len(LEVELS), axis=2)
    q = np.concatenate([known, q[:, max(first - start, 0) :]], axis=1)
    steps = np.arange(first, len(dates)) - last
    index = pd.MultiIndex.from_product(
        [tri.places, steps, LEVELS],
        names=["location", "steps_ahead", "quantile_level"],
    )
    out = pd.DataFrame({"value": q.reshape(-1)}, index=index).reset_index()
    out["reference_date"] = dates[out["steps_ahead"].to_numpy() + last]
    out["type"] = np.where(out["steps_ahead"] > 0, "forecast", "nowcast")
    return out[list(COLUMNS)]
