"""Nowcast and forecast a reporting triangle with fine-tuned Chronos-3.

The block is laid out as the hub's `foundation` model lays out its own:
one lag count for the triangle, from its own reporting delays
(`lag_count`), the settled counts as context and the count reported by
each lag as covariates (`layout_block`). The forecast runs through
`_predict`, which gives the model each row's place, as the adapters'
learned attention biases need.
`checkpoints.forecast_triangle` does the same for a triangle in memory but
hands the pipeline the places too, which Chronos-3 refuses, so it is not
used here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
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

from nowcastfoundation import forecaster
from nowcastfoundation.backends import chronos3
from nowcastfoundation.backends.runtime import _predict
from triangle import InputError, Triangle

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

MAX_SERIES = 500
"""Most series of one block: each location's count and its lags."""


GPU_SECONDS = 15
"""Longest GPU time asked of ZeroGPU for a run; it counts the time used."""


class RunError(RuntimeError):
    """The model failed; the message is the error's type, never its text."""


@dataclass(frozen=True)
class Pin:
    """A fine-tuned adapter on the Hugging Face Hub, at one commit."""

    repo: str
    revision: str
    checkpoint: str


CHECKPOINTS = {
    "tiny": Pin(
        "seabbs/chronos-3-tiny-nowcast",
        "99245f72b2b815aef16c2ebcd01323e6e0655065",
        "slots-e6100d40e726",
    ),
    "mini": Pin(
        "seabbs/chronos-3-mini-nowcast",
        "96dd57f581f6ba73b2c6ad3db7902dfb0fe9b4fc",
        "slots-7a2ba4b6d801",
    ),
}
"""Each size's adapter. The base model's commit is pinned by the package."""


def _installed_code_digest() -> str:
    """Name the installed code, in place of a digest of the repository's.

    The package reads its own source from a checkout to key its caches of
    quantiles. A pip install has no checkout, and the demo keeps none.
    """
    return "installed"


chronos3.code_digest = _installed_code_digest


@cache
def pipeline(size: str) -> Any:
    """Return a size's fine-tuned pipeline, loaded once and checked."""
    pin = CHECKPOINTS[size]
    checkpoint = forecaster.hub_checkpoint(pin.repo, pin.revision)
    if checkpoint.hash != pin.checkpoint:
        raise ValueError(
            f"{pin.repo} holds {checkpoint.hash}, not {pin.checkpoint}."
        )
    return forecaster._chronos(checkpoint)


def _on_gpu(task: Callable[..., Any]) -> Callable[..., Any]:
    """Run a function on ZeroGPU's card, or as it is on any other host."""
    return spaces.GPU(duration=GPU_SECONDS)(task) if ZERO else task


@_on_gpu
def _quantiles(size: str, block: Any, horizon: int) -> np.ndarray | str:
    """Return the block's quantiles, or the type of the error met.

    ZeroGPU runs this in a process of its own, which logs the traceback of
    an error that leaves it. It is given counts and place codes, not names.
    """
    try:
        (q,) = _predict(pipeline(size), [block], horizon, np.array(LEVELS))
        q = q.float().cpu().numpy() if hasattr(q, "cpu") else np.asarray(q)
    except Exception as err:
        return type(err).__name__
    return np.sort(q, axis=-1)


def preload() -> None:
    """Load every size, as ZeroGPU needs before the first call."""
    for size in CHECKPOINTS:
        pipeline(size)


def forecast(tri: Triangle, ahead: int, size: str) -> pd.DataFrame:
    """Nowcast the steps still filling in and forecast `ahead` more.

    Parameters
    ----------
    tri : Triangle
        The triangle (`triangle.read`).
    ahead : int
        Days or weeks to forecast past the last report date.
    size : str
        One of `CHECKPOINTS`.

    Returns
    -------
    pandas.DataFrame
        `COLUMNS`, one row per location, date and quantile level.
        `steps_ahead` is 0 at the last report date.

    Raises
    ------
    InputError
        If the block is over `MAX_SERIES`.
    RunError
        If the model fails.
    """
    n = len(tri.dates)
    n_places = len(tri.places)
    whole = forecaster.HubTriangle(
        [str(d.date()) for d in tri.dates], tri.reported, tri.partial, n - 1
    )
    source = "weekly" if tri.step == "week" else "daily"
    lags = forecaster.lag_count(whole, source)
    if n_places * (lags + 1) > MAX_SERIES:
        raise InputError(
            f"Reports take up to {lags} {tri.step}s to come in, which with "
            f"{n_places} location{'s' if n_places > 1 else ''} makes "
            f"{n_places * (lags + 1)} series. The demo takes at most "
            f"{MAX_SERIES}. Use fewer locations."
        )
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
    start = padded.n_context
    # Codes, not names: the model reads a hierarchy from names like CD-NK.
    codes = [f"P{i + 1}" for i in range(n_places)]
    block = forecaster.layout_block(padded, "ragged", codes, start)
    horizon = len(dates) - start
    q = _quantiles(size, block, horizon)
    if isinstance(q, str):
        raise RunError(q)
    steps = np.arange(start, len(dates)) - (n - 1)
    index = pd.MultiIndex.from_product(
        [tri.places, steps, LEVELS],
        names=["location", "steps_ahead", "quantile_level"],
    )
    out = pd.DataFrame({"value": q.reshape(-1)}, index=index).reset_index()
    out["reference_date"] = dates[out["steps_ahead"].to_numpy() + n - 1]
    out["type"] = np.where(out["steps_ahead"] > 0, "forecast", "nowcast")
    return out[list(COLUMNS)]
