# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Smooth paths over days, with no change tied to the calendar week.

The simulator's processes that vary over time (noise by time, the walks
of R and of the delay and ascertainment changes) are smoothed with a
Gaussian kernel over days, so they change a little every day and never
jump or bend on a fixed weekday:

- `smooth_noise`: daily standard normal noise smoothed with a kernel of
  sd `scale` days, each day's weights scaled to unit sum of squares, so
  the noise keeps unit variance on every day, including at the ends;
- `smooth_path`: a path averaged over a kernel of sd `scale` days, each
  day's weights summing to one, as a walk read between its weekly
  values.

Both work on the first `observed` days and hold the last of those on
later (padded) days, so padding a frame keeps its days' values.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

__all__ = [
    "NOISE_DAYS",
    "RADIUS",
    "WALK_DAYS",
    "kernel",
    "smooth_noise",
    "smooth_path",
]

RADIUS = 4.0
"""The kernel's half-width in sds; days further away have no weight."""

NOISE_DAYS = 7.0
"""The default time scale of noise by time, the sd of its kernel in days."""

WALK_DAYS = 5.0
"""The sd in days of the kernel a walk is read through. At five days the
bends from its weekly values overlap so much that they vary by about 1%
over the week (at half a week, about 20%), so none falls every seventh
day."""


@cache
def kernel(n: int, scale: float, unit: str = "variance") -> np.ndarray:
    """Return the `(n, n)` Gaussian weights of each day over the days.

    Parameters
    ----------
    n : int
        Days.
    scale : float
        The kernel's sd in days; the identity if not positive.
    unit : str
        `"variance"`: each day's weights have unit sum of squares (noise);
        `"mean"`: they sum to one (a path).

    Returns
    -------
    numpy.ndarray
        `(n, n)`, row `t` the weights of day `t`.
    """
    if scale <= 0:
        return np.eye(n)
    d = np.arange(n)
    gap = d[:, None] - d[None, :]
    # Cut at four sds, so a day's value depends only on days near it.
    k = np.where(
        np.abs(gap) <= RADIUS * scale, np.exp(-0.5 * (gap / scale) ** 2), 0
    )
    if unit == "variance":
        return k / np.sqrt((k**2).sum(axis=1, keepdims=True))
    if unit == "mean":
        return k / k.sum(axis=1, keepdims=True)
    raise ValueError(f"unknown unit {unit!r}")


def _smooth(x: Any, scale: float, observed: int | None, unit: str) -> Any:
    n = x.shape[-1]
    obs = n if observed is None else int(observed)
    k = kernel(obs, float(scale), unit)
    out = x[..., :obs] @ k.T
    return out[..., np.minimum(np.arange(n), obs - 1)]


def smooth_noise(z: Any, scale: float, observed: int | None = None) -> Any:
    """Return standard normal noise by day smoothed over `scale` days.

    Parameters
    ----------
    z : array_like
        Independent standard normals by day on the last axis (NumPy or
        JAX).
    scale : float
        The kernel's sd in days.
    observed : int, optional
        Smooth the first `observed` days and hold the last on later ones;
        all days if None.

    Returns
    -------
    array_like
        The same shape, unit variance on each day.
    """
    return _smooth(z, scale, observed, "variance")


def smooth_path(
    x: Any, scale: float = WALK_DAYS, observed: int | None = None
) -> Any:
    """Return a path by day averaged over a kernel of sd `scale` days.

    Parameters
    ----------
    x : array_like
        The path by day on the last axis (NumPy or JAX).
    scale : float
        The kernel's sd in days.
    observed : int, optional
        As `smooth_noise`.

    Returns
    -------
    array_like
        The same shape.
    """
    return _smooth(x, scale, observed, "mean")
