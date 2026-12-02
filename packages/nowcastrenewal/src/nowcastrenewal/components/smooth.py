# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Gaussian smoothing over days for the simulator's time-varying processes.

So none jumps or bends on a fixed weekday.
"""

from __future__ import annotations

from functools import lru_cache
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
"""The sd in days of the kernel a walk is read through."""


@lru_cache(maxsize=64)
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
    k = np.where(
        np.abs(gap) <= RADIUS * scale, np.exp(-0.5 * (gap / scale) ** 2), 0
    )
    if unit == "variance":
        out = k / np.sqrt((k**2).sum(axis=1, keepdims=True))
    elif unit == "mean":
        out = k / k.sum(axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown unit {unit!r}")
    # Cached and shared between calls, so read-only.
    out.setflags(write=False)
    return out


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
