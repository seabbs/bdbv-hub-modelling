# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Reporting quality: when and where corrections are likely.

Reports filed under a nearby day, reports later withdrawn and short
over-reporting bursts come from the same reporting system, so their
chance moves together over calendar time. `ReportingQuality` gives each
stratum $g$ a level on each day $r$,

$$m_{g,r} = \frac{e^{\eta_{g,r}}}
{\frac{1}{T}\sum_{s} e^{\eta_{g,s}}},$$

with $\eta$ a change over time from the shared menu
(`components.temporal`), shared by the strata, related or independent
(`structure.StructuredChange`). $m$ has mean 1 over the observed days, so
the drawn shares stay a stratum's average. The errors and moves of the
reports made on day $r$ are $m_{g,r}$ times as likely, and bursts start
on days in proportion to $m$, so a system with many corrections lately
is more likely to have more.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..components.parameters import Parameters
from ..components.temporal import own_pattern, sample_change, shared_pattern
from ..latent.parameters import span_weeks
from .effects import ReferenceFrame, change_path
from .structure import StructuredChange

__all__ = [
    "ReportingQuality",
    "burst_days",
    "following",
    "reporting_quality",
]


def _kinds(change: str) -> tuple[str, ...]:
    return tuple(k for k in str(change).split("+") if k != "static")


class ReportingQuality:
    """Each stratum's level of corrections by day (module docstring).

    Parameters
    ----------
    frame : ReferenceFrame
        The triangle's strata and dates.
    design, values : mapping
        The simulation's design (`quality_change`,
        `quality_change_strata`) and values (the `qual_` settings).

    Attributes
    ----------
    level : numpy.ndarray
        $m$, `(G, T)`; padded days take the last observed day's value.
    values : dict
        The settings sampled (`reporting_quality`).
    """

    def __init__(
        self,
        frame: ReferenceFrame,
        design: Mapping[str, Any],
        values: Mapping[str, Any],
    ) -> None:
        shared = shared_pattern(values, "qual_")
        kinds = _kinds(design["quality_change"])
        own = [
            own_pattern(values, "qual_own_", g) for g in range(len(frame.place))
        ]
        change = StructuredChange(
            "quality",
            frame,
            shared=lambda sign: change_path(frame, kinds, shared, sign),
            own=[([k for k in ks if k != "static"], v) for ks, v in own],
            relation=str(design.get("quality_change_strata", "shared")),
            rho=float(values["qual_rho"]),
        )
        eta = np.asarray(change(sign=1.0), dtype=float)
        m = np.exp(eta - eta.max(axis=1, keepdims=True))
        obs = frame.observed
        self.level = m / m[:, :obs].mean(axis=1, keepdims=True)
        self.values: dict[str, Any] = {}


def reporting_quality(
    name: str,  # noqa: ARG001 - its sites are the settings'
    values: Mapping[str, Any],
    *,
    grid: Mapping[str, Any],
    design: Mapping[str, Any],
    frame: ReferenceFrame,
) -> ReportingQuality | None:
    """Build the reporting quality, sampling its parameters.

    None if it does not change in any stratum.
    """
    if not any(
        _kinds(k)
        for k in (
            design.get("quality_change", "static"),
            *(values.get("qual_own_change") or []),
        )
    ):
        return None
    span = span_weeks(grid, int(values["weeks"]))
    v = sample_change(Parameters(grid), "quality", design, values, span)
    quality = ReportingQuality(frame, design, v)
    quality.values = v
    return quality


def burst_days(
    level: np.ndarray, strata: Any, rank: Any, observed: int
) -> list[float]:
    """Return each burst's start, a share of the observed days.

    A burst starts on a day of its stratum with a chance in proportion to
    the stratum's level that day, weighted by where the grid places
    bursts: `rank` is where in the level's cumulative sum it falls.

    Parameters
    ----------
    level : numpy.ndarray
        The level by stratum and day, `(G, T)`.
    strata : sequence of int
        Each burst's stratum, from 1.
    rank : sequence of float
        Each burst's draw, in `[0, 1]`.
    observed : int
        The observed days.
    """
    out = []
    for s, u in zip(np.atleast_1d(strata), np.atleast_1d(rank), strict=True):
        total = np.cumsum(level[int(s) - 1, :observed])
        day = int(np.searchsorted(total, float(u) * total[-1]))
        out.append(min(day, observed - 1) / observed)
    return out


def following(at: Any, source: Any, lag: Any, observed: int) -> list[float]:
    """Return problems' starts, those that follow another moved after it.

    Parameters
    ----------
    at : sequence of float
        Each problem's own start, a share of the observed days.
    source : sequence of int
        The problem each follows, by position, itself an earlier one; -1
        for a problem of its own.
    lag : sequence of int
        The days a problem starts after the one it follows.
    observed : int
        The observed days. A start past them never happens.
    """
    out = [float(a) for a in at]
    for i, (s, days) in enumerate(zip(source, lag, strict=True)):
        if s >= 0:
            out[i] = out[s] + int(days) / observed
    return out
