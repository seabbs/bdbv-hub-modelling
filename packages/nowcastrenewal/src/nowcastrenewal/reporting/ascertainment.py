# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Ascertainment that changes over time, by stratum.

The latent step ascertains a static share $a_g$ of each stratum's
reference events. `AscertainmentChange` moves it on the logit scale:

$$\operatorname{logit} a_{g,t} = \operatorname{logit} a_g + \eta_{g,t},$$

so the expected counts by reference date become
$\lambda_{g,t} a_{g,t} / a_g$. The shift $\eta$ has two parts, each the
delay's structure applied to ascertainment (`structure`):

- a change over time from the shared menu (`components.temporal`: any
  combination of a trend, smooth variation, steps and a periodic term),
  shared by the strata, related or independent, with a switch between
  shared and own (`structure.StructuredChange`);
- a term linear in the stratum's log expected counts by reference date,
  lower or higher ascertainment at peaks (`structure.CountCoupling`).

$\eta$ is centred over the strata and observed days, so the drawn
ascertainment stays the level. Ascertainment changes how many cases are
ever reported, the delay's terms only when; the two are kept apart.
Its sites are the count link's, `"{name}::counts::..."`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logit
from pyrenew.metaclass import RandomVariable

from ..components.smooth import NOISE_DAYS
from ..components.temporal import own_pattern, shared_pattern
from .effects import ReferenceFrame, change_path
from .structure import CountCoupling, StructuredChange

__all__ = [
    "AscertainmentChange",
    "ascertainment_change",
]


def _active(design: Mapping[str, Any]) -> bool:
    return any(
        design.get(k, off) != off
        for k, off in (
            ("ascertainment_change", "static"),
            ("ascertainment_change_strata", "shared"),
            ("ascertainment_counts", "none"),
        )
    )


class AscertainmentChange(RandomVariable):
    """Ascertainment that changes over time (module docstring).

    Parameters
    ----------
    name : str
        Name of the component.
    frame : ReferenceFrame
        The triangle's strata and dates.
    design, values : mapping
        The simulation's design (`ascertainment_change`,
        `ascertainment_change_strata`, `ascertainment_change_switch`,
        `ascertainment_counts`) and values (`ascertainment` and the
        `asc_` settings).
    """

    def __init__(
        self,
        name: str,
        frame: ReferenceFrame,
        design: Mapping[str, Any],
        values: Mapping[str, Any],
    ) -> None:
        super().__init__(name=name)
        self.frame = frame
        v = values
        G = len(frame.place)
        self.level = np.broadcast_to(
            np.atleast_1d(np.asarray(v["ascertainment"], dtype=float)), (G,)
        )
        kinds = tuple(
            k
            for k in str(design.get("ascertainment_change", "static")).split(
                "+"
            )
            if k != "static"
        )
        shared = shared_pattern(v, "asc_")
        self.change = StructuredChange(
            f"{name}::change",
            frame,
            shared=lambda sign: change_path(frame, kinds, shared, sign),
            own=[own_pattern(v, "asc_own_", g) for g in range(G)],
            relation=str(design.get("ascertainment_change_strata", "shared")),
            rho=float(v["asc_rho"]),
            switch=str(design.get("ascertainment_change_switch", "none")),
            switch_at=float(v["asc_switch_at"]),
            switch_days=float(v["asc_switch_days"]),
        )
        counts = str(design.get("ascertainment_counts", "none"))
        self.coupling = None
        if counts != "none":
            sign = np.broadcast_to(np.atleast_1d(v["asc_counts_sign"]), (G,))
            self.coupling = CountCoupling(
                f"{name}::counts",
                frame,
                slope=float(v["asc_counts_slope"]) * sign,
                level=counts,
                sd=float(v["asc_counts_sd"]),
                scale_days=float(v.get("noise_days", NOISE_DAYS)),
            )

    def shift(self, log_lambda: Any) -> Array:
        r"""Return $\eta$ by stratum and reference day, `(G, T)`."""
        eta = jnp.asarray(self.change(sign=1.0))
        if self.coupling is not None:
            eta = eta + self.coupling(log_lambda=log_lambda)
        obs = self.frame.observed
        return eta - eta[:, :obs].mean()

    def sample(self, log_lambda: Any, **kwargs: object) -> Array:
        """Return the log expected counts with the changing ascertainment.

        Parameters
        ----------
        log_lambda : array_like
            Log expected counts at the static ascertainment, `(G, T)`.
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        Array
            `(G, T)`.
        """
        a = jnp.clip(jnp.asarray(self.level), 1e-6, 1 - 1e-6)[:, None]
        base = logit(a)
        eta = self.shift(log_lambda)
        # log a_{g,t} = log sigmoid(logit a_g + eta).
        log_a = -jnp.logaddexp(0.0, -(base + eta))
        return jnp.asarray(log_lambda) + log_a - jnp.log(a)


def ascertainment_change(
    name: str,
    frame: ReferenceFrame,
    design: Mapping[str, Any],
    values: Mapping[str, Any],
) -> AscertainmentChange | None:
    """Return the design's `AscertainmentChange`, or None if static."""
    if not _active(design):
        return None
    return AscertainmentChange(name, frame, design, values)
