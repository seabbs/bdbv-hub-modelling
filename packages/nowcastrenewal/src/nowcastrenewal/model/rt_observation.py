# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""External Rt estimates as an inflated prior on a latent Rt."""

from __future__ import annotations

import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import Array
from jax.typing import ArrayLike
from pyrenew.metaclass import RandomVariable


def group_sums(
    infections: ArrayLike,
    pressure: ArrayLike,
    members: ArrayLike,
    xp: Any = np,
) -> tuple[Any, Any]:
    """Return each group's summed infections and summed pressure.

    The numerator and denominator of `group_rt`, with array module `xp`
    (NumPy, or `jax.numpy` inside the model).

    Parameters
    ----------
    infections
        New infections of each place, `(..., P)`.
    pressure
        Infection pressure of each place, `(..., P)`.
    members
        Membership of each group, `(G, P)`.
    xp
        The array module.

    Returns
    -------
    tuple
        `(..., G)` summed infections and summed pressure.
    """
    m = xp.asarray(members, dtype=float).T
    return (
        xp.asarray(infections, dtype=float) @ m,
        xp.asarray(pressure, dtype=float) @ m,
    )


def group_rt(
    infections: ArrayLike, pressure: ArrayLike, members: ArrayLike
) -> np.ndarray:
    r"""Return the Rt of groups of places: of their summed infections.

    $$R_G = \frac{\sum_{p \in G} I_p}{\sum_{p \in G} \Lambda_p},$$

    with $I_p$ a place's new infections and $\Lambda_p$ its infection
    pressure, $\sum_{s \ge 1} g_s I_p(t - s)$, each summed over the
    same days. This is the Rt a renewal fitted to the group's summed
    infections gives, as BVDOutbreakSize's national Rt is. It equals
    $\sum_p \Lambda_p R_p / \sum_p \Lambda_p$ with $R_p = I_p /
    \Lambda_p$. A group with no pressure has no Rt (NaN).

    Parameters
    ----------
    infections
        New infections of each place, `(..., P)`.
    pressure
        Infection pressure of each place, `(..., P)`.
    members
        Membership of each group, `(G, P)`.

    Returns
    -------
    numpy.ndarray
        `(..., G)` group Rt.
    """
    num, den = group_sums(infections, pressure, members, np)
    out: np.ndarray = np.divide(
        num, den, out=np.full_like(num, np.nan), where=den > 0
    )
    return out


class RtPseudoObservation(RandomVariable):
    r"""External Rt estimates as an inflated prior on each week's Rt.

    For groups $G$ of places (the nation, BVDOutbreakSize patches, or a
    single zone) and each week $w$ of the external Rt series, the
    model's group Rt is the Rt of the group's summed infections,

    $$R_G(w) = \frac{\sum_{p \in G} \sum_{t \in w} I_p(t)}
    {\sum_{p \in G} \sum_{t \in w} \Lambda_p(t)}, \qquad
    \Lambda_p(t) = \frac{I_p(t)}{R_p(t)},$$

    as BVDOutbreakSize defines its national Rt (`group_rt`). $I_p(t)$
    are a place's new infections as counts and $\Lambda_p(t)$ the
    infection pressure that the effective Rt $R_p(t)$ (Rt times the
    susceptible share) acted on to give them. The renewal passes
    effective Rt, as external estimates fit cases with no susceptible
    pool. $R_G(w)$ is the pressure-weighted mean of the daily effective
    Rt of the group's places, so a group of one place takes that
    place's weekly Rt. The weekly summaries enter as

    The SD inflation $\kappa \ge 1$ says how far we trust an external
    estimate built partly on the same data: its SDs are widened by
    $\kappa$. It is a power prior with tempering $1 / \kappa^2$. With
    $\kappa = \infty$ nothing is added, so the model is unchanged. A
    term whose group, or the nation, has no infections in its week (a
    place not yet seeded) is masked out, as it has no Rt there.
    PyRenew routes only infections to observation processes, so this is
    a `RandomVariable` that the latent process calls, as it holds both
    Rt and infections. Its sites are `{name}_log_rt_model`,
    `{name}_z` and `{name}_rt_obs`.
    """

    def __init__(
        self,
        name: str,
        sd_inflation: float,
        weeks: ArrayLike,
        groups: ArrayLike,
        values: ArrayLike,
        scales: ArrayLike,
        kinds: ArrayLike,
    ) -> None:
        r"""Initialize the inflated prior.

        Parameters
        ----------
        name
            Prefix for the sites.
        sd_inflation
            $\kappa$, at least 1; `math.inf` adds no term.
        weeks
            Week of each term as an index from the first data week,
            `(G,)`.
        groups
            Boolean membership of each term, `(G, P)`.
        values
            Log-scale summaries, `(G,)`.
        scales
            Their SDs, positive, `(G,)`.
        kinds
            0 for the national level, 1 for a deviation from it, `(G,)`.

        Raises
        ------
        ValueError
            If `sd_inflation` is below 1 or NaN, a week is negative, the
            shapes do not match, a scale is not positive or a kind is not
            0 or 1.
        """
        weeks = jnp.asarray(weeks, dtype=int)
        groups = jnp.asarray(groups, dtype=float)
        values = jnp.asarray(values, dtype=float)
        scales = jnp.asarray(scales, dtype=float)
        kinds = jnp.asarray(kinds, dtype=int)
        if not float(sd_inflation) >= 1.0:
            raise ValueError(
                f"sd_inflation must be at least 1, got {sd_inflation}."
            )
        if groups.ndim != 2:
            raise ValueError(
                f"groups must have shape (G, P), got {groups.shape}."
            )
        n_groups = groups.shape[0]
        for label, x in (
            ("weeks", weeks),
            ("values", values),
            ("scales", scales),
            ("kinds", kinds),
        ):
            if x.shape != (n_groups,):
                raise ValueError(
                    f"{label} must have shape ({n_groups},), got {x.shape}."
                )
        if bool(jnp.any(weeks < 0)):
            raise ValueError("weeks must be non-negative.")
        if bool(jnp.any(scales <= 0)):
            raise ValueError("scales must be positive.")
        if not bool(jnp.all((kinds == 0) | (kinds == 1))):
            raise ValueError("kinds must be 0 (national) or 1 (deviation).")
        super().__init__(name=name)
        self.sd_inflation = float(sd_inflation)
        self.weeks = weeks
        self.n_weeks = int(weeks.max()) + 1 if n_groups else 0
        self.groups = groups
        self.values = values
        self.scales = scales
        self.kinds = kinds

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"RtPseudoObservation(name={self.name!r}, "
            f"sd_inflation={self.sd_inflation}, "
            f"n_weeks={self.n_weeks}, n_terms={self.groups.shape[0]})"
        )

    def log_group_rt(
        self,
        rt: Array,
        infections: Array,
        n_init: int,
        fractions: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """Return log $R_G(w)$ of each term and the national log Rt.

        Infections are per resident, so infections and pressure are
        scaled by the population `fractions` to be proportional to
        counts. A day with no effective Rt has no pressure.

        Parameters
        ----------
        rt
            Daily effective Rt by province.
        infections
            Daily infections per resident by province.
        n_init
            Seeding days at the start of the axis.
        fractions
            Population share of each province.

        Returns
        -------
        tuple[Array, Array, Array]
            `(G,)` group values, `(G,)` national values in each term's
            week, and `(G,)` whether both have infections. Terms with no
            infections take 0.
        """
        days = slice(n_init, n_init + 7 * self.n_weeks)
        n_places = rt.shape[-1]
        r = rt[days]
        counts = jnp.clip(infections[days], 0.0)
        if fractions is not None:
            counts = counts * fractions
        positive = r > 0
        pressure = jnp.where(
            positive, counts / jnp.where(positive, r, 1.0), 0.0
        )

        def weekly(x: Array) -> Array:
            return x.reshape(self.n_weeks, 7, n_places).sum(axis=1)

        new, felt = weekly(counts), weekly(pressure)
        num, den = group_sums(new, felt, self.groups, jnp)
        term = jnp.arange(self.groups.shape[0])
        num, den = num[self.weeks, term], den[self.weeks, term]
        nat_num = new.sum(axis=-1)[self.weeks]
        nat_den = felt.sum(axis=-1)[self.weeks]
        valid = (num > 0) & (den > 0) & (nat_num > 0) & (nat_den > 0)

        def log_ratio(a: Array, b: Array) -> Array:
            return jnp.log(jnp.where(valid, a, 1.0) / jnp.where(valid, b, 1.0))

        return log_ratio(num, den), log_ratio(nat_num, nat_den), valid

    def sample(
        self,
        rt: Array,
        infections: Array,
        n_init: int,
        fractions: Array | None = None,
        **kwargs: object,
    ) -> None:
        """Add the inflated prior and record its diagnostics.

        Parameters
        ----------
        rt
            Daily effective Rt by province.
        infections
            Daily infections per resident by province.
        n_init
            Seeding days at the start of the axis.
        fractions
            Population share of each province.
        **kwargs
            Ignored, for the PyRenew interface.
        """
        group, national, valid = self.log_group_rt(
            rt, infections, n_init, fractions
        )
        model = jnp.where(self.kinds == 0, group, group - national)
        numpyro.deterministic(f"{self.name}_log_rt_model", model)
        numpyro.deterministic(
            f"{self.name}_z", (self.values - model) / self.scales
        )
        if math.isfinite(self.sd_inflation):
            numpyro.sample(
                f"{self.name}_rt_obs",
                dist.Normal(model, self.sd_inflation * self.scales).mask(valid),
                obs=self.values,
            )
