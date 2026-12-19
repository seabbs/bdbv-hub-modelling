# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""External Rt estimates as an inflated prior on a latent Rt."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax import Array
from jax.typing import ArrayLike
from pyrenew.metaclass import RandomVariable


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
    members = np.asarray(members, dtype=float).T
    num = np.asarray(infections, dtype=float) @ members
    den = np.asarray(pressure, dtype=float) @ members
    out: np.ndarray = np.divide(
        num, den, out=np.full_like(num, np.nan), where=den > 0
    )
    return out


class RtPseudoObservation(RandomVariable):
    r"""External Rt estimates as an inflated prior on each week's Rt.

    For groups $G$ of provinces (the nation, or BVDOutbreakSize patches)
    and each week $w$ of the external Rt series, the model's group Rt is
    infection weighted over that week,

    $$R_G(w) = \frac{\sum_{p \in G} I_p(w) R_p(w)}{\sum_{p \in G} I_p(w)},$$

    with $R_p(w)$ the geometric mean of a place's daily Rt over the
    week and $I_p(w)$ its infections in the week. The renewal passes
    effective Rt (Rt times the susceptible share), as external estimates
    fit cases with no susceptible pool. The weekly summaries
    enter as

    $$\log R_N(w) \sim N(\mu_N(w), \kappa \sigma_N(w)), \qquad
    \log R_k(w) - \log R_N(w) \sim N(d_k(w), \kappa \tau_k(w)).$$

    The SD inflation $\kappa \ge 1$ says how far we trust an external
    estimate built partly on the same data: its SDs are widened by
    $\kappa$. It is a power prior with tempering $1 / \kappa^2$. With
    $\kappa = \infty$ nothing is added, so the model is unchanged. A
    term whose group has no infections in its week (a place not yet
    seeded) is masked out, as the group has no Rt there.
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

        Infections are per resident, so the weights are scaled by the
        population `fractions` to be proportional to counts.

        Parameters
        ----------
        rt
            Daily Rt by province.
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
            week, and `(G,)` whether both have infections to weight by.
            Terms with no infections take 0.
        """
        days = slice(n_init, n_init + 7 * self.n_weeks)
        n_places = rt.shape[-1]
        log_r = jnp.log(rt[days]).reshape(self.n_weeks, 7, n_places)
        r = jnp.exp(log_r.mean(axis=1))[self.weeks]
        w = infections[days].reshape(self.n_weeks, 7, n_places).sum(axis=1)
        if fractions is not None:
            w = w * fractions
        w = w[self.weeks]
        w = jnp.where(w > 0, w, 0.0)
        wr = w * r

        num = (wr * self.groups).sum(axis=-1)
        den = (w * self.groups).sum(axis=-1)
        nat_num, nat_den = wr.sum(axis=-1), w.sum(axis=-1)
        valid = (den > 0) & (nat_den > 0)
        group = jnp.log(jnp.where(valid, num, 1.0) / jnp.where(valid, den, 1.0))
        national = jnp.log(
            jnp.where(valid, nat_num, 1.0) / jnp.where(valid, nat_den, 1.0)
        )
        return group, national, valid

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
            Daily Rt by province.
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
