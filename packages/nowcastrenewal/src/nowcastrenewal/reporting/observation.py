# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The reporting triangle's observed counts.

Each cell's count is drawn around its expected reports with the
simulation's count family (`components.noise`), its $\phi$ by stratum
($\phi = 1 / \sqrt{\phi}^2$ from `obs_sqrt_phi`). For NB1 the simulator
scales $\sqrt{\phi}$ by $\sqrt{\hat\lambda \sum_d p_d^2}$, with
$\hat\lambda$ the median expected onset among those of at least 1 and
$p$ the reporting delay's pmf (`nb1_scale`).
The noise is on the expected count $\mu$ itself.

The counts are one numpyro site, `"{name}::counts"`, which takes observed
counts to condition on, so the same model could be fitted.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from pyrenew.latent import HierarchicalNormalPrior
from pyrenew.metaclass import RandomVariable
from pyrenew.observation.noise import CountNoise

from ..components.noise import count_noise
from ..components.parameters import Parameters, grid_variable
from ..components.registry import Registry
from .delays import delay_family, report_delay_pmf

__all__ = [
    "OBSERVATION",
    "NegBin1Reports",
    "NegBinReports",
    "ObservedReports",
    "PoissonReports",
    "nb1_scale",
]


def nb1_scale(
    onsets: ArrayLike,
    delay_family: str,
    values: Mapping[str, Any],
    max_delay: int,
) -> tuple[float, float, float]:
    r"""Return $\hat\lambda$, $\sum_d p_d^2$ and the NB1 scale.

    Parameters
    ----------
    onsets : array_like
        Expected onsets (reference events), any shape.
    delay_family : str
        The reporting delay's family, or `"none"`
        (`delays.report_delay_pmf`).
    values : mapping
        The values.
    max_delay : int
        Delays in the window.

    Returns
    -------
    tuple of float
        $\hat\lambda$ (at least 1), $\sum_d p_d^2$ and
        $\sqrt{\hat\lambda \sum_d p_d^2}$.
    """
    x = np.asarray(onsets, dtype=float)
    big = x[x >= 1]
    lam = max(1.0, float(np.median(big))) if big.size else 1.0
    pmf = report_delay_pmf(delay_family, values, max_delay)
    s2 = float((pmf**2).sum())
    return lam, s2, float(np.sqrt(lam * s2))


class ObservedReports(RandomVariable):
    r"""The observed counts of a reporting triangle (module docstring).

    The counts are drawn around the expected reports with the count noise
    of a family (`noise`), which each subclass gives:

    - `PoissonReports`: Poisson, with no dispersion;
    - `NegBinReports`: NB2 with $\phi$ by stratum;
    - `NegBin1Reports`: NB1, its $\sqrt{\phi}$ scaled (`nb1_scale`).

    The grid's `observation` levels (`negbin1d`, `poisson`) choose one
    (`OBSERVATION`); each samples its own parameters from grid.yaml as
    pyrenew `DistributionalVariable`s (`from_grid`) and keeps them in
    `values`.

    Parameters
    ----------
    name : str
        Name of the component; the counts are `"{name}::counts"`.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self.values: dict[str, Any] = {}

    @abstractmethod
    def noise(self) -> CountNoise:
        """Return the count noise, its parameters by stratum `(G, 1, 1)`."""

    def sample(
        self,
        log_expected: ArrayLike,
        counts: ArrayLike | None = None,
        **kwargs: object,
    ) -> Array:
        r"""Draw, or condition on, the counts.

        Parameters
        ----------
        log_expected : array_like
            Log expected reports, `(G, T, D)`; $-\infty$ where none.
        counts : array_like, optional
            Observed counts to condition on.
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        Array
            Counts, `(G, T, D)`; 0 where none are expected.
        """
        mu = jnp.exp(jnp.asarray(log_expected))
        on = mu > 0
        # Cells with none expected are drawn at a tiny mean and set to 0,
        # and left out of the likelihood.
        safe = jnp.where(on, mu, 1e-12)
        y = self.noise().sample(
            f"{self.name}::counts", safe, obs=counts, mask=on
        )
        return jnp.where(on, y, 0)


class PoissonReports(ObservedReports):
    """Poisson counts: no dispersion."""

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],  # noqa: ARG003 - no parameters
        design: Mapping[str, Any],  # noqa: ARG003
        onsets: ArrayLike,  # noqa: ARG003
        max_delay: int,  # noqa: ARG003
    ) -> PoissonReports:
        """Build it; it has no parameters."""
        return cls(name)

    def noise(self) -> CountNoise:
        """Return Poisson noise (pyrenew's `PoissonNoise`)."""
        return count_noise("poisson")


class NegBinReports(ObservedReports):
    r"""NB2 counts, $\phi = 1 / \sqrt{\phi}^2$ by stratum.

    Not a level of the grid's `observation` factor; kept to check the
    counts against epinowcast's NB2.

    Parameters
    ----------
    name
        As `ObservedReports`.
    sqrt_phi : array_like
        $1 / \sqrt{\phi}$ by stratum, `(G,)`.
    """

    family = "negbin"

    def __init__(self, name: str, sqrt_phi: ArrayLike) -> None:
        super().__init__(name)
        self.phi = 1 / np.asarray(sqrt_phi, dtype=float) ** 2

    def noise(self) -> CountNoise:
        r"""Return the family's noise with $\phi$ by stratum."""
        return count_noise(self.family, jnp.asarray(self.phi)[:, None, None])


class NegBin1Reports(NegBinReports):
    r"""NB1 counts, their $\sqrt{\phi}$ scaled (`nb1_scale`).

    The scale is $\sqrt{\hat\lambda \sum_d p_d^2}$.

    Parameters
    ----------
    name, sqrt_phi
        As `NegBinReports`; `sqrt_phi` before the scale.
    onsets : array_like
        Expected onsets, for the scale (`nb1_scale`).
    delay_family : str
        The reporting delay's family, or `"none"`.
    values : mapping
        The reporting delay's parameters.
    max_delay : int
        Delays in the window.
    """

    family = "negbin1d"

    def __init__(
        self,
        name: str,
        sqrt_phi: ArrayLike,
        onsets: ArrayLike,
        delay_family: str,
        values: Mapping[str, Any],
        max_delay: int,
    ) -> None:
        scale = nb1_scale(onsets, delay_family, values, max_delay)[2]
        super().__init__(name, np.asarray(sqrt_phi, dtype=float) * scale)

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        design: Mapping[str, Any],
        onsets: ArrayLike,
        max_delay: int,
    ) -> NegBin1Reports:
        r"""Build it, sampling its dispersion.

        The outbreak's `sqrt_phi` and each stratum's `obs_sqrt_phi`: the
        same (`obs_strata` shared) or the outbreak's times
        $e^{\delta}$, the $\delta$ (`obs_phi_effect`) pyrenew's
        `HierarchicalNormalPrior` with sd `obs_phi_sd`.
        """
        p = Parameters(grid)
        n_s = int(design["n_places"]) * int(design["n_ages"])
        sqrt_phi = p("sqrt_phi")
        if design["obs_strata"] == "shared":
            phi = np.full(n_s, sqrt_phi)
        else:
            effects = HierarchicalNormalPrior(
                "obs_phi_effect", grid_variable(grid, "obs_phi_sd")
            )
            phi = sqrt_phi * np.exp(p.sample(effects, n_groups=n_s))
        p.record("obs_sqrt_phi", phi)
        reports = cls(
            name, phi, onsets, delay_family(design), values, max_delay
        )
        reports.values = {"sqrt_phi": sqrt_phi, "obs_sqrt_phi": phi.tolist()}
        return reports


OBSERVATION: Registry[ObservedReports] = Registry(
    "observation",
    {
        "negbin1d": NegBin1Reports.from_grid,
        "poisson": PoissonReports.from_grid,
    },
)
"""The observed reports of each level of the grid's `observation` factor."""
