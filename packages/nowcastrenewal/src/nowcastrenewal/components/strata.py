# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""A setting's value for each stratum: shared, pooled or independent.

A stratum setting (each stratum's ascertainment, its share of reports
withdrawn, ...) relates its strata as the grid's `observation_strata`
or `reporting_strata` factor draws, and each level is a pyrenew
`RandomVariable` of its own:

- `shared` (`SharedValue`): one value $v$ for every stratum;
- `pooled` (`PooledValues`): a shared value $v$ moved by each stratum's
  deviation $\delta_g$ on the setting's link scale,
  $v_g = g^{-1}(g(v) + \delta_g)$, with $\delta_g$ from pyrenew's
  `HierarchicalNormalPrior` with sd $\tau$ (the grid's `pool_tau`);
- `independent` (`IndependentValues`): each stratum its own draw.

The link $g$ (`grid_link`) keeps a pooled value within its setting's
support: the logit for a probability, the logit of the rescaled support
for any other beta, the log otherwise (so $v_g = v e^{\delta_g}$).

The values are grid settings (`components.parameters.grid_variable`),
sampled as sites named from the component's name `name`:
`{name}_shared`, `{name}_tau`, `{name}_dev` and `{name}_strata`, and
each stratum's value is recorded as `name`. `OBSERVATION_STRATA` and
`REPORTING_STRATA` build the level a design draws.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
from jax import Array
from numpyro import handlers
from pyrenew.deterministic import DeterministicVariable
from pyrenew.latent import HierarchicalNormalPrior
from pyrenew.metaclass import RandomVariable

from .parameters import grid_variable
from .registry import Registry

__all__ = [
    "OBSERVATION_STRATA",
    "REPORTING_STRATA",
    "IndependentValues",
    "PooledValues",
    "SharedValue",
    "StratumValues",
    "grid_link",
]


def grid_link(
    spec: Mapping[str, Any], probability: bool = False
) -> dist.transforms.Transform:
    """Return a setting's inverse link, from the real line to its support.

    `SigmoidTransform` for a probability; for any other beta on
    `lower` to `upper`, a sigmoid scaled onto that support; else
    `ExpTransform`. Its `inv` is the link.
    """
    if probability:
        return dist.transforms.SigmoidTransform()
    if spec["dist"] == "beta":
        lo, hi = float(spec["lower"]), float(spec["upper"])
        return dist.transforms.ComposeTransform(
            [
                dist.transforms.SigmoidTransform(),
                dist.transforms.AffineTransform(lo, hi - lo),
            ]
        )
    return dist.transforms.ExpTransform()


class StratumValues(RandomVariable):
    """A setting's value for each of `n` strata, recorded as `name`.

    Parameters
    ----------
    name : str
        The setting's name in the simulation's values, which names the
        sites.
    n : int
        Strata.
    """

    def __init__(self, name: str, n: int) -> None:
        super().__init__(name=name)
        self.n = int(n)

    def _record(self, x: Array) -> Array:
        x = jnp.broadcast_to(jnp.asarray(x, dtype=float), (self.n,))
        numpyro.deterministic(self.name, x)
        return x


class SharedValue(StratumValues):
    """One value for every stratum.

    Parameters
    ----------
    name, n
        As `StratumValues`.
    value_rv : RandomVariable
        The value, a site `{name}_shared`.
    """

    def __init__(self, name: str, n: int, value_rv: RandomVariable) -> None:
        super().__init__(name, n)
        self.value_rv = value_rv

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],
        setting: str,
        n: int,
        probability: bool = False,  # noqa: ARG003 - no link
    ) -> SharedValue:
        """Build it from the grid setting `setting`."""
        return cls(name, n, grid_variable(grid, setting, f"{name}_shared"))

    def sample(self, **kwargs: object) -> Array:
        """Return the value for each stratum, shape `(n,)`."""
        return self._record(self.value_rv())


class PooledValues(StratumValues):
    r"""A shared value moved by each stratum's deviation on a link scale.

    $v_g = g^{-1}(g(v) + \delta_g)$, $\delta_g$ pyrenew's
    `HierarchicalNormalPrior` with sd $\tau$, recorded as `{name}_dev`.

    Parameters
    ----------
    name, n
        As `StratumValues`.
    value_rv : RandomVariable
        The shared value $v$, a site `{name}_shared`.
    tau_rv : RandomVariable
        The deviations' sd $\tau$, a site `{name}_tau`.
    link : numpyro.distributions.transforms.Transform
        The inverse link $g^{-1}$ (`grid_link`).
    """

    def __init__(
        self,
        name: str,
        n: int,
        value_rv: RandomVariable,
        tau_rv: RandomVariable,
        link: dist.transforms.Transform,
    ) -> None:
        super().__init__(name, n)
        self.value_rv = value_rv
        self.tau_rv = tau_rv
        self.link = link

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],
        setting: str,
        n: int,
        probability: bool = False,
    ) -> PooledValues:
        """Build it from the grid setting `setting` and `pool_tau`."""
        return cls(
            name,
            n,
            grid_variable(grid, setting, f"{name}_shared"),
            grid_variable(grid, "pool_tau", f"{name}_tau"),
            grid_link(grid["distributions"][setting], probability),
        )

    def sample(self, **kwargs: object) -> Array:
        """Return each stratum's value, shape `(n,)`."""
        shared = jnp.asarray(self.value_rv())
        tau = jnp.asarray(self.tau_rv())
        prior = HierarchicalNormalPrior(
            f"{self.name}_dev", DeterministicVariable(f"{self.name}_sd", tau)
        )
        # The prior's standard normal innovations are inner sites.
        with handlers.scope(prefix="_", divider="/"):
            dev = prior.sample(n_groups=self.n)
        numpyro.deterministic(f"{self.name}_dev", dev)
        return self._record(self.link(self.link.inv(shared) + dev))


class IndependentValues(StratumValues):
    """Each stratum's own draw of the setting.

    Parameters
    ----------
    name, n
        As `StratumValues`.
    values_rv : RandomVariable
        The `n` draws, a site `{name}_strata`.
    """

    def __init__(self, name: str, n: int, values_rv: RandomVariable) -> None:
        super().__init__(name, n)
        self.values_rv = values_rv

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],
        setting: str,
        n: int,
        probability: bool = False,  # noqa: ARG003 - no link
    ) -> IndependentValues:
        """Build it from the grid setting `setting`, drawn `n` times."""
        return cls(name, n, grid_variable(grid, setting, f"{name}_strata", n))

    def sample(self, **kwargs: object) -> Array:
        """Return each stratum's value, shape `(n,)`."""
        return self._record(self.values_rv())


_LEVELS = {
    "shared": SharedValue.from_grid,
    "pooled": PooledValues.from_grid,
    "independent": IndependentValues.from_grid,
}

OBSERVATION_STRATA: Registry[StratumValues] = Registry(
    "observation_strata", _LEVELS
)
"""The stratum values of each level of the grid's `observation_strata`."""

REPORTING_STRATA: Registry[StratumValues] = Registry(
    "reporting_strata", _LEVELS
)
"""The stratum values of each level of the grid's `reporting_strata`."""
