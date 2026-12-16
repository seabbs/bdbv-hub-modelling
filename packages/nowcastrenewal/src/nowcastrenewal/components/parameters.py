# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The simulator's continuous parameters, as pyrenew random variables.

grid.yaml's `distributions` name each continuous setting's sampling
distribution. `grid_distribution` turns one into the numpyro
distribution that samples it as `nowcastfoundation.simulator.draws.
draw_setting` does with numpy:

- `lognormal` (median $m$, sdlog $s$): $\text{LogNormal}(\log m, s)$;
- `normal` (mean, sd) and `halfnormal` (scale);
- `gamma` (mean $\mu$, sd $\sigma$): $\text{Gamma}(\mu^2 / \sigma^2,
  \mu / \sigma^2)$, shape and rate;
- `beta` ($a$, $b$ on its support `lower` to `upper`): a $\text{Beta}(a,
  b)$ scaled onto the support;
- `uniform` (lower, upper).

`grid_variable` wraps one in pyrenew's `DistributionalVariable`, so a
simulator component holds its parameters as pyrenew random variables, as
pyrenew's own components hold their priors. `Parameters` samples a
setting, or a component built from settings (`Parameters.sample`), for
a component's builder, which runs inside the numpyro model, so every
continuous parameter is a named site of the model. The components
themselves are elsewhere: stratum values (`components.strata`), the
smooth patterns' knots (`components.temporal.SmoothKnots`).

Every parameter's site, and every value derived from them that the
settings record (`Parameters.record`), is named `param/<name>`
(`PARAM`), so a simulation's parameters are the trace's sites under it
(`parameters_of`). A component's own innovations (the standard normal
draws inside a pooled value or an AR(1)) are under `param/_/` (`INNER`),
which the settings leave out: they record the values built from them.

The fitted models do not import this module, so it is in none of their
fit keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from pyrenew.metaclass import RandomVariable
from pyrenew.randomvariable import DistributionalVariable
from pyrenew.randomvariable.distributionalvariable import (
    StaticDistributionalVariable,
)

__all__ = [
    "INNER",
    "PARAM",
    "Parameters",
    "fixed",
    "grid_distribution",
    "grid_variable",
    "parameters_of",
]

PARAM = "param"
"""The scope of every parameter site: `param/<name>`."""

INNER = f"{PARAM}/_"
"""The scope of the innovations inside pyrenew's priors: `param/_/<name>`."""


def grid_distribution(spec: Mapping[str, Any]) -> dist.Distribution:
    """Return the numpyro distribution of a grid `distributions` entry.

    Parameters
    ----------
    spec : Mapping
        The entry: `dist` and its parameters.

    Returns
    -------
    numpyro.distributions.Distribution
        The distribution, on the same scale as `draw_setting`'s draws.

    Raises
    ------
    ValueError
        If the family is unknown.
    """
    match spec["dist"]:
        case "lognormal":
            return dist.LogNormal(np.log(spec["median"]), spec["sdlog"])
        case "normal":
            return dist.Normal(spec["mean"], spec["sd"])
        case "halfnormal":
            return dist.HalfNormal(spec["scale"])
        case "gamma":
            mean, sd = float(spec["mean"]), float(spec["sd"])
            return dist.Gamma((mean / sd) ** 2, mean / sd**2)
        case "beta":
            lo, hi = float(spec["lower"]), float(spec["upper"])
            return dist.TransformedDistribution(
                dist.Beta(spec["a"], spec["b"]),
                dist.transforms.AffineTransform(lo, hi - lo),
            )
        case "uniform":
            return dist.Uniform(spec["lower"], spec["upper"])
        case other:
            raise ValueError(f"unknown distribution {other}")


def grid_variable(
    grid: Mapping[str, Any],
    name: str,
    site: str | None = None,
    n: int | None = None,
) -> StaticDistributionalVariable:
    """Return a grid setting as a pyrenew `DistributionalVariable`.

    Parameters
    ----------
    grid : Mapping
        The grid (grid.yaml).
    name : str
        The setting's name in the grid's `distributions`.
    site : str, optional
        The numpyro site's name; `name` if None. A setting drawn for
        several purposes (a pattern's `period` for each process, say) has
        a site for each.
    n : int, optional
        Draw a vector of `n` independent values; one value if None.

    Returns
    -------
    StaticDistributionalVariable
        The random variable.

    Raises
    ------
    KeyError
        If the grid has no such setting.
    """
    spec = grid["distributions"].get(name)
    if spec is None:
        raise KeyError(f"no sampling distribution for {name}")
    d = grid_distribution(spec)
    if n is not None:
        d = d.expand([int(n)])
    rv = DistributionalVariable(name if site is None else site, d)
    assert isinstance(rv, StaticDistributionalVariable)
    return rv


def parameters_of(trace: Mapping[str, Any]) -> dict[str, Any]:
    """Return a traced simulation's parameters, by name.

    Parameters
    ----------
    trace : Mapping
        A numpyro trace of the simulator.

    Returns
    -------
    dict
        Each site under `PARAM` (sampled or recorded), its name without
        the scope, as a float or a list.
    """
    head, inner = f"{PARAM}/", f"{INNER}/"
    out: dict[str, Any] = {}
    for name, site in trace.items():
        if site["type"] not in ("sample", "deterministic"):
            continue
        if not name.startswith(head) or name.startswith(inner):
            continue
        x = np.asarray(site["value"])
        out[name[len(head) :]] = float(x) if x.ndim == 0 else x.tolist()
    return out


def fixed(values: Mapping[str, Any]) -> handlers.substitute:
    """Return a handler that fixes parameter sites to given values.

    Each key names a sampled site without its scope (`mixing_eps` for
    `param/mixing_eps`); recorded values derived from sites (a stratum
    setting's `ascertainment`, say) are not sites and cannot be fixed:
    fix the sites they are built from (`ascertainment_shared`, ...).
    Values that are not numbers are left out.

    Parameters
    ----------
    values : Mapping
        Site values by name.

    Returns
    -------
    numpyro.handlers.substitute
        The handler, to wrap a model or a part's builder.
    """
    data: dict[str, Any] = {}
    for k, v in values.items():
        try:
            data[f"{PARAM}/{k}"] = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            continue
    return handlers.substitute(data=data)


class Parameters:
    """Sample a component's parameters as named sites.

    Each call builds the setting's `grid_variable` and samples it, so
    a component's builder, run inside the numpyro model, gets concrete
    values whose sites the trace records, under `PARAM`.

    Parameters
    ----------
    grid : Mapping
        The grid.
    """

    def __init__(self, grid: Mapping[str, Any]) -> None:
        self.grid = grid

    def record(self, name: str, value: Any) -> Any:
        """Record a value derived from the parameters, as `param/<name>`.

        A ragged value (lists of different lengths, as strata's own
        steps) is not a site and is left unrecorded.

        Returns
        -------
        object
            `value`, unchanged.
        """
        try:
            x = jnp.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return value
        with handlers.scope(prefix=PARAM, divider="/"):
            numpyro.deterministic(name, x)
        return value

    def sample(self, rv: RandomVariable, **kwargs: Any) -> np.ndarray:
        """Sample a random variable's sites under `PARAM`.

        For a component built from grid settings, such as a stratum
        setting's `components.strata.StratumValues`, the smooth knots
        `components.temporal.SmoothKnots` or pyrenew's
        `HierarchicalNormalPrior` with a `grid_variable` sd.

        Parameters
        ----------
        rv : RandomVariable
            The random variable.
        **kwargs
            Its `sample` arguments.

        Returns
        -------
        numpy.ndarray
            Its value, as floats.
        """
        with handlers.scope(prefix=PARAM, divider="/"):
            x = rv(**kwargs)
        return np.asarray(x, dtype=float)

    def __call__(
        self, name: str, n: int | None = None, site: str | None = None
    ) -> Any:
        """Sample a setting.

        Parameters
        ----------
        name : str
            The setting's name in the grid's `distributions`.
        n : int, optional
            Values to draw, as a vector; one, as a float, if None.
        site : str, optional
            The site's name; `name` if None.

        Returns
        -------
        float or numpy.ndarray
            The sampled value, or `n` of them (an empty vector for 0).
        """
        if n is not None and int(n) == 0:
            return np.zeros(0)
        with handlers.scope(prefix=PARAM, divider="/"):
            x = grid_variable(self.grid, name, site, n)()
        if n is None:
            return float(jnp.asarray(x))
        return np.asarray(x, dtype=float)
