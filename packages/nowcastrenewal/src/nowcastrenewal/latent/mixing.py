# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The simulator's kernel between strata and its share over time.

A `Mixing` builds the kernel $K$ between strata (rows receive, each age
mixing with the same age elsewhere, normalised per receiver) and the
share $\varepsilon_t$ of each day. The mixing matrix is the shared
`components.mixing.mixing_matrix` with `outflow="received"`: each
stratum's force is $(1 - \varepsilon_t) F_p + \varepsilon_t \sum_q K_{pq}
F_q$.

Each level of the grid's `mixing` factor is a component of its own,
registered in `MIXING`:

- `none` (`NoMixing`): no transmission between places;
- `symmetric` (`SymmetricMixing`): every place with every other;
- `asymmetric` (`AsymmetricMixing`): only from places earlier in an
  order;
- `distance` (`DistanceMixing`): decaying with distance;
- `time_varying` (`TimeVaryingMixing`): the distance kernel switching on
  or off over time.

Each class extends pyrenew's `RandomVariable` and samples its own
parameters from grid.yaml's distributions as pyrenew
`DistributionalVariable`s (`from_grid`, through
`components.parameters.Parameters`): the share that moves
(`mixing_eps`), and for the distance kernels each place's coordinates
(`mixing_x`, `mixing_y`) and the kernel's range (`mixing_range`), and
the switch's place (`mixing_switch_at`). The order of places and the
switch's direction and days are design-time draws (`draws.draw_structure`).
The simulator builds the level a design draws with
`MIXING.build(level, name, values, grid=..., quiet=..., horizon=...)`.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from pyrenew.metaclass import RandomVariable

from ..components.mixing import distance_kernel, normalise_kernel
from ..components.parameters import Parameters
from ..components.registry import Registry
from .rt import vector

__all__ = [
    "KINDS",
    "MIXING",
    "AsymmetricMixing",
    "DistanceMixing",
    "Mixing",
    "NoMixing",
    "SymmetricMixing",
    "TimeVaryingMixing",
]


def _distance_parameters(
    grid: Mapping[str, Any], values: Mapping[str, Any]
) -> tuple[float, np.ndarray, float]:
    """Sample a distance kernel's share, coordinates and range.

    Each place's `mixing_x` and `mixing_y` (one place for each entry of
    the drawn `mixing_order`), on the grid's `mixing_xy`.
    """
    p = Parameters(grid)
    n_p = len(vector(values.get("mixing_order")))
    share = p("mixing_eps")
    x = p("mixing_xy", n_p, site="mixing_x")
    y = p("mixing_xy", n_p, site="mixing_y")
    return share, np.stack([x, y], axis=1), p("mixing_range")


class Mixing(RandomVariable):
    r"""The kernel between strata and its share on each day.

    Places without cases (`quiet`) neither give nor take infections, and
    each place's kernel row is normalised to sum to 1 where it has any
    weight. A subclass gives the weights between places
    (`place_weights`) and, if they change, the shares (`shares`).

    Parameters
    ----------
    name : str
        Name of the component.
    share : float
        $\varepsilon$, the share of transmission that moves.
    quiet : sequence of int
        Places (0-based) without cases.
    horizon : int, optional
        Days the shares' timing refers to, the series' length; the
        sampled `n` if None. Days past it pad the arrays to a shared
        shape.
    """

    def __init__(
        self,
        name: str,
        share: float = 0.0,
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> None:
        super().__init__(name=name)
        self.share = share
        self.quiet = [int(q) for q in quiet]
        self.horizon = horizon

    @abstractmethod
    def place_weights(self, n_places: int) -> np.ndarray:
        """Return the unnormalised weights between places, rows receive.

        Parameters
        ----------
        n_places : int
            Places, at least 2.

        Returns
        -------
        numpy.ndarray
            `(n_places, n_places)`.
        """

    def place_kernel(self, n_places: int) -> np.ndarray:
        """Return the kernel between places, rows receive.

        Parameters
        ----------
        n_places : int
            Places.

        Returns
        -------
        numpy.ndarray
            `(n_places, n_places)`, each row with weight summing to 1.
        """
        if n_places < 2:
            return np.zeros((n_places, n_places))
        kernel = self.place_weights(n_places)
        quiet = [q for q in self.quiet if q < n_places]
        kernel[quiet, :] = 0
        kernel[:, quiet] = 0
        return normalise_kernel(kernel, "receiver")

    def shares(self, n: int) -> np.ndarray:
        r"""Return $\varepsilon_t$ on each of `n` days: `share` on each.

        Parameters
        ----------
        n : int
            Days.

        Returns
        -------
        numpy.ndarray
            Shape `(n,)`.
        """
        return np.full(n, float(self.share))

    def sample(
        self, n: int, place: ArrayLike, age: ArrayLike, **kwargs: object
    ) -> tuple[Array, Array]:
        r"""Return the kernel between strata and the share of each day.

        Parameters
        ----------
        n : int
            Days.
        place : array_like
            Each stratum's place index (0-based).
        age : array_like
            Each stratum's age group.
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        tuple of Array
            $K$, strata by strata (rows receive), and $\varepsilon$,
            shape `(n,)`.
        """
        idx = np.asarray(place, dtype=int)
        ages = np.asarray(age)
        kernel = self.place_kernel(int(idx.max()) + 1)
        K = kernel[np.ix_(idx, idx)] * (ages[:, None] == ages[None, :])
        return jnp.asarray(K), jnp.asarray(self.shares(n))


class NoMixing(Mixing):
    """No transmission between places: a zero kernel and zero shares."""

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],  # noqa: ARG003 - it samples none
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> NoMixing:
        """Build it; it has no parameters."""
        return cls(name, quiet=quiet, horizon=horizon)

    def place_weights(self, n_places: int) -> np.ndarray:
        """Return zero weights."""
        return np.zeros((n_places, n_places))

    def place_kernel(self, n_places: int) -> np.ndarray:
        """Return a zero kernel."""
        return np.zeros((n_places, n_places))

    def shares(self, n: int) -> np.ndarray:
        """Return zero shares."""
        return np.zeros(n)


class SymmetricMixing(Mixing):
    """Every place mixing with every other, at a constant share."""

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],  # noqa: ARG003 - it reads none
        *,
        grid: Mapping[str, Any],
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> SymmetricMixing:
        """Build it, sampling the share that moves (`mixing_eps`)."""
        share = Parameters(grid)("mixing_eps")
        return cls(name, share, quiet=quiet, horizon=horizon)

    def place_weights(self, n_places: int) -> np.ndarray:
        """Return a weight of 1 between every two places."""
        return 1 - np.eye(n_places)


class AsymmetricMixing(Mixing):
    """Each place taking only from the places before it in an order.

    Parameters
    ----------
    name, share, quiet, horizon
        As `Mixing`.
    order : sequence of int
        Place indices (0-based) in the order infection moves. Indices
        past the number of places are ignored.
    """

    def __init__(
        self,
        name: str,
        share: float = 0.0,
        order: Sequence[int] = (),
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> None:
        super().__init__(name, share, quiet, horizon)
        self.order = list(order)

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> AsymmetricMixing:
        """Build it: the share sampled, the order (1-based) drawn."""
        order = [int(i) - 1 for i in vector(values.get("mixing_order"))]
        share = Parameters(grid)("mixing_eps")
        return cls(name, share, order, quiet, horizon)

    def place_weights(self, n_places: int) -> np.ndarray:
        """Return a weight of 1 from each earlier place in the order."""
        order = [i for i in self.order if i < n_places]
        at = np.array([order.index(i) for i in range(n_places)])
        return (at[:, None] > at[None, :]).astype(float)


class DistanceMixing(Mixing):
    r"""Mixing decaying with distance, $e^{-d / \text{range}}$.

    Parameters
    ----------
    name, share, quiet, horizon
        As `Mixing`.
    xy : array_like, optional
        Each place's coordinates, `(n_places, 2)` or longer.
    distance_range : float, optional
        The kernel's decay length.
    """

    def __init__(
        self,
        name: str,
        share: float = 0.0,
        xy: ArrayLike | None = None,
        distance_range: float | None = None,
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> None:
        super().__init__(name, share, quiet, horizon)
        self.xy = None if xy is None else np.asarray(xy, dtype=float)
        self.distance_range = distance_range

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> DistanceMixing:
        """Build it, sampling the share, coordinates and range."""
        share, xy, distance_range = _distance_parameters(grid, values)
        return cls(name, share, xy, distance_range, quiet, horizon)

    def place_weights(self, n_places: int) -> np.ndarray:
        """Return weights decaying with distance, normalised per receiver.

        Raises
        ------
        ValueError
            If the coordinates or the range are missing.
        """
        if self.xy is None or self.distance_range is None:
            raise ValueError(f"{type(self).__name__} needs xy and a range")
        xy = self.xy[:n_places]
        dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        return distance_kernel(dist, self.distance_range, "receiver")


class TimeVaryingMixing(DistanceMixing):
    """The distance kernel, its share switching on or off over time.

    The share ramps linearly from 0 to `share` (`"on"`) or from `share`
    to 0 (`"off"`) over `switch_days`, from day `round(switch_at * h)`
    with `h` the horizon.

    Parameters
    ----------
    name, share, xy, distance_range, quiet, horizon
        As `DistanceMixing`; `share` is the share at full strength.
    switch : str
        `"on"` or `"off"`.
    switch_at : float
        The share of the way through at which the switch starts (rounded
        to a day).
    switch_days : float
        The days the switch takes.
    """

    def __init__(
        self,
        name: str,
        share: float = 0.0,
        xy: ArrayLike | None = None,
        distance_range: float | None = None,
        quiet: Sequence[int] = (),
        horizon: int | None = None,
        switch: str = "on",
        switch_at: float = 0.0,
        switch_days: float = 1.0,
    ) -> None:
        super().__init__(name, share, xy, distance_range, quiet, horizon)
        self.switch = switch
        self.switch_at = switch_at
        self.switch_days = switch_days

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        quiet: Sequence[int] = (),
        horizon: int | None = None,
    ) -> TimeVaryingMixing:
        """Build it, sampling the distance kernel's and the switch's place.

        The switch's direction and days are design-time draws.
        """
        share, xy, distance_range = _distance_parameters(grid, values)
        return cls(
            name,
            share,
            xy,
            distance_range,
            quiet,
            horizon,
            switch=str(values.get("mixing_switch") or "on"),
            switch_at=Parameters(grid)("mixing_switch_at"),
            switch_days=float(values.get("mixing_switch_days") or 1.0),
        )

    def shares(self, n: int) -> np.ndarray:
        r"""Return $\varepsilon_t$ on each of `n` days, through the switch.

        Parameters
        ----------
        n : int
            Days.

        Returns
        -------
        numpy.ndarray
            Shape `(n,)`.
        """
        h = n if self.horizon is None else self.horizon
        start = int(np.round(self.switch_at * h))
        ramp = np.clip((np.arange(1, n + 1) - start) / self.switch_days, 0, 1)
        return self.share * (ramp if self.switch == "on" else 1 - ramp)


MIXING: Registry[Mixing] = Registry(
    "mixing",
    {
        "none": NoMixing.from_grid,
        "symmetric": SymmetricMixing.from_grid,
        "asymmetric": AsymmetricMixing.from_grid,
        "distance": DistanceMixing.from_grid,
        "time_varying": TimeVaryingMixing.from_grid,
    },
)
"""The mixing component of each level of the grid's `mixing` factor."""

KINDS = MIXING.levels
"""The mixing levels, `MIXING.levels`."""
