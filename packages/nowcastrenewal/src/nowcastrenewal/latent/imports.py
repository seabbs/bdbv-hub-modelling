# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Infections imported into each stratum from outside the population.

Imports are added to a day's infections after depletion, so they seed or
reseed a stratum whatever its force of infection.

Each level of the grid's `imports` factor is a component of its own,
registered in `IMPORTS`, on a shared base (`Imports`) that holds what
every level has: a late stratum's unit over its late days, and a trickle
into every other stratum with cases. Each level adds its own imports:

- `none` (`NoImports`): nothing more;
- `constant` (`ConstantImports`): a daily rate times the unit;
- `pulses` (`PulseImports`): pulses that arrive along the generation
  time.

Each class extends pyrenew's `RandomVariable` and samples its own
parameters from grid.yaml as pyrenew `DistributionalVariable`s
(`from_grid`, through `components.parameters.Parameters`): the shared
`late_at` and `trickle`, and its level's `import_rate`, or `import_at`
and `import_size`. How many pulses there are and the late days are
design-time draws (`draws.draw_structure`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from pyrenew.metaclass import RandomVariable

from ..components.parameters import Parameters
from ..components.registry import Registry

__all__ = [
    "IMPORTS",
    "KINDS",
    "ConstantImports",
    "Imports",
    "NoImports",
    "PulseImports",
]


class Imports(RandomVariable):
    """Each stratum's imported infections on each day.

    A late stratum is imported its unit over `late_days` days from a
    share `late_at` of the way through, and nothing else. Every other
    stratum with a positive unit is imported a constant `trickle` a day,
    plus its level's own imports (`level_imports`).

    Parameters
    ----------
    name : str
        Name of the component.
    late : array_like of bool, optional
        Strata seeded late. `None` is none.
    late_at : float
        The share of the way through at which late strata are seeded.
    late_days : int
        The days over which they are seeded.
    trickle : float
        A constant daily import into every stratum with cases that is not
        late.
    horizon : int, optional
        Days the shares of the way through refer to, the series' length;
        the sampled `n` if None. Days past it pad the arrays to a shared
        shape.
    """

    def __init__(
        self,
        name: str,
        late: ArrayLike | None = None,
        late_at: float = 0.0,
        late_days: int = 1,
        trickle: float = 0.0,
        horizon: int | None = None,
    ) -> None:
        super().__init__(name=name)
        self.late = None if late is None else np.asarray(late, dtype=bool)
        self.late_at = late_at
        self.late_days = int(late_days)
        self.trickle = trickle
        self.horizon = horizon

    @staticmethod
    def _shared(
        p: Parameters,
        values: Mapping[str, Any],
        late: ArrayLike | None,
        horizon: int | None,
    ) -> dict[str, Any]:
        """Sample the settings every level has, as constructor arguments."""
        return {
            "late": late,
            "late_at": p("late_at"),
            "late_days": int(values.get("late_days") or 1),
            "trickle": p("trickle"),
            "horizon": horizon,
        }

    def level_imports(
        self, n: int, h: int, unit: np.ndarray, on: np.ndarray
    ) -> np.ndarray:
        """Return the level's own imports, days by strata.

        Parameters
        ----------
        n : int
            Days.
        h : int
            Days the shares of the way through refer to.
        unit : numpy.ndarray
            Each stratum's unit.
        on : numpy.ndarray
            The strata that take imports: with cases, and not late.

        Returns
        -------
        numpy.ndarray
            `(n, strata)`; zeros here, as a level with none.
        """
        return np.zeros((n, unit.shape[0]))

    def sample(self, n: int, unit: ArrayLike, **kwargs: object) -> Array:
        """Return the imports.

        Parameters
        ----------
        n : int
            Days.
        unit : array_like
            Each stratum's unit (its seed or level), 0 for strata without
            cases.
        **kwargs
            Ignored, for the PyRenew interface.

        Returns
        -------
        Array
            Days by strata.
        """
        unit = np.asarray(unit, dtype=float)
        k = unit.shape[0]
        out = np.zeros((n, k))
        late = np.zeros(k, dtype=bool) if self.late is None else self.late
        h = n if self.horizon is None else self.horizon
        if late.any():
            first = max(1, int(np.round(self.late_at * h)))
            last = min(h, first + self.late_days - 1)
            days = np.arange(first, last + 1) - 1
            out[np.ix_(days, np.flatnonzero(late))] = unit[late] / len(days)
        on = ~late & (unit > 0)
        out += self.level_imports(n, h, unit, on)
        out[:, on] += self.trickle
        return jnp.asarray(out)


class NoImports(Imports):
    """No imports beyond the late strata's and the trickle."""

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        spread: ArrayLike,  # noqa: ARG003 - no pulses
        late: ArrayLike | None = None,
        horizon: int | None = None,
    ) -> NoImports:
        """Build it, sampling the shared `late_at` and `trickle`."""
        return cls(name, **cls._shared(Parameters(grid), values, late, horizon))


class ConstantImports(Imports):
    """A constant daily import, `rate` times each stratum's unit.

    Parameters
    ----------
    name, late, late_at, late_days, trickle, horizon
        As `Imports`.
    rate : float
        The daily import as a share of the unit.
    """

    def __init__(self, name: str, rate: float = 0.0, **shared: Any) -> None:
        super().__init__(name, **shared)
        self.rate = rate

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        spread: ArrayLike,  # noqa: ARG003 - no pulses
        late: ArrayLike | None = None,
        horizon: int | None = None,
    ) -> ConstantImports:
        """Build it, sampling the daily rate (`import_rate`)."""
        p = Parameters(grid)
        rate = p("import_rate")
        return cls(name, rate, **cls._shared(p, values, late, horizon))

    def level_imports(
        self, n: int, h: int, unit: np.ndarray, on: np.ndarray
    ) -> np.ndarray:
        """Return `rate` times each stratum's unit on every day."""
        out = np.zeros((n, unit.shape[0]))
        out[:, on] = self.rate * unit[on]
        return out


class PulseImports(Imports):
    """Pulses of imports, each arriving along the generation time.

    A pulse of `pulse_size` times the unit at a share `pulse_at` of the
    way through arrives over the days from its own along the
    generation-time pmf (`spread`), as one generation of infections from
    outside would, so it does not enter the renewal as a one-day spike.

    Parameters
    ----------
    name, late, late_at, late_days, trickle, horizon
        As `Imports`.
    pulse_at : sequence of float
        The shares of the way through (each rounded to a day, at least
        day 1; pulses on the same day count once).
    pulse_size : float
        Each pulse as a multiple of the unit.
    spread : array_like
        The share of a pulse that arrives on its day and each day after:
        the generation-time pmf. A pulse past the last day is cut there.

    Raises
    ------
    ValueError
        If `spread` is empty.
    """

    def __init__(
        self,
        name: str,
        pulse_at: Sequence[float] | ArrayLike = (),
        pulse_size: float = 0.0,
        spread: Sequence[float] | ArrayLike = (),
        **shared: Any,
    ) -> None:
        spread = np.atleast_1d(np.asarray(spread, dtype=float))
        if not spread.size:
            raise ValueError("pulses need a spread (the generation time)")
        super().__init__(name, **shared)
        self.pulse_at = np.atleast_1d(np.asarray(pulse_at, dtype=float))
        self.pulse_size = pulse_size
        self.spread = spread

    @classmethod
    def from_grid(
        cls,
        name: str,
        values: Mapping[str, Any],
        *,
        grid: Mapping[str, Any],
        spread: ArrayLike,
        late: ArrayLike | None = None,
        horizon: int | None = None,
    ) -> PulseImports:
        """Build it, sampling each pulse's place and their size.

        As many pulses as the drawn `import_pulses`, each at a sampled
        `import_at`, sorted, and all of `import_size`.
        """
        p = Parameters(grid)
        n = int(values.get("import_pulses") or 0)
        raw = p("import_at", n, site="import_at_raw")
        pulse_at = p.record("import_at", np.sort(raw))
        pulse_size = p("import_size")
        return cls(
            name,
            pulse_at,
            pulse_size,
            spread,
            **cls._shared(p, values, late, horizon),
        )

    def level_imports(
        self, n: int, h: int, unit: np.ndarray, on: np.ndarray
    ) -> np.ndarray:
        """Return the pulses as they arrive, by stratum."""
        out = np.zeros((n, unit.shape[0]))
        at = np.maximum(1, np.round(self.pulse_at * h)).astype(int)
        arrive = np.zeros(n + len(self.spread))
        for day in np.unique(at) - 1:
            arrive[day : day + len(self.spread)] += self.spread
        out[:, on] += arrive[:n, None] * self.pulse_size * unit[on]
        return out


IMPORTS: Registry[Imports] = Registry(
    "imports",
    {
        "none": NoImports.from_grid,
        "constant": ConstantImports.from_grid,
        "pulses": PulseImports.from_grid,
    },
)
"""The imports of each level of the grid's `imports` factor."""

KINDS = IMPORTS.levels
"""The import levels, `IMPORTS.levels`."""
