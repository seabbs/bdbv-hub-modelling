# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The parts of a simulated outbreak's model, by slot and grid level.

A grid factor (`grid.yaml`'s `factors`) names a slot of the simulated
outbreak, such as `mixing`, and each of its levels one component that
fills it. A `Registry` maps those levels to the components, so the
simulator builds the component a design draws (`Registry.build`) and
the component holds only its own level's logic, with no branching on
the level inside it.

Each level has a builder, a component class's `from_grid` or a
function (as the `bursts` levels), that reads its structure from a
simulation's design-time values and samples its parameters from the
grid's distributions, and the registry holds those builders.
`Registry.build` passes the values and any context shared with the
simulation's other components on to the level's.

The fitted models do not import this module, so it is in none of their
fit keys.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Builder",
    "Fixed",
    "ModelParts",
    "ModelPartsBuilder",
    "Registry",
    "Slot",
]

type Builder[T] = Callable[..., T]
"""A component's `from_grid`: `(name, values, **context)` to the
component."""


@dataclass(frozen=True)
class Registry[T]:
    """The components of one grid factor, by level.

    Attributes
    ----------
    factor : str
        The grid factor, as `grid.yaml` names it.
    builders : Mapping[str, Builder]
        Each level's component constructor, such as
        `NoMixing.from_grid`.
    default : str, optional
        The level of a design that has no such factor; such a design is
        an error if None.
    """

    factor: str
    builders: Mapping[str, Builder[T]]
    default: str | None = None

    @property
    def levels(self) -> tuple[str, ...]:
        """The levels, in the registry's order."""
        return tuple(self.builders)

    def builder(self, level: str) -> Builder[T]:
        """Return a level's component constructor.

        Raises
        ------
        ValueError
            If the level has no component.
        """
        try:
            return self.builders[level]
        except KeyError:
            raise ValueError(
                f"{self.factor} must be one of {self.levels}, not {level!r}"
            ) from None

    def build(
        self,
        level: str,
        name: str,
        values: Mapping[str, Any],
        /,
        **context: Any,
    ) -> T:
        """Build a level's component from a simulation's drawn values.

        Parameters
        ----------
        level : str
            The level the design drew.
        name : str
            The component's name.
        values : Mapping
            The simulation's drawn values.
        **context
            Settings shared with the simulation's other components, passed
            to the level's constructor.

        Returns
        -------
        object
            The component.
        """
        return self.builder(level)(name, values, **context)

    def choose(self, design: Mapping[str, Any]) -> Builder[T]:
        """Return the constructor of the level `design` draws."""
        if self.default is not None:
            return self.builder(str(design.get(self.factor, self.default)))
        return self.builder(str(design[self.factor]))


@dataclass(frozen=True)
class Fixed[T]:
    """A slot filled by one component whatever the design draws.

    For a slot no grid factor chooses, or whose component still reads
    its factor itself.

    Attributes
    ----------
    builder : Builder
        The component's constructor.
    """

    builder: Builder[T]

    def choose(self, design: Mapping[str, Any]) -> Builder[T]:
        """Return the constructor, for any design."""
        return self.builder


type Slot[T] = Registry[T] | Fixed[T]
"""A part of the model: chosen by a grid factor, or fixed."""


@dataclass(frozen=True)
class ModelParts:
    """The parts of a simulated outbreak's model, each a named slot.

    They are not the model: they sample nothing. The model is its steps
    (`latent.simulate.simulate_latent`, `reporting.simulate.
    reporting_model`, `simulation.outbreak.outbreak_model`), as pyrenew's
    `MultiSignalModel.sample` is, and they ask the parts for each
    component by slot (`component`). So a part is replaced by replacing
    its slot (`replace`), with no change to the steps. Build them with
    `ModelPartsBuilder`.

    Attributes
    ----------
    slots : Mapping[str, Slot]
        Each slot's registry or fixed component.
    """

    slots: Mapping[str, Slot[Any]]

    def component(
        self,
        slot: str,
        design: Mapping[str, Any],
        name: str,
        values: Mapping[str, Any],
        /,
        **context: Any,
    ) -> Any:
        """Build a slot's component for a simulation.

        Parameters
        ----------
        slot : str
            The slot.
        design : Mapping
            The simulation's design, which chooses the level of a
            registry's factor.
        name : str
            The component's name, which prefixes its numpyro sites.
        values : Mapping
            The simulation's drawn values.
        **context
            What the step passes on from the simulation's other parts.

        Returns
        -------
        object
            The component, or None for a slot left empty in this design.

        Raises
        ------
        KeyError
            If there is no such slot.
        """
        if slot not in self.slots:
            raise KeyError(f"the model has no {slot!r} slot")
        return self.slots[slot].choose(design)(name, values, **context)

    def require(self, slots: Sequence[str]) -> None:
        """Check every one of `slots` is filled.

        Raises
        ------
        ValueError
            If any is missing.
        """
        missing = [s for s in slots if s not in self.slots]
        if missing:
            raise ValueError(f"the model has no {missing} slots")

    def replace(self, **slots: Slot[Any]) -> ModelParts:
        """Return the parts with some slots replaced or added."""
        return ModelParts({**self.slots, **slots})

    def __or__(self, other: ModelParts) -> ModelParts:
        """Join two sets of parts; a slot in both must be the same."""
        both = set(self.slots) & set(other.slots)
        clash = sorted(s for s in both if self.slots[s] != other.slots[s])
        if clash:
            raise ValueError(f"slots {clash} differ")
        return ModelParts({**self.slots, **other.slots})


class ModelPartsBuilder:
    """Collect a model's parts by slot, as PyRenew's `PyrenewBuilder`.

    `add` fills a slot with a `Registry` (chosen by a grid factor) or a
    `Fixed` component; `build` checks the slots and returns the
    `ModelParts`.
    """

    def __init__(self) -> None:
        self._slots: dict[str, Slot[Any]] = {}

    def add(self, slot: str, part: Slot[Any]) -> ModelPartsBuilder:
        """Fill a slot; returns the builder, to chain.

        Raises
        ------
        ValueError
            If the slot is already filled.
        """
        if slot in self._slots:
            raise ValueError(f"the {slot!r} slot is already filled")
        self._slots[slot] = part
        return self

    def build(self, required: Sequence[str] = ()) -> ModelParts:
        """Return the parts, checking they fill `required`.

        Raises
        ------
        ValueError
            If a required slot is missing.
        """
        parts = ModelParts(dict(self._slots))
        parts.require(required)
        return parts
