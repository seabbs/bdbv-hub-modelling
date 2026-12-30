# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Simulate a batch of outbreaks from the grid config.

Each simulation draws its design and design-time structure with numpy
(`draws`), then runs as one numpyro model built from pyrenew components,
its latent infections to its reported counts
(`nowcastrenewal.simulation.outbreak`), in which every continuous
parameter is a numpyro site. Its settings row records the design, the
structure and every parameter as sampled.
A draw that errors or reports no cases is drawn
again, up to `tries` times, then from a new design, up to `designs`, so the
batch always holds `n` simulations.
Independent strata are single-stratum simulations of their own, with their
own designs, sharing the outbreak's series length, calendar offset and
observation family. Their settings row records each stratum's design
(`stratum_factors`): a factor is the strata's level where they all share
it, else `mixed`, and `stratum_<factor>` lists each stratum's, `;`
separated (`report_weekdays` by `|`, as each is itself `;` separated).

The simulations advance together in passes: each pass runs one draw of
every simulation still without one. Every draw's generator is keyed by
the batch seed and the draw's place (simulation, design, stratum, try), so
a simulation's draws do not depend on the others'.
"""

from __future__ import annotations

import datetime as dt
import gc
import platform
import socket
import sys
import time
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .draws import draw_design, draw_structure, generator, read_grid

__all__ = [
    "COUNTS",
    "LATENT",
    "simulate_batch",
    "stratum_factors",
]

COUNTS = (
    "outbreak",
    "timestep",
    "location",
    "reference_date",
    "report_date",
    "count",
)
"""The counts file's columns: each outbreak's daily release triangle as
increments, outbreak `<seed>-<index>-<draw>`."""

LATENT = (
    "day",
    "infections",
    "onsets",
    "r",
    "reff",
    "date",
    "location",
    "outbreak",
)
"""The latent file's columns: each outbreak's whole path (`location`
`all`), or each independent stratum's."""

MAPS = Path("/proc/self/maps")
"""This process's memory maps, one a line (Linux)."""

MAP_LIMIT = Path("/proc/sys/vm/max_map_count")
"""The most memory maps a process may hold (Linux)."""

START = dt.date(2026, 1, 3)
"""A series' first day with offset 0."""

SHARED_FACTORS = (
    "strata",
    "spread",
    "seeding",
    "mixing",
    "strata_link",
    "observation",
    "regions",
)
"""The design factors an independent outbreak's strata share: its own."""

SHAPE = ("weeks", "n_places", "n_ages")
"""The outbreak's shape, which its independent strata share too."""

MIXED = "mixed"
"""An independent outbreak's factor where its strata's levels differ."""

# Generator tags, so no two kinds of draw share a key.
DESIGN, VALUES, SHARED, STRATUM, LATENT_KEY = range(1, 6)


@dataclass
class _Job:
    id: str
    design: dict[str, Any]
    vals: dict[str, Any]
    key: tuple[int, ...]


@dataclass
class _Outcome:
    error: str | None = None
    vals: dict[str, Any] = field(default_factory=dict)
    counts: pd.DataFrame | None = None
    latent: pd.DataFrame | None = None
    cases: float = 0.0
    design: dict[str, Any] = field(default_factory=dict)


Draw = Generator[_Job, _Outcome, Any]


@dataclass
class _Batch:
    grid: Mapping[str, Any]
    seed: int
    draws: int
    weeks: int | None

    @staticmethod
    def redraw_reason(cases: float) -> str | None:
        return "no cases" if cases <= 0 else None

    def cell(
        self, design: dict[str, Any], keys: tuple[int, ...], sim_id: str
    ) -> Draw:
        """Up to `tries` draws of a design's values; the first kept."""
        n_s = int(design["n_places"]) * int(design["n_ages"])
        if design["strata_link"] == "independent" and n_s > 1:
            return (yield from self.independent(design, keys, sim_id))
        failures: list[dict[str, Any]] = []
        for t in range(1, int(self.grid["tries"]) + 1):
            key = (*keys, VALUES, t)
            v = draw_structure(self.grid, design, generator(self.seed, *key))
            res = yield _Job(sim_id, design, v, key)
            reason = res.error or self.redraw_reason(res.cases)
            if reason is None:
                return res, failures
            failures.append(
                flat(
                    {
                        "outbreak": sim_id,
                        "try": t,
                        "reason": reason,
                        **design,
                        **v,
                    }
                )
            )
        return None, failures

    def independent(
        self, design: dict[str, Any], keys: tuple[int, ...], sim_id: str
    ) -> Draw:
        """Independent strata, each a single-stratum simulation."""
        n_p, n_a = int(design["n_places"]), int(design["n_ages"])
        place_ids = [f"P{i:02d}" for i in range(1, n_p + 1)]
        age_ids = [f"A{i}" for i in range(1, n_a + 1)]
        if n_p > 1 and n_a > 1:
            labels = [f"{p}-{a}" for a in age_ids for p in place_ids]
        elif n_a > 1:
            labels = age_ids
        else:
            labels = place_ids
        shared = draw_structure(
            self.grid, design, generator(self.seed, *keys, SHARED)
        )
        quiet = set(shared["quiet_places"])
        # Age strata have no place, so none is quiet.
        heads = [lab.split("-")[0] for lab in labels]
        place_of = [
            place_ids.index(h) + 1 if h in place_ids else None for h in heads
        ]
        active = [s for s, p in enumerate(place_of) if p not in quiet]
        failures: list[dict[str, Any]] = []
        record = []
        parts, latents, values_of, designs = [], [], [], []
        values: dict[str, Any] = {}
        for s in active:
            run = None
            for attempt in range(1, int(self.grid["tries"]) + 1):
                key = (*keys, STRATUM, s + 1, attempt)
                one = draw_design(
                    self.grid,
                    generator(self.seed, *key),
                    weeks=int(design["weeks"]),
                )
                one.update(
                    offset=shared["offset"],
                    strata="single",
                    n_places=1,
                    n_ages=1,
                    spread="even",
                    seeding="start",
                    mixing="none",
                    strata_link="linked",
                    # One family per outbreak.
                    observation=design["observation"],
                )
                res, f = yield from self.cell(one, key, f"{sim_id}/{labels[s]}")
                failures += f
                if res is not None:
                    run = res
                    break
            if run is None:
                return None, failures
            parts.append(run.counts.assign(location=labels[s]))
            latents.append(run.latent.assign(location=labels[s]))
            record.append(
                {
                    "trajectory": one["trajectory"],
                    "delay_family": one["delay_family"],
                    "observation": _first(run.vals["obs_family"]),
                    "size": run.cases,
                    "max_delay": run.vals["max_delay"],
                }
            )
            values_of.append(run.vals)
            designs.append(one)
            if s == active[0]:
                values = dict(run.vals)
        for k in ("observation", "size"):
            values[f"stratum_{k}"] = ";".join(_text(r[k]) for r in record)
        values["max_delay"] = max(int(r["max_delay"]) for r in record)
        values["stratum_population"] = [
            float(np.sum(x["stratum_population"])) for x in values_of
        ]
        values["stratum_location"] = [labels[s] for s in active]
        values["quiet_places"] = sorted(quiet)
        # The outbreak's regions, not its first stratum's one.
        values["n_regions"] = shared["n_regions"]
        values["place_region"] = shared["place_region"]
        own: dict[str, Any] = {}
        for k in stratum_factors(design):
            levels = [d[k] for d in designs]
            own[k] = levels[0] if len(set(levels)) == 1 else MIXED
            sep = "|" if k == "report_weekdays" else ";"
            values[f"stratum_{k}"] = sep.join(_text(x) for x in levels)
        counts = pd.concat(parts, ignore_index=True)
        out = _Outcome(
            design=own,
            vals=values,
            counts=counts,
            latent=pd.concat(latents, ignore_index=True),
            cases=float(counts["count"].sum()) / self.draws,
        )
        return out, failures

    def simulation(self, i: int) -> Draw:
        """One simulation: designs until one gives an outbreak."""
        sim_id = f"{self.seed}-{i:04d}"
        failures: list[dict[str, Any]] = []
        for d in range(1, int(self.grid["designs"]) + 1):
            key = (i, d)
            design = draw_design(
                self.grid,
                generator(self.seed, *key, DESIGN),
                weeks=self.weeks,
            )
            out, f = yield from self.cell(design, key, sim_id)
            failures += f
            if out is not None:
                return sim_id, design, out, len(f) + 1, d, failures
        raise RuntimeError(
            f"simulation {sim_id}: no design in {self.grid['designs']} gave one"
        )


def stratum_factors(design: Mapping[str, Any]) -> list[str]:
    """Return the design factors each independent stratum draws its own of.

    Every factor of the design but its shape and `SHARED_FACTORS`, with
    `report_weekdays`.
    """
    return [k for k in design if k not in (*SHARED_FACTORS, *SHAPE)]


def _first(x: Any) -> Any:
    return x[0] if isinstance(x, list | tuple) else x


def _text(e: Any) -> str:
    if isinstance(e, np.generic):
        e = e.item()
    if isinstance(e, bool):
        return "TRUE" if e else "FALSE"
    return repr(e) if isinstance(e, float) else str(e)


def flat(x: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten values for a settings row.

    A one-element vector is its element, others are joined by ";". The
    structure's nested draws (a pattern's signs and steps, a weekday
    pattern's parts) are left out: the settings record the values built
    from them.
    """
    out: dict[str, Any] = {}
    for k, e in x.items():
        if isinstance(e, Mapping) or (
            isinstance(e, list | tuple)
            and any(isinstance(i, Mapping) for i in e)
        ):
            continue
        if isinstance(e, list | tuple | np.ndarray):
            items = list(e)
            out[k] = (
                _scalar(items[0])
                if len(items) == 1
                else ";".join(_text(i) for i in items)
            )
        else:
            out[k] = _scalar(e)
    return out


def _scalar(e: Any) -> Any:
    if isinstance(e, np.generic):
        e = e.item()
    if isinstance(e, bool):
        return "TRUE" if e else "FALSE"
    return e


def _strata(design: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the strata in epinowcast's `.group` order: places, then ages."""
    n_p, n_a = int(design["n_places"]), int(design["n_ages"])
    return [
        {"place": f"P{p:02d}", "age": f"A{a}", ".group": (p - 1) * n_a + a}
        for p in range(1, n_p + 1)
        for a in range(1, n_a + 1)
    ]


def _n_days(values: Mapping[str, Any]) -> int:
    """Return the reporting frame's days: series, longest delay, horizon."""
    from nowcastrenewal.simulation.outbreak import frame_days

    return frame_days(int(values["weeks"]), int(values["max_delay"]))


def _free_programs() -> None:
    """Drop JAX's compiled programs once they fill half the memory maps.

    Each simulation compiles programs for its own shapes, and each takes
    memory maps. Linux ends a process that passes `vm.max_map_count` (an
    LLVM "Cannot allocate memory" error). The draws do not change. A host
    without the limit keeps them.
    """
    try:
        limit = int(MAP_LIMIT.read_text())
        with MAPS.open("rb") as lines:
            used = sum(1 for _ in lines)
    except OSError:
        return
    if used > limit // 2:
        import jax

        jax.clear_caches()  # type: ignore[no-untyped-call]
        gc.collect()


def _run_joint(batch: _Batch, jobs: Sequence[_Job]) -> list[_Outcome]:
    """Run one draw of each job through the joint model.

    Each simulation is one numpyro model, its latent infections to its
    reported counts (`nowcastrenewal.simulation.outbreak`), sampled under
    one key. Any error is the simulation's, so it is drawn again.
    """
    from nowcastrenewal.simulation import outbreak

    grid = batch.grid
    out = []
    for j in jobs:
        _free_programs()
        key = int(generator(batch.seed, *j.key, LATENT_KEY).integers(2**31 - 1))
        try:
            latent, counts, added = outbreak.simulate_outbreak(
                key,
                pd.DataFrame(_strata(j.design)),
                j.design,
                j.vals,
                batch.draws,
                kinds=tuple(grid["factors"]["trajectory"]),
                grid=grid,
            )
        except Exception as e:  # any error is the draw's: drawn again
            msg = (
                str(e) if type(e) is ValueError else f"{type(e).__name__}: {e}"
            )
            out.append(_Outcome(error=msg))
            continue
        path = latent.path
        dates = [
            (
                START + dt.timedelta(days=int(j.vals["offset"]) + int(d))
            ).isoformat()
            for d in path["day"]
        ]
        values = {
            **j.vals,
            **latent.settings,
            "stratum_population": latent.stratum_population.tolist(),
            "attack": latent.attack,
            **added,
        }
        out.append(
            _Outcome(
                vals=values,
                counts=counts,
                latent=path.assign(date=dates, location="all"),
                cases=float(counts["count"].sum()) / batch.draws,
            )
        )
    return out


def simulate_batch(
    grid_file: str | Path,
    seed: int,
    n: int,
    out_dir: str | Path,
    *,
    draws: int = 1,
    weeks: int | None = None,
) -> dict[str, Path]:
    """Simulate a batch of outbreaks and write its files.

    Parameters
    ----------
    grid_file : str or pathlib.Path
        The grid config
        (`packages/nowcastfoundation/config/finetune/grid.yaml`).
    seed : int
        The batch's seed.
    n : int
        Simulations.
    out_dir : str or pathlib.Path
        Where the files go: `counts-<seed>.csv.gz`, `settings-<seed>.csv`,
        `latent-<seed>.csv.gz` and, if any try failed,
        `failures-<seed>.csv`.
    draws : int
        Observation draws per simulation.
    weeks : int, optional
        Fix every series' length (pilots).

    Returns
    -------
    dict
        The files written, by name.

    Raises
    ------
    RuntimeError
        If a simulation gets no outbreak from `designs` designs.
    """
    grid = read_grid(grid_file)
    batch = _Batch(grid, int(seed), int(draws), weeks)
    running: dict[int, Draw] = {}
    pending: dict[int, _Job] = {}
    seconds = dict.fromkeys(range(1, n + 1), 0.0)
    done: dict[int, Any] = {}
    for i in range(1, n + 1):
        running[i] = batch.simulation(i)
        pending[i] = next(running[i])
    while pending:
        order = sorted(pending)
        t0 = time.monotonic()
        outcomes = _run_joint(batch, [pending[i] for i in order])
        share = (time.monotonic() - t0) / len(order)
        for i, outcome in zip(order, outcomes, strict=True):
            seconds[i] += share
            try:
                pending[i] = running[i].send(outcome)
            except StopIteration as stop:
                done[i] = stop.value
                del pending[i]
    from nowcastrenewal.simulation.outbreak import SIMULATOR_VERSION

    stack = {
        "simulator_version": SIMULATOR_VERSION,
        "nowcastrenewal_version": metadata.version("nowcastrenewal"),
        "python_version": platform.python_version(),
        **{
            f"{name}_version": metadata.version(name)
            for name in ("jax", "numpyro", "pyrenew")
        },
        "host": socket.gethostname(),
    }
    counts, latent, settings, failures = [], [], [], []
    for i in range(1, n + 1):
        sim_id, design, out, tries, designs, f = done[i]
        failures += f
        c = out.counts
        counts.append(
            pd.DataFrame(
                {
                    "outbreak": [f"{sim_id}-{d}" for d in c["draw"]],
                    "timestep": "day",
                    "location": c["location"].to_numpy(),
                    "reference_date": c["reference_date"].to_numpy(),
                    "report_date": c["report_date"].to_numpy(),
                    "count": c["count"].astype(int).to_numpy(),
                }
            )
        )
        latent.append(out.latent.assign(outbreak=sim_id)[list(LATENT)])
        settings.append(
            flat(
                {
                    "outbreak": sim_id,
                    **design,
                    **out.design,
                    **out.vals,
                    "draws": draws,
                    "tries": tries,
                    "designs": designs,
                    "cases": out.cases,
                    "seconds": seconds[i],
                    **stack,
                }
            )
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def write(rows: pd.DataFrame, name: str, ext: str) -> None:
        final = out_dir / f"{name}-{seed}.{ext}"
        tmp = out_dir / f".tmp-{final.name}"
        rows.to_csv(tmp, index=False)
        tmp.replace(final)
        written[name] = final

    # Counts before settings, so a reader that sees the settings sees the
    # whole batch.
    if failures:
        write(pd.DataFrame(failures), "failures", "csv")
    write(pd.concat(latent, ignore_index=True), "latent", "csv.gz")
    write(pd.concat(counts, ignore_index=True), "counts", "csv.gz")
    write(pd.DataFrame(settings), "settings", "csv")
    print(
        f"{n} simulations in {sum(seconds.values()):.1f} s (grid {grid_file})",
        file=sys.stderr,
    )
    return written
