"""Fit a zone model's zones in shards, apart, and gather them to one fit.

A model that fits each zone on its own (`renewalsp`,
`nowcastrenewal.zones.SingleZoneRenewalModel`) runs every zone fit
through one call, `_run_all`. Here that call is replaced: in a shard
(`fit_shard`), it fits only the zones the shard owns (`assign`) and keeps
their runs; in the gather (`gather`), it returns every shard's runs, and
the store's own `fit` makes the stored fit from them. Each zone fit is
seeded by its own task, so the gathered fit is the joint one, and its key
is the joint fit's. This module is in no model's key
(`store.fit_code`): sharding changes where the zones are fitted, not what.

A shard that never wrote its runs (it timed out) or that failed gathers
to a fit stored as failed at the current key, so it is not planned again
until its inputs change or a dispatch retries failed fits.
"""

from __future__ import annotations

import base64
import json
import pickle
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final
from unittest import mock

from bdbvhub.store.store import (
    StoredFit,
    _meta,
    build_model,
    failed,
    fit,
    fit_key,
)
from nowcastutils.base import ForecastTask

__all__ = [
    "SHARDS",
    "ShardMissingError",
    "assign",
    "fit_shard",
    "gather",
    "part_path",
]

SHARDS: Final[dict[str, int]] = {"renewalsp": 6}
"""Shards each model's fit is split into in the fit store's runs. At
2026-11-29 renewalsp fitted 54 zones in about 9.6 hours of sampling, two
at a time on a hosted runner, and the slowest zone took 40 minutes."""

DIAGNOSTICS: Final = "diagnostics.json"


class ShardMissingError(RuntimeError):
    """A shard's runs were not written, or not for this fit."""


class _ShardDoneError(Exception):
    """Stops a shard's fit once its zones are fitted."""


def _size(task: ForecastTask) -> float:
    """Return a zone task's cases in its own place, as `_run_all` sizes it."""
    target = task.target
    own = target["location"].isin(task.locations)
    return float(target.loc[own, "total"].sum())


def assign(tasks: Mapping[str, ForecastTask], shards: int) -> dict[str, int]:
    """Give each zone fit a shard, spreading the largest across them.

    The zones are taken largest first (as `_run_all` orders them, then
    by name) and dealt to the shards forwards then backwards, so each
    shard holds a like share of the large zones and no shard holds more
    than one zone more than another.

    Parameters
    ----------
    tasks : mapping
        Zone task by key, as `_run_all` takes them.
    shards : int
        Number of shards.

    Returns
    -------
    dict
        Shard (from 0) by key.
    """
    order = sorted(tasks, key=lambda k: (-_size(tasks[k]), k))
    owner = {}
    for i, key in enumerate(order):
        lap, pos = divmod(i, shards)
        owner[key] = pos if lap % 2 == 0 else shards - 1 - pos
    return owner


def part_path(
    parts: Path | str, model: str, origin: str, shard: int, shards: int
) -> Path:
    """Return where a shard's runs are kept.

    Parameters
    ----------
    parts : pathlib.Path or str
        The directory of the shards' runs.
    model, origin : str
        The fit.
    shard, shards : int
        The shard (from 0) and how many there are.

    Returns
    -------
    pathlib.Path
        `<parts>/<model>/<origin>/<shard>-of-<shards>.pkl`.
    """
    return Path(parts) / model / origin / f"{shard}-of-{shards}.pkl"


def fit_shard(
    name: str,
    task: ForecastTask,
    sampler: Mapping[str, Any],
    code: str,
    shard: int,
    shards: int,
    parts: Path | str,
) -> Path:
    """Fit one shard's zones and keep their runs.

    The model runs as the store's `fit` runs it until it fits its zones.
    Then only the zones `assign` gives this shard are fitted, and their
    runs, with the fit's key, are pickled to `part_path`. An error is
    kept in their place, for the gather to raise.

    Parameters
    ----------
    name : str
        A model that fits its zones through `_run_all`.
    task : ForecastTask
        The task at the origin (`store.origin_tasks`).
    sampler : mapping
        `store.samplers`.
    code : str
        `store.code_digest`.
    shard, shards : int
        This shard (from 0) and how many there are.
    parts : pathlib.Path or str
        The directory of the shards' runs.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    model = build_model(name, sampler)
    record: dict[str, Any] = {
        "key": fit_key(model, task, code),
        "zones": [],
        "runs": {},
        "error": None,
    }
    # Patched on the class, not the model: the zone fits send the model
    # to worker processes, which import the class as it is.
    cls = type(model)
    joint = cls._run_all  # type: ignore[attr-defined]

    def run_mine(
        self: object, tasks: Mapping[str, ForecastTask]
    ) -> dict[str, Any]:
        owner = assign(tasks, shards)
        mine = {k: t for k, t in tasks.items() if owner[k] == shard}
        record["zones"] = list(mine)
        record["runs"] = joint(self, mine) if mine else {}
        raise _ShardDoneError

    start = time.monotonic()
    with mock.patch.object(cls, "_run_all", run_mine):
        try:
            model.forecast(task)
        except _ShardDoneError:
            pass
        except Exception as err:
            record["error"] = err
            # The gather stores the fit as failed with this error.
            print(
                f"ERROR: shard {shard + 1} of {shards}: {err!r}",
                file=sys.stderr,
            )
    record["seconds"] = time.monotonic() - start
    path = part_path(parts, name, task.vintage, shard, shards)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written whole or not at all, so a shard stopped mid-write leaves
    # no runs.
    partial = path.with_suffix(".partial")
    with partial.open("wb") as fh:
        pickle.dump(record, fh)
    partial.replace(path)
    return path


def _read(
    parts: Path | str, name: str, origin: str, shards: int, key: str
) -> list[dict[str, Any]]:
    """Read every shard's runs, stopping at one missing or of another fit."""
    records = []
    for i in range(shards):
        path = part_path(parts, name, origin, i, shards)
        record = None
        if path.exists():
            with path.open("rb") as fh:
                record = pickle.load(fh)
        if record is None or record["key"] != key:
            raise ShardMissingError(
                f"{name} at {origin}: shard {i + 1} of {shards} wrote no "
                "runs for this fit (it timed out, failed to start or fitted "
                "other data)."
            )
        records.append(record)
    return records


def _runtime(stored: StoredFit, seconds: float) -> StoredFit:
    """Give the fit records the time to the gathered fit."""
    if stored.meta["status"] != "ok" or DIAGNOSTICS not in stored.files:
        return stored
    from bdbvhub.submission.fitting import _write_json

    record = json.loads(base64.b64decode(stored.files[DIAGNOSTICS]))
    record["runtime_seconds"] = round(seconds, 3)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / DIAGNOSTICS
        _write_json(path, record)
        body = base64.b64encode(path.read_bytes()).decode()
    return StoredFit(
        stored.meta,
        stored.forecasts,
        stored.fits,
        stored.delays,
        {**stored.files, DIAGNOSTICS: body},
        stored.zones,
        stored.zone_delays,
    )


def gather(
    name: str,
    task: ForecastTask,
    sampler: Mapping[str, Any],
    code: str,
    shards: int,
    parts: Path | str,
) -> StoredFit:
    """Make the stored fit from every shard's runs.

    The store's `fit` runs as for the joint fit, but its zones come from
    the shards' runs, in the joint fit's order. A shard missing, or of
    another key, stores the fit as failed (`ShardMissingError`); a shard
    that raised stores it as failed with that error, as the joint fit
    would. The diagnostics' `runtime_seconds` is the slowest shard's
    and the gather's.

    Parameters
    ----------
    name : str
        A model that fits its zones through `_run_all`.
    task : ForecastTask
        The task at the origin (`store.origin_tasks`).
    sampler : mapping
        `store.samplers`.
    code : str
        `store.code_digest`.
    shards : int
        How many shards there are.
    parts : pathlib.Path or str
        The directory of the shards' runs.

    Returns
    -------
    StoredFit
        The fit, as `store.fit` returns it.
    """
    start = time.monotonic()
    model = build_model(name, sampler)
    key = fit_key(model, task, code)
    try:
        records = _read(parts, name, task.vintage, shards, key)
    except ShardMissingError as err:
        return failed(_meta(model, task.vintage, key), err)

    def run_gathered(
        self: object, tasks: Mapping[str, ForecastTask]
    ) -> dict[str, Any]:
        del self
        for record in records:
            if record["error"] is not None:
                raise record["error"]
        runs = {k: v for r in records for k, v in r["runs"].items()}
        if set(runs) != set(tasks):
            raise ShardMissingError(
                f"{name} at {task.vintage}: the shards fitted "
                f"{sorted(runs)}, not {sorted(tasks)}."
            )
        return {k: runs[k] for k in tasks}

    with mock.patch.object(type(model), "_run_all", run_gathered):
        stored = fit(name, task, sampler, code)
    slowest = max(r["seconds"] for r in records)
    return _runtime(stored, slowest + time.monotonic() - start)
