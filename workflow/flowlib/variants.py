"""Variants and run selections: one workflow config, changed on purpose.

A variant is a committed overlay of the workflow config,
`workflow/variants/<name>.yaml`, holding only the keys it changes, so
every variant is rebuilt from git. `VARIANT=<name>` (a task option or the
environment) applies it; its runs then live under names carrying it,
`<ROOT>/runs/<name>-<run>/`, beside the repository config's, and each
records its variant, commit and overlay (`record`, `variant.json`).
Everything else under ROOT (rounds, blocks, scores) is shared: the code
keys decide what reruns.

`RUNS=<run> ...` limits the runs that train (`train_runs`) to those
named, as the config names them.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

FOLDER = Path(__file__).parents[1] / "variants"
"""The committed overlays, one file each."""


def overlay_path(name: str, folder: Path | str = FOLDER) -> Path:
    """Return variant `name`'s overlay, or raise naming the ones there are."""
    path = Path(folder) / f"{name}.yaml"
    if not path.is_file():
        there = sorted(p.stem for p in Path(folder).glob("*.yaml"))
        raise ValueError(
            f"no variant {name} (workflow/variants/{name}.yaml); "
            f"there are: {', '.join(there) or 'none'}"
        )
    return path


def _merge(base: dict[str, Any], over: Mapping[str, Any]) -> None:
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def apply(
    config: Mapping[str, Any],
    variant: str,
    runs: Iterable[str],
    folder: Path | str = FOLDER,
) -> dict[str, Any]:
    """Return `config` with the variant's overlay and run names.

    `train_runs` is limited to `runs`, named as the config, or the
    variant's overlay, names them.
    """
    out = copy.deepcopy(dict(config))
    if variant:
        over = yaml.safe_load(overlay_path(variant, folder).read_text())
        _merge(out, over or {})
    chosen = list(runs)
    if chosen:
        unknown = [r for r in chosen if r not in (out.get("runs") or {})]
        if unknown:
            raise ValueError(
                f"RUNS names {', '.join(unknown)}, not in `runs` "
                f"({', '.join(out.get('runs') or {})})"
            )
        out["train_runs"] = chosen
    if not variant:
        return out

    def named(run: str) -> str:
        return f"{variant}-{run}"

    renamed = {}
    for run, entry in (out.get("runs") or {}).items():
        entry = copy.deepcopy(entry) or {}
        for key in ("series_from", "start_from", "blocks_from"):
            if entry.get(key):
                entry[key] = named(entry[key])
        renamed[named(run)] = entry
    out["runs"] = renamed
    if out.get("train_runs"):
        out["train_runs"] = [named(r) for r in out["train_runs"]]
    if out.get("live_run"):
        out["live_run"] = named(out["live_run"])
    return out


def record(
    run_dir: Path | str,
    variant: str,
    commit: str,
    folder: Path | str = FOLDER,
) -> Path:
    """Write the run's variant, commit and overlay to its `variant.json`."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "variant.json"
    found = {
        "variant": variant,
        "commit": commit,
        "overlay": overlay_path(variant, folder).read_text() if variant else "",
    }
    out.write_text(json.dumps(found, indent=1) + "\n")
    return out
