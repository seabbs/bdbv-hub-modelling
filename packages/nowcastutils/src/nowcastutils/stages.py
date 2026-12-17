"""Each cached stage's code key: the code that shapes its outputs.

A stage (a simulation batch, the cut blocks, a checkpoint, a German
model's rows, ...) is keyed on the parts of the repository's code its
roots reach (`codekey.parts`): functions, classes and constants, not
whole files or import trees. So an edit reruns only the stages whose
roots reach what it changed. Two records (`RECORD`) carry a cache across
a change that leaves outputs as they were:

- `equivalence`: a change proven to leave outputs bit for bit as they
  were, by a test that runs in CI. Each part it touched maps from its new
  code back to its old (`codekey.equivalent`), so the key stays the old
  one.
- `legacy`: the value a stage was keyed by before its key was its parts,
  for the key its parts give on that same code, so outputs made then
  stay current (`stage_value`).
"""

from __future__ import annotations

import hashlib
import json
import sys
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from nowcastutils import codekey

RECORD = Path(__file__).with_name("equivalences.toml")
"""The equivalence and legacy records."""

STREAM = "nowcastfoundation.finetune.stream"


@dataclass(frozen=True)
class Stage:
    """A cached stage: where its code starts, and what else it reads."""

    roots: tuple[str, ...]
    """Its entry points (`codekey.parts`)."""

    files: tuple[str, ...] = ()
    """Files it reads as code (configs), hashed whole, repo-relative."""

    registries: bool = True
    """Whether registered models its code looks up are in."""

    variants: str = ""
    """What a variant names: "model" for one registered model's key."""


STAGES: dict[str, Stage] = {
    "simulation": Stage(("nowcastfoundation.simulator.__main__",)),
    "blocks": Stage(
        (
            f"{STREAM}:cut_in_workers",
            f"{STREAM}:init_worker",
            f"{STREAM}:snapshots",
        )
    ),
    "trainer": Stage((f"{STREAM}:main",)),
    "realdata-trainer": Stage(
        ("nowcastfoundation.finetune.realdata:main",),
        ("packages/nowcastfoundation/config/finetune.toml",),
    ),
    "evaluator": Stage(("workflow/scripts/evaluate_offloaded.py",)),
    "german-model": Stage(
        ("nowcastgermany.checkpoint:germany_unit",),
        ("packages/nowcastgermany/config/germany.toml",),
        registries=False,
        variants="model",
    ),
    "bdbv-check": Stage(
        ("bdbvhub.ftcheck",), ("packages/nowcastbdbv/config/backtest.toml",)
    ),
    "validation": Stage(
        ("paper/scripts/run_synthetic.py", "paper/scripts/gather_synthetic.py")
    ),
    "dashboard-sims": Stage(("flowlib.dashboard.sims:summarise_batch",)),
    "chronos-quantiles": Stage(
        (
            "nowcastfoundation.forecaster:_chronos",
            "nowcastfoundation.forecaster:_whole_patches",
            "nowcastfoundation.forecaster:_widened",
            "nowcastfoundation.backends.chronos2:_predict",
        ),
        registries=False,
    ),
}
"""The cached stages, by name.

- simulation: a batch of `simulate_batch` (`python -m
  nowcastfoundation.simulator`).
- blocks: validation and training blocks cut from saved simulations (the
  block store).
- trainer, realdata-trainer: a checkpoint's code (`code_sha256`); a
  variant per series-bias setting.
- evaluator: validation-loss evaluation, its rolling-sum check and the base
  model's forecasts (workflow/scripts/evaluate_offloaded.py).
- german-model: one German model's rows; a variant per model.
- bdbv-check: the BDBV check and the runs' Ebola forecasts (`bdbvhub
  ft-check`).
- validation: the synthetic validation (paper/scripts/run_synthetic.py).
- dashboard-sims: the dashboard's batch summaries.
- chronos-quantiles: Chronos-2's quantiles of a group, kept for every
  forecast (`nowcastfoundation.forecaster.cached_quantiles`).
"""


COMBINED = frozenset({"german-unit"})
"""Stages keyed on other stages' values: a German unit on its models'."""


def _root(root: str | Path | None) -> Path:
    return Path(root).resolve() if root is not None else codekey.PACKAGES.parent


@cache
def record(root: str | Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Return the equivalence and legacy records (`RECORD`)."""
    path = _root(root) / RECORD.relative_to(codekey.PACKAGES.parent)
    data = tomllib.loads(path.read_text()) if path.is_file() else {}
    return {
        "equivalence": data.get("equivalence", []),
        "legacy": data.get("legacy", []),
    }


@cache
def _model_roots(root: Path) -> dict[str, list[str]]:
    """Return each registered model's factory parts, by model name.

    Read from the registration calls the German unit's code reaches.
    """
    found = codekey.closure(STAGES["german-model"].roots, root)
    return {
        name: [f"{m}:{n}" if n else m for m, n in targets]
        for name, targets in found.registered.items()
    }


@cache
def _stage_parts(name: str, root: Path, variant: str) -> dict[str, str]:
    stage = STAGES[name]
    roots = list(stage.roots)
    if stage.variants == "model":
        models = _model_roots(root)
        if variant not in models:
            raise KeyError(f"{name}: no registered model {variant}")
        roots += models[variant]
    found = codekey.parts(roots, root, registries=stage.registries)
    for f in stage.files:
        digest = hashlib.sha256((root / f).read_bytes()).hexdigest()[:16]
        found[f"file:{f}"] = digest
    return found


def stage_parts(
    name: str, root: str | Path | None = None, variant: str = ""
) -> dict[str, str]:
    """Return the parts a stage's code reaches, by digest, with its files."""
    return dict(_stage_parts(name, _root(root), variant))


def stage_key(
    name: str, root: str | Path | None = None, variant: str = ""
) -> str:
    """Return a stage's code key: a digest of its parts and `variant`.

    Each proven change (`record` "equivalence") is first mapped back to
    the code it replaced.
    """
    base = _root(root)
    found = codekey.equivalent(
        stage_parts(name, base, variant), record(base)["equivalence"]
    )
    if variant:
        found["<variant>"] = variant
    return codekey.parts_digest(found)


def stage_value(
    name: str, root: str | Path | None = None, variant: str = ""
) -> Any:
    """Return what a stage's outputs are keyed by.

    Its key, or the value a `record` "legacy" entry gives for it: what
    the stage was keyed by on the same code before keys were its parts.
    """
    key = stage_key(name, root, variant)
    return _legacy(f"{name}:{variant}" if variant else name, key, root)


def _legacy(stage: str, key: str, root: str | Path | None) -> Any:
    """Return the legacy value of `stage`'s `key`, else the key."""
    for entry in record(_root(root))["legacy"]:
        if entry["stage"] == stage and entry["key"] == key:
            return json.loads(entry["value"])
    return key


def combined_value(
    name: str,
    values: dict[str, Any],
    root: str | Path | None = None,
    variant: str = "",
) -> Any:
    """Return what a stage keyed on other stages' values is keyed by.

    A digest of `values` (each part's value by name), or its legacy value.
    """
    if name not in COMBINED:
        raise KeyError(name)
    text = json.dumps(values, sort_keys=True)
    key = hashlib.sha256(text.encode()).hexdigest()[:12]
    return _legacy(f"{name}:{variant}" if variant else name, key, root)


def legacy_values(root: str | Path | None = None) -> list[Any]:
    """Return every legacy value in the record."""
    return [json.loads(e["value"]) for e in record(root)["legacy"]]


def main(argv: list[str] | None = None) -> None:
    """Print a stage's value as JSON.

    `python -m nowcastutils.stages NAME [VARIANT] [--root ROOT] [--key |
    --parts]`: its value, key or parts, of the checkout at ROOT.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    root = None
    if "--root" in args:
        i = args.index("--root")
        root = args[i + 1]
        del args[i : i + 2]
    what = "value"
    for flag in ("--key", "--parts"):
        if flag in args:
            args.remove(flag)
            what = flag[2:]
    name, variant = args[0], args[1] if len(args) > 1 else ""
    out = {
        "value": stage_value,
        "key": stage_key,
        "parts": stage_parts,
    }[what](name, root, variant)
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
