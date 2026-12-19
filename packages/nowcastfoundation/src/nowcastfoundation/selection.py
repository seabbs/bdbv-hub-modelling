"""The checkpoint a fine-tuning run reports: its lowest validation loss.

Every run, on simulations or on real data, trains to its full budget
with the learning rate falling linearly to zero, saving a checkpoint at
each prefix. Afterwards the run reports the saved checkpoint with the
lowest validation loss, as the Hugging Face Trainer does when asked to
load the best model at the end. A simulated run's validation loss is on its
validation simulations, never the test round; the real-data
run's is on its validation dates (`finetune.realdata`). Nothing else,
such as a German or BDBV score, enters the choice.

A checkpoint's loss is its `settings.json`'s `held_out_loss`, or its
sidecar's when the run's evaluation is offloaded
(`nowcastfoundation.sidecar`). A loss that is not finite (NaN or
infinite) counts as missing. Only once every prefix has a finite one is
a checkpoint chosen; a tie keeps the earlier checkpoint, as the Hugging
Face Trainer keeps its best until a later one is strictly lower.

The workflow's `select_checkpoint` rule writes the choice to
`<train>/selected.json` (`write_selection`); the paper, the releases and
the progress figures read it (`read_selection`, `selected_dir`).

    python -m nowcastfoundation.selection TRAIN PREFIX... [--out FILE]
    python -m nowcastfoundation.selection TRAIN --dir
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Final

from nowcastfoundation.sidecar import SIDECAR, with_sidecar

__all__ = [
    "RULE",
    "SELECTION_FILE",
    "choose",
    "read_selection",
    "select",
    "selected_dir",
    "validation_losses",
    "write_selection",
]

SELECTION_FILE: Final = "selected.json"
"""The record of a run's reported checkpoint, in its train folder."""

RULE: Final = "lowest validation loss"
"""How the reported checkpoint is chosen, as the record states it."""


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _settings(where: Path) -> dict[str, Any]:
    settings = _read(where / "settings.json")
    sidecar = _read(where / SIDECAR)
    return with_sidecar(
        settings if isinstance(settings, dict) else {},
        sidecar if isinstance(sidecar, dict) else None,
    )


def validation_losses(
    train: Path | str, prefixes: Iterable[int]
) -> dict[int, float | None]:
    """Return each prefix's validation loss, None where it has none yet.

    A loss that is not finite is None too, as if missing.
    """
    out: dict[int, float | None] = {}
    for n in prefixes:
        loss = _settings(Path(train) / f"n{int(n)}").get("held_out_loss")
        value = float(loss) if loss is not None else None
        out[int(n)] = (
            value if value is not None and math.isfinite(value) else None
        )
    return out


def choose(losses: Mapping[int, float | None]) -> int | None:
    """Return the prefix with the lowest loss; None if any is missing.

    A loss that is not finite counts as missing: `validation_losses`
    already maps those to None, but `choose` is public and may be given
    raw losses, so it checks again. A tie keeps the earlier prefix.
    """
    finite = {
        n: v for n, v in losses.items() if v is not None and math.isfinite(v)
    }
    if not losses or len(finite) < len(losses):
        return None
    # `min` keeps the first of equal values, so the earlier prefix.
    return min(sorted(finite), key=finite.__getitem__)


def select(train: Path | str, prefixes: Iterable[int]) -> dict[str, Any] | None:
    """Return the record of run `train`'s reported checkpoint.

    The checkpoint `n`, its folder name, settings hash, steps and
    validation loss, every prefix's loss and the `RULE`; None until every
    prefix has a finite validation loss.
    """
    losses = validation_losses(train, prefixes)
    n = choose(losses)
    if n is None:
        return None
    settings = _settings(Path(train) / f"n{n}")
    return {
        "n": n,
        "checkpoint": f"n{n}",
        "hash": settings.get("hash"),
        "steps": settings.get("steps"),
        "held_out_loss": losses[n],
        "losses": {str(k): v for k, v in sorted(losses.items())},
        "rule": RULE,
    }


def write_selection(
    train: Path | str, prefixes: Iterable[int], out: Path | str | None = None
) -> dict[str, Any]:
    """Write run `train`'s selection record (`SELECTION_FILE`) and return it.

    Raises
    ------
    ValueError
        If a prefix has no finite validation loss yet.
    """
    prefixes = list(prefixes)
    record = select(train, prefixes)
    if record is None:
        missing = [
            n
            for n, v in validation_losses(train, prefixes).items()
            if v is None
        ]
        raise ValueError(
            f"{train}: no finite validation loss yet for checkpoints "
            f"{', '.join(f'n{n}' for n in missing)}"
        )
    path = Path(out) if out else Path(train) / SELECTION_FILE
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)
    return record


def read_selection(train: Path | str) -> dict[str, Any] | None:
    """Return run `train`'s selection record, or None before there is one."""
    record = _read(Path(train) / SELECTION_FILE)
    return record if isinstance(record, dict) else None


def selected_dir(train: Path | str) -> Path:
    """Return the folder of run `train`'s reported checkpoint.

    What a release or the paper loads for the run.

    Raises
    ------
    FileNotFoundError
        If the run has no selection record yet (rule `select_checkpoint`).
    """
    record = read_selection(train)
    if record is None:
        raise FileNotFoundError(
            f"{Path(train) / SELECTION_FILE}: no checkpoint selected yet; "
            "run the workflow's select_checkpoint rule"
        )
    return Path(train) / str(record["checkpoint"])


def main(argv: list[str] | None = None) -> None:
    """Write a run's selection record, or print its checkpoint's folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("prefixes", type=int, nargs="*")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dir", action="store_true")
    args = parser.parse_args(argv)
    if args.dir:
        print(selected_dir(args.train))
        return
    if not args.prefixes:
        parser.error("give the run's prefixes")
    record = write_selection(args.train, args.prefixes, args.out)
    print(
        f"{args.train}: {record['checkpoint']} "
        f"(validation loss {record['held_out_loss']:.4f})"
    )


if __name__ == "__main__":
    main()
