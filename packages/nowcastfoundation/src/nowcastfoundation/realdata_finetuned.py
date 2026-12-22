# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""`foundation_finetuned_real`: the fine-tuned model, trained on real data.

The ragged model with the reported checkpoint of the workflow's
`realdata-finetuned` run, whose adapter starts as the simulation
fine-tune's in place of base Chronos-3 (`finetune.realdata`,
`--start-from`). For the SI's comparison with `foundation_real`, which
starts from base Chronos-3.

It has no pin in `config/finetune.toml`: `FINETUNED_REAL_ENV` names its
checkpoint, which the paper's workflow sets once the run has reported
one. Importing this module registers the model only where it is set.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final

from nowcastfoundation.forecaster import (
    Checkpoint,
    FoundationModel,
    _zeroshot,
    local_checkpoint,
    resolve_checkpoint,
)
from nowcastutils.base import register_model

__all__ = [
    "FINETUNED_REAL_ENV",
    "FINETUNED_REAL_MODEL",
    "finetuned_real_checkpoint",
    "register_finetuned_real",
]

FINETUNED_REAL_ENV: Final = "BDBV_CHRONOS_FINETUNED_REAL"
"""The checkpoint `foundation_finetuned_real` loads.

A segment folder, read in place, a settings hash, staged locally, or a
run's release.
"""

FINETUNED_REAL_MODEL: Final = "foundation_finetuned_real"
"""The model's id."""


def finetuned_real_checkpoint() -> Checkpoint:
    """Return the checkpoint `FINETUNED_REAL_ENV` names.

    Raises
    ------
    LookupError
        If it is not set.
    """
    spec = os.environ.get(FINETUNED_REAL_ENV, "")
    if not spec:
        raise LookupError(
            f"{FINETUNED_REAL_ENV} names no checkpoint for "
            f"{FINETUNED_REAL_MODEL}"
        )
    if Path(spec).is_dir():
        local = local_checkpoint(spec)
        settings = json.loads((Path(spec) / "settings.json").read_text())
        return Checkpoint(str(settings["hash"]), local.sha256, path=local.path)
    return resolve_checkpoint(spec, realdata=True)


def _model() -> FoundationModel:
    """Build the model with its checkpoint."""
    return _zeroshot(
        FINETUNED_REAL_MODEL, "ragged", checkpoint=finetuned_real_checkpoint()
    )


def register_finetuned_real() -> None:
    """Register `foundation_finetuned_real`, for the paper alone."""
    register_model(
        FINETUNED_REAL_MODEL,
        _model,
        "Chronos-3 fine-tuned on simulations, then on real data (German and "
        "BDBV), on the hub target's releases, ragged layout (SI only).",
        fitted=True,
        paper_only=True,
        replace=True,
    )


if os.environ.get(FINETUNED_REAL_ENV):
    register_finetuned_real()
