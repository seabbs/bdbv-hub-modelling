"""Every run of a chain trains on the same code, precision and block limit.

The runs of `workflow/config.yaml` train one after another and differ
only in their options. A run trained after a code change, or at another
GPU's precision or block limit, would differ from the others in more than its
options, so each run's final checkpoint is checked against the chain's
first (`workflow/scripts/check_chain.py`, before `select_checkpoint`).
The series bias's code is left out: runs without biases do not hash it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

BIAS_CODE = ("packages/nowcastfoundation/src/nowcastfoundation/series_bias.py",)
"""Code hashed only by runs with series biases (`stream.BIAS_CODE`)."""


def problems(
    reference: Mapping[str, Any], settings: Mapping[str, Any]
) -> list[str]:
    """Return how a run's settings differ from the chain's first.

    In code (bias code aside), precision or block limit, both resolved
    for the GPU each trained on; empty if they agree.
    """
    a = {
        k: v
        for k, v in dict(reference.get("code_sha256") or {}).items()
        if k not in BIAS_CODE
    }
    b = {
        k: v
        for k, v in dict(settings.get("code_sha256") or {}).items()
        if k not in BIAS_CODE
    }
    out = []
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if differ:
        out.append("code differs: " + ", ".join(differ))
    if reference.get("training_precision") != settings.get(
        "training_precision"
    ):
        out.append(
            f"training precision differs: {settings.get('training_precision')}"
            f", not {reference.get('training_precision')}"
        )
    if reference.get("block_limit") != settings.get("block_limit"):
        out.append(
            f"block limit differs: {settings.get('block_limit')}, not "
            f"{reference.get('block_limit')}"
        )
    return out
