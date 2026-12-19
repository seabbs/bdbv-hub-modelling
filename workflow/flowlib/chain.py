"""Every run of a chain trains on the same code, precision and block limit.

The runs of `workflow/config.yaml` train one after another and differ
only in their options. A run trained after a code change, or at another
GPU's precision or block limit, would differ from the others in more than its
options, so each run's final checkpoint is checked against the chain's
first (`workflow/scripts/check_chain.py`, before `select_checkpoint`).
The code is the trainer's code key without biases (`trainer_code`), which
every run records whether it trains biases or not; settings keyed file by
file leave the series bias's code out. The block limit is compared
between runs of one size, as each size fits its own on a card.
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

    In code (bias code aside), precision or, for runs of one size, block
    limit, both resolved for the GPU each trained on; empty if they
    agree.
    """
    out = _code_problems(reference, settings)
    if reference.get("training_precision") != settings.get(
        "training_precision"
    ):
        out.append(
            f"training precision differs: {settings.get('training_precision')}"
            f", not {reference.get('training_precision')}"
        )
    if reference.get("size") == settings.get("size") and reference.get(
        "block_limit"
    ) != settings.get("block_limit"):
        out.append(
            f"block limit differs: {settings.get('block_limit')}, not "
            f"{reference.get('block_limit')}"
        )
    return out


def _code_problems(
    reference: Mapping[str, Any], settings: Mapping[str, Any]
) -> list[str]:
    """Return how two runs' trainer code differs, as `problems` states it."""
    if "trainer_code" in reference or "trainer_code" in settings:
        if reference.get("trainer_code") != settings.get("trainer_code"):
            return ["code differs: trainer"]
        return []
    ref_code, run_code = (
        reference.get("code_sha256"),
        settings.get("code_sha256"),
    )
    if not isinstance(ref_code, Mapping) or not isinstance(run_code, Mapping):
        return [] if ref_code == run_code else ["code differs: trainer"]
    a = {k: v for k, v in dict(ref_code).items() if k not in BIAS_CODE}
    b = {k: v for k, v in dict(run_code).items() if k not in BIAS_CODE}
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    return ["code differs: " + ", ".join(differ)] if differ else []
