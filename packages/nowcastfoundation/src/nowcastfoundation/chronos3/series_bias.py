# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The hierarchy bias on Chronos-3's group attention.

Chronos-3's group attention runs one group per place
(`chronos3.group_attention`). The bias opens the pairs of a parent's and
a child's rows: one learned value per layer for each of `up` (child to
parent) and `down` (parent to child), shared by the heads, starting at
zero, which the group mask holds in place of upstream's block. Shared by
the heads, it keeps the mask upstream's size, `(time, 1, rows, rows)`.
With no pairs the model holds an empty bias, which only carries each
batch's rows (`series_bias.assigned`), so it runs upstream's groups,
one per place.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nowcastfoundation import group_attention as ga
from nowcastfoundation import series_bias

__all__ = ["attach", "attach_for", "load_adapter"]


def attach(model: Any, pairs: Sequence[str] = ("up", "down")) -> None:
    """Add a zero hierarchy bias to a Chronos-3 model.

    One value per layer for each of `pairs`, in fp32 whatever the
    model's dtype, in place of an empty bias. Installs the group
    attention over places with the model's settings, or the
    environment's.

    Raises
    ------
    ValueError
        If the model has a bias with pairs already, or a pair is not
        one of `group_attention.HIERARCHY`.
    """
    from nowcastfoundation.chronos3 import group_attention

    if series_bias.model_pairs(model):
        raise ValueError("the model already has the series bias")
    unknown = set(pairs) - set(group_attention.HIERARCHY)
    if unknown:
        raise ValueError(
            f"Chronos-3's bias pairs are {group_attention.HIERARCHY}, "
            f"not {sorted(unknown)}"
        )
    config = model.config
    module = series_bias._bias_module(config.num_layers, 1, tuple(pairs))
    weight = next(model.input_patch_embedding.parameters())
    setattr(model, series_bias.BIAS_MODULE, module.to(weight.device))
    if not hasattr(model, series_bias.STATE):
        setattr(model, series_bias.STATE, {"rows": None, "checkpoint": True})
    if group_attention.installed(model) is None:
        group_attention.install(model, ga.installed(model))


def attach_for(model: Any, adapter: Path | str) -> bool:
    """Attach the bias an adapter holds, with its pairs; return whether."""
    if not series_bias.adapter_has_bias(adapter):
        return False
    attach(model, series_bias.adapter_pairs(adapter))
    return True


def load_adapter(model: Any, adapter: Path | str) -> Any:
    """Return Chronos-3 `model` with an adapter merged, its bias included.

    As `series_bias.load_adapter` does for Chronos-2: the bias is
    attached first when the adapter holds it, and every weight in the
    adapter's file must reach the model.
    """
    import warnings

    from peft import PeftModel

    attach_for(model, adapter)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Found missing adapter keys")
        peft_model = PeftModel.from_pretrained(
            model,
            str(adapter),
            torch_device=str(next(model.parameters()).device),
        )
    series_bias._check_loaded(peft_model, adapter)
    return peft_model.merge_and_unload()
