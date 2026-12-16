# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The series bias on Chronos-3's group attention.

The bias is `nowcastfoundation.series_bias`'s: one learned value per
layer, head and kind of row pair (`series_bias.PAIRS`), starting at
zero, added to the group attention scores. Chronos-3's group attention
also turns each series' queries and keys by a learned phase read from
its context (`SeriesPhase`), so it has some series identity of its own;
the bias names the pairs a block's layout gives, which the phase does
not know.

`attach` adds it to a Chronos-3 model and installs the group attention
(`nowcastfoundation.chronos3.group_attention`), which adds each layer's
bias to the mask as it computes it, from the rows given by
`series_bias.assigned`, as for Chronos-2.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nowcastfoundation import group_attention as ga
from nowcastfoundation import series_bias

__all__ = ["attach", "attach_for", "load_adapter"]


def attach(model: Any, pairs: Sequence[str] = series_bias.PAIRS) -> None:
    """Add a zero bias to a Chronos-3 model's group attention.

    One bias per kind of pair in `pairs`, per layer and head, in fp32
    whatever the model's dtype. Installs the group attention with the
    model's settings, or the environment's.

    Raises
    ------
    ValueError
        If the model has the bias already, a pair is unknown, or it has
        not one group attention layer per encoder block.
    """
    from chronos.chronos3.layers import GroupSelfAttention

    from nowcastfoundation.chronos3 import group_attention

    if series_bias.has_bias(model):
        raise ValueError("the model already has the series bias")
    unknown = set(pairs) - set(series_bias._KNOWN)
    if unknown:
        raise ValueError(f"unknown series bias pairs: {sorted(unknown)}")
    config = model.config
    groups = [m for m in model.modules() if isinstance(m, GroupSelfAttention)]
    if len(groups) != config.num_layers:
        raise ValueError(
            f"{len(groups)} group attention layers, not {config.num_layers}"
        )
    module = series_bias._bias_module(
        config.num_layers, config.num_heads, pairs
    )
    weight = next(model.input_patch_embedding.parameters())
    setattr(model, series_bias.BIAS_MODULE, module.to(weight.device))
    setattr(model, series_bias.STATE, {"rows": None, "checkpoint": True})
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
