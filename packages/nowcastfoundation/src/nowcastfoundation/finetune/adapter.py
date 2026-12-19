# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The model the trainer fine-tunes: its weights, adapter and loss.

Upstream's `Chronos3Pipeline.fit` is not implemented, but
`Chronos3Model.forward` returns the quantile loss when given
`future_target`, and its training path is plain PyTorch. The trainer
(`nowcastfoundation.finetune.stream`) loads the pretrained model
(`load_base`), wraps it in the LoRA adapter (`lora_model`), records its
settings (`model_settings`), splits its loss into the nowcast and
forecast steps (`LossSplit`), and with `HEAD_LOSS` adds the aggregation
head's loss over the forecast's weeks (`head_windows`).
"""

from __future__ import annotations

import inspect
from typing import Any, Final

from nowcastfoundation import series_bias
from nowcastfoundation.backends import chronos3 as weights

__all__ = [
    "HEAD",
    "HEAD_WEEK",
    "LORA_TARGETS",
    "LossSplit",
    "accepted_inputs",
    "head_windows",
    "load_base",
    "lora_config",
    "lora_model",
    "model_settings",
]

LORA_TARGETS: Final = (
    r"encoder\.block\.\d+\.layer\.[01]\.self_attention\.(q|k|v|o)"
    r"|output_patch_embedding\.output_layer"
)
"""The modules the LoRA adapter trains, as PEFT's full-match regex: each
encoder block's time and group attention and the output head, not the
aggregation head's attention."""


HEAD: Final = "aggregation_head"
"""Chronos-3's aggregation head, trained whole when asked (`lora_config`)."""


def lora_config(
    bias: bool, r: int = 8, alpha: int = 16, head: bool = False
) -> Any:
    """Return the LoRA config, saving the series bias if `bias`.

    Rank 8 and scale 16. The bias (`series_bias`) trains beside the
    adapter as one of PEFT's `modules_to_save`, so it is saved in the
    adapter's files and loaded with it. With `head`, the aggregation head
    trains whole beside the adapters,
    as one of PEFT's `modules_to_save`, and is saved with them; else it
    stays frozen, as released.
    """
    from peft import LoraConfig

    saved = [series_bias.BIAS_MODULE] if bias else []
    if head:
        saved.append(HEAD)
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=LORA_TARGETS,
        modules_to_save=saved or None,
    )


def lora_model(model: Any, bias: bool, head: bool = False) -> Any:
    """Return a model with the adapter, and the hierarchy bias if `bias`.

    The group attention runs over places (`group_attention.install`),
    with the bias attached first when asked for. With `head`, the
    aggregation head trains too (`lora_config`).
    """
    from peft import get_peft_model

    from nowcastfoundation import group_attention

    if bias:
        series_bias.attach(model)
    elif not group_attention.installed(model):
        group_attention.install(model)
    return get_peft_model(model, lora_config(bias, head=head))


def accepted_inputs() -> frozenset[str]:
    """Return the batch keys `Chronos3Model.forward` takes."""
    from chronos.chronos3.model import Chronos3Model

    return frozenset(inspect.signature(Chronos3Model.forward).parameters)


class LossSplit:
    """The model's loss, then its parts over the nowcast and forecast steps.

    While open, each
    `_quantile_loss` is computed twice more, with the target masked to
    the steps before `steps[row]` and then from them, once `steps` is
    set. The parts of the last loss are in `parts`.
    """

    def __init__(self) -> None:
        self.steps: Any = None
        self.parts: dict[str, float] = {}

    def __enter__(self) -> LossSplit:
        """Split each loss computed until the block closes."""
        from chronos.chronos3.model import Chronos3Model

        self.original = original = Chronos3Model._quantile_loss

        def compute(
            model: Any,
            quantile_preds: Any,
            embedding: Any,
            covariates_mask: Any,
        ) -> Any:
            loss = original(model, quantile_preds, embedding, covariates_mask)
            if self.steps is not None:
                self.parts.update(
                    _parts(
                        original,
                        model,
                        quantile_preds,
                        embedding,
                        covariates_mask,
                        self.steps,
                    )
                )
            return loss

        Chronos3Model._quantile_loss = compute
        return self

    def __exit__(self, *exc: Any) -> None:
        """Compute the loss as upstream does again."""
        from chronos.chronos3.model import Chronos3Model

        Chronos3Model._quantile_loss = self.original


def _parts(
    original: Any,
    model: Any,
    quantile_preds: Any,
    embedding: Any,
    covariates_mask: Any,
    steps: Any,
) -> dict[str, float]:
    """Return the loss over the steps before each row's `steps`, and after."""
    import torch

    target = embedding.future_target
    mask = embedding.future_target_mask
    mask = ~torch.isnan(target) if mask is None else mask > 0
    at = torch.arange(target.shape[-1], device=mask.device)
    cut = torch.as_tensor(steps, device=mask.device)
    now = at[None, :] < cut[:, None]
    parts = {}
    for part, keep in (("nowcast", now), ("forecast", ~now)):
        masked = embedding._replace(future_target_mask=(mask & keep).float())
        parts[part] = float(
            original(model, quantile_preds, masked, covariates_mask)
        )
    return parts


HEAD_WEEK: Final = 7
"""Steps in each window the head's loss sums (`head_windows`)."""


def head_windows(rows: int, horizon: int) -> Any:
    """Return the head's loss windows: the horizon's weeks, every row's.

    `[rows, K, horizon]`, window `k` the steps `7k` to `7k + 6`
    (`HEAD_WEEK`), the last cut at the horizon.
    """
    import torch

    k = -(-horizon // HEAD_WEEK)
    week = torch.arange(horizon) // HEAD_WEEK
    masks = (week[None, :] == torch.arange(k)[:, None]).float()
    return masks.expand(rows, -1, -1)


def model_settings(
    size: str = weights.SIZE, upsampling: bool = False, head: bool = False
) -> dict[str, Any]:
    """Return what the model adds to a checkpoint's settings.

    Its size and pinned revision, the groups its attention runs, whether
    its forecasts upsample short histories as upstream's do
    (`upsampling`, off by default: the trainer never upsamples, so the
    checkpoint forecasts as it trained), and, with `head`, that its
    aggregation head trained through its own loss.
    """
    out: dict[str, Any] = {
        "chronos_model": weights.MODELS[size],
        "chronos_revision": weights.REVISIONS[size],
        "size": size,
        "context_upsampling": upsampling,
        "groups": "one per block",
    }
    if head:
        out["aggregation_head"] = "trained"
    return out


def load_base(device: str, size: str = weights.SIZE) -> Any:
    """Return the pretrained model of `size` on `device`, to fine-tune.

    In fp32, as upstream loads it off CUDA; on an Apple GPU its frame
    token's features run on the CPU
    (`backends.chronos3.frame_features_on_cpu`).
    """
    import torch
    from chronos.chronos3.model import Chronos3Model

    if str(device).startswith("mps"):
        weights.frame_features_on_cpu()
    return Chronos3Model.from_pretrained(
        weights.MODELS[size],
        revision=weights.REVISIONS[size],
        dtype=torch.float32,
    ).to(device)
