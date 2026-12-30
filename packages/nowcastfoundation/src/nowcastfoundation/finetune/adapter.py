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

import argparse
import inspect
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any, Final

from nowcastfoundation import delay_layer, series_bias
from nowcastfoundation.backends import chronos3 as weights

__all__ = [
    "HEAD",
    "HEAD_WEEK",
    "LORA_TARGETS",
    "LossSplit",
    "Update",
    "accepted_inputs",
    "add_update_options",
    "head_windows",
    "load_base",
    "lora_config",
    "lora_model",
    "lora_settings",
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


FEED_FORWARD: Final = r"encoder\.block\.\d+\.layer\.2\.mlp\.(wi|wo)"
"""The encoder blocks' feed-forward layers, as `LORA_TARGETS` is written."""

FROZEN: Final = (HEAD, "text.projector", "text.tags")
"""The parts a run on every weight leaves as released, which the trainer's
loss does not reach: the aggregation head and the text layers, but for the
no-text token every forward pass reads."""


@dataclass(frozen=True)
class Update:
    """What a run trains besides its biases: a LoRA adapter, or every weight.

    LoRA of `rank` and `alpha` on `LORA_TARGETS`, with `feed_forward` on
    the feed-forward layers (`FEED_FORWARD`) too. With `all_weights` no
    LoRA: every weight but those of `FROZEN` trains.
    """

    rank: int = 8
    alpha: int = 16
    feed_forward: bool = False
    all_weights: bool = False

    @classmethod
    def of(cls, args: argparse.Namespace) -> Update:
        """Return the update a trainer's options ask for.

        Raises
        ------
        ValueError
            If `--train-all` is given with a LoRA option.
        """
        update = cls(args.lora_rank, args.lora_alpha, args.lora_feed_forward)
        if not args.train_all:
            return update
        if update != cls():
            raise ValueError(
                "--train-all trains no LoRA: give it no --lora-rank, "
                "--lora-alpha or --lora-feed-forward"
            )
        return cls(all_weights=True)

    def recipe(self) -> dict[str, Any]:
        """Return it as a saved state records it (`stream.check_recipe`)."""
        return asdict(self)


def add_update_options(parser: argparse.ArgumentParser) -> None:
    """Add the options `Update.of` reads to a trainer's parser."""
    parser.add_argument("--lora-rank", type=int, default=Update.rank)
    parser.add_argument("--lora-alpha", type=int, default=Update.alpha)
    parser.add_argument("--lora-feed-forward", action="store_true")
    parser.add_argument("--train-all", action="store_true")


def _whole_modules(model: Any) -> Iterator[str]:
    """Yield the outermost modules holding weights of their own.

    Those of `FROZEN`, the series bias and the delay layer are left out.
    """

    def walk(module: Any, name: str) -> Iterator[str]:
        if name in (*FROZEN, series_bias.BIAS_MODULE, delay_layer.MODULE):
            return
        if name and any(True for _ in module.parameters(recurse=False)):
            yield name
            return
        for child, sub in module.named_children():
            yield from walk(sub, f"{name}.{child}" if name else child)

    yield from walk(model, "")


def lora_settings(
    bias: bool, update: Update, delay: bool = False
) -> dict[str, Any]:
    """Return a checkpoint's `lora` settings, which its hash holds."""
    out: dict[str, Any] = (
        {"all_weights": True}
        if update.all_weights
        else {"r": update.rank, "alpha": update.alpha}
    )
    if update.feed_forward:
        out["feed_forward"] = True
    if bias:
        out["modules_to_save"] = [series_bias.BIAS_MODULE]
    if delay:
        out["modules_to_save"] = [
            *out.get("modules_to_save", []),
            delay_layer.MODULE,
        ]
    return out


def lora_config(
    bias: bool,
    head: bool = False,
    update: Update | None = None,
    model: Any = None,
    delay: bool = False,
) -> Any:
    """Return the PEFT config of `update`, saving the series bias if `bias`.

    LoRA of rank 8 and alpha 16 unless `update` says otherwise. To train
    every weight, `model`'s modules are PEFT's `modules_to_save`, trained
    whole with no LoRA, so they save, resume and load as an adapter does.
    The bias (`series_bias`) trains beside the
    adapter as one of PEFT's `modules_to_save`, so it is saved in the
    adapter's files and loaded with it, and so is the delay layer with
    `delay` (`delay_layer`). With `head`, the aggregation head
    trains whole beside the adapters,
    as one of PEFT's `modules_to_save`, and is saved with them; else it
    stays frozen, as released.
    """
    from peft import LoraConfig
    from peft.utils.constants import DUMMY_TARGET_MODULES

    update = update or Update()
    saved = [series_bias.BIAS_MODULE] if bias else []
    if delay:
        saved.append(delay_layer.MODULE)
    if head:
        saved.append(HEAD)
    targets = LORA_TARGETS
    if update.feed_forward:
        targets = f"{LORA_TARGETS}|{FEED_FORWARD}"
    if update.all_weights:
        saved += _whole_modules(model)
        targets = DUMMY_TARGET_MODULES
    return LoraConfig(
        r=update.rank,
        lora_alpha=update.alpha,
        target_modules=targets,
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
