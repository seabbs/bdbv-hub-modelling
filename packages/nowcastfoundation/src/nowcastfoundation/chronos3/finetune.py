# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Fine-tuning Chronos-3 with the trainer's adapter, bias and blocks.

`Chronos3Pipeline.fit` is not implemented upstream, but
`Chronos3Model.forward` returns the quantile loss when given
`future_target`, and its training path is plain PyTorch. This module
gives the pieces the trainer (`nowcastfoundation.finetune.stream`) uses
for Chronos-2, for Chronos-3:

- `LORA_TARGETS`: the LoRA adapter on each encoder block's time and
  group attention and on the output head, not on the aggregation head
  or the text prefix, which our loss never trains.
- `loss_split`: the loss over the nowcast and forecast steps.
- `spike`: a short training run on cut simulation blocks, with the
  group attention from its `GroupMask` and optionally the series bias,
  recording the loss, the held-out loss before and after, the steps per
  minute and the peak memory.

    python -m nowcastfoundation.chronos3.finetune SIMS OUT [options]
"""

from __future__ import annotations

import argparse
import inspect
import json
import resource
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from nowcastfoundation import series_bias

__all__ = [
    "LORA_TARGETS",
    "LossSplit",
    "accepted_inputs",
    "lora_config",
    "lora_model",
    "loss_split",
    "spike",
]

LORA_TARGETS: Final = (
    r"encoder\.block\.\d+\.layer\.[01]\.self_attention\.(q|k|v|o)"
    r"|output_patch_embedding\.output_layer"
)
"""The modules the LoRA adapter trains, as PEFT's full-match regex.

Chronos-2's names (`stream.LORA_TARGETS`) also match the aggregation
head's attention in Chronos-3, whose adapters our loss would leave
untrained."""


HEAD: Final = "aggregation_head"
"""Chronos-3's aggregation head, trained whole when asked (`lora_config`)."""


def lora_config(
    bias: bool, r: int = 8, alpha: int = 16, head: bool = False
) -> Any:
    """Return the LoRA config, saving the series bias if `bias`.

    The rank and scale are the Chronos-2 trainer's (`stream.lora_config`).
    With `head`, the aggregation head trains whole beside the adapters,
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
    """Return a Chronos-3 model with the adapter, and the bias if `bias`.

    The group attention runs from its `GroupMask`
    (`chronos3.group_attention.install`), with the bias attached first
    when asked for. With `head`, the aggregation head trains too
    (`lora_config`).
    """
    from peft import get_peft_model

    from nowcastfoundation.chronos3 import group_attention
    from nowcastfoundation.chronos3 import series_bias as bias3

    if bias:
        bias3.attach(model)
    elif group_attention.installed(model) is None:
        group_attention.install(model)
    return get_peft_model(model, lora_config(bias, head=head))


def accepted_inputs() -> frozenset[str]:
    """Return the batch keys `Chronos3Model.forward` takes."""
    from chronos.chronos3.model import Chronos3Model

    return frozenset(inspect.signature(Chronos3Model.forward).parameters)


class LossSplit:
    """Chronos-3's loss, then its parts over the nowcast and forecast steps.

    The trainer's `stream._LossSplit` for Chronos-3: while open, each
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
        """Compute the loss as Chronos-3 does again."""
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


@contextmanager
def loss_split(steps: Sequence[int] | Any) -> Iterator[dict[str, float]]:
    """Give each loss Chronos-3 computes its nowcast and forecast parts.

    While open, each `_quantile_loss` is computed twice more, with the
    target masked to the steps before `steps[row]` and then from them.
    The loss is a mean over every step of the horizon, so the parts sum
    to it; the loss itself is as before. Yields the parts of the last
    loss, by name.
    """
    from chronos.chronos3.model import Chronos3Model

    original = Chronos3Model._quantile_loss
    parts: dict[str, float] = {}

    def compute(
        model: Any, quantile_preds: Any, embedding: Any, covariates_mask: Any
    ) -> Any:
        loss = original(model, quantile_preds, embedding, covariates_mask)
        parts.update(
            _parts(
                original,
                model,
                quantile_preds,
                embedding,
                covariates_mask,
                steps,
            )
        )
        return loss

    Chronos3Model._quantile_loss = compute
    try:
        yield parts
    finally:
        Chronos3Model._quantile_loss = original


def _peak_memory(device: str) -> int:
    """Return the peak memory of the run on `device`, in bytes.

    On CUDA the allocator's peak; on Apple GPUs the driver's current
    allocation (read after a step, its high point); on the CPU the
    process's peak resident set.
    """
    import torch

    kind = device.split(":")[0]
    if kind == "cuda":
        return int(torch.cuda.max_memory_allocated(device))
    if kind == "mps":
        return int(torch.mps.driver_allocated_memory())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, kilobytes on Linux.
    return int(rss if sys.platform == "darwin" else rss * 1024)


def _cut_blocks(
    sims: Path, seed: int, per_simulation: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return training and held-out blocks cut from simulations `sims`.

    Every simulation's blocks are cut as the trainer cuts them
    (`stream.cut`); the last fifth of the simulations are held out.
    """
    from nowcastfoundation.finetune import stream

    settings = pd.concat(
        [pd.read_csv(p) for p in sorted(sims.glob("settings-*.csv"))]
    )
    ids = sorted(settings["outbreak"].astype(str).unique())
    held = max(1, len(ids) // 5)
    train = [b for _, b in stream.cut(sims, ids[:-held], seed, per_simulation)]
    valid = [b for _, b in stream.cut(sims, ids[-held:], seed, per_simulation)]
    return train, valid


def _batches(
    blocks: list[dict[str, Any]],
    batch_size: int,
    bias: bool,
    seed: int,
    mode: str = "train",
) -> tuple[Any, list[list[int]]]:
    """Return the trainer's dataset of `blocks` and its batches' indices."""
    from chronos.chronos2.dataset import DatasetMode

    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream

    sizes = np.array([int(b["context"].shape[0]) for b in blocks])
    lengths = np.array([b["prediction_length"] for b in blocks])
    rng = np.random.default_rng(seed)
    plan = ft.plan_by_length(lengths, sizes, batch_size, rng, ft.MAX_SERIES)
    kind = DatasetMode.TRAIN if mode == "train" else DatasetMode.VALIDATION
    data = stream.ByLength(blocks, batch_size, kind, bias)
    return data, [indices for _, indices in plan]


def _loss(
    model: Any, batch: dict[str, Any], accepted: frozenset[str], device: str
) -> Any:
    """Return the model's loss on a batch.

    The rows' places must be assigned (`series_bias.assigned`) around the
    call and, while training, its backward, which recomputes the bias.
    """
    import torch

    inputs = {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in batch.items()
        if k in accepted
    }
    return model(**inputs).loss


def _held_out(
    model: Any,
    data: Any,
    plan: list[list[int]],
    accepted: frozenset[str],
    device: str,
    precision: str,
) -> float:
    """Return the mean loss over the held-out batches, without gradients."""
    import torch

    from nowcastfoundation.backends import chronos2

    model.eval()
    losses = []
    with torch.no_grad(), chronos2.training_autocast(device, precision):
        for indices in plan:
            batch = data._build_batch(indices)
            with series_bias.assigned(model, batch.get("series_rows")):
                losses.append(float(_loss(model, batch, accepted, device)))
    model.train()
    return float(np.mean(losses))


def spike(
    sims: Path,
    out: Path,
    size: str = "small",
    steps: int = 300,
    batch_size: int = 512,
    lr: float = 1e-4,
    bias_lr: float = 1e-3,
    bias: bool = True,
    seed: int = 1,
    per_simulation: int = 8,
    device: str | None = None,
    precision: str = "auto",
    recompute_above: int | None = None,
) -> dict[str, Any]:
    """Fine-tune Chronos-3 of `size` for `steps` steps; return the record.

    The blocks are cut from `sims` (`_cut_blocks`), batched as the trainer
    batches them, and each step is one batch, with the gradients clipped
    as the trainer clips them (`stream.finite_step`). The record, also
    written to `out`, holds each step's loss, the held-out loss before
    and after, the steps per minute and the peak memory.
    """
    import torch

    from nowcastfoundation import group_attention as ga
    from nowcastfoundation.backends import chronos2
    from nowcastfoundation.backends.chronos3 import (
        MODELS,
        REVISIONS,
        frame_features_on_cpu,
    )
    from nowcastfoundation.chronos3 import group_attention
    from nowcastfoundation.finetune import stream

    device = chronos2.torch_device(device)
    if device.startswith("mps"):
        frame_features_on_cpu()
    precision = chronos2.training_precision(device, precision)
    torch.manual_seed(seed)
    start = time.monotonic()
    train, valid = _cut_blocks(sims, seed, per_simulation)
    cut_s = time.monotonic() - start
    from chronos.chronos3.model import Chronos3Model

    model = Chronos3Model.from_pretrained(
        MODELS[size], revision=REVISIONS[size], dtype=torch.float32
    ).to(device)
    group_attention.install(
        model, ga.Settings.from_env(recompute_above=recompute_above)
    )
    model = lora_model(model, bias)
    model.train()
    accepted = accepted_inputs()
    optimiser = stream.make_optimiser(model, lr, bias_lr if bias else 0.0)
    params = [p for p in model.parameters() if p.requires_grad]
    scaler = chronos2.grad_scaler(device, precision)
    # Every batch carries its rows: the group attention runs by place.
    data, plan = _batches(train, batch_size, True, seed)
    vdata, vplan = _batches(valid, batch_size, True, seed, "validation")
    before = _held_out(model, vdata, vplan, accepted, device, precision)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    history: list[dict[str, Any]] = []
    peak = 0
    tick = time.monotonic()
    for step in range(steps):
        indices = plan[step % len(plan)]
        batch = data._build_batch(indices)
        # Assigned through backward, which recomputes the bias.
        with series_bias.assigned(model, batch.get("series_rows")):
            with chronos2.training_autocast(device, precision):
                loss = _loss(model, batch, accepted, device).float()
            scaled = scaler.scale(loss) if scaler.is_enabled() else loss
            scaled.backward()
        value = float(loss.detach())
        stream.finite_step(params, optimiser, value, scaler)
        peak = max(peak, _peak_memory(device))
        history.append(
            {
                "step": step + 1,
                "loss": value,
                "series": int(batch["context"].shape[0]),
                "tokens": int(batch["context"].shape[1]),
            }
        )
        if (step + 1) % 25 == 0:
            recent = np.mean([h["loss"] for h in history[-25:]])
            rate = (step + 1) / ((time.monotonic() - tick) / 60)
            print(
                f"step {step + 1}: loss {recent:.4f}, {rate:.1f} steps/min",
                flush=True,
            )
    train_s = time.monotonic() - tick
    after = _held_out(model, vdata, vplan, accepted, device, precision)
    first = float(np.mean([h["loss"] for h in history[: max(1, steps // 10)]]))
    last = float(np.mean([h["loss"] for h in history[-max(1, steps // 10) :]]))
    record = {
        "size": size,
        "revision": REVISIONS[size],
        "device": device,
        "precision": precision,
        "steps": steps,
        "batch_size": batch_size,
        "bias": bias,
        "lr": lr,
        "train_blocks": len(train),
        "held_out_blocks": len(valid),
        "cut_s": round(cut_s, 1),
        "train_s": round(train_s, 1),
        "steps_per_min": round(steps / (train_s / 60), 2),
        "peak_memory_gb": round(peak / 2**30, 2),
        "train_loss_first_tenth": first,
        "train_loss_last_tenth": last,
        "held_out_before": before,
        "held_out_after": after,
        "max_series": max(h["series"] for h in history),
        "history": history,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    return record


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(
        prog="python -m nowcastfoundation.chronos3.finetune"
    )
    parser.add_argument("sims", type=Path, help="the simulations' folder")
    parser.add_argument("out", type=Path, help="the record's JSON file")
    parser.add_argument("--size", default="small")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-bias", action="store_true")
    parser.add_argument("--per-simulation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", default="auto")
    parser.add_argument("--recompute-above", type=int, default=None)
    args = parser.parse_args(argv)
    record = spike(
        args.sims,
        args.out,
        size=args.size,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        bias=not args.no_bias,
        seed=args.seed,
        per_simulation=args.per_simulation,
        device=args.device,
        precision=args.precision,
        recompute_above=args.recompute_above,
    )
    print(json.dumps({k: v for k, v in record.items() if k != "history"}))


if __name__ == "__main__":
    main()
