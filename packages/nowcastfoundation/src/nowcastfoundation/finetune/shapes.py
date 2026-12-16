# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Training batches padded to a few fixed shapes, for a compiled step.

A training step's batch has as many series as its blocks hold and a
context as wide as its observed patches (`stream.trim_context`), so no
two steps need share a shape. `torch.compile` builds one program a shape,
so the trainer pads each batch to the smallest of a few series counts
(`series_buckets`, geometric up to the largest step) and its context to a
multiple of `WIDTH_STEP`. The padded series are all missing, in a group
of their own and outside the loss, and the extra context patches are
missing in every series, so Chronos-2 masks both; `pad_batch` scales the
loss back to its batch's series (`loss_scale`), as Chronos-2's loss is a
mean over the batch's series. The loss and gradients are the batch's to
floating point rounding; compiled, the step's attention dropout draws
other masks than the uncompiled step's, so a compiled run trains on the
same batches with other dropout draws, and its settings record it.

`resolve_compile` turns the trainer's `--compile` into whether to
compile: `auto` compiles on CUDA alone, where it pays (on MPS and the
CPU the step runs as it is, unpadded).
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

SERIES_STEP: Final = 16
"""A bucket is a whole number of these series."""

GROWTH: Final = 1.25
"""Each bucket is at most this many times the one before."""

FIRST: Final = 64
"""The smallest bucket."""

WIDTH_STEP: Final = 128
"""A padded batch's context is a whole number of these steps (8 of
Chronos-2's patches)."""

COMPILE_CHOICES: Final = ("auto", "on", "off")
"""The trainer's `--compile`."""


def series_buckets(most: int) -> tuple[int, ...]:
    """Return the series counts batches are padded to, up to `most`.

    From `FIRST`, each `GROWTH` times the last rounded up to
    `SERIES_STEP`, the last at least `most`.
    """
    out = [FIRST]
    while out[-1] < most:
        nxt = int(np.ceil(out[-1] * GROWTH / SERIES_STEP)) * SERIES_STEP
        out.append(max(nxt, out[-1] + SERIES_STEP))
    return tuple(out)


def bucket(series: int, buckets: tuple[int, ...]) -> int | None:
    """Return the smallest bucket that holds `series`, None if none does."""
    return next((b for b in buckets if b >= series), None)


def resolve_compile(value: str, device: str) -> bool:
    """Return whether the trainer compiles its step on `device`.

    `on` and `off` say; `auto` compiles on CUDA alone.
    """
    if value not in COMPILE_CHOICES:
        raise ValueError(f"--compile {value}: one of {COMPILE_CHOICES}")
    if value == "auto":
        return str(device).split(":")[0] == "cuda"
    return value == "on"


def pad_batch(batch: dict[str, Any], series: int, width: int) -> dict[str, Any]:
    """Return `batch` padded to `series` series and a multiple of `width`.

    The context is left-padded with missing steps to a whole number of
    `width`, then every tensor gets missing series up to `series`, in a
    group after the batch's; with the series bias, their rows are a place
    of their own with no parent. `loss_scale` is the padded series over
    the batch's, by which Chronos-2's mean loss over the padded batch is
    the batch's own.
    """
    import torch

    context = batch["context"]
    n, length = context.shape
    wide = -(-length // width) * width
    out = dict(batch)
    padded = torch.full((series, wide), float("nan"), dtype=context.dtype)
    padded[:n, wide - length :] = context
    out["context"] = padded
    for key in ("future_target", "future_covariates"):
        value = batch.get(key)
        if value is None:
            continue
        full = torch.full(
            (series, value.shape[1]), float("nan"), dtype=value.dtype
        )
        full[:n] = value
        out[key] = full
    groups = batch["group_ids"]
    out["group_ids"] = torch.cat(
        [groups, torch.full((series - n,), int(groups.max()) + 1).to(groups)]
    )
    if batch.get("series_rows") is not None:
        from nowcastfoundation import series_bias

        rows = np.asarray(batch["series_rows"])
        extra = np.stack(
            [
                np.full(series - n, int(rows[0].max()) + 1),
                np.full(series - n, -1),
                np.full(series - n, series_bias.LAG),
            ]
        )
        out["series_rows"] = np.concatenate([rows, extra], axis=1)
    out["loss_scale"] = series / n
    return out
