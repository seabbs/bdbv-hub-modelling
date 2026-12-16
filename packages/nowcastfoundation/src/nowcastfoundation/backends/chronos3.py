# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The Chronos-3 backend: its sizes, weights and inference options.

A `Chronos3Weights` names a Chronos-3 size at a pinned revision, an
optional LoRA adapter and the inference options (`InferenceOptions`).
Given as a `FoundationModel`'s checkpoint, it is loaded by `load` once
`dispatch` has routed `forecaster._chronos` to it, and every other step
of a forecast (the blocks, the passes of `backends.chronos2._predict`,
the quantiles kept and the copula) runs as for Chronos-2. Chronos-2
stays the default: the forecaster's code is not changed, so no model
list, fit key or stage key of Chronos-2 changes, and no registered model
uses Chronos-3 until `register_models` is called, which calls
`dispatch`.

The pipeline groups each pass's series as Chronos-2's does: every group
of a pass attends only within itself (`cross_learning` off). Its group
attention runs from the rows' groups and observed steps rather than a
dense mask (`nowcastfoundation.chronos3.group_attention`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Final

__all__ = [
    "MODELS",
    "REVISIONS",
    "SIZES",
    "Chronos3Weights",
    "InferenceOptions",
    "code_digest",
    "dispatch",
    "frame_features_on_cpu",
    "load",
    "model_name",
    "register_models",
]

log = logging.getLogger(__name__)

SIZES: Final = ("tiny", "mini", "small", "base", "large")
"""Chronos-3's sizes, smallest first: 25M, 46M, 156M, 473M and 1.5B
parameters."""

MODELS: Final = {size: f"amazon/chronos-3-{size}" for size in SIZES}
"""Each size's Hugging Face checkpoint."""

REVISIONS: Final = {
    "tiny": "2e83f1493447bff4ff28c9e810298afca3d52273",
    "mini": "5cb6b99d5bc3d8c2817dd54045e683835aba4746",
    "small": "807c03969daac1d7048aa2af2b7dadcee11d4747",
    "base": "82143e8cca0640097599f53020829e66423e1f20",
    "large": "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
}
"""Each checkpoint's commit, pinned so runs are reproducible."""


@dataclass(frozen=True)
class InferenceOptions:
    """The options of `Chronos3Pipeline.predict` a forecast runs with.

    Each is chosen for our blocks rather than taken from the pipeline,
    whose defaults suit single benchmark series.

    Attributes
    ----------
    cross_learning : bool
        Off. The pipeline's default puts every row of a pass in one
        group. Our passes pack many blocks (`backends.chronos2._passes`),
        each its own group, as Chronos-2 forecasts them, so a block's
        forecast does not depend on the other blocks of its pass.
    symmetric_averaging : bool
        Off. Averaging with the forecast of the negated series doubles a
        pass's compute, and a fine-tuned model never sees negated counts
        in training. Off for zero-shot too, so the zero-shot and
        fine-tuned models forecast on one path and their difference is
        the fine-tuning alone. It is skipped anyway on rows whose context
        has a zero, as most count rows do.
    context_upsampling : bool
        Off. Upsampling repeats each step of a history up to 1,024 steps
        four times, which most of our blocks are, at up to four times
        the compute; it changes the time scale a lag row and the series
        bias are read on, and training never upsamples.
    trend_differencing : bool
        Off, as in `predict`; training never differences.
    clip_nonnegative : bool
        On. Counts and lag rows are non-negative, so it sets only
        impossible negative quantiles to zero.
    snap_integers : bool
        Off. Rounding the quantiles of integer-valued rows ties levels,
        which the copula's draws between levels
        (`nowcastutils.trajectories.couple`) and its PIT scores read as
        point masses; Chronos-2's quantiles are never rounded.
    nan_context_fallback : str or None
        None: a row with no observed step gets the model's own forecast,
        as with Chronos-2, rather than zero.
    """

    cross_learning: bool = False
    symmetric_averaging: bool = False
    context_upsampling: bool = False
    trend_differencing: bool = False
    clip_nonnegative: bool = True
    snap_integers: bool = False
    nan_context_fallback: str | None = None

    def kwargs(self) -> dict[str, Any]:
        """Return the options as `Chronos3Pipeline.predict`'s arguments."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Chronos3Weights:
    """A Chronos-3 size, its revision, an optional adapter and the options.

    Given as a `FoundationModel`'s checkpoint, `forecaster._chronos`
    loads it with `load` (`dispatch`). Its repr keys the forecasts and
    quantiles kept, so it names everything that changes them: the size,
    revision, adapter and options.

    Attributes
    ----------
    size : str
        One of `SIZES`.
    revision : str
        The checkpoint's commit, `REVISIONS[size]` by default.
    adapter : str or None
        A folder holding a LoRA adapter to load, None for zero-shot.
    options : InferenceOptions
        The inference options.
    """

    size: str = "small"
    revision: str = ""
    adapter: str | None = None
    options: InferenceOptions = field(default_factory=InferenceOptions)

    def __post_init__(self) -> None:
        """Check the size; take its pinned revision if none is given."""
        if self.size not in SIZES:
            raise ValueError(
                f"Chronos-3 size {self.size!r} is not one of {SIZES}"
            )
        if not self.revision:
            object.__setattr__(self, "revision", REVISIONS[self.size])

    @property
    def model(self) -> str:
        """The Hugging Face checkpoint."""
        return MODELS[self.size]

    @property
    def tag(self) -> str:
        """The weights' name in logs: `chronos-3-<size>`."""
        return f"chronos-3-{self.size}"


def code_digest() -> str:
    """Return a digest of the Chronos-3 code a forecast runs.

    The parts `load` reaches (`nowcastutils.codekey.parts`), so the
    quantiles kept of Chronos-3 forecasts change with its code, which the
    `chronos-quantiles` stage of Chronos-2 does not reach.
    """
    from nowcastutils import codekey

    found = codekey.parts(
        [
            "nowcastfoundation.backends.chronos3:load",
            "nowcastfoundation.backends.chronos2:_predict",
        ],
        registries=False,
    )
    return codekey.parts_digest(found)


def _pipeline_class() -> Any:
    """Return `Chronos3Pipeline` with its forecasts at our options.

    `predict_quantiles` gives `predict` the pipeline's `options` unless
    a call names them, so `backends.chronos2._predict` calls it as it
    calls Chronos-2's.
    """
    from chronos import Chronos3Pipeline

    class OptionedPipeline(Chronos3Pipeline):  # type: ignore[misc]
        options: InferenceOptions = InferenceOptions()

        def predict_quantiles(
            self, inputs: Any, *args: Any, **kwargs: Any
        ) -> Any:
            return super().predict_quantiles(
                inputs, *args, **{**self.options.kwargs(), **kwargs}
            )

    return OptionedPipeline


def frame_features_on_cpu() -> None:
    """Compute the frame token's context features on the CPU from MPS.

    `chronos.chronos3.text_layers.context_scale_features` counts steps in
    float64, which Apple GPUs do not have (chronos-forecasting 3.0.0,
    upstream issue 564). From an MPS tensor it then runs on the CPU, in
    float64 as on any other device, so the features are the same; other
    devices run it as before. Called again, it does nothing.
    """
    from chronos.chronos3 import text_layers

    original = text_layers.context_scale_features
    if getattr(original, "on_cpu_from_mps", False):
        return

    def features(context: Any, scale: Any) -> Any:
        if context.device.type != "mps":
            return original(context, scale)
        return original(context.cpu(), scale.cpu()).to(context.device)

    features.on_cpu_from_mps = True  # type: ignore[attr-defined]
    text_layers.context_scale_features = features


def load(weights: Chronos3Weights, device: str | None = None) -> Any:
    """Return a Chronos-3 pipeline of `weights` on the torch device.

    The weights load in fp32 where the device's inference precision is
    fp32 (`chronos2.inference_precision`), else in the checkpoint's fp16,
    whose residual stream Chronos-3 keeps in fp32; the forecast runs at
    the inference precision either way (`chronos2.autocast`). The group
    attention runs from the rows' groups (`chronos3.group_attention`),
    and an adapter, with any series bias it holds, loads on top. The
    pipeline's `cache_identity` keys the quantiles kept: the weights and
    the Chronos-3 code (`code_digest`). On an Apple GPU the frame token's
    features run on the CPU (`frame_features_on_cpu`).
    """
    import torch

    from nowcastfoundation.backends.chronos2 import (
        apply_threads,
        inference_precision,
        torch_device,
    )
    from nowcastfoundation.chronos3 import group_attention
    from nowcastfoundation.chronos3 import series_bias as bias3

    start = time.monotonic()
    apply_threads()
    device = torch_device(device)
    if device.startswith("mps"):
        frame_features_on_cpu()
    dtype = torch.float32 if inference_precision(device) == "fp32" else None
    cls = _pipeline_class()
    pipeline = cls.from_pretrained(
        weights.model,
        revision=weights.revision,
        device_map=device,
        **({"dtype": dtype} if dtype is not None else {}),
    )
    model = pipeline.model
    group_attention.install(model)
    if weights.adapter is not None:
        model = bias3.load_adapter(model, weights.adapter)
        pipeline = cls(model=model)
    pipeline.options = weights.options
    digest = hashlib.sha256(
        f"{weights!r}|{code_digest()}".encode()
    ).hexdigest()[:16]
    pipeline.cache_identity = f"{weights!r}#{digest}"
    log.info(
        "%s loaded on %s in %.1f s",
        weights.tag,
        device,
        time.monotonic() - start,
    )
    return pipeline


def dispatch() -> None:
    """Route `forecaster._chronos` to `load` for `Chronos3Weights`.

    The forecaster's functions load their pipeline through the module's
    `_chronos`, which this replaces in this process with a cached
    function that loads `Chronos3Weights` with `load` and anything else
    with the forecaster's own. Called again, it does nothing.
    """
    import functools

    from nowcastfoundation import forecaster

    if getattr(forecaster._chronos, "routes_chronos3", False):
        return
    original = forecaster._chronos

    @functools.cache
    def routed(checkpoint: Any = None) -> Any:
        if isinstance(checkpoint, Chronos3Weights):
            return load(checkpoint)
        return original(checkpoint)

    routed.routes_chronos3 = True  # type: ignore[attr-defined]
    forecaster._chronos = routed


def model_name(size: str, layout: str = "ragged") -> str:
    """Return the registered name of zero-shot Chronos-3 of `size`."""
    suffix = "" if layout == "ragged" else f"_{layout}"
    return f"foundation_zeroshot_chronos3_{size}{suffix}"


def _zeroshot3(name: str, size: str, layout: str) -> Any:
    from nowcastfoundation import forecaster

    return forecaster._zeroshot(
        name,
        layout,
        checkpoint=Chronos3Weights(size),  # type: ignore[arg-type]
    )


def register_models(sizes: tuple[str, ...] = SIZES) -> list[str]:
    """Register zero-shot Chronos-3 models of `sizes`, ragged layout.

    Each builds the blocks `foundation_zeroshot` builds, with Chronos-3
    of its size for Chronos-2. Not registered on import, so no model
    list, fit key or stage of Chronos-2 changes; a run that compares
    them calls this first (`dispatch`). Returns their names.
    """
    from nowcastutils.base import register_model

    dispatch()
    names = []
    for size in sizes:
        name = model_name(size)
        register_model(
            name,
            partial(_zeroshot3, name, size, "ragged"),
            f"Chronos-3 {size} zero-shot on the hub target's releases, "
            "ragged layout, in the fine-tuned model's blocks.",
            fitted=True,
            paper_only=True,
            replace=True,
        )
        names.append(name)
    return names
