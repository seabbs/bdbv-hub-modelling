# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The Chronos-3 backend: its sizes, weights and inference options.

A `Chronos3Weights` names a Chronos-3 size at a pinned revision, an
optional LoRA adapter and the inference options (`InferenceOptions`).
Given as a `FoundationModel`'s checkpoint, or named by a fine-tuned
checkpoint's `backend` (`BACKENDS`), `forecaster._chronos` loads it with
`load`, and every other step of a forecast (the blocks, the passes of
`backends.chronos2._predict`, the quantiles kept and the copula) runs as
for Chronos-2.

The pipeline groups each pass's series as Chronos-2's does: every group
of a pass attends only within itself (`cross_learning` off). Its group
attention runs from the rows' groups and observed steps rather than a
dense mask (`nowcastfoundation.chronos3.group_attention`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BACKENDS",
    "CHRONOS2",
    "MODELS",
    "REVISIONS",
    "SIZES",
    "Chronos3Weights",
    "InferenceOptions",
    "adapter_settings",
    "code_digest",
    "frame_features_on_cpu",
    "load",
    "model_name",
    "weights_of",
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

CHRONOS2: Final = "chronos2"
"""The backend of Chronos-2, and of a checkpoint that names none."""

BACKENDS: Final = (CHRONOS2, *(f"chronos3-{size}" for size in SIZES))
"""The backends a model fine-tunes and forecasts with: Chronos-2 or a
Chronos-3 size (`chronos3-<size>`)."""


def size_of(backend: str) -> str:
    """Return the Chronos-3 size `backend` names."""
    if backend not in BACKENDS or backend == CHRONOS2:
        raise ValueError(
            f"{backend!r} is not a Chronos-3 backend: one of {BACKENDS[1:]}"
        )
    return backend.removeprefix("chronos3-")


@dataclass(frozen=True)
class InferenceOptions:
    """The options of `Chronos3Pipeline.predict` a forecast runs with.

    Upstream's defaults (chronos-forecasting 3.0.0), but for
    `cross_learning`, which our blocks need off.

    Attributes
    ----------
    cross_learning : bool
        Off, where upstream's is on. On puts every row of a call in one
        group. Our passes pack many blocks (`backends.chronos2._passes`),
        each its own group, so a block's forecast must not depend on the
        other blocks of its pass.
    symmetric_averaging : bool
        On, as upstream: the forecast is averaged with that of the
        negated series where the context has no zero.
    context_upsampling : bool
        On, as upstream: a history of up to 1,024 steps is upsampled
        before the forecast.
    trend_differencing : bool
        Off, as upstream.
    clip_nonnegative : bool
        On, as upstream: rows that are never negative get no negative
        quantile.
    snap_integers : bool
        On, as upstream: rows of integers get integer quantiles.
    nan_context_fallback : str or None
        `"zero"`, as upstream: a row with no observed step is read as
        zeros.
    """

    cross_learning: bool = False
    symmetric_averaging: bool = True
    context_upsampling: bool = True
    trend_differencing: bool = False
    clip_nonnegative: bool = True
    snap_integers: bool = True
    nan_context_fallback: str | None = "zero"

    def kwargs(self) -> dict[str, Any]:
        """Return the options as `Chronos3Pipeline.predict`'s arguments."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Chronos3Weights:
    """A Chronos-3 size, its revision, an optional adapter and the options.

    Given as a `FoundationModel`'s checkpoint, `forecaster._chronos`
    loads it with `load`. Its repr keys the forecasts and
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
    calls Chronos-2's. It runs with any autocast around the call turned
    off, at the precision the weights load in, as upstream runs.
    """
    import torch
    from chronos import Chronos3Pipeline

    class OptionedPipeline(Chronos3Pipeline):  # type: ignore[misc]
        options: InferenceOptions = InferenceOptions()

        def predict_quantiles(
            self, inputs: Any, *args: Any, **kwargs: Any
        ) -> Any:
            kind = self.model.device.type
            with torch.autocast(kind, enabled=False):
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

    The weights load as upstream loads them: fp32 off CUDA, the
    checkpoint's fp16 on CUDA, whose residual stream Chronos-3 keeps in
    fp32; the forecast runs at that precision (`_pipeline_class`). The group
    attention runs from the rows' groups (`chronos3.group_attention`),
    and an adapter, with any series bias it holds, loads on top. The
    pipeline's `cache_identity` keys the quantiles kept: the weights and
    the Chronos-3 code (`code_digest`). On an Apple GPU the frame token's
    features run on the CPU (`frame_features_on_cpu`).
    """
    from nowcastfoundation import place_scale
    from nowcastfoundation.backends.chronos2 import (
        apply_threads,
        torch_device,
    )
    from nowcastfoundation.chronos3 import group_attention
    from nowcastfoundation.chronos3 import series_bias as bias3

    start = time.monotonic()
    apply_threads()
    device = torch_device(device)
    if device.startswith("mps"):
        frame_features_on_cpu()
    cls = _pipeline_class()
    pipeline = cls.from_pretrained(
        weights.model, revision=weights.revision, device_map=device
    )
    model = pipeline.model
    group_attention.install(model)
    if weights.adapter is not None:
        model = bias3.load_adapter(model, weights.adapter)
        # The input scaling the checkpoint trained with (`place_scale`).
        place_scale.apply(model, place_scale.adapter_mode(weights.adapter))
        pipeline = cls(model=model)
    pipeline.options = weights.options
    # Its forecasts' memory (`memory.scaled`).
    pipeline.backend = f"chronos3-{weights.size}"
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


def weights_of(backend: str, adapter: str | None = None) -> Any:
    """Return the `Chronos3Weights` of a Chronos-3 `backend` and adapter.

    An adapter forecasts with the context upsampling its settings record
    (`finetune.stream.backend_settings`), upstream's default where they
    record none.
    """
    options = InferenceOptions()
    if adapter is not None:
        found = adapter_settings(adapter)
        upsampling = bool(found.get("context_upsampling", True))
        options = dataclasses.replace(options, context_upsampling=upsampling)
    return Chronos3Weights(size_of(backend), options=options, adapter=adapter)


def adapter_settings(adapter: str | Path) -> dict[str, Any]:
    """Return the training settings of the checkpoint in `adapter`.

    Its settings.json beside the adapter (a release) or in the folder
    above (a training segment's); empty if neither reads.
    """
    adapter = Path(adapter)
    for where in (adapter, adapter.parent):
        try:
            found = json.loads((where / "settings.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(found, dict):
            return found
    return {}


def model_name(size: str, layout: str = "ragged") -> str:
    """Return the registered name of zero-shot Chronos-3 of `size`."""
    suffix = "" if layout == "ragged" else f"_{layout}"
    return f"foundation_zeroshot_chronos3_{size}{suffix}"
