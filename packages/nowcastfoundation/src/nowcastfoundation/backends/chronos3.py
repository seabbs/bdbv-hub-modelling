# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Chronos-3: its sizes, weights and inference options.

A `Weights` names a Chronos-3 size at a pinned revision, an optional
LoRA adapter and the inference options (`InferenceOptions`).
`forecaster._chronos` loads it with `load`; the passes of
`backends.runtime._predict` run the pipeline.

Each block of a pass attends only within itself (`cross_learning`
off), and its group attention runs one group per place, from the rows
each pass is given (`nowcastfoundation.group_attention`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

__all__ = [
    "HEAD_TOKENS",
    "MODELS",
    "REVISIONS",
    "SIZE",
    "SIZES",
    "SIZE_ENV",
    "InferenceOptions",
    "Weights",
    "adapter_settings",
    "check_adapter_base",
    "code_digest",
    "frame_features_on_cpu",
    "head_windows_per_call",
    "load",
    "load_dtype",
    "size_setting",
    "weights_of",
    "window_quantiles",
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

SIZE: Final = "base"
"""The size fine-tuned and forecast with unless a run names another."""

SIZE_ENV: Final = "CHRONOS_SIZE"
"""The environment variable that sets the size zero-shot forecasts run at
and whose run's release `"latest"` loads (`size_setting`): `tiny` in CI,
which cannot run `base`."""


def size_setting() -> str:
    """Return the size forecasts run at: `SIZE_ENV` when set, else `SIZE`.

    Raises
    ------
    ValueError
        If `SIZE_ENV` names no size of `SIZES`.
    """
    size = os.environ.get(SIZE_ENV) or SIZE
    if size not in SIZES:
        raise ValueError(f"{SIZE_ENV}={size!r} is not one of {SIZES}.")
    return size


@dataclass(frozen=True)
class InferenceOptions:
    """The options of `Chronos3Pipeline.predict` a forecast runs with.

    Upstream's defaults (chronos-forecasting 3.0.0), but for
    `cross_learning`, which our blocks need off.

    Attributes
    ----------
    cross_learning : bool
        Off, where upstream's is on. On puts every row of a call in one
        group. Our passes pack many blocks (`backends.runtime._passes`),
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
class Weights:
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
    scale : str
        How the inputs are scaled (`place_scale.MODES`): `place` by
        default, a place's rows on one loc and scale; an adapter's is the
        one it trained with (`place_scale.adapter_mode`).
    """

    size: str = SIZE
    revision: str = ""
    adapter: str | None = None
    options: InferenceOptions = field(default_factory=InferenceOptions)
    scale: str = "place"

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


HEAD_TOKENS: Final = 2**19
"""Most aggregation-head tokens of one model call.

The head runs every row of a pass, its lag rows too, over every window:
rows x windows x (its queries and the output patches) tokens, each
through a feed-forward layer of `d_ff` (4,096 in `base`). The German
ragged block of 4,998 rows with its 57 windows and 5 output patches is
2.28 million tokens, a 17.4 GiB activation in bf16; at this many tokens
one is 4 GiB, about the encoder's over that block."""


def head_windows_per_call(rows: int, patches: int, tokens: int) -> int:
    """Return the windows a model call takes within `tokens` head tokens.

    For a pass of `rows` rows and `patches` output patches; at least one.
    """
    from chronos.chronos3.aggregation import AGGREGATIONS

    return max(1, tokens // (rows * (len(AGGREGATIONS) + patches)))


def code_digest() -> str:
    """Return a digest of the code a forecast runs.

    The parts `load` and `_predict` reach (`nowcastutils.codekey.parts`),
    so the quantiles kept of forecasts change with that code.
    """
    from nowcastutils import codekey

    found = codekey.parts(
        [
            "nowcastfoundation.backends.chronos3:load",
            "nowcastfoundation.backends.runtime:_predict",
        ],
        registries=False,
    )
    return codekey.parts_digest(found)


def _pipeline_class() -> Any:
    """Return `Chronos3Pipeline` with its forecasts at our options.

    `predict_quantiles` gives `predict` the pipeline's `options` unless
    a call names them. It runs with any autocast around the call turned
    off, at the precision the weights load in, as upstream runs.
    """
    import torch
    from chronos import Chronos3Pipeline

    class OptionedPipeline(Chronos3Pipeline):  # type: ignore[misc]
        options: InferenceOptions = InferenceOptions()
        windows: Any = None
        """Masks of forecast steps, `[K, H]`, whose totals a pass with
        `aggregation="sum"` gives in place of its one mask's
        (`window_quantiles`)."""

        def _predict_step(
            self,
            context: Any,
            group_ids: Any,
            future_covariates: Any,
            num_output_patches: int,
            text: Any = None,
            aggregation: str | None = None,
            aggregation_mask: Any = None,
        ) -> Any:
            if self.windows is None or aggregation != "sum":
                return super()._predict_step(
                    context,
                    group_ids,
                    future_covariates,
                    num_output_patches,
                    text=text,
                    aggregation=aggregation,
                    aggregation_mask=aggregation_mask,
                )
            from chronos.chronos3.aggregation import AGGREGATIONS

            size = num_output_patches * self.model_output_patch_size
            future_covariates = future_covariates[..., :size]
            future_covariates = torch.nn.functional.pad(
                future_covariates,
                (0, size - future_covariates.shape[-1]),
                value=torch.nan,
            )
            masks = torch.as_tensor(self.windows, device=context.device)
            masks = masks.float().expand(len(context), -1, -1)
            # The head's tokens grow with rows x windows: the windows go
            # to the model a share at a time (`HEAD_TOKENS`), each
            # window's total its own, so the same as in one call.
            per = head_windows_per_call(
                len(context), num_output_patches, HEAD_TOKENS
            )
            if per < masks.shape[1]:
                log.info(
                    "aggregation head: %d rows, %d windows, %d a call",
                    len(context),
                    masks.shape[1],
                    per,
                )
            parts = []
            for at in range(0, masks.shape[1], per):
                with self._compile_scope(len(context)):
                    output = self.model(
                        context=context,
                        group_ids=group_ids,
                        future_covariates=future_covariates,
                        num_output_patches=num_output_patches,
                        aggregation_mask=masks[:, at : at + per],
                    )
                # (rows, windows, aggregations, quantiles): the sums.
                parts.append(
                    output.aggregate_preds[:, :, AGGREGATIONS.index("sum")]
                )
                del output
            # To the (rows, quantiles, steps) of a forecast, a window a
            # step.
            totals = torch.cat(parts, dim=1)
            return totals.transpose(1, 2).to(context)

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


def load_dtype(device: str) -> Any:
    """Return the dtype the weights load in on `device`, None for upstream's.

    On CUDA, the device's precision (`runtime.inference_precision`), so
    the forecast runs in the precision its provenance records; elsewhere
    upstream's fp32.
    """
    import torch

    from nowcastfoundation.backends import runtime

    if not device.startswith("cuda"):
        return None
    return {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[runtime.inference_precision(device)]


def load(weights: Weights, device: str | None = None) -> Any:
    """Return a Chronos-3 pipeline of `weights` on the torch device.

    The weights load in fp32 off CUDA and in the device's precision on
    CUDA (`load_dtype`); the forecast runs at that precision
    (`_pipeline_class`). The group attention runs one group per block
    (`group_attention`), and an
    adapter, with any hierarchy bias it holds, loads on top. The
    pipeline's `cache_identity` keys the quantiles kept: the weights and
    the Chronos-3 code (`code_digest`). On an Apple GPU the frame token's
    features run on the CPU (`frame_features_on_cpu`).
    """
    from nowcastfoundation import group_attention, place_scale, series_bias
    from nowcastfoundation.backends.runtime import (
        apply_threads,
        torch_device,
    )

    start = time.monotonic()
    apply_threads()
    device = torch_device(device)
    if device.startswith("mps"):
        frame_features_on_cpu()
    cls = _pipeline_class()
    dtype = load_dtype(device)
    pipeline = cls.from_pretrained(
        weights.model,
        revision=weights.revision,
        device_map=device,
        **({} if dtype is None else {"dtype": dtype}),
    )
    model = pipeline.model
    group_attention.install(model)
    if weights.adapter is not None:
        model = series_bias.load_adapter(model, weights.adapter)
        pipeline = cls(model=model)
    # The input scaling (`place_scale`): the checkpoint's, else place.
    place_scale.apply(model, weights.scale)
    pipeline.options = weights.options
    # Its forecasts' memory (`memory.scaled`).
    pipeline.size = weights.size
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


def window_quantiles(
    pipeline: Any,
    groups: Sequence[Any],
    horizon: int,
    windows: Any,
    levels: Any,
) -> list[Any]:
    """Return each group's targets' window totals at `levels`.

    The aggregation head's quantiles of the sum of each target row over
    each window of forecast steps (`windows`, `[K, horizon]` bool), every
    window in the same pass, as upstream's `predict_quantiles` with
    `aggregation="sum"` gives each alone: upstream's inputs, passes and
    processing, which for an aggregate leaves out symmetric averaging and
    upsampling. Per group `[targets, K, levels]`. The per-step forecast
    is not changed. A model server's worker has them predicted in its
    server (`served.Pipeline`).

    Raises
    ------
    ValueError
        If `windows` is not `[K, horizon]` or a window has no step.
    """
    import numpy as np

    from nowcastfoundation.backends.runtime import _predict

    masks = np.asarray(windows, dtype=bool)
    if masks.ndim != 2 or masks.shape[1] != horizon:
        raise ValueError(f"windows of shape {masks.shape}, not [K, {horizon}]")
    if not masks.any(1).all():
        raise ValueError("every window needs at least one step")
    from nowcastfoundation.backends import served

    if isinstance(pipeline, served.Pipeline):
        return pipeline.window_quantiles(groups, horizon, masks, levels)

    class Windowed:
        """The pipeline, each pass asking for the windows' totals."""

        model = pipeline.model

        @staticmethod
        def predict_quantiles(inputs: Any, **kwargs: Any) -> Any:
            return pipeline.predict_quantiles(
                inputs,
                **kwargs,
                aggregation="sum",
                aggregation_indices=[0],
            )

    pipeline.windows = masks
    try:
        return _predict(Windowed(), groups, horizon, np.asarray(levels))
    finally:
        pipeline.windows = None


def weights_of(
    adapter: str | Path | None = None, size: str | None = None
) -> Weights:
    """Return the `Weights` of a fine-tuned adapter, or zero-shot `size`.

    An adapter forecasts at the size and with the context upsampling its
    settings record (`finetune.stream.model_settings`); zero-shot runs
    upstream's options.
    """
    from nowcastfoundation import place_scale

    if adapter is None:
        return Weights(size or size_setting())
    found = adapter_settings(adapter)
    options = dataclasses.replace(
        InferenceOptions(),
        context_upsampling=bool(found.get("context_upsampling", False)),
    )
    return Weights(
        str(found.get("size", SIZE)),
        adapter=str(adapter),
        options=options,
        scale=place_scale.mode_of(found),
    )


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


def check_adapter_base(adapter: str | Path, where: str) -> None:
    """Raise unless the adapter in `adapter` was trained on Chronos-3.

    Its adapter_config.json's `base_model_name_or_path`, which PEFT
    writes from the model it trained on, must be one of `MODELS`.

    Parameters
    ----------
    adapter : str or pathlib.Path
        The adapter's directory.
    where : str
        Where the adapter was read from, for the error: a release, a Hub
        revision or a folder.

    Raises
    ------
    ValueError
        If the adapter names another base model, such as Chronos-2, or
        none.
    """
    try:
        config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    except (OSError, ValueError):
        config = {}
    found = (
        config.get("base_model_name_or_path")
        if isinstance(config, dict)
        else None
    )
    if found in MODELS.values():
        return
    known = ", ".join(MODELS.values())
    if found is None:
        raise ValueError(
            f"The adapter of {where} names no base model in its "
            f"adapter_config.json, so it is not a Chronos-3 adapter "
            f"({known})."
        )
    raise ValueError(
        f"The adapter of {where} was trained on {found}: it is not a "
        f"Chronos-3 adapter ({known}). Release a Chronos-3 checkpoint "
        "there; no other is loaded."
    )
