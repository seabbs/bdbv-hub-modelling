# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Device, precision and batched quantiles for the foundation model.

`_predict` gives groups of series (`nowcastfoundation.backends.Series`)
to the pipeline in forward passes of up to `chronos_batch()` rows
(`_passes`), a group over it or over `PASS_ROWS` alone in its pass, with
each row's place and parent (`series_bias.batch_rows`). A worker of a
pool on one CUDA card holds its share of the card for each pass
(`shared_pass`, `nowcastutils.workers.CardShare`).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np

from nowcastfoundation import delay_layer, series_bias
from nowcastfoundation.backends import Series

__all__ = [
    "CHRONOS_KEYS",
    "PASS_ROWS",
    "PRECISIONS",
    "apply_threads",
    "card_peak",
    "card_reserved",
    "check_cuda",
    "check_mask",
    "chronos_batch",
    "device_memory",
    "device_provenance",
    "free_cuda_cache",
    "grad_scaler",
    "inference_precision",
    "pass_estimate",
    "pass_kind",
    "reset_card_peak",
    "shared_pass",
    "torch_device",
    "training_autocast",
    "training_precision",
]

log = logging.getLogger(__name__)


def torch_device(device: str | None = None) -> str:
    """Return the torch device the model runs on, to train or predict.

    `device`, by default `DEVICE`: the workflow config names it
    (`forecast.device` for forecasting jobs, the trainer's `DEVICE`), and
    a caller outside the workflow passes one or sets `DEVICE`. It is
    never detected here.

    Raises
    ------
    ValueError
        If no device is given or set, or it is `auto`.
    """
    device = device or os.environ.get("DEVICE")
    if not device:
        raise ValueError(
            "no torch device: set DEVICE (cpu, cuda or mps; the workflow's "
            "`forecast.device`) or pass one"
        )
    if device == "auto":
        raise ValueError(
            "device auto is not allowed: name cpu, cuda or mps (the "
            "workflow config's `forecast.device`)"
        )
    return device


def check_cuda(device: str, available: Callable[[], bool]) -> None:
    """Stop at once if `device` is a CUDA one torch cannot reach.

    `available` is the probe (`torch.cuda.is_available`). A trainer calls
    this before it loads anything, so a missing driver library is named
    at the start rather than failing the first step.

    Raises
    ------
    RuntimeError
        If `device` is `cuda` (or `cuda:<n>`) and `available()` is False.
    """
    if device.startswith("cuda") and not available():
        raise RuntimeError(
            f"device {device}: torch finds no NVIDIA driver. Check that "
            "the system's libcuda.so.1 is on the loader path this Python "
            "uses (LD_LIBRARY_PATH), or name another DEVICE"
        )


PRECISIONS: Final = ("fp32", "fp16", "bf16", "auto")
"""Inference precisions (`PRECISION`) and training precisions
(`training_precision`)."""


def inference_precision(device: str, precision: str | None = None) -> str:
    """Return the precision the model forecasts in on `device`.

    `precision`, by default `PRECISION`, `auto` if unset, so every
    forecast takes its device's: fp32 on a CPU, where stored fits and
    submissions run. `auto` takes each device's
    half precision: fp16 on CUDA GPUs below compute capability 8 (fp16
    tensor cores, no bf16), bf16 on compute capability 8 and above and on
    Apple GPUs, fp32 on the CPU (bf16 ran about 5 times slower on a CPU
    without native bf16). fp16 moved relative WIS by under 0.06% on a GPU
    without bf16.

    Raises
    ------
    ValueError
        If the precision is not one of `PRECISIONS`.
    """
    precision = precision or os.environ.get("PRECISION") or "auto"
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} is not one of {PRECISIONS}")
    if precision != "auto":
        return precision
    kind = device.split(":")[0]
    if kind == "cuda":
        import torch

        major, _ = torch.cuda.get_device_capability(device)
        return "bf16" if major >= 8 else "fp16"
    return "bf16" if kind == "mps" else "fp32"


def device_provenance(device: str) -> dict[str, str]:
    """Return what a forecast on `device` ran on, to record beside it.

    The device's kind (cpu, cuda, mps), its precision
    (`inference_precision`), the machine type and, on CUDA, the GPU's
    name ("" elsewhere), recorded beside scores and in logs. Score keys
    hold neither: forecasts at another device or precision differ only at
    float rounding.
    """
    import platform

    kind = device.split(":")[0]
    gpu = ""
    if kind == "cuda":
        import torch

        gpu = torch.cuda.get_device_name(device)
    return {
        "device": kind,
        "precision": inference_precision(device),
        "machine": platform.machine(),
        "gpu": gpu,
    }


def training_precision(device: str, precision: str = "auto") -> str:
    """Return the precision the model fine-tunes in on `device`.

    `auto` takes each CUDA GPU's mixed precision: fp16 autocast below
    compute capability 8 (fp16 tensor cores, no bf16), with a gradient
    scaler (`grad_scaler`), and bf16 autocast on compute capability 8 and
    above. Elsewhere it is fp32: on the CPU, and on Apple GPUs, where
    mixed-precision training is untested. Either way the LoRA and bias
    weights, their gradients and the loss stay fp32. The fine-tuning
    config's `finetune.precision` sets it, apart from the inference
    precision (`PRECISION`).

    Raises
    ------
    ValueError
        If the precision is not one of `PRECISIONS`.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision {precision!r} is not one of {PRECISIONS}")
    if precision != "auto":
        return precision
    if device.split(":")[0] == "cuda":
        return inference_precision(device, "auto")
    return "fp32"


def training_autocast(device: str, precision: str) -> Any:
    """Return the context a training step's forward pass runs in.

    Autocast at `training_precision`'s half precision, or none at fp32,
    so an fp32 step runs exactly as without the setting.
    """
    precision = training_precision(device, precision)
    if precision == "fp32":
        return contextlib.nullcontext()
    import torch

    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type=device.split(":")[0], dtype=dtype)


def grad_scaler(device: str, precision: str) -> Any:
    """Return the gradient scaler for training at `precision` on `device`.

    Enabled only for fp16, whose small gradients would underflow
    unscaled; disabled (each call a no-op) for fp32 and bf16.
    """
    import torch

    precision = training_precision(device, precision)
    return torch.amp.GradScaler(
        device.split(":")[0], enabled=precision == "fp16"
    )


def apply_threads() -> None:
    """Set torch's CPU threads to `TORCH_THREADS`, if set (the rule's).

    Both pools: the intra-op one, and the inter-op one, which otherwise
    takes every core. The inter-op pool is fixed once torch has used it,
    so it keeps its size then.
    """
    n = os.environ.get("TORCH_THREADS", "").strip()
    if n:
        import torch

        torch.set_num_threads(int(n))
        with contextlib.suppress(RuntimeError):
            torch.set_num_interop_threads(int(n))


PASS_ROWS: Final = 128
"""Rows of a forecast pass: upstream's predict batch."""


def chronos_batch() -> int:
    """Return the rows of a forecast pass: `CHRONOS_BATCH`, or `PASS_ROWS`."""
    return int(os.environ.get("CHRONOS_BATCH") or PASS_ROWS)


CHRONOS_KEYS: Final = ("target", "past_covariates", "future_covariates")
"""The parts of a group the pipeline reads; the rest name its rows' places."""


def _chronos_input(group: Series) -> dict[str, Any]:
    """Return the parts of a group the pipeline reads (`CHRONOS_KEYS`)."""
    return {k: group[k] for k in CHRONOS_KEYS if k in group}


def _covariate_names(group: Series) -> list[str]:
    """Return a group's covariates in the order Chronos-3 stacks them.

    By name, those not known ahead first.
    """
    known = group.get("future_covariates", {})
    return sorted(
        group.get("past_covariates", {}), key=lambda n: (n in known, n)
    )


def _group_rows(group: Series) -> np.ndarray:
    """Return each of a group's rows' place, parent and role, `[3, rows]`.

    In the pipeline's row order: the targets, then the covariates by
    sorted name, past-only ones before known-future ones. Places are
    numbered in the group's `places` order; a target row's place is its
    `target_places` entry, one row per place by default. A target row's
    role is `series_bias.COUNT`, a covariate's `series_bias.LAG`.

    Raises
    ------
    ValueError
        If a covariate names no place, or the target rows do not match
        their places.
    """
    past = list(group.get("past_covariates", {}))
    n_targets = np.atleast_2d(group["target"]).shape[0]
    named = dict.fromkeys(n.rsplit("_lag_", 1)[0] for n in past)
    places = list(group.get("places") or named)
    target_places = list(group.get("target_places", range(len(places))))
    if len(target_places) != n_targets:
        raise ValueError(
            f"{len(target_places)} target places for {n_targets} targets"
        )
    rows = _covariate_names(group)
    at = {p: i for i, p in enumerate(places)}
    try:
        owner = [at[n.rsplit("_lag_", 1)[0]] for n in rows]
    except KeyError as err:
        raise ValueError(f"covariate of no target place: {err}") from err
    place = np.concatenate([target_places, owner]).astype(int)
    parent = np.asarray(series_bias.parents_of(places), dtype=int)
    role = np.r_[
        np.full(n_targets, series_bias.COUNT),
        np.full(len(owner), series_bias.LAG),
    ]
    return np.stack([place, parent[place], role])


def _group_days(group: Series) -> np.ndarray | None:
    """Return each of a group's rows' delays in days, in `_group_rows`' order.

    NaN for a target row (`delay_layer.row_days`); None for a group that
    does not say its days per step (`step_days`).
    """
    if "step_days" not in group:
        return None
    past = group.get("past_covariates", {})
    known = group.get("future_covariates", {})
    rows = _covariate_names(group)
    n_targets = np.atleast_2d(group["target"]).shape[0]
    ahead = max((len(v) for v in known.values()), default=0)
    none = np.full(ahead, np.nan)
    cells = [np.concatenate([past[n], known.get(n, none)]) for n in rows]
    return delay_layer.row_days(
        np.stack(cells) if cells else np.empty((0, 1)),
        n_targets,
        int(group["step_days"]),
    )


def _pass_days(groups: Sequence[Series]) -> np.ndarray | None:
    """Return the delays of the rows of groups predicted in one pass.

    None if any group does not say its days per step.
    """
    delays = [d for g in groups if (d := _group_days(g)) is not None]
    return np.concatenate(delays) if len(delays) == len(groups) else None


def _schema(group: Series) -> tuple[Any, ...]:
    """Return what groups predicted in one pass must share.

    The pipeline takes one schema a call: the same number of targets and
    the same covariate names.
    """
    return (
        np.atleast_2d(group["target"]).shape[0],
        tuple(sorted(group.get("past_covariates", {}))),
        tuple(sorted(group.get("future_covariates", {}))),
    )


def _n_rows(group: Series) -> int:
    """Return a group's rows in a pass: targets and covariates."""
    n = np.atleast_2d(group["target"]).shape[0]
    return int(n + len(group.get("past_covariates", {})))


OUTPUT_PATCH: Final = 16
"""Steps in one of the model's input and output patches."""


def group_tokens(group: Series, horizon: int) -> int:
    """Return a group's tokens.

    Its context patches, the register token and its output patches.
    """
    width = int(np.atleast_2d(group["target"]).shape[-1])
    return -(-width // OUTPUT_PATCH) + 1 + -(-horizon // OUTPUT_PATCH)


def _passes(groups: Sequence[Series], rows: int) -> list[list[int]]:
    """Return the groups of each forward pass, by index.

    Groups of one schema share passes of at most `rows` rows, in order;
    a group over it, or over `PASS_ROWS` whatever `rows` is, is a pass of
    its own. A pass's group mask and activations grow with its rows, so
    two large blocks, such as two dates' German blocks, never share one.
    """
    by: dict[tuple[Any, ...], list[int]] = {}
    for i, g in enumerate(groups):
        by.setdefault(_schema(g), []).append(i)
    out: list[list[int]] = []
    for idx in by.values():
        chunk: list[int] = []
        used = 0
        large = False
        for i in idx:
            n = _n_rows(groups[i])
            if chunk and (used + n > rows or large or n > PASS_ROWS):
                out.append(chunk)
                chunk, used = [], 0
            chunk.append(i)
            used += n
            large = n > PASS_ROWS
        out.append(chunk)
    return out


def free_cuda_cache() -> None:
    """Return the CUDA memory PyTorch caches but no tensor uses to the card.

    Off CUDA it does nothing. Called with no error in hand, so no
    traceback still holds a failed pass's tensors.
    """
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def device_memory() -> tuple[int, int] | None:
    """Return the CUDA device's free and total bytes, or None off CUDA.

    Free counts what PyTorch caches but does not use, as a pass can take
    it; within the job's share of a card it shares with a trainer
    (`memory.cuda_room`).
    """
    import torch

    from nowcastfoundation import memory as gpu_memory

    if not torch.cuda.is_available():
        return None
    return gpu_memory.cuda_room(None)


def check_mask(groups: Sequence[Series], horizon: int, device: str) -> None:
    """Raise if a pass's group mask would not fit the CUDA card's memory.

    The mask is `(tokens, 1, rows, rows)` over every row of the pass
    (`memory.mask_bytes`, two alive at once). A pass of
    `chronos_batch()` rows holds a few megabytes and the largest view a
    forecast gives under a gigabyte, so this only stops a view too large
    for the card, with its size, rather than splitting it.

    Raises
    ------
    MemoryError
        If the mask would take more than the free memory.
    """
    from nowcastfoundation import memory as gpu_memory

    found = device_memory() if device.startswith("cuda") else None
    if found is None or not groups:
        return
    rows = sum(_n_rows(g) for g in groups)
    tokens = max(group_tokens(g, horizon) for g in groups)
    need = gpu_memory.mask_bytes(rows, tokens, inference_precision(device))
    if need > found[0]:
        raise MemoryError(
            f"a pass of {rows} rows needs {need / 1e9:.1f} GB of group mask, "
            f"over the {found[0] / 1e9:.1f} GB free"
        )


def card_reserved() -> int:
    """Return the CUDA bytes this process's allocator holds."""
    import torch

    return int(torch.cuda.memory_reserved())


def card_peak() -> int:
    """Return the most CUDA bytes this process's allocator held since reset."""
    import torch

    return int(torch.cuda.max_memory_reserved())


def reset_card_peak() -> None:
    """Start this process's CUDA peak (`card_peak`) again from now."""
    import torch

    torch.cuda.reset_peak_memory_stats()


def pass_estimate(
    pipeline: Any, part: Sequence[Series], horizon: int, device: str
) -> int:
    """Return the card bytes a pass of `part` takes (`memory.pass_need`).

    At the pipeline's size and context upsampling (`chronos3.load`),
    else base without it.
    """
    from nowcastfoundation import memory

    options = getattr(pipeline, "options", None)
    return memory.pass_need(
        sum(_n_rows(g) for g in part),
        max(group_tokens(g, horizon) for g in part),
        str(getattr(pipeline, "size", None) or "base"),
        bool(getattr(options, "context_upsampling", False)),
        inference_precision(device),
    )


_SEEN: dict[tuple[str, bool], float] = {}
"""The most card memory a pass of this process took over its estimate,
by kind of pass (`pass_kind`), once one of the kind has run
(`shared_pass`)."""


def pass_kind(pipeline: Any, rows: int) -> tuple[str, bool]:
    """Return a pass's kind: its pipeline's class and if over `PASS_ROWS`.

    A small pass takes far more than its estimate (the allocator's
    blocks), and an aggregation pass its head too, so each kind's
    estimate is scaled by its own passes' (`shared_pass`).
    """
    return type(pipeline).__name__, rows > PASS_ROWS


def shared_pass(
    share: Any,
    go: Callable[[], None],
    estimate: int,
    kind: tuple[str, bool] = ("", True),
) -> None:
    """Run a pass, `go`, holding its `share` of a card the pool shares.

    `share` is the pool's `nowcastutils.workers.CardShare`.
    The pool's passes share the card less each worker's context and
    weights (`memory.pass_budget`). A worker's first pass of a `kind`
    holds all of it, as what such a pass takes is not yet seen; the next
    hold their `estimate` scaled to the most a pass of the kind took over
    its estimate. Each frees the cache before the card is given back. A
    pass out of memory beside others runs again alone; its quantiles are
    the pass's own. A large pass logs its bytes and its wait.
    """
    import time

    import torch

    from nowcastfoundation import memory

    held = card_reserved()
    found = device_memory()
    total = found[1] if found is not None else 0
    budget = memory.pass_budget(total, held, share.workers)
    ratio = _SEEN.get(kind)
    need = budget if ratio is None else int(estimate * ratio)
    failed = False
    asked = time.monotonic()
    with share.hold(need, budget):
        waited = time.monotonic() - asked
        reset_card_peak()
        try:
            go()
        except torch.OutOfMemoryError:
            if need >= budget:
                raise
            failed = True
        if not failed:
            took = card_peak() - held
            _SEEN[kind] = max(ratio or 1.0, took / max(1, estimate))
            log.log(
                logging.INFO if kind[1] else logging.DEBUG,
                "shared pass: %.1f of %.1f GB held, %.1f GB taken, "
                "%.1f s waited",
                need / 1e9,
                budget / 1e9,
                took / 1e9,
                waited,
            )
        free_cuda_cache()
    if failed:
        with share.hold(budget, budget):
            go()
            free_cuda_cache()


def _log_pass(
    k: int, n: int, part: Sequence[Series], horizon: int, dtype: Any
) -> None:
    """Log a pass's groups, rows, tokens a row and the model's dtype.

    At info for a pass over `PASS_ROWS` rows, whose memory is a large
    block's, else at debug.
    """
    rows = sum(_n_rows(g) for g in part)
    tokens = max(group_tokens(g, horizon) for g in part)
    log.log(
        logging.INFO if rows > PASS_ROWS else logging.DEBUG,
        "pass %d of %d: %d groups, %d rows, %d tokens, %s",
        k,
        n,
        len(part),
        rows,
        tokens,
        dtype,
    )


def _predict(
    pipeline: Any,
    groups: Sequence[Series],
    horizon: int,
    levels: np.ndarray,
    report: Callable[[int, int], None] | None = None,
) -> list[Any]:
    """Return the pipeline's quantiles at `levels` for each group.

    Groups of one schema share forward passes of up to `chronos_batch()`
    rows (`_passes`), each pass one of the pipeline's batches; a pass of
    several groups that runs out of memory is split between them, the
    CUDA cache freed first. With the group attention over places each
    pass carries its groups' rows' places and parents, kept apart
    (`series_bias.batch_rows`). Each pass is logged (`_log_pass`), and
    the CUDA cache is freed once every pass is done, so the next task or
    model starts from an empty cache.
    """
    import torch

    model = getattr(pipeline, "model", None)
    # Each row's place, for the pair biases and the place scaling.
    bias = model is not None and series_bias.needs_rows(model)
    dtype = getattr(model, "dtype", None)
    device = torch_device()
    out: list[Any] = [None] * len(groups)

    def run(chunk: list[int]) -> None:
        part = [groups[i] for i in chunk]
        rows = (
            series_bias.batch_rows([_group_rows(g) for g in part])
            if bias
            else None
        )
        days = _pass_days(part) if bias else None
        failed = False
        try:
            with (
                series_bias.assigned(model, rows, days)
                if bias
                else contextlib.nullcontext()
            ):
                quantiles, _ = pipeline.predict_quantiles(
                    [_chronos_input(g) for g in part],
                    batch_size=sum(_n_rows(g) for g in part),
                    prediction_length=horizon,
                    quantile_levels=levels.tolist(),
                )
        except torch.OutOfMemoryError:
            if len(chunk) == 1:
                log.error(
                    "out of memory in a pass of 1 group, %d rows, %d "
                    "tokens, %s",
                    _n_rows(part[0]),
                    group_tokens(part[0], horizon),
                    dtype,
                )
                raise
            failed = True
        if failed:
            # Out of the `except`, the error and the tensors its
            # traceback held are gone, so the cache can free them.
            free_cuda_cache()
            half = len(chunk) // 2
            run(chunk[:half])
            run(chunk[half:])
            return
        for i, q in zip(chunk, quantiles, strict=True):
            out[i] = q

    from nowcastutils import workers

    share = workers.card_share() if device.startswith("cuda") else None
    chunks = _passes(groups, chronos_batch())
    for k, chunk in enumerate(chunks, start=1):
        part = [groups[i] for i in chunk]
        _log_pass(k, len(chunks), part, horizon, dtype)
        if share is None:
            check_mask(part, horizon, device)
            run(chunk)
        else:
            # Not `check_mask`: the card's free memory is the other
            # workers' to give back. A pass too large runs alone.
            estimate = pass_estimate(pipeline, part, horizon, device)
            kind = pass_kind(pipeline, sum(_n_rows(g) for g in part))
            go = functools.partial(run, chunk)
            shared_pass(share, go, estimate, kind)
        if report is not None:
            report(k, len(chunks))
    free_cuda_cache()
    return out
