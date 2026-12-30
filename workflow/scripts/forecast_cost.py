"""Time and size the model's forecast passes on this machine's GPU.

A diagnostic, run once per card (HPC test 1); nothing reads its output.
It writes one JSON line per measurement to stdout:

- `pass`: one forecast pass (`backends.runtime._predict`) of blocks with
  the real row layout (a count row and its lag rows per place), packed to
  128, 256, 512 and 1,024 rows, the largest Ebola view (52 places, 43
  lags) and the whole German block (119 places, 41 lags): seconds and
  peak GPU memory.
- `kernel`: which SDPA kernels take the group mask at the largest pass
  size, with and without the mask needing a gradient (the attention
  biases in training).
- `validation`: with `--val-blocks`, zero-shot validation loss of the
  model scaled by row and by place (`place_scale`) on the same blocks
  (`finetune.stream.validation_parts`). Blocks of a layout this code no
  longer trains on are left out.

    uv run --group chronos python workflow/scripts/forecast_cost.py \
        --device cuda [--size base] [--val-blocks <held-out-blocks.pkl>]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EBOLA = (52, 43, 200)
"""The largest Ebola view: places, lags, context days."""

GERMANY = (119, 41, 310)
"""The whole German block: places, lags, context days."""

HORIZON = 42

PARTS = ("packed", "ebola", "germany", "kernels", "validation")
"""The parts a run measures (`--only`)."""


def emit(**row: Any) -> None:
    """Print one measurement as a JSON line."""
    print(json.dumps(row), flush=True)


def places_of(n: int) -> list[str]:
    """Return `n` places: a country, 5 provinces, the rest zones."""
    provinces = [f"CD-P{i}" for i in range(min(5, n - 1))]
    zones = [
        f"{provinces[i % len(provinces)]}-Z{i}"
        for i in range(n - 1 - len(provinces))
    ]
    return ["CD", *provinces, *zones]


def block(places: int, lags: int, days: int, seed: int) -> Any:
    """Return a ragged block of the real layout with Poisson counts."""
    from nowcastfoundation import forecaster as fc

    rng = np.random.default_rng(seed)
    n = days + HORIZON
    dates = [
        str(np.datetime64("2026-01-01") + np.timedelta64(i, "D"))
        for i in range(n)
    ]
    final = rng.poisson(5.0, (places, n)).astype(float)
    partial = np.repeat(final[:, :, None], lags, axis=2) * 0.7
    tri = fc.HubTriangle(dates, final, partial, last=days - 1)
    group = fc.layout_block(tri, "ragged", places_of(places), days)
    return {**group, "step_days": 1}


def rows_of(group: Any) -> int:
    """Return the series of a forecast group."""
    return int(np.atleast_2d(group["target"]).shape[0]) + len(
        group.get("past_covariates", {})
    )


def time_pass(pipeline: Any, groups: list[Any], label: str) -> None:
    """Time one forecast pass of `groups` and its peak GPU memory."""
    import torch

    from nowcastfoundation.backends import runtime

    levels = np.asarray(pipeline.quantiles, dtype=float)
    device = runtime.torch_device()
    cuda = device.startswith("cuda")
    try:
        runtime._predict(pipeline, groups[:1], HORIZON, levels)  # warm-up
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        runtime._predict(pipeline, groups, HORIZON, levels)
        if cuda:
            torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
        emit(
            kind="pass",
            label=label,
            rows=sum(rows_of(g) for g in groups),
            groups=len(groups),
            seconds=round(time.perf_counter() - start, 3),
            peak_gb=peak,
        )
    except Exception as error:
        emit(kind="pass", label=label, error=repr(error))


def kernels(rows: int, tokens: int, heads: int, dim: int, dtype: Any) -> None:
    """Which SDPA kernels take a float group mask of `rows` rows."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(tokens, heads, rows, dim, device="cuda", dtype=dtype)
    for grad in (False, True):
        mask = torch.zeros(tokens, 1, rows, rows, device="cuda", dtype=dtype)
        mask.requires_grad_(grad)
        for backend in (
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.MATH,
        ):
            try:
                with sdpa_kernel([backend]):
                    out = torch.nn.functional.scaled_dot_product_attention(
                        q, q, q, attn_mask=mask
                    )
                    if grad:
                        out.sum().backward()
                ok = True
            except RuntimeError:
                ok = False
            emit(
                kind="kernel",
                rows=rows,
                mask_grad=grad,
                backend=backend.name,
                works=ok,
            )
        torch.cuda.empty_cache()


def validation(path: Path, device: str, size: str, n: int) -> None:
    """Zero-shot validation loss scaled by row and by place."""
    from nowcastfoundation import group_attention, place_scale
    from nowcastfoundation.finetune import adapter
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs

    blocks = [b for b in fs.load_blocks(path) if b.get("source") in ft.SOURCES][
        :n
    ]
    model = adapter.load_base(device, size)
    group_attention.install(model)
    for mode in ("row", "place"):
        place_scale.apply(model, mode)
        start = time.perf_counter()
        parts = fs.validation_parts(model, blocks, 256)
        emit(
            kind="validation",
            scale=mode,
            blocks=len(blocks),
            seconds=round(time.perf_counter() - start, 1),
            **parts,
        )
        start = time.perf_counter()
        counts = count_losses(model, blocks)
        emit(
            kind="validation_counts",
            scale=mode,
            blocks=len(blocks),
            seconds=round(time.perf_counter() - start, 1),
            **counts,
        )


def pinball(q: Any, y: Any, tau: Any) -> Any:
    """Return twice the quantile loss of quantiles `q` at levels `tau`."""
    return 2 * (q - y) * ((y <= q) - tau)


def count_losses(model: Any, blocks: list[Any]) -> dict[str, float]:
    r"""Return the quantile loss of `blocks`' forecasts in count units.

    The loss `validation_parts` reports is in each row's scaled units,
    which differ between scaling modes; this one is on the counts, and on
    log(1 + counts), so modes compare. Each is the mean over target steps
    with a truth of $2 (q_\tau - y) (1\{y \le q_\tau\} - \tau)$, averaged
    over the model's levels.
    """
    from nowcastfoundation.finetune import evaluate

    levels = np.asarray(model.chronos_config.quantiles, dtype=float)
    tau = levels[None, :, None]
    sums = {"counts": 0.0, "log_counts": 0.0}
    n = 0
    for _, raw, target, _ in evaluate._predictions(model, blocks, 256):
        y = target[:, None, :]
        keep = np.broadcast_to(np.isfinite(y), raw.shape)
        for name, f in (("counts", lambda x: x), ("log_counts", np.log1p)):
            q, t = f(np.maximum(raw, 0)), f(np.maximum(np.nan_to_num(y), 0))
            loss = pinball(q, t, tau)
            sums[name] += float(loss[keep].sum()) / len(levels)
        n += int(np.isfinite(target).sum())
    return {k: v / max(n, 1) for k, v in sums.items()} | {"steps": n}


def main() -> None:
    """Run the measurements the arguments ask for."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", default="base")
    parser.add_argument("--val-blocks", type=Path)
    parser.add_argument("--val-n", type=int, default=2000)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=PARTS,
        default=list(PARTS),
        help="the parts to run (default all)",
    )
    args = parser.parse_args()

    import os

    os.environ["DEVICE"] = args.device
    from nowcastfoundation.backends import chronos3 as backend3
    from nowcastfoundation.backends import runtime

    emit(kind="device", **runtime.device_provenance(args.device))
    pipeline = backend3.load(backend3.Weights(args.size), args.device)
    small = block(10, 13, 120, 0)  # 140 rows, about one pass of 128
    per = rows_of(small)
    for target in (128, 256, 512, 1024) if "packed" in args.only else ():
        os.environ["CHRONOS_BATCH"] = str(target)
        groups = [block(10, 13, 120, s) for s in range(max(1, target // per))]
        time_pass(pipeline, groups, f"packed-{target}")
    os.environ.pop("CHRONOS_BATCH", None)
    if "ebola" in args.only:
        time_pass(pipeline, [block(*EBOLA, 1)], "ebola-largest-view")
    if "germany" in args.only:
        time_pass(pipeline, [block(*GERMANY, 2)], "germany-whole")
    if args.device.startswith("cuda") and "kernels" in args.only:
        import torch

        config = pipeline.model.config
        heads = getattr(config, "num_heads", 12)
        dim = getattr(config, "d_kv", 64)
        for rows in (1024, 2288, 4998):
            kernels(rows, 8, heads, dim, torch.bfloat16)
    if args.val_blocks is not None and "validation" in args.only:
        validation(args.val_blocks, args.device, args.size, args.val_n)


if __name__ == "__main__":
    sys.exit(main())
