"""Score an offloaded run's step 0 and checkpoints (rules/evaluate.smk).

    python workflow/scripts/evaluate_offloaded.py base TRAIN/n<N> [--cache DIR]
    python workflow/scripts/evaluate_offloaded.py checkpoint TRAIN/n<N>
    python workflow/scripts/evaluate_offloaded.py seven-day TRAIN/n<N>
    python workflow/scripts/evaluate_offloaded.py validation TRAIN/n<N>
    python workflow/scripts/evaluate_offloaded.py validation-base TRAIN/n<N>

`base` scores step 0 alone (base Chronos-2, the start loss), `checkpoint`
segment n<N>'s adapter, `seven-day` its 7-day check (`SEVEN_DAY`, beside
its settings), `validation` its forecasts of a sample of the validation
blocks and `validation-base` base Chronos-2's of the same blocks
(`evaluations.VALIDATION_FILE`, `VALIDATION_BASE`), with the trainer's own
losses
(nowcastfoundation.finetune.evaluate); the files are as
`flowlib.evaluations` says.

    python workflow/scripts/evaluate_offloaded.py base TRAIN/n<N> \
        --shard K --shards S --out SHARD [--cache DIR]
    python workflow/scripts/evaluate_offloaded.py base TRAIN/n<N> \
        --gather SHARD ... [--cache DIR]

and the same for `checkpoint`, are how the rules run them: `S` jobs
each score shard `K`'s batches (`fe.shard_entries`) into its own file,
and `--gather` joins them into the result one pass writes
(`fe.gather_shards`). Without `--shard` or `--gather`, `base` and
`checkpoint` score the whole pass in one job, for use by hand, over
`EVALUATE_WORKERS` worker processes on the CPU (`fe.evaluate_workers`).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

from flowlib import evaluations  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.backends.chronos2 import (  # noqa: E402
    apply_threads,
    torch_device,
)
from nowcastfoundation.finetune import evaluate as fe  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402
from nowcastutils import stages  # noqa: E402


def base_step(where: Path, device: str, cache: Path | None = None) -> None:
    """Score step 0 (base Chronos-2) alone, unless it has a result.

    It scores every validation block; a checkpoint's evaluation needs it
    for the start loss. With `cache`, a result for the same model,
    validation set, request, evaluator and precision (`base_key`) is taken
    from it, and a new one kept in it, so each is scored once.
    """
    train = where.parent
    snap = train / "evals" / "step-0000000"
    out = snap.with_name(snap.name + ".json")
    if out.exists():
        fs.log(f"{out}: step 0 is scored")
        return
    kept = cached(train, device, cache)
    if kept is not None:
        fe.write_json(out, json.loads(kept.read_text()))
        fs.log(f"{out}: step 0 from {kept}")
        return
    score_snapshots(train, evaluations.pending(train, -1, 0), device)
    if cache is not None and out.is_file():
        keep(train, device, cache, out)


def base_key(train: Path, device: str) -> str:
    """Return what step 0's result depends on, hashed.

    Base Chronos-2 and its revision, the validation set
    (`stream.VALIDATION_SET_KEY`), step 0's request, the evaluator's stage
    value (`nowcastutils.stages`, which maps a proven no-op change back
    to the code it replaced) and the inference precision on `device`. Not
    the device: at one precision devices differ only at float rounding,
    so a GPU's fp32 step 0 is the CPU's.
    """
    import hashlib

    from nowcastfoundation.backends.chronos2 import inference_precision

    request = json.loads(
        (train / "evals/step-0000000/request.json").read_text()
    )
    key = {
        "model": fe.CHRONOS_MODEL,
        "revision": fe.CHRONOS_REVISION,
        "held_out": json.loads((train / fs.VALIDATION_SET_KEY).read_text()),
        "request": {k: v for k, v in request.items() if k != "step"},
        "evaluator": stages.stage_value("evaluator", ROOT),
        "precision": inference_precision(device),
    }
    text = json.dumps(key, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def cached(train: Path, device: str, cache: Path | None) -> Path | None:
    """Return step 0's result in `cache` under `base_key`, if it is valid.

    Valid is a JSON object with a finite validation loss; anything else
    (a partial write, an empty file) is not a hit.
    """
    import math

    if cache is None:
        return None
    kept = cache / f"{base_key(train, device)}.json"
    try:
        got = json.loads(kept.read_text())
    except (OSError, ValueError):
        return None
    loss = got.get("held_out_loss") if isinstance(got, dict) else None
    if not isinstance(loss, int | float) or not math.isfinite(loss):
        return None
    return kept


def keep(train: Path, device: str, cache: Path, result: Path) -> None:
    """Keep step 0's `result` in `cache` under `base_key`."""
    cache.mkdir(parents=True, exist_ok=True)
    kept = cache / f"{base_key(train, device)}.json"
    fe.write_json(kept, json.loads(result.read_text()))


def logging_batches(label: str) -> Any:
    """Log each batch of an evaluation as `label` (fs.batch_progress)."""
    start = time.perf_counter()

    def report(k: int, n: int) -> None:
        fs.log(f"{label}: batch {k}/{n} ({time.perf_counter() - start:.0f} s)")

    return fs.batch_progress(report)


def score_snapshots(train: Path, todo: Sequence[Path], device: str) -> None:
    """Score step snapshots `todo`, newest first, writing each result."""
    if not todo:
        fs.log(f"{train}: no step snapshots to score")
        return
    todo = sorted(todo, key=evaluations.step_of, reverse=True)
    base = fe.load_base("cpu")
    blocks: dict[Any, list[dict]] = {}
    path = train / fs.VALIDATION_SET
    for snap in todo:
        n = json.loads((snap / "request.json").read_text()).get("n_validation")
        if n not in blocks:
            blocks[n] = fe.load_blocks(path, n)
        split = fe.Split(fe.evaluate_workers(device), path, n)
        with logging_batches(snap.name):
            result = fe.snapshot_result(base, snap, blocks[n], device, split)
        fe.write_json(snap.with_name(snap.name + ".json"), result)
        kinds = ", ".join(result["kinds"])
        fs.log(f"{snap.name}: {kinds} in {result['seconds']:.0f} s")


def checkpoint(where: Path, device: str) -> None:
    """Score a checkpoint's adapter and write its validation-loss sidecar."""
    settings = json.loads((where / "settings.json").read_text())
    path = where.parent / fs.VALIDATION_SET
    n = settings.get("n_validation")
    blocks = fe.load_blocks(path, n)
    split = fe.Split(fe.evaluate_workers(device), path, n)
    try:
        with logging_batches(where.name):
            got = fe.write_checkpoint_sidecar(
                where,
                fe.load_base("cpu"),
                blocks,
                device,
                settings.get("batch_size", 256),
                split,
            )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    fs.log(f"{where.name}: validation loss {got['held_out_loss']:.4f}")


def write_shard(out: Path, shard: dict[str, Any]) -> None:
    """Write a shard's entries to `out`, moved into place."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(pickle.dumps(shard))
    tmp.replace(out)


def read_shards(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Return the shards `write_shard` wrote."""
    return [pickle.loads(Path(p).read_bytes()) for p in paths]


def _step_zero(where: Path) -> tuple[Path, Path, Path | None]:
    """Return a run's step 0 snapshot, its result and the cache's copy."""
    train = where.parent
    snap = train / "evals" / "step-0000000"
    return train, snap, snap.with_name(snap.name + ".json")


def base_shard(
    where: Path,
    device: str,
    shard: int,
    shards: int,
    out: Path,
    cache: Path | None = None,
) -> None:
    """Score shard `shard` of `shards` of step 0's pass into `out`.

    Nothing to score only when `cache` holds a valid result under this
    key (`cached`): the shard is then empty, marked with the key, and
    `base_gather` takes the cache's result. Never on step 0's own result,
    which the workflow removes before the gather once the key moves.
    """
    train, snap, _ = _step_zero(where)
    kept = cached(train, device, cache)
    if kept is not None:
        write_shard(
            out,
            {
                "entries": {},
                "shard": shard,
                "shards": shards,
                "device": device,
                "cached": kept.stem,
            },
        )
        fs.log(f"{snap.name}: in {kept}, shard {shard} is empty")
        return
    request = json.loads((snap / "request.json").read_text())
    blocks = fe.load_blocks(
        train / fs.VALIDATION_SET, request.get("n_validation")
    )
    base = fe.load_base(device)
    series_bias.attach_for(base, snap / "adapter")
    with logging_batches(f"{snap.name} shard {shard}/{shards}"):
        got = fe.shard_entries(
            snap / "adapter",
            base,
            blocks,
            request["kinds"],
            request.get("batch_size", 256),
            device,
            shard,
            shards,
        )
    write_shard(out, {**got, "device": device})
    fs.log(f"{snap.name}: shard {shard}/{shards} in {got['seconds']:.0f} s")


def skipped(shard: dict[str, Any]) -> bool:
    """Return whether a shard skipped scoring rather than scored.

    Marked with the cache key it skipped on (`base_shard`), or, as
    written before that, with no time: a scored shard always has one.
    """
    return "cached" in shard or "seconds" not in shard


def shard_devices(shards: Sequence[dict[str, Any]], device: str) -> str:
    """Return the devices a pass's shards ran on, joined by `+`.

    Each shard's own record, else `device` (shards written before they
    recorded it), so a pass scored partly on a GPU says so.
    """
    return "+".join(sorted({str(s.get("device", device)) for s in shards}))


def _gathered(
    train: Path,
    n: int | None,
    kinds: list[str],
    paths: Sequence[Path],
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a pass's losses from its shard files, and its time.

    The time is the shards' `seconds` summed, their count and the
    devices they ran on (`shard_devices`), `device` where they say none.
    """
    blocks = fe.load_blocks(train / fs.VALIDATION_SET, n)
    shards = read_shards(paths)
    losses = fe.gather_shards(blocks, kinds, shards)
    took = {
        "seconds": sum(s.get("seconds", 0.0) for s in shards),
        "shards": len(shards),
        "device": shard_devices(shards, device),
    }
    return losses, took


def base_gather(
    where: Path, device: str, paths: Sequence[Path], cache: Path | None = None
) -> None:
    """Write step 0's result from its shards, as `base_step` writes it.

    From `cache` when it holds a valid result (`cached`). Otherwise every
    shard must have scored: shards that skipped (`skipped`), on a cache
    entry since gone or, before they were marked, on an old result, are
    removed so the next run scores them, and the gather fails.
    """
    train, snap, result = _step_zero(where)
    if result.exists():
        fs.log(f"{result}: step 0 is scored")
        return
    kept = cached(train, device, cache)
    if kept is not None:
        fe.write_json(result, json.loads(kept.read_text()))
        fs.log(f"{result}: step 0 from {kept}")
        return
    empty = [
        Path(p)
        for p, s in zip(paths, read_shards(paths), strict=True)
        if skipped(s)
    ]
    if empty:
        for path in empty:
            path.unlink(missing_ok=True)
        raise SystemExit(
            f"{snap.name}: shards skipped scoring and the cache has no "
            f"result for this key; removed so they score on the next run: "
            + ", ".join(map(str, empty))
        )
    request = json.loads((snap / "request.json").read_text())
    losses, took = _gathered(
        train, request.get("n_validation"), request["kinds"], paths, device
    )
    fe.write_json(
        result,
        {
            **{k: request[k] for k in ("step", "n_outbreaks") if k in request},
            **losses,
            "kinds": list(request["kinds"]),
            **took,
        },
    )
    if cache is not None:
        keep(train, device, cache, result)
    fs.log(f"{snap.name}: validation loss {losses['held_out_loss']:.4f}")


def checkpoint_shard(
    where: Path, device: str, shard: int, shards: int, out: Path
) -> None:
    """Score shard `shard` of `shards` of a checkpoint's pass into `out`."""
    settings = json.loads((where / "settings.json").read_text())
    blocks = fe.load_blocks(
        where.parent / fs.VALIDATION_SET, settings.get("n_validation")
    )
    adapter = where / "finetuned-ckpt"
    base = fe.load_base(device)
    series_bias.attach_for(base, adapter)
    with logging_batches(f"{where.name} shard {shard}/{shards}"):
        got = fe.shard_entries(
            adapter,
            base,
            blocks,
            ["checkpoint"],
            settings.get("batch_size", 256),
            device,
            shard,
            shards,
        )
    write_shard(out, {**got, "device": device})
    fs.log(f"{where.name}: shard {shard}/{shards} in {got['seconds']:.0f} s")


def checkpoint_gather(where: Path, device: str, paths: Sequence[Path]) -> None:
    """Write a checkpoint's validation-loss sidecar from its shards.

    As `fe.write_checkpoint_sidecar` writes it from one pass.
    """
    from nowcastfoundation import sidecar

    start = sidecar.start_loss(where.parent)
    if start is None:
        raise SystemExit(
            f"{where}: no base Chronos-2 loss: neither evals/step-0000000.json "
            "nor a locally evaluated checkpoint's held_out_loss_start"
        )
    settings = json.loads((where / "settings.json").read_text())
    losses, took = _gathered(
        where.parent,
        settings.get("n_validation"),
        ["checkpoint"],
        paths,
        device,
    )
    fe.write_json(
        where / sidecar.SIDECAR,
        {"held_out_loss_start": start, **losses, **took},
    )
    fs.log(f"{where.name}: validation loss {losses['held_out_loss']:.4f}")


SEVEN_DAY = "seven-day.json"
"""A checkpoint's 7-day check (`seven_day`), beside its settings."""


def seven_day(where: Path, device: str) -> None:
    """Write a checkpoint's 7-day check on its run's validation blocks."""
    settings = json.loads((where / "settings.json").read_text())
    blocks = fe.load_blocks(
        where.parent / fs.VALIDATION_SET, settings.get("n_validation")
    )
    base = fe.load_base(device)
    series_bias.attach_for(base, where / "finetuned-ckpt")
    t0 = time.perf_counter()
    with logging_batches(f"{where.name} 7-day"):
        check = fe.seven_day_check(
            where / "finetuned-ckpt",
            base,
            blocks,
            settings.get("batch_size", 256),
        )
    seconds = time.perf_counter() - t0
    fe.write_json(
        where / SEVEN_DAY,
        {"seven_day": check, "device": device, "seconds": seconds},
    )
    fs.log(f"{where.name}: 7-day check {check} in {seconds:.0f} s")


def validation(where: Path, device: str, base_only: bool = False) -> None:
    """Write a checkpoint's (or base Chronos-2's) validation forecasts.

    Of the sample of the run's validation blocks that
    `fe.validation_sample` picks; `where` is a checkpoint's folder, whose
    settings give the run's batch size and validation blocks.
    """
    import gzip

    settings = json.loads((where / "settings.json").read_text())
    blocks = fe.load_blocks(
        where.parent / fs.VALIDATION_SET, settings.get("n_validation")
    )
    model = fe.load_base(device)
    if base_only:
        out, label = where.parent / evaluations.VALIDATION_BASE, "base"
    else:
        series_bias.attach_for(model, where / "finetuned-ckpt")
        model = fe.merged(model, where / "finetuned-ckpt")
        out, label = where / evaluations.VALIDATION_FILE, where.name
    model.eval()
    t0 = time.perf_counter()
    with logging_batches(f"{label} validation forecasts"):
        records = fe.validation_forecasts(
            model, blocks, settings.get("batch_size", 256)
        )
    seconds = time.perf_counter() - t0
    tmp = out.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(
            {
                "model": label,
                "n_outbreaks": 0 if base_only else settings.get("n_outbreaks"),
                "device": device,
                "seconds": seconds,
                "blocks": records,
            },
            f,
        )
    tmp.replace(out)
    fs.log(f"{label}: {len(records)} validation forecasts in {seconds:.0f} s")


WHAT = (
    "base",
    "checkpoint",
    "seven-day",
    "validation",
    "validation-base",
)
"""The subcommands."""


def main(argv: Sequence[str] | None = None) -> None:
    """Run one of `WHAT`."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=WHAT)
    p.add_argument("where", type=Path)
    # The rule passes its scoring device (flowlib.compute); never detected.
    p.add_argument("--device", required=True)
    p.add_argument(
        "--cache",
        type=Path,
        help="where step 0's results are kept across runs (`base`)",
    )
    p.add_argument("--shard", type=int, help="this job's shard (from 0)")
    p.add_argument("--shards", type=int, help="the pass's shards")
    p.add_argument("--out", type=Path, help="the shard's file")
    p.add_argument(
        "--gather", type=Path, nargs="+", help="the shards' files to join"
    )
    args = p.parse_args(argv)
    sharded = args.shard is not None or args.gather is not None
    if sharded and args.what not in ("base", "checkpoint"):
        p.error("only base and checkpoint are sharded")
    if args.shard is not None and (args.shards is None or args.out is None):
        p.error("--shard needs --shards and --out")
    apply_threads()
    device = torch_device(args.device)
    if args.what == "base" and args.gather is not None:
        base_gather(args.where, device, args.gather, args.cache)
    elif args.what == "base" and args.shard is not None:
        base_shard(
            args.where, device, args.shard, args.shards, args.out, args.cache
        )
    elif args.what == "checkpoint" and args.gather is not None:
        checkpoint_gather(args.where, device, args.gather)
    elif args.what == "checkpoint" and args.shard is not None:
        checkpoint_shard(args.where, device, args.shard, args.shards, args.out)
    elif args.what == "base":
        base_step(args.where, device, args.cache)
    elif args.what == "seven-day":
        seven_day(args.where, device)
    elif args.what in ("validation", "validation-base"):
        validation(args.where, device, args.what == "validation-base")
    else:
        checkpoint(args.where, device)


if __name__ == "__main__":
    main()
