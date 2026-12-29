# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Fine-tune Chronos-3 in one pass while the outbreaks are simulated.

The training outbreaks are taken in order of seed and index, in chunks of
`CHUNK` outbreaks. A chunk is trained on as soon as every simulation
batch it needs has finished (the workflow's `simulate_batch`), and the
trainer waits for it otherwise. Within a chunk the blocks
(`finetune.chronos.outbreak_blocks`, seeded per outbreak) are shuffled
and packed by size (`finetune.chronos.plan_batches`). The learning rate
falls linearly to zero over the run's `--outbreaks` simulations
(`sims_done`), so the checkpoint after the first N outbreaks is
the model fine-tuned on those N in one pass of that schedule. Each is
saved in `OUT/n<N>` with its consumed order and settings hash; the
workflow's `publish_checkpoint` stages it locally (`stage`), and
`task workflow:release-checkpoint` releases the one a run reports
(`release_run`).
Validation loss is on the first `--holdout` outbreaks of the validation
seeds, simulated first.

    uv run --group chronos python scripts/finetune_stream.py SIM_DIR OUT \
        --train-seeds FIRST LAST --validation-seeds FIRST LAST

The workflow's `finetune` rule runs it (workflow/rules/finetune.smk).

`OUT/stream-status.json` holds the trainer's state, and while
`OUT/../PAUSE` exists the trainer waits between steps.
`OUT/timings/n<N>.json` holds each chunk's time in segment n<N> over
every attempt (`write_timings`), and a checkpoint's settings its
segment's `train_seconds` and `wall_seconds` over every attempt.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import multiprocessing
import os
import pickle
import re
import shutil
import subprocess
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd

from nowcastfoundation import (
    delay_layer,
    group_attention,
    place_scale,
    series_bias,
    sidecar,
)
from nowcastfoundation import memory as memory_model
from nowcastfoundation.backends import chronos3 as backend3
from nowcastfoundation.backends import runtime
from nowcastfoundation.backends.runtime import check_cuda, torch_device
from nowcastfoundation.finetune import (
    adapter,
    batchtune,
    blockstore,
    combinations,
    simulations,
    speed,
    verify,
    worstblock,
)
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.forecaster import (
    LAYOUTS,
    RUN_RELEASE_PREFIX,
    SUMS_FILE,
    staged_name,
)
from nowcastutils import endpoints, stages

CHUNK = 500
"""Outbreaks per chunk."""

LEVEL_BLOCKS = 300
"""Validation blocks scored by level at each checkpoint."""

SAVE_EVERY = 50
"""Steps between saves of the trainer's state, which a restarted trainer
resumes from."""
BY_SOURCE_EVERY = 200
"""Steps between validation losses by source, which cost three monitor
evals (the default of `--by-source-every`)."""

EVAL_MODES = ("local", "offload")
"""Where validation-loss evaluation runs (`--eval`)."""
VALIDATION_SET = "held-out-blocks.pkl"
"""The validation blocks an offloaded run saves for its evaluator."""
VALIDATION_SET_KEY = "held-out-blocks.json"
"""What the saved validation blocks were cut from (`validation_blocks`)."""
CHUNK_SLOTS = 2
"""Cut chunks kept saved (`save_chunk`, `chunk-blocks-<i>.pkl` and their
keys): the chunk in training and the next, so a restart within a chunk
loads its blocks rather than cutting them again with the GPU idle."""

POLL = 60
"""Seconds between checks for a chunk's simulations."""


REPO = "seabbs/bdbv-hub-modelling"
"""Repository of the checkpoint releases."""


def log(message: str) -> None:
    """Print a timestamped line."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} [train] {message}", flush=True)


def read_ids(path: Path) -> pd.Series:
    """Return a batch file's outbreak ids; none if every draw failed."""
    if path.stat().st_size == 0:
        return pd.Series([], dtype=str)
    try:
        return pd.read_csv(path, usecols=["outbreak"])["outbreak"]
    except pd.errors.EmptyDataError:
        return pd.Series([], dtype=str)


def real_share(real: list[Any], chunk: int, chunks: int) -> list[Any]:
    """Return the real-data blocks trained with chunk `chunk` of `chunks`.

    The blocks are spread evenly and in order over the round's chunks, so
    real data is seen throughout training, not only at its end.
    """
    return real[chunk::chunks]


BLOCK_KEYS = ("context", "n_targets", "prediction_length", "levels")
"""Keys every block the trainer reads must have."""


def load_blocks(path: Path) -> list[dict[str, Any]]:
    """Return the blocks pickled at `path`, refusing stale ones.

    A block cut by older code may lack a key the trainer reads only at a
    checkpoint, hours later; this fails at once instead. Blocks saved
    through gzip (`blockstore`) load as well.

    Raises
    ------
    ValueError
        If a block lacks one of `BLOCK_KEYS`.
    """
    blocks: list[dict[str, Any]] = blockstore.load(path)
    for i, block in enumerate(blocks):
        missing = [k for k in BLOCK_KEYS if k not in block]
        if missing:
            raise ValueError(
                f"{path} block {i} has no {', '.join(missing)}: cut it again"
            )
    return blocks


def read_seed_list(path: Path) -> list[int]:
    """Return the training seeds a file lists, one a line, in its order."""
    return [int(x) for x in path.read_text().split()]


SIZE: str = backend3.SIZE
"""The size the trainer fine-tunes (`--size`)."""

HEAD_LOSS: bool = False
"""Whether a training step adds its aggregation head's loss over the
forecast's weeks (`forward`, `adapter.head_windows`); off, the head stays
frozen."""


def code_variant(bias: bool, grid_file: Path | str) -> str:
    """Return the trainer's code-key variant (`stages` "trainer").

    Whether the series bias trains, and the grid file the parents are
    read from (`ft.use_grid`), by content.
    """
    kind = "bias" if bias else "plain"
    return f"{kind}-grid-{ft._sha256(Path(grid_file))[:12]}"


def code_value(bias: bool, grid_file: Path | str) -> Any:
    """Return a checkpoint's `code_sha256`: the trainer's code key.

    The parts of the repository's code the trainer reaches
    (`nowcastutils.stages`, stage "trainer"), so an edit to code it
    never runs, or a change proven to leave training as it was, keeps
    the key.
    """
    return stages.stage_value("trainer", ft.ROOT, code_variant(bias, grid_file))


def shared_code(grid_file: Path | str) -> Any:
    """Return the trainer's code key as a run without biases takes it.

    Every run of a chain records it (`trainer_code`, outside the hash), so
    runs with and without biases compare on the code they share
    (`workflow/flowlib/chain.py`).
    """
    return code_value(False, grid_file)


PAIR_TEXT = {
    "delays": "a place's count and lag series, either way round",
    "up": "child to parent",
    "down": "parent to child",
}
"""Each kind of pair, as the settings state it."""


def bias_settings(
    bias: bool,
    lr: float = 0.0,
    pairs: tuple[str, ...] = series_bias.PAIRS,
) -> dict[str, Any]:
    """Return the series bias's entry of a checkpoint's settings.

    It states the kinds of pair (`pairs`) by `PAIR_TEXT`, each one
    value per encoder layer and attention head, added to the group mask
    (`group_attention`).
    """
    if not bias:
        return {}
    per = "encoder layer and attention head, added to the group mask"
    return {
        "series_bias": {
            "pairs": "; ".join(PAIR_TEXT[p] for p in pairs),
            "per": per,
            "relations": list(pairs),
            "init": "zero",
            "learning_rate": lr,
            "parent_rule": "nearest '-' prefix in the block, else the "
            f"country ({', '.join(series_bias.COUNTRIES)})",
            "module": series_bias.BIAS_MODULE,
        }
    }


def horizon_settings(loss_days: int | None) -> dict[str, Any]:
    """Return the loss horizon's entries of a checkpoint's settings.

    Unset, only the prediction length is stated.
    """
    length = f"each block's horizon in whole patches of {ft.OUTPUT_PATCH} steps"
    if loss_days is None:
        return {"prediction_length": length}
    return {
        "loss_horizon_days": loss_days,
        "prediction_length": (
            f"{length}, the horizon stopping {loss_days} days after the "
            "cut-off's step"
        ),
    }


def view_settings(
    limit: int | None, active: float = 0.0, active_fit: float = 0.0
) -> dict[str, Any]:
    """Return the block limit's entry of a checkpoint's settings.

    With `active`, the share of systems over the limit cut as forecasts
    cut them (`finetune.chronos.active_views`), and with `active_fit`, the
    share of multi-tier systems within it laid out so
    (`finetune.chronos.active_split`).
    """
    if limit is None:
        return {}
    return {
        "block_limit": limit,
        "block_views": ft.VIEW_RULE,
        **({"active_view_share": active} if active else {}),
        **({"active_view_share_fit": active_fit} if active_fit else {}),
    }


def age_settings(grouped: float = 0.0, views: float = 0.0) -> dict[str, Any]:
    """Return the age layouts' entry of a checkpoint's settings.

    The share of whole blocks of places by ages laid out by age
    (`finetune.chronos.whole_system`) and of those over the block limit
    cut by age (`finetune.chronos.system_views`), each only when set.
    """
    return {
        **({"age_grouped_share": grouped} if grouped else {}),
        **({"age_view_share": views} if views else {}),
    }


VIEWS_FILE = "views.csv"
"""Each block cut from a system over the block limit, by outbreak, in the
run's training folder (`record_views`)."""


def record_views(
    out: Path, pairs: list[tuple[str, dict[str, Any]]], part: str
) -> str:
    """Add each view of a system over the block limit to `VIEWS_FILE`.

    One row a block: the outbreak, the part of the run (`held-out` or the
    outbreaks' segment), source, cut, view kind, levels collapsed and its
    places and series before and after. Returns a line for the log.
    """
    rows = [
        {
            "part": part,
            "outbreak": outbreak,
            "source": block["source"],
            "cut": block["cut"],
            **{k: v for k, v in block["view"].items() if k != "collapsed"},
            "collapsed": "+".join(block["view"]["collapsed"]),
        }
        for outbreak, block in pairs
        if block.get("view", {}).get("kind", "whole") != "whole"
    ]
    if not rows:
        return "every system within the block limit"
    frame = pd.DataFrame(rows)
    path = out / VIEWS_FILE
    # A resumed run cuts its validation blocks and its chunk again.
    kept = (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        if path.exists()
        else frame.iloc[:0]
    )
    new = pd.concat([kept, frame]).astype(str).drop_duplicates()
    new.to_csv(path, index=False)
    systems = frame[["outbreak", "source", "cut"]].drop_duplicates()
    return (
        f"{len(systems)} systems over the block limit cut into "
        f"{len(frame)} views (largest {frame['series_before'].max()} "
        f"series, at most {frame['series_after'].max()} after)"
    )


def release_settings(layer: dict[str, Any] | None) -> dict[str, Any]:
    """Return the release layer's entry of a checkpoint's settings.

    No layer, the default, adds nothing, so its hash is as before.
    """
    return {} if layer is None else {"release_layer": layer}


RELEASES_FILE = "releases.csv"
"""Each block's releases under the release layer (`ft.RELEASE_LAYER`), by
outbreak, in the run's train folder (`record_releases`)."""


def record_releases(
    out: Path, pairs: list[tuple[str, dict[str, Any]]], part: str
) -> str:
    """Add each block's releases to `RELEASES_FILE`, under a release layer.

    One row a block: the outbreak, the part of the run, source, cut,
    cadence, the drawn release-start delay in days, whether it has no
    lag series, its lag pattern, the first kept release, the number of
    releases and the cut's date. Returns a line for the log, empty
    without a layer.
    """
    if ft.RELEASE_LAYER is None or not pairs:
        return ""
    cols = (
        "source",
        "cut",
        "cadence",
        "release_start_days",
        "no_lags",
        "lag_pattern",
    )
    frame = pd.DataFrame(
        [
            {
                "part": part,
                "outbreak": outbreak,
                **{c: block[c] for c in cols},
                "first_release": block["first_release"],
                "releases": block["releases"],
                "cut_date": block["cut_date"],
            }
            for outbreak, block in pairs
        ]
    )
    path = out / RELEASES_FILE
    # A resumed run cuts its validation blocks and its chunk again.
    kept = (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        if path.exists()
        else frame.iloc[:0]
    )
    pd.concat([kept, frame]).astype(str).drop_duplicates().to_csv(
        path, index=False
    )
    late = frame["release_start_days"] > 0
    weekly = (frame["cadence"] == "weekly").mean()
    median = (
        int(frame.loc[late, "release_start_days"].median()) if late.any() else 0
    )
    return (
        f"{late.mean():.0%} of {len(frame)} blocks start their releases "
        f"late (median {median} days), {weekly:.0%} released weekly, "
        f"{frame['no_lags'].mean():.0%} without lag series, "
        f"{(frame['lag_pattern'] != 'all').mean():.0%} with fewer"
    )


def layout_settings(layout: str) -> dict[str, Any]:
    """Return the block layout's entry of a checkpoint's settings.

    The ragged layout, the default, adds nothing, so its hash is as before.
    """
    return {} if layout == "ragged" else {"layout": layout}


def precision_settings(precision: str) -> dict[str, Any]:
    """Return the training precision's entry of a checkpoint's settings.

    `precision` is the resolved one (`runtime.training_precision`), so a
    run resumed on another GPU cannot mix fp16 and bf16 segments. fp32,
    as every run before the setting, adds no entry.
    """
    if precision == "fp32":
        return {}
    scaler = ", gradient scaler" if precision == "fp16" else ""
    return {"training_precision": f"{precision} autocast{scaler}, fp32 weights"}


def source_settings(sources: tuple[str, ...]) -> dict[str, Any]:
    """Return the sources' entry of a checkpoint's settings.

    Every run names its sources, so the settings hash and the model
    card's expected input (`modelcard`) follow them.
    """
    return {"sources": list(sources)}


def quiet_settings(min_cases: int | None) -> dict[str, Any]:
    """Return the quiet cut-off rule's entry of a checkpoint's settings."""
    if min_cases is None:
        return {}
    return {
        "drop_quiet": (
            f"blocks with fewer than {min_cases} cases reported across "
            f"their places in the {ft.QUIET_WINDOW_DAYS} days up to the "
            "cut-off, from what is known at it, each step counted once at "
            "its latest report, at the block's busiest level"
        )
    }


def param_groups(
    model: Any, lr: float, bias_lr: float = 0.0, delay_lr: float | None = None
) -> list[dict[str, Any]]:
    """Return the optimiser's groups: the adapter at `lr`, the bias at its own.

    Each keeps its starting rate as `base_lr`, which `set_learning_rates`
    decays. The bias scalars moving at Adam's step of about `lr` would
    reach only about 0.2 by the end at 1e-5, small against the
    attention scores, so they have their own rate. So has the delay
    layer, which starts at zero (`delay_layer`).
    """
    adapter: list[Any] = []
    bias: list[Any] = []
    delay: list[Any] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if series_bias.BIAS_MODULE in name:
            bias.append(p)
        elif f".{delay_layer.MODULE}." in f".{name}":
            delay.append(p)
        else:
            adapter.append(p)
    groups = [{"params": adapter, "lr": lr, "base_lr": lr, "name": "lora"}]
    if bias:
        groups.append(
            {"params": bias, "lr": bias_lr, "base_lr": bias_lr, "name": "bias"}
        )
    if delay:
        groups.append(
            {
                "params": delay,
                "lr": delay_lr,
                "base_lr": delay_lr,
                "name": "delay",
            }
        )
    return groups


def make_optimiser(
    model: Any, lr: float, bias_lr: float = 0.0, delay_lr: float | None = None
) -> Any:
    """Return AdamW over `param_groups`, with no weight decay in any group.

    As upstream Chronos fine-tuning (the HF Trainer's default weight
    decay of 0, a linear schedule and no warmup).
    """
    import torch

    return torch.optim.AdamW(
        param_groups(model, lr, bias_lr, delay_lr), weight_decay=0.0
    )


def group_rates(optimiser: Any) -> dict[str, Any]:
    """Return each optimiser group's current rate by its name."""
    return {g["name"]: g["lr"] for g in optimiser.param_groups}


def set_learning_rates(optimiser: Any, sims: float, outbreaks: int) -> None:
    """Set each group's rate at `sims` simulations of `outbreaks`."""
    for group in optimiser.param_groups:
        group["lr"] = learning_rate(sims, group["base_lr"], outbreaks)


def check_pairs(model: Any, pairs: tuple[str, ...], source: Any) -> None:
    """Refuse to continue from `source` unless it holds `model`'s pairs.

    A run continues only with the series bias it was trained with.

    Raises
    ------
    ValueError
        If `source` holds bias pairs other than `model`'s.
    """
    if not pairs:
        return
    have = series_bias.model_pairs(model)
    if have and tuple(pairs) != tuple(have):
        raise ValueError(
            f"{source} holds series bias pairs {list(pairs)}, this run "
            f"{list(have)}: continue it with the code it was trained with"
        )


def check_shapes(model: Any, saved: dict[str, Any], source: Any) -> None:
    """Refuse to continue from `source` unless its biases fit `model`'s.

    Raises
    ------
    ValueError
        If a series bias in `saved` has another shape than `model`'s.
    """
    want = series_bias.model_shape(model)
    for name, value in saved.items():
        if f".{series_bias.BIAS_MODULE}." not in f".{name}":
            continue
        if want is not None and tuple(value.shape) != want:
            raise ValueError(
                f"{source} holds a series bias of shape "
                f"{tuple(value.shape)}, this run one of {want}: continue it "
                "with the code it was trained with"
            )


def start_from(model: Any, adapter: Path) -> None:
    """Load a saved adapter's LoRA and series bias weights into `model`.

    `model` is the PEFT model with a fresh adapter
    (`adapter.lora_model`), its
    series bias attached with the saved adapter's pairs.
    Every weight in the saved adapter's file must reach the model.

    Raises
    ------
    ValueError
        If the saved adapter's series bias pairs or shape are not the
        model's, only one has the delay layer, or a weight does not load.
    """
    from peft import set_peft_model_state_dict

    saved = series_bias.adapter_pairs(adapter)
    if saved != series_bias.model_pairs(model):
        raise ValueError(
            f"{adapter} holds series bias pairs {saved}, the model "
            f"{series_bias.model_pairs(model)}"
        )
    if delay_layer.adapter_has(adapter) != delay_layer.installed(model):
        raise ValueError(
            f"{adapter} and the model: only one has the delay layer"
        )
    weights = series_bias._saved_weights(adapter)
    check_shapes(model, weights, adapter)
    set_peft_model_state_dict(model, weights)
    series_bias._check_loaded(model, adapter, weights)


def init_settings(adapter: Path | None) -> dict[str, Any]:
    """Return the starting adapter's entry of a checkpoint's settings.

    Its weights' SHA-256 and, where its settings are beside it or in the
    folder above, its settings hash. None without one.
    """
    if adapter is None:
        return {}
    adapter = Path(adapter)
    entry: dict[str, Any] = {
        "adapter_sha256": ft._sha256(adapter / "adapter_model.safetensors")
    }
    for where in (adapter, adapter.parent):
        try:
            found = json.loads((where / "settings.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(found, dict) and found.get("hash"):
            entry["settings_hash"] = found["hash"]
            break
    return {"init_adapter": entry}


def learning_rate(sims: float, base: float, outbreaks: int) -> float:
    """Return the learning rate once `sims` simulations are trained.

    It falls linearly from `base` to zero over the run's `outbreaks`
    simulations, so it reaches zero as the last simulation's last batch
    is trained, however the blocks are packed into steps.
    """
    return base * max(0.0, 1 - sims / outbreaks)


def sims_done(done: int, size: int, position: int, steps: int) -> float:
    """Return the simulations trained before step `position` of a chunk.

    `done` simulations before the chunk of `size`, planned as `steps`
    steps: within the chunk, its share of steps taken, so the rate falls
    smoothly.
    """
    return done + size * position / steps


def saved_batch(state_dir: Path) -> int | None:
    """Return the batch a saved state was trained at, None without one."""
    path = state_dir / "state.json"
    if not path.exists():
        return None
    recipe = json.loads(path.read_text()).get("recipe") or {}
    batch = recipe.get("batch_size")
    return int(batch) if batch is not None else None


def tune_batch(
    args: Any,
    model: Any,
    blocks: list[dict[str, Any]],
    device: Any,
    precision: str,
    scaler: Any,
    state_dir: Path,
    size: str,
    saved: int | None = None,
) -> dict[str, Any]:
    """Return the run's batch and how it was chosen (`batchtune`).

    A number is kept, and without CUDA `auto` is the reference batch.
    On a CUDA card `auto` is the resumed state's batch (`saved`, else
    the one `state_dir` records), the cache's
    (`args.batch_cache`, by default beside the state) or timed on
    `blocks` at each candidate. Timing accumulates gradients and clears
    them, never stepping the optimiser, with the random state kept, so
    training runs as it would at that batch without the timing.
    """
    from chronos.chronos2.dataset import DatasetMode

    planned = batchtune.planned_batch(args.batch_size, str(device))
    if planned is not None:
        source = "fixed" if args.batch_size != "auto" else "no CUDA"
        return {"batch": planned, "source": source}
    card = str(device)
    key = batchtune.cache_key(
        ft.gpu_name(card), ft.gpu_memory(card), size, ft.BLOCK_LIMIT, precision
    )
    cache = args.batch_cache or state_dir.parent / "batches.json"
    sizes = np.array([int(b["context"].shape[0]) for b in blocks])
    lengths = np.array([b["prediction_length"] for b in blocks])
    accepted = adapter.accepted_inputs()
    rule = memory_rule(model, device, None)

    def zero() -> None:
        model.zero_grad(set_to_none=True)
        free_memory()

    def measure(batch: int) -> float | None:
        data = ByLength(
            blocks, batch, DatasetMode.TRAIN, series_bias.needs_rows(model)
        )
        backward = batch_backward(
            data, model, accepted, device, rule, precision, scaler
        )

        def step(indices: list[int]) -> None:
            accumulate(indices, backward, zero)
            model.zero_grad(set_to_none=True)

        with batchtune.kept_rng():
            rate = batchtune.time_batch(
                sizes, lengths, batch, step, seed=args.seed
            )
        zero()
        log(f"batch {batch}: {rate or 0:.0f} series a second")
        return rate

    if saved is None:
        saved = saved_batch(state_dir)
    return batchtune.tuned_batch(cache, key, measure, saved)


def quarantine(sim_dir: Path, seed: int, reason: str) -> None:
    """Move a bad batch's files aside, so the driver runs it again.

    Raises
    ------
    RuntimeError
        If the batch is linked to its round's files, naming them: moving
        the links would leave them dangling and run nothing again.
    """
    linked = [
        f
        for f in (
            sim_dir / f"counts-{seed}.csv.gz",
            sim_dir / f"settings-{seed}.csv",
        )
        if f.is_symlink()
    ]
    if linked:
        raise RuntimeError(
            f"simulation batch {seed} {reason}: "
            + ", ".join(str(f.resolve()) for f in linked)
        )
    where = sim_dir / "bad" / f"{seed}-{int(time.time())}"
    where.mkdir(parents=True, exist_ok=True)
    for path in (
        sim_dir / f"counts-{seed}.csv.gz",
        sim_dir / f"settings-{seed}.csv",
        sim_dir / f"failures-{seed}.csv",
        sim_dir / "logs" / f"{seed}.log",
    ):
        if path.exists():
            path.rename(where / path.name)
    log(f"batch {seed} {reason}: moved to {where} to be run again")


# Outbreaks of each finished batch, by simulation folder and seed.
_READY: dict[tuple[Path, int], list[str]] = {}


def seed_done(sim_dir: Path, seed: int) -> bool:
    """Return whether a simulation batch has finished and is whole.

    A batch whose counts and settings hold different simulations is moved
    aside (`quarantine`), so it counts as not done and is run again. A
    failed batch is not done; the trainer stops for it only once it waits
    for it (`check_wait`).

    Raises
    ------
    RuntimeError
        If the batch is bad and linked to its round's files (`quarantine`).
    """
    if (sim_dir, seed) in _READY:
        return True
    counts = sim_dir / f"counts-{seed}.csv.gz"
    settings = sim_dir / f"settings-{seed}.csv"
    if not (counts.exists() and settings.exists()):
        return False
    a = set(simulations(read_ids(settings)))
    b = set(simulations(read_ids(counts)))
    if a != b:
        quarantine(sim_dir, seed, "has counts and settings that disagree")
        return False
    return True


FAILED = ("Execution halted", "Traceback (most recent call last)")
"""Errors in a failed batch's log."""

BATCH_WAIT_S = 6 * 3600.0
"""Seconds the trainer waits for a batch before it stops (`check_wait`)."""


def batch_logs(sim_dir: Path, seed: int) -> list[Path]:
    """Return batch `seed`'s log paths here and in linked round folders."""
    places = {sim_dir}
    for link in sim_dir.glob("counts-*.csv.gz"):
        if link.is_symlink():
            places.add(link.resolve().parent)
    return [p / "logs" / f"{seed}.log" for p in sorted(places)]


def batch_failed(sim_dir: Path, seed: int) -> Path | None:
    """Return the log of batch `seed` if it shows the batch failed."""
    for log_file in batch_logs(sim_dir, seed):
        if log_file.exists():
            text = log_file.read_text(errors="replace")
            if any(f in text for f in FAILED):
                return log_file
    return None


def check_wait(sim_dir: Path, seeds: Sequence[int], since: float) -> None:
    """Stop a wait, begun at `since`, for the first of `seeds` not done.

    Raises
    ------
    RuntimeError
        If that batch failed (`batch_failed`), or has not come in
        `BATCH_WAIT_S`.
    """
    seed = next((s for s in seeds if not seed_done(sim_dir, s)), None)
    if seed is None:
        return
    failed = batch_failed(sim_dir, seed)
    if failed is not None:
        raise RuntimeError(f"simulation batch {seed} failed: {failed}")
    waited = time.time() - since
    if waited > BATCH_WAIT_S:
        raise RuntimeError(
            f"simulation batch {seed} has not come in {waited / 3600:.1f} h"
            f" ({sim_dir}); run the workflow again to fetch or simulate it"
        )


def batch_outbreaks(sim_dir: Path, seed: int) -> list[str] | None:
    """Return a finished batch's outbreaks in order, or None if not done.

    A finished batch is read once and remembered.
    """
    if (sim_dir, seed) not in _READY:
        if not seed_done(sim_dir, seed):
            return None
        ids = read_ids(sim_dir / f"settings-{seed}.csv")
        _READY[sim_dir, seed] = sorted(ids, key=ft._order)
    return _READY[sim_dir, seed]


def ready_outbreaks(sim_dir: Path, seeds: Sequence[int]) -> list[str]:
    """Return the outbreaks of the finished batches, in order.

    The batches are read in seed order up to the first not yet finished.
    """
    out: list[str] = []
    for seed in seeds:
        ids = batch_outbreaks(sim_dir, seed)
        if ids is None:
            break
        out.extend(ids)
    return out


def next_chunk(
    sim_dir: Path,
    seeds: Sequence[int],
    trained: list[str],
    size: int,
) -> list[str] | None:
    """Return the next `size` outbreaks to train on, or None if not ready.

    They are the first outbreaks not yet `trained` of the finished
    batches in seed order, up to the first batch not finished, so a
    chunk waits for a missing batch and every run trains in seed order.
    """
    seen = set(trained)
    out: list[str] = []
    for seed in seeds:
        ids = batch_outbreaks(sim_dir, seed)
        if ids is None:
            break
        out.extend(o for o in ids if o not in seen)
        if len(out) >= size:
            return out[:size]
    return None


DRAWS_PER_PASS: int | None = None
"""Observation draws of each simulation a pass trains on; None is all."""

SUBSET_SEED = 0
"""Seed of the draws a pass takes (`snapshots`)."""


def snapshots(
    draws: list[str],
    rng: np.random.Generator,
    n_draws: int | None = None,
    subset_seed: int = 0,
) -> list[tuple[str, str, int]]:
    """Return the draws cut at each of `CUTS` snapshots, with a source each.

    Every observation draw is cut once at each snapshot, so a simulation
    of 10 draws gives 160 blocks; each block's source is drawn from
    `SOURCES` at its share (`SOURCE_SHARES`). With `n_draws`, a pass cuts
    only that many draws at each snapshot, sampled across all the draws
    by `subset_seed`, the simulation and the snapshot, so a later pass
    with another seed can take the others.
    """
    simulation = draws[0].rsplit("-", 1)[0] if draws else ""
    shares = np.array([ft.SOURCE_SHARES[s] for s in ft.SOURCES])
    shares = shares / shares.sum()
    out: list[tuple[str, str, int]] = []
    for j in range(ft.CUTS):
        chosen: Sequence[int] = range(len(draws))
        if n_draws is not None and n_draws < len(draws):
            chosen = sorted(
                np.random.default_rng(
                    [subset_seed, zlib.crc32(simulation.encode()), j]
                ).choice(len(draws), n_draws, replace=False)
            )
        for i in chosen:
            out.append((draws[i], str(rng.choice(ft.SOURCES, p=shares)), j))
    return out


def cut(
    sim_dir: Path,
    ids: list[str],
    seed: int,
    per_simulation: int,
    empty: list[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return a sample of blocks of each simulation, with its draw.

    A simulation's candidate blocks are each of its observation draws
    (`<id>-<draw>`) cut in each of `CUTS` slots of each source; a sample of
    `per_simulation` of them, seeded by the simulation, is cut. Blocks
    skipped for having no rows are described in `empty`.
    """
    seeds = sorted({ft._order(o)[0] for o in ids})
    counts = pd.concat(
        [pd.read_csv(sim_dir / f"counts-{s}.csv.gz") for s in seeds]
    )
    counts["simulation"] = simulations(counts["outbreak"])
    settings = pd.concat(
        [pd.read_csv(sim_dir / f"settings-{s}.csv") for s in seeds]
    ).set_index("outbreak")
    by = dict(tuple(counts.groupby("simulation")))
    out: list[tuple[str, dict[str, Any]]] = []
    for simulation in ids:
        row = cast(pd.Series, settings.loc[simulation])
        days = cast(float, row.get("max_delay", np.nan))
        weeks = ft.SIM_DELAY_WEEKS if pd.isna(days) else int(days) // 7
        draws = cast(
            dict[str, pd.DataFrame],
            dict(tuple(by[simulation].groupby("outbreak"))),
        )
        # One set of regions a simulation, the same in every draw and pass.
        nest = ft.simulation_regions(row)
        rng = np.random.default_rng([seed, zlib.crc32(simulation.encode())])
        candidates = snapshots(sorted(draws), rng, DRAWS_PER_PASS, SUBSET_SEED)
        k = min(per_simulation, len(candidates))
        chosen = [candidates[i] for i in rng.choice(len(candidates), k, False)]
        for outbreak in sorted(draws):
            picks = {(s, j) for o, s, j in chosen if o == outbreak}
            if not picks:
                continue
            draw_rng = np.random.default_rng(
                [seed, zlib.crc32(outbreak.encode())]
            )
            blocks = ft.outbreak_blocks(
                draws[outbreak],
                ft.strata(row),
                draw_rng,
                weeks,
                picks=picks,
                empty=empty,
                place_regions=nest,
            )
            out.extend((outbreak, block) for block in blocks)
    return out


def cut_code_value() -> Any:
    """Return the key of the code that decides the cut blocks.

    The parts of the repository's code the cut reaches (`stages`
    "blocks"): the sampling, the block design, the lag rule, the truth
    and the layout. Not training, evaluation or status, so an edit to
    those leaves saved blocks valid (`validation_blocks`). Not the
    simulator: the blocks are cut from sims already on disk, whose own
    files the key hashes (`sims_sha256`).
    """
    return stages.stage_value("blocks", ft.ROOT)


def sims_sha256(sim_dir: Path, ids: Sequence[str]) -> dict[str, str]:
    """Return the hashes of the sim files outbreaks `ids` are cut from.

    Each of their seeds' counts and settings files (`cut`), by name.
    """
    seeds = sorted({ft._order(o)[0] for o in ids})
    names = [
        name
        for s in seeds
        for name in (f"counts-{s}.csv.gz", f"settings-{s}.csv")
    ]
    return {name: ft._sha256(Path(sim_dir) / name) for name in names}


_POOLS: list[ProcessPoolExecutor] = []
"""The trainer's cutting pools, stopped if it fails (`main`)."""


def _init_cut_worker(parent: int, initargs: tuple[Any, ...]) -> None:
    # A trainer killed for its memory would otherwise leave its workers
    # waiting for tasks with its log pipe open, so the job's shell, and
    # the job, never end.
    from nowcastutils.workers import watch_parent

    watch_parent(parent)
    if initargs:
        init_worker(*initargs)


def cut_pool(
    workers: int, initargs: tuple[Any, ...] = ()
) -> ProcessPoolExecutor:
    """Return a pool of cutting workers that end with the trainer.

    Each worker runs `init_worker(*initargs)` (if given) and exits when
    the trainer does (`nowcastutils.workers.watch_parent`); `stop_pools`
    stops them at once.
    """
    pool = ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_cut_worker,
        initargs=(os.getpid(), initargs),
    )
    _POOLS.append(pool)
    return pool


def stop_pools() -> None:
    """Stop every cutting pool now, its queued and running cuts too.

    Without this a trainer that fails waits, as it exits, for every cut
    still queued: hours with the GPU held and idle.
    """
    while _POOLS:
        pool = _POOLS.pop()
        procs = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()


def main(root: Path | None = None) -> None:
    """Train on the chunks as they are simulated (`_main`).

    If training fails, the cutting workers are stopped first, so the
    trainer exits at once with the error.
    """
    try:
        _main(root)
    except BaseException:
        stop_pools()
        raise


def init_worker(
    max_series: int,
    sources: tuple[str, ...],
    univariate: float = ft.UNIVARIATE_SHARE,
    draws: int | None = None,
    subset_seed: int = 0,
    grid_file: Path | str = ft.GRID_FILE,
    loss_days: int | None = None,
    quiet_min_cases: int | None = None,
    block_limit: int | None = None,
    layout: str = "ragged",
    release_layer: dict[str, Any] | None = None,
    cuts: int = ft.CUTS,
    active_view_share: float = 0.0,
    active_view_share_fit: float = 0.0,
    age_grouped_share: float = 0.0,
    age_view_share: float = 0.0,
) -> None:
    """Give a cutting worker the trainer's block settings."""
    global DRAWS_PER_PASS, SUBSET_SEED
    ft.use_grid(grid_file)
    ft.MAX_SERIES, ft.SOURCES = max_series, sources
    ft.UNIVARIATE_SHARE = univariate
    ft.LOSS_HORIZON_DAYS = loss_days
    ft.QUIET_MIN_CASES = quiet_min_cases
    ft.BLOCK_LIMIT = block_limit
    ft.LAYOUT = layout
    ft.RELEASE_LAYER = release_layer
    ft.CUTS = cuts
    ft.ACTIVE_VIEW_SHARE = active_view_share
    ft.ACTIVE_VIEW_SHARE_FIT = active_view_share_fit
    ft.AGE_GROUPED_SHARE = age_grouped_share
    ft.AGE_VIEW_SHARE = age_view_share
    DRAWS_PER_PASS, SUBSET_SEED = draws, subset_seed


def _cut_part(
    sim_dir: Path, ids: list[str], seed: int, per_simulation: int
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Return `cut` of some simulations and the empty blocks skipped."""
    empty: list[str] = []
    return cut(sim_dir, ids, seed, per_simulation, empty), empty


def cut_in_workers(
    pool: Executor | None,
    sim_dir: Path,
    ids: list[str],
    seed: int,
    per_simulation: int,
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Return `cut` of the simulations `ids`, one task each run by `pool`.

    Each simulation's blocks are seeded by it alone, so the tasks, joined
    in order, are the blocks `cut` gives for all of them at once. Without
    a pool the tasks run here.
    """
    return _join(submit_cut(pool, sim_dir, ids, seed, per_simulation))


def submit_cut(
    pool: Executor | None,
    sim_dir: Path,
    ids: list[str],
    seed: int,
    per_simulation: int,
) -> list[Future[Any]]:
    """Start cutting each of the simulations `ids` (`cut_in_workers`).

    One task a simulation, so the workers take the next as each finishes
    and one large simulation holds up no others.
    """
    futures = []
    for simulation in ids:
        args = (sim_dir, [simulation], seed, per_simulation)
        if pool is None:
            future: Future[Any] = Future()
            future.set_result(_cut_part(*args))
        else:
            future = pool.submit(_cut_part, *args)
        futures.append(future)
    return futures


def _join(
    futures: list[Future[Any]],
    progress: Callable[[int, int], None] | None = None,
    every: float = 60.0,
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """Return the blocks and empty blocks of cut parts, in order.

    While they run, `progress(done, total)` is called every `every`
    seconds, so the trainer's status shows the cut going on.
    """
    if progress is not None:
        left = set(futures)
        while left:
            progress(len(futures) - len(left), len(futures))
            _, left = wait(left, timeout=every)
    pairs: list[tuple[str, dict[str, Any]]] = []
    empty: list[str] = []
    for future in futures:
        part, skipped = future.result()
        pairs.extend(part)
        empty.extend(skipped)
    return pairs, empty


def save_ahead(
    ahead: dict[tuple[str, ...], list[Future[Any]]],
    saved: set[tuple[str, ...]],
    save: Callable[[tuple[str, ...], list[Any], list[str]], None],
) -> set[tuple[str, ...]]:
    """Save each cut-ahead chunk whose cut is done; return those saved."""
    out = set(saved)
    for ids, futures in ahead.items():
        if ids not in out and all(f.done() for f in futures):
            save(ids, *_join(futures))
            out.add(ids)
    return out


def write_whole(path: Path, text: str) -> None:
    """Write `text` to `path` through a temporary file, so it is whole."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


SKIPPED_WARN = 0.01
"""Share of steps skipped for a non-finite gradient past which the
trainer warns (`record_skipped`)."""


def record_skipped(
    history: list[dict[str, Any]], step: int, loss: float, blocks: list[str]
) -> int:
    """Add a skipped step and its blocks to `history`; return the count.

    A step is skipped when its loss is finite but a gradient is not: the
    fp16 scaler halves and the batch is not trained on (`finite_step`).
    """
    history.append(
        {"step": step, "skipped": float(loss), "skipped_blocks": blocks}
    )
    return skipped_steps(history)


def skipped_steps(history: list[dict[str, Any]]) -> int:
    """Return how many steps in `history` were skipped (`record_skipped`)."""
    return sum("skipped" in entry for entry in history)


def forward(
    model: Any,
    batch: dict[str, Any],
    accepted: Any,
    device: Any = None,
) -> Any:
    """Run the model on a batch, its rows given their places if any."""
    import torch

    inputs = {
        k: v.to(device or model.device) if torch.is_tensor(v) else v
        for k, v in batch.items()
        if k in accepted
    }
    target = inputs.get("future_target")
    if HEAD_LOSS and target is not None and "aggregation_mask" in accepted:
        # The head's loss over the forecast's weeks (`HEAD_LOSS`).
        inputs["aggregation_mask"] = adapter.head_windows(*target.shape).to(
            target.device
        )
    with series_bias.assigned(
        model, batch.get("series_rows"), batch.get("series_days")
    ):
        return model(**inputs)


class RunAgainError(RuntimeError):
    """A step ran out of memory, and the rule now runs one its size with less.

    Raised by `train_step`; `accumulate` runs its batch again whole.
    """


def train_step(
    model: Any,
    batch: dict[str, Any],
    accepted: Any,
    device: Any,
    share: float,
    rule: MemoryRule | None = None,
    meter: Any = None,
    precision: str = "fp32",
    scaler: Any = None,
) -> float:
    """Accumulate a batch's gradients, scaled by `share`; return its loss.

    The forward pass runs at `precision` (`runtime.training_autocast`):
    the weights, their gradients and the loss stay fp32. With a `scaler`
    (`runtime.grad_scaler`), the loss is scaled before backward, and
    `finite_step` unscales the gradients.

    Forward and backward both run with the rows' places assigned, so a
    block recomputed in backward (`group_attention.RECOMPUTING`) gets the
    same group mask. With a `rule`, a batch predicted not to fit is
    recomputed from the start, and the peak `meter` measures (by default
    `CudaPeak`) is recorded in it. Either way the gradients are the same.
    A batch that runs out of memory having held more than the rule now
    allows for its size raises `RunAgainError`; one already recomputed
    raises the error on to `accumulate`.
    """
    series, tokens = int(batch["context"].shape[0]), batch_tokens(batch)
    large = rule is not None and rule.needs_recompute(series, tokens)
    if rule is not None:
        meter = meter or CudaPeak()
        meter.start()
    try:
        with (
            recompute_every_block() if large else nullcontext(),
            series_bias.assigned(
                model, batch.get("series_rows"), batch.get("series_days")
            ),
        ):
            with runtime.training_autocast(str(device), precision):
                loss = forward(model, batch, accepted, device).loss
            # Kept fp32 whatever the autocast; a no-op on an fp32 loss.
            loss = loss.float()
            scaled = loss * share
            if scaler is not None:
                scaled = scaler.scale(scaled)
            scaled.backward()
    except RuntimeError as error:
        recomputed = large or group_attention.RECOMPUTING["all"]
        if (
            rule is not None
            and "out of memory" in str(error)
            and not recomputed
        ):
            rule.ran_out(series, tokens)
            raise RunAgainError(str(error)) from error
        raise
    if rule is not None:
        recomputed = large or group_attention.RECOMPUTING["all"]
        rule.record(series, tokens, recomputed, meter.peak())
    return float(loss.detach())


def batch_backward(
    data: Any,
    model: Any,
    accepted: Any,
    device: Any,
    rule: MemoryRule | None,
    precision: str,
    scaler: Any,
) -> Callable[[list[int], float], float]:
    """Return `accumulate`'s backward over `data`'s batches.

    It builds the batch of the given rows, accumulates its gradients
    scaled by the share (`train_step`) and returns its loss. Both trainers
    use it.
    """

    def backward(part: list[int], share: float) -> float:
        with speed.phase("build"):
            batch = data._build_batch(part)
        value = train_step(
            model,
            batch,
            accepted,
            device,
            share,
            rule,
            precision=precision,
            scaler=scaler,
        )
        del batch
        return value

    return backward


def bias_summary(model: Any) -> dict[str, Any]:
    """Return each series bias pair's values, by layer and head, and range.

    The values to four decimals, as every evaluation step logs them.
    Empty for a model without the bias.
    """
    out = {}
    for name, p in model.named_parameters():
        pair = name.rsplit(".", 1)[-1]
        if series_bias.BIAS_MODULE not in name:
            continue
        if not p.requires_grad:
            continue
        values = p.detach().float().cpu()
        out[pair] = {
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
            "values": values.double().round(decimals=4).tolist(),
        }
    return out


def _bias_range(summary: dict[str, Any]) -> str:
    """Describe the bias pairs' means and ranges for the log."""
    return ", ".join(
        f"{k} {v['mean']:+.3f} [{v['min']:+.3f}, {v['max']:+.3f}]"
        for k, v in summary.items()
    )


def block_rows(blocks: list[dict[str, Any]]) -> np.ndarray:
    """Return the places, parents and roles of blocks' rows batched together.

    A block's targets are at its `target_places` (a place's daily counts,
    then its period totals), then each place's lags
    (`series_bias.block_rows`); each block's places are its own
    (`series_bias.batch_rows`).
    """
    return series_bias.batch_rows(
        [
            series_bias.block_rows(
                b.get("target_places", range(int(b["n_targets"]))),
                int(b["n_covariates"]),
                block_parents(b),
            )
            for b in blocks
        ]
    )


def block_days(blocks: list[dict[str, Any]]) -> np.ndarray:
    """Return the delays of blocks' rows batched together, in days.

    In `block_rows`' order, NaN for a count row (`delay_layer.row_days`).
    """
    out = []
    for b in blocks:
        n = int(b["n_targets"])
        step = ft.DAYS_PER_STEP[b.get("source", "daily")]
        cells = np.asarray(b["context"])[n:]
        out.append(delay_layer.row_days(cells, n, step))
    return np.concatenate(out)


def block_parents(block: dict[str, Any]) -> list[int]:
    """Return each place's parent in a block (`series_bias.parents_of`).

    A block without place names links every place to the country, when
    it holds it, by its levels.
    """
    if "places" in block:
        return series_bias.parents_of(block["places"])
    levels = list(block["levels"])
    root = levels.index("national") if "national" in levels else -1
    return [-1 if i == root else root for i in range(len(levels))]


def tensors(block: dict[str, Any]) -> dict[str, Any]:
    """Return a block with its arrays as the tensors the model reads."""
    import torch

    context = torch.from_numpy(block["context"])
    return {
        **block,
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
    }


def attach_attention(
    model: Any,
    bias: bool,
    pairs: Sequence[str] = series_bias.PAIRS,
    recompute_above: int | None = None,
    delay: bool = False,
) -> None:
    """Run the group attention over each block, with the pair biases if on.

    `series_bias.attach` with `pairs` if `bias`, then
    `group_attention.install`; above `recompute_above` series a training
    step recomputes each encoder block in backward. With `delay`, the
    delay layer (`delay_layer.attach`).

    Raises
    ------
    ValueError
        If `delay` is asked for without `bias`.
    """
    if delay and not bias:
        raise ValueError("the delay layer trains with the series bias")
    if bias:
        series_bias.attach(model, pairs)
    group_attention.install(model, recompute_above)
    if delay:
        delay_layer.attach(model)


OFF_GPU_CHECKPOINT_ABOVE: Final = 733
"""`checkpoint_above: auto` off CUDA, where no card's memory sizes it."""


def checkpoint_above_arg(text: str) -> int | str:
    """Read a `--checkpoint-above`: a number of series or `auto`."""
    return "auto" if text == "auto" else int(text)


def resolve_checkpoint_above(
    value: int | str, device: str, precision: str
) -> int:
    """Return the series above which a step recomputes, from `value`.

    A number is kept. `auto` is the most series a step with nothing
    recomputed fits on the CUDA card `device` (`memory.held_capacity`,
    at `precision`), so a step recomputes only when it would not fit;
    off CUDA it is `OFF_GPU_CHECKPOINT_ABOVE`. Memory and speed only.
    """
    from nowcastfoundation import memory

    if value != "auto":
        return int(value)
    total = ft.gpu_memory(device) if str(device).startswith("cuda") else None
    if total is None:
        return OFF_GPU_CHECKPOINT_ABOVE
    return memory.held_capacity(total, precision=precision, size=SIZE)


@contextmanager
def recompute_every_block() -> Iterator[None]:
    """Checkpoint every encoder block while open, whatever its series.

    Memory also grows with a block's context: a block under the series
    threshold with a long context can run out of memory alone, and
    recomputing its activations gives the same gradients in less memory.
    """
    before = group_attention.RECOMPUTING["all"]
    group_attention.RECOMPUTING["all"] = True
    try:
        yield
    finally:
        group_attention.RECOMPUTING["all"] = before


ACTIVATION_BYTES: Final = 750_000
"""GPU memory a training step is taken to hold for backward per
series and token, without recomputation, until the trainer has measured
its own (`MemoryRule`). Conservative: on an RTX 2070 (8 GB) blocks of 600
to 730 series ran out of memory from about 9,900 series x tokens."""

MEMORY_MARGIN: Final = 0.15
"""Share of the device's memory a step leaves unused (`MemoryRule`): the
CUDA context, the display and the allocator's fragmentation."""

FIT_FROM: Final = 2_000
"""Fewest series x tokens of a step whose measured peak fits the cost, so
fixed costs of small steps do not inflate it."""

FIT_AFTER: Final = 50
"""Measured steps the fitted cost needs before it replaces
`ACTIVATION_BYTES`."""


def batch_tokens(batch: dict[str, Any]) -> int:
    """Return the tokens the model runs a batch's series over.

    Its context patches (after `trim_context`), the reg token and its
    output patches.
    """
    width = int(batch["context"].shape[-1])
    outputs = int(batch.get("num_output_patches", 1))
    return -(-width // INPUT_PATCH) + 1 + outputs


def fixed_footprint(model: Any) -> int:
    """Return the bytes the trainer holds whatever the step.

    The model's parameters and buffers, and for each trainable parameter
    its gradient and the optimiser's two moments. Counted from the model,
    not measured, so a resumed run has the same.
    """
    held = sum(t.numel() * t.element_size() for t in model.parameters())
    held += sum(t.numel() * t.element_size() for t in model.buffers())
    trained = sum(
        t.numel() * t.element_size()
        for t in model.parameters()
        if t.requires_grad
    )
    return int(held + 3 * trained)


class MemoryRule:
    """Decide which training steps recompute their activations.

    A step's peak is predicted as its series x tokens (`batch_tokens`)
    times the activation cost per series and token, plus its group
    attention's scores (`memory.group_bytes`). A step predicted over
    the budget, the device's total memory less the trainer's fixed
    footprint (`fixed_footprint`) and `MEMORY_MARGIN` of the total, is
    recomputed from the start, which gives the same gradients in less
    memory. The cost starts at `ACTIVATION_BYTES`. Each step run without
    recomputation of at least `FIT_FROM` series x tokens has its measured
    peak, less its pairs' part, recorded, and once `FIT_AFTER` are, the
    cost is the most any of them used per series and token. A step that
    runs out of memory raises the cost so that one its size is recomputed.
    The cost depends only on the steps run, so the same run history on the
    same card makes the same decisions, and it is kept in the trainer's
    state (`state`).
    """

    def __init__(
        self,
        total: int,
        footprint: int,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.total = total
        self.footprint = footprint
        self.budget = total - footprint - int(MEMORY_MARGIN * total)
        state = state or {}
        self.measured = int(state.get("measured", 0))
        self.most = int(state.get("most", 0))
        self.floor = int(state.get("floor", 0))
        self.rows: list[dict[str, Any]] = []

    @property
    def cost(self) -> int:
        """Return the activation bytes per series and token in use."""
        fitted = self.most if self.measured >= FIT_AFTER else ACTIVATION_BYTES
        return max(fitted, self.floor)

    def predict(self, series: int, tokens: int) -> int:
        """Return a step's predicted peak without recomputation."""
        return series * tokens * self.cost + self.pairs(series, tokens)

    @staticmethod
    def pairs(series: int, tokens: int) -> int:
        """Return a step's bytes for its pairs of series.

        At half precision, the trainer's on CUDA.
        """
        return memory_model.group_bytes(series, tokens, "bf16", SIZE)

    def needs_recompute(self, series: int, tokens: int) -> bool:
        """Return whether a step must recompute its activations to fit."""
        return self.predict(series, tokens) > self.budget

    def record(
        self,
        series: int,
        tokens: int,
        recomputed: bool,
        peak: int,
    ) -> None:
        """Record a step's measured peak, fitting the cost from it."""
        self.rows.append(
            {
                "series": series,
                "tokens": tokens,
                "recomputed": recomputed,
                "predicted": self.predict(series, tokens),
                "measured": peak,
                "cost": self.cost,
            }
        )
        if recomputed or series * tokens < FIT_FROM:
            return
        self.measured += 1
        own = peak - self.pairs(series, tokens)
        self.most = max(self.most, -(-own // (series * tokens)))

    def ran_out(self, series: int, tokens: int) -> None:
        """Change the rule so that a step this size is recomputed whole."""
        left = max(self.budget - self.pairs(series, tokens), 0)
        self.floor = max(self.floor, left // (series * tokens) + 1)

    def state(self) -> dict[str, Any]:
        """Return what a resumed run needs to make the same decisions."""
        return {
            "measured": self.measured,
            "most": self.most,
            "floor": self.floor,
        }


class CudaPeak:
    """Measure the GPU memory a step allocates above what it starts with."""

    def __init__(self) -> None:
        self.base = 0

    def start(self) -> None:
        """Reset the device's peak and note the memory in use."""
        import torch

        torch.cuda.reset_peak_memory_stats()
        self.base = torch.cuda.memory_allocated()

    def peak(self) -> int:
        """Return the step's peak above its start."""
        import torch

        return int(torch.cuda.max_memory_allocated()) - self.base


def view_tokens(block: dict[str, Any], length: int) -> int:
    """Return the tokens a training batch of `block` alone runs over.

    Its context (`ft.CONTEXT` steps, as a training batch slices it) less
    the leading patches no row observes (`trim_context`), the reg token
    and its output patches (`batch_tokens`). A batch runs over the most
    of its blocks'.
    """
    import torch

    context = torch.as_tensor(block["context"])[:, : ft.CONTEXT]
    width = int(context.shape[1])
    seen = (~torch.isnan(context)).any(dim=0)
    first = int(seen.to(torch.int8).argmax()) if bool(seen.any()) else width
    keep = max(INPUT_PATCH, -(-(width - first) // INPUT_PATCH) * INPUT_PATCH)
    keep = min(keep, width)
    return -(-keep // INPUT_PATCH) + 1 + -(-length // ft.OUTPUT_PATCH)


def plan_views(
    data: Any,
    plan: Sequence[tuple[int, Sequence[int]]],
    precision: str,
    size: str,
) -> list[worstblock.View]:
    """Return each step of a chunk's `plan` as the memory model sees it.

    Its series, its tokens (`view_tokens`) and the memory model's bytes
    for it recomputed (`memory.train_bytes`), from `data`'s blocks
    (`ByLength`) without building its batch.
    """
    views = []
    for step, (_, indices) in enumerate(plan):
        rows = sum(int(data.inputs[i]["context"].shape[0]) for i in indices)
        tokens = max(
            view_tokens(data.inputs[i], int(data.lengths[i])) for i in indices
        )
        views.append(
            worstblock.View(
                step,
                rows,
                tokens,
                memory_model.train_bytes(rows, tokens, precision, size),
            )
        )
    return views


_WORST_CHECKED: dict[str, bool] = {"done": False}
"""Whether this process has run its worst-block check
(`worst_block_check`): once a process, not once a chunk."""


def worst_block_check(
    model: Any,
    data: Any,
    plan: Sequence[tuple[int, Sequence[int]]],
    accepted: Any,
    device: Any,
    precision: str,
    rule: MemoryRule | None,
    params: Sequence[Any],
    enabled: bool = True,
    meter: Any = None,
    size: str | None = None,
) -> None:
    """Run the chunk's costliest steps once before training them.

    Once a process (`_WORST_CHECKED`), before its first training step:
    the steps of `plan` the memory model ranks costliest
    (`worstblock.costliest`, `plan_views`), each one forward and backward
    pass (`train_step`) of its batch as training builds it, at
    `precision`, recomputed where the `rule` would recompute it, with
    the LoRA and series bias as trained. It runs without the gradient
    scaler, which scales only the loss and is left as it was. Its peak
    (`meter`, by default `CudaPeak`) is logged against the card and the
    memory model's prediction (`worstblock.check`), which stops the run
    if the step does not fit even recomputed. The rule records nothing,
    the gradients are discarded, the optimiser is not touched and the
    random state is restored (`worstblock.kept_rng`), so training is as
    it would have been. Off (`--no-worst-block-check`) or without CUDA it
    logs one line and runs nothing. The memory model sizes the model at
    `size`, by default the trainer's (`SIZE`).
    """
    if _WORST_CHECKED["done"]:
        return
    _WORST_CHECKED["done"] = True
    if not enabled:
        log("worst-block check off (--no-worst-block-check)")
        return
    if rule is None or not str(device).startswith("cuda"):
        log(f"worst-block check skipped: no CUDA device ({device})")
        return
    size = SIZE if size is None else size

    def run(view: worstblock.View, recompute: bool) -> None:
        batch = data._build_batch(list(plan[view.step][1]))
        with recompute_every_block() if recompute else nullcontext():
            train_step(model, batch, accepted, device, 1.0, precision=precision)

    def clear() -> None:
        for p in params:
            p.grad = None
        free_memory()

    with worstblock.kept_rng():
        worstblock.check(
            plan_views(data, plan, precision, size),
            run,
            needs_recompute=lambda v: rule.needs_recompute(v.rows, v.tokens),
            predict=lambda v, recomputed: memory_model.train_bytes(
                v.rows, v.tokens, precision, size, recomputed
            ),
            meter=meter or CudaPeak(),
            total=rule.total,
            clear=clear,
            log=log,
        )


TRAINER_GPU_ENV = "TRAINER_GPU_MB"
"""The environment variable with the GPU memory (MB) a trainer plans its
steps in, where it shares its card with forecasting jobs; unset, the
whole card."""


def trainer_card(total: int, given: str | None) -> int:
    """Return the card bytes a trainer plans in: `total`, or `given` MB.

    The smaller of the two. A trainer kept to less recomputes the steps
    that would not fit (`MemoryRule`): the same gradients, in less
    memory, more slowly.
    """
    if not given:
        return total
    return min(total, int(float(given) * 2**20))


def memory_rule(
    model: Any, device: Any, state: dict[str, Any] | None
) -> MemoryRule | None:
    """Return the trainer's `MemoryRule` on CUDA, or None elsewhere.

    It plans in the card's memory, or in what `TRAINER_GPU_ENV` keeps it
    to (`trainer_card`).
    """
    import torch

    if not torch.cuda.is_available() or str(device).startswith(("cpu", "mps")):
        return None
    total = trainer_card(
        torch.cuda.get_device_properties(device).total_memory,
        os.environ.get(TRAINER_GPU_ENV),
    )
    return MemoryRule(total, fixed_footprint(model), state)


def series_threshold(above: int, rule: MemoryRule | None) -> int | None:
    """Return the series above which every step is recomputed, if any.

    With a memory rule the rule alone decides, from each step's series and
    tokens; without one (off CUDA) the threshold `above` does.
    """
    return None if rule is not None else above


MEMORY_FILE = "memory.csv"
"""Each training step's series, tokens, whether it was recomputed or held
its series bias, and its predicted and measured peak (`MemoryRule`), in
the run's training folder."""


def record_memory(out: Path, step: int, rule: MemoryRule) -> None:
    """Add the rule's rows for `step` to `MEMORY_FILE` and clear them."""
    if not rule.rows:
        return
    path = out / MEMORY_FILE
    frame = pd.DataFrame(rule.rows).assign(step=step)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)
    rule.rows.clear()


def trim_memory(out: Path, step: int) -> None:
    """Keep the rows of `MEMORY_FILE` up to `step`, for a resumed run."""
    path = out / MEMORY_FILE
    if path.exists():
        frame = pd.read_csv(path)
        frame[frame["step"] <= step].to_csv(path, index=False)


_PROGRESS: dict[str, Callable[[int, int], None] | None] = {"report": None}
"""Who `report_batch` tells of each batch, inside `batch_progress`."""


@contextmanager
def batch_progress(report: Callable[[int, int], None]) -> Iterator[None]:
    """Tell `report` of each batch of a pass while open.

    `report(k, n)` follows batch `k` of the pass's `n`
    (`ByLength.indices`), so a long validation-loss evaluation shows how far it
    has got.
    """
    _PROGRESS["report"] = report
    try:
        yield
    finally:
        _PROGRESS["report"] = None


def report_batch(k: int, n: int) -> None:
    """Tell `batch_progress`'s reporter, if any, that batch `k` of `n` ran."""
    report = _PROGRESS["report"]
    if report is not None:
        report(k, n)


INPUT_PATCH = 16
"""Steps in one of the model's input patches."""


def trim_context(batch: dict[str, Any]) -> dict[str, Any]:
    """Return a batch without its leading context patches that no row observes.

    Blocks are left-padded to `ft.CONTEXT` with missing values, and early in
    an outbreak most of the context is missing in every row. Chronos-3 masks
    a patch with no observation out of time and group attention, its time
    encoding counts back from the context's end, and its rotary positions
    are relative, so cutting whole such patches from the left leaves the
    loss and gradients as they were, while the step works on fewer tokens.
    At least one patch is kept.
    """
    import torch

    context = batch["context"]
    seen = (~torch.isnan(context)).any(dim=0)
    width = context.shape[1]
    first = int(seen.to(torch.int8).argmax()) if bool(seen.any()) else width
    keep = max(INPUT_PATCH, -(-(width - first) // INPUT_PATCH) * INPUT_PATCH)
    if keep >= width:
        return batch
    return {**batch, "context": context[:, width - keep :]}


class ByLength:
    """Upstream datasets of blocks, one for each prediction length.

    Upstream's `Chronos2Dataset`, which Chronos-3's pipeline uses too.

    `_build_batch` takes indices of blocks that share a length
    (`finetune.chronos.plan_by_length`), as `Chronos2Dataset` does.
    """

    def __init__(
        self,
        blocks: list[dict[str, Any]],
        batch_size: int,
        mode: Any,
        bias: bool = False,
    ) -> None:
        from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

        # With the series bias, each batch carries its rows' places and
        # parents (`block_rows`).
        self.bias = bias
        self.batch_size = batch_size
        self.inputs = [tensors(b) for b in blocks]
        self.lengths = [b["prediction_length"] for b in blocks]
        self.local: dict[int, int] = {}
        self.data = {}
        for length in sorted(set(self.lengths)):
            idx = [i for i, n in enumerate(self.lengths) if n == length]
            self.local |= {i: j for j, i in enumerate(idx)}
            self.data[length] = Chronos2Dataset(
                inputs=[self.inputs[i] for i in idx],
                context_length=ft.CONTEXT,
                prediction_length=length,
                batch_size=batch_size,
                output_patch_size=ft.OUTPUT_PATCH,
                mode=mode,
                **(
                    {"min_past": ft.CONTEXT}
                    if mode == DatasetMode.TRAIN
                    else {}
                ),
            )

    def _build_batch(self, indices: list[int]) -> dict[str, Any]:
        """Return the batch of blocks `indices`, all of one length."""
        length = self.lengths[indices[0]]
        batch = self.data[length]._build_batch([self.local[i] for i in indices])
        if self.bias:
            blocks = [self.inputs[i] for i in indices]
            batch["series_rows"] = block_rows(blocks)
            batch["series_days"] = block_days(blocks)
        return trim_context(batch)

    def indices(self) -> Any:
        """Yield every block's index once, in batches of one length.

        The batches of `plan`, each reported once used (`report_batch`).
        """
        planned = self.plan()
        for k, batch in enumerate(planned, start=1):
            yield batch
            report_batch(k, len(planned))

    def plan(self) -> list[list[int]]:
        """Return every block's index once, in batches of one length.

        Batches are those the upstream dataset's sequential batches make:
        blocks in order until a batch holds `batch_size` series.
        """
        planned = []
        for length in self.data:
            idx = [i for i, n in enumerate(self.lengths) if n == length]
            batch, rows = [], 0
            for i in idx:
                batch.append(i)
                rows += int(self.inputs[i]["context"].shape[0])
                if rows >= self.batch_size:
                    planned.append(batch)
                    batch, rows = [], 0
            if batch:
                planned.append(batch)
        return planned

    def batches(self) -> Any:
        """Yield every block once, in batches of one length."""
        for indices in self.indices():
            yield self._build_batch(indices)


def nowcast_steps(block: dict[str, Any]) -> int:
    """Return a block's nowcast steps, from its start to the cut-off.

    A block starts $D$ steps before the release's cut-off, where $D$ is
    its release lag, and records them. With no record, each of its places
    has one lag series for each of those steps, so $D$ is its lag series
    over its places. A block with fewer lag series (`ft.pattern_block`)
    or none (`ft.complete_block`) needs its record.
    """
    if "nowcast" in block:
        return int(block["nowcast"])
    places = len(block.get("places", ())) or int(block["n_targets"])
    return int(block["n_covariates"]) // places


def validation_parts(
    model: Any, blocks: list[dict[str, Any]], batch_size: int
) -> dict[str, float]:
    """Return the mean quantile loss of a model on blocks, and its parts.

    `loss` is `held_out_loss`; `nowcast` and `forecast` are its parts
    over the steps to each block's cut-off (`nowcast_steps`) and after
    it, which sum to it.
    """
    import torch
    from chronos.chronos2.dataset import DatasetMode

    data = ByLength(
        blocks,
        batch_size,
        DatasetMode.VALIDATION,
        series_bias.needs_rows(model),
    )
    accepted = adapter.accepted_inputs()
    training = model.training
    model.eval()
    losses: dict[str, list[float]] = {"loss": [], "nowcast": [], "forecast": []}
    weights = []
    with torch.no_grad(), adapter.LossSplit() as split:
        for indices in data.indices():
            batch = data._build_batch(indices)
            split.steps = np.concatenate(
                [
                    np.full(
                        int(blocks[i]["context"].shape[0]),
                        nowcast_steps(blocks[i]),
                    )
                    for i in indices
                ]
            )
            if len(split.steps) != len(batch["context"]):
                raise ValueError("a batch's rows are not its blocks' rows")
            losses["loss"].append(float(forward(model, batch, accepted).loss))
            for part in ("nowcast", "forecast"):
                losses[part].append(split.parts[part])
            weights.append(len(batch["context"]))
    model.train(training)
    return {k: float(np.average(v, weights=weights)) for k, v in losses.items()}


def checkpoint_stage(n: int) -> str:
    """Return the status stage while checkpoint `n<n>` is evaluated."""
    return f"evaluating checkpoint n{n}"


def loss_parts(name: str, parts: dict[str, float]) -> dict[str, float]:
    """Return a loss's nowcast and forecast parts as `<name>_<part>`."""
    return {f"{name}_{k}": parts[k] for k in ("nowcast", "forecast")}


def _described(parts: dict[str, float]) -> str:
    """Describe a loss's nowcast and forecast parts for the log."""
    return (
        f" (nowcast {parts['nowcast']:.4f}, forecast {parts['forecast']:.4f})"
    )


def validation_loss(
    model: Any, blocks: list[dict[str, Any]], batch_size: int
) -> float:
    """Return the mean quantile loss of a model on blocks."""
    import torch
    from chronos.chronos2.dataset import DatasetMode

    data = ByLength(
        blocks,
        batch_size,
        DatasetMode.VALIDATION,
        series_bias.needs_rows(model),
    )
    accepted = adapter.accepted_inputs()
    training = model.training
    model.eval()
    losses, weights = [], []
    with torch.no_grad():
        for indices in data.indices():
            batch = data._build_batch(indices)
            losses.append(float(forward(model, batch, accepted).loss))
            weights.append(len(batch["context"]))
    model.train(training)
    return float(np.average(losses, weights=weights))


def free_memory(cache: bool = True) -> None:
    """Collect garbage; return the GPU memory PyTorch caches but does not use.

    Without `cache`, the garbage alone: the cache is kept for the next
    step to reuse (`speed.cache_every`).
    """
    import torch

    gc.collect()
    if not cache:
        return
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def settle_heap() -> None:
    """Collect garbage, then leave what survives out of later collections.

    `free_memory` collects every step, and each collection walks every
    object Python tracks: a chunk's blocks, the validation blocks and the
    model's modules. Frozen (`gc.freeze`), they are skipped, while the
    step's own garbage is still collected and reference counting still
    frees them. Called once a chunk, it first unfreezes, so cycles left by
    the chunk before are collected then.
    """
    gc.unfreeze()
    gc.collect()
    gc.freeze()


def memory() -> str:
    """Describe the GPU memory in use."""
    import torch

    if torch.backends.mps.is_available():
        used = torch.mps.current_allocated_memory() / 1e9
        driver = torch.mps.driver_allocated_memory() / 1e9
        return f"MPS allocated {used:.1f} GB, driver {driver:.1f} GB"
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1e9
        return f"CUDA allocated {used:.1f} GB"
    return "CPU"


CHECKPOINT_FILES: Final = (
    "finetuned-ckpt/adapter_config.json",
    "finetuned-ckpt/adapter_model.safetensors",
    "settings.json",
)
"""A checkpoint's files under its folder, which its release holds."""

RECORD_FILES: Final = ("outbreaks.txt", "blocks.txt")
"""What a checkpoint trained on, the one its folder holds."""


def write_sums(where: Path) -> Path:
    """Write `SUMS_FILE` of checkpoint `where`'s files; return the files.

    Its adapter, settings and the record of what it trained on
    (`RECORD_FILES`), the files its release holds besides the sums.
    """
    files = [where / f for f in CHECKPOINT_FILES]
    files += [where / f for f in RECORD_FILES if (where / f).is_file()]
    sums = where / SUMS_FILE
    sums.write_text("".join(f"{ft._sha256(f)}  {f.name}\n" for f in files))
    return sums


def stage_as(where: Path, tag: str, root: Path | str | None = None) -> str:
    """Stage checkpoint `where` under the local root as `tag`; return it.

    Writes its `SUMS_FILE` and links `<root>/<tag>` to its folder
    (`nowcastutils.endpoints`), so readers load it by its spec before,
    or without, any release. Nothing is uploaded.
    """
    write_sums(where)
    link = endpoints.local_dir(tag, root)
    link.parent.mkdir(parents=True, exist_ok=True)
    tmp = link.with_name(f".{tag}.tmp")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(where.resolve(), target_is_directory=True)
    if link.is_dir() and not link.is_symlink():
        shutil.rmtree(link)
    tmp.replace(link)
    log(f"staged {tag} at {link}")
    return tag


def stage(where: Path, key: str, root: Path | str | None = None) -> str:
    """Stage a checkpoint as `checkpoint-<key>` (`staged_name`); return it.

    `key` is its spec, `slots-<hash>` or a settings hash. Safe to run
    again: the link and sums are replaced in place.
    """
    return stage_as(where, staged_name(key), root)


def run_release(run_name: str) -> str:
    """Return the release of run `run_name`'s reported checkpoint."""
    return f"{RUN_RELEASE_PREFIX}{run_name}"


DEV_SUFFIX: Final = "-dev"
"""The suffix of a run's development release (`release_run`, `dev`)."""


def release_title(where: Path, run_name: str, *, dev: bool = False) -> str:
    """Return the title of the release of checkpoint `where` of a run."""
    if dev:
        return (
            f"Chronos-3 fine-tuned, run {run_name}: development checkpoint "
            f"{where.name}, replaced as training continues"
        )
    return f"Chronos-3 fine-tuned, run {run_name}"


def release_run(
    where: Path,
    run_name: str,
    *,
    repo: str = REPO,
    force: bool = False,
    dry_run: bool = False,
    dev: bool = False,
    reported: bool = False,
    run: Any = subprocess.run,
) -> str:
    """Release checkpoint `where` as run `run_name`'s one release.

    The release `checkpoint-<run>` holds the checkpoint the run reports
    only (workflow/scripts/release_endpoint.py chooses it): its adapter,
    settings, what it trained on, its validation losses if scored and
    `SUMS_FILE`. An existing release's assets are replaced
    only with `force`, which also deletes any asset of the checkpoint
    before that this one lacks; with `dry_run` nothing is uploaded and
    `SUMS_FILE` is not rewritten (`nowcastutils.endpoints.release`).
    With `dev`, `where` is a named checkpoint, not the reported one, and
    goes to its own release `checkpoint-<run>-dev` (`DEV_SUFFIX`) for
    development builds, never the run's; with `reported` too, it is the
    run's reported checkpoint (AUTO_RELEASE=dev) and its notes say so.

    Returns
    -------
    str
        The release tag.
    """
    if not dry_run:
        write_sums(where)
    files = [where / f for f in CHECKPOINT_FILES]
    files += [where / f for f in RECORD_FILES if (where / f).is_file()]
    if (where / sidecar.SIDECAR).is_file():
        files.append(where / sidecar.SIDECAR)
    files.append(where / SUMS_FILE)
    settings = json.loads((where / "settings.json").read_text())
    tag = run_release(run_name) + (DEV_SUFFIX if dev else "")
    chosen = (
        f"Development checkpoint {where.name} of fine-tuning run "
        f"{run_name}, named by hand before the run's selection (not its "
        "lowest validation loss)"
        if dev and not reported
        else f"Development release of the reported checkpoint {where.name} "
        f"of fine-tuning run {run_name}, its lowest validation loss"
        if dev
        else f"The reported checkpoint of fine-tuning run {run_name}, its "
        "lowest validation loss"
    )
    endpoints.release(
        tag,
        files,
        repo=repo,
        title=release_title(where, run_name, dev=dev),
        notes=(
            f"{chosen}: the LoRA "
            f"adapter of Chronos-3 with settings hash {settings['hash']}. "
            "Replaced in place when the run is released again. Check the "
            f"files with {SUMS_FILE}.\n\nThis was opened by a bot. Please "
            "ping @seabbs for any questions."
        ),
        force=force,
        dry_run=dry_run,
        exact=True,
        run=run,
    )
    return tag


OOM_PAUSE = 60
"""Seconds a block that runs out of memory alone waits before it reruns."""
OOM_WAITS = 120
"""Waits for memory (`OOM_PAUSE` each, two hours) before the run stops."""

OTHERS_MIN = 256 * 2**20
"""GPU memory other processes must hold for a block that runs out alone to
wait for them: more than a desktop's display server holds."""

_ALLOCATION = re.compile(
    r"Tried to allocate ([0-9.]+) ?(GiB|MiB|KiB|bytes|B)\b"
)
_UNITS = {"GiB": 2**30, "MiB": 2**20, "KiB": 2**10, "bytes": 1, "B": 1}


def requested_bytes(error: BaseException) -> int:
    """Return the allocation an out-of-memory error failed on, or 0."""
    found = _ALLOCATION.search(str(error))
    if found is None:
        return 0
    return int(float(found.group(1)) * _UNITS[found.group(2)])


def others_on_gpu() -> int | None:
    """Return the memory other processes hold on the trainer's GPU.

    Read from `nvidia-smi`'s compute processes on the GPUs that list the
    trainer. None when that cannot be read, or lists no process of the
    trainer (as in a container), so the other processes are unknown.
    """
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 3 or not fields[1].isdigit():
            continue
        mib = int(fields[2]) if fields[2].isdigit() else 0
        rows.append((fields[0], int(fields[1]), mib))
    own = os.getpid()
    gpus = {gpu for gpu, pid, _ in rows if pid == own}
    if not gpus:
        return None
    return sum(m for gpu, pid, m in rows if gpu in gpus and pid != own) * 2**20


def free_on_gpu() -> int:
    """Return the free memory on the current CUDA device, 0 off CUDA."""
    try:
        import torch
    except ImportError:
        return 0
    if not torch.cuda.is_available():
        return 0
    return int(torch.cuda.mem_get_info()[0])


def wait_for_memory(waits: int) -> None:
    """Log that memory ran out and sleep `OOM_PAUSE` seconds."""
    log(
        f"out of memory for a single block recomputed (wait {waits}/"
        f"{OOM_WAITS}): another process may hold the GPU; retrying in "
        f"{OOM_PAUSE} s"
    )
    time.sleep(OOM_PAUSE)


def accumulate(
    indices: list[int],
    backward: Any,
    zero: Any,
    wait: Any = wait_for_memory,
    recompute: Callable[[], AbstractContextManager[Any]] = (
        recompute_every_block
    ),
    others: Callable[[], int | None] = others_on_gpu,
    free: Callable[[], int] = free_on_gpu,
) -> float:
    """Return a batch's loss, accumulating its gradients by `backward`.

    The gradients are clear when it starts (`finite_step`). If memory runs
    out, they are cleared and the memory freed (`zero`). A part whose step
    asks to be run again (`RunAgainError`), the memory rule now running it with
    less, is run again whole, once; otherwise the batch is run again in
    halves, and so on, so every block is used once and they share the
    gradient as the whole batch would. A single block that runs
    out is run once more at once with its activations recomputed
    (`recompute`), which gives the same gradients in less memory. If it
    still runs out, it is run again after each `wait` (called with the
    wait's number), up to `OOM_WAITS` times, while other processes on the
    GPU (`others`) hold at least `OTHERS_MIN` and, with the memory `free`
    once the step's is freed, the allocation that failed; otherwise the
    run stops at once. With the other processes unknown, it waits.

    Raises
    ------
    RuntimeError
        If a single block still does not fit: leaving it out would bias
        training, so the run stops.
    """
    parts = [indices]
    retried: dict[int, int] = {}
    alone: set[int] = set()
    again: set[tuple[int, ...]] = set()
    retry = False
    while True:
        if retry:
            zero()
        retry = True
        values, sizes = [], []
        total = sum(len(p) for p in parts)
        runs = 0
        try:
            for part in parts:
                if len(part) == 1 and part[0] in alone:
                    with recompute():
                        values.append(backward(part, len(part) / total))
                else:
                    values.append(backward(part, len(part) / total))
                sizes.append(len(part))
            return (
                float(np.average(values, weights=sizes)) if values else np.nan
            )
        except RuntimeError as error:
            if "out of memory" not in str(error):
                raise
            if isinstance(error, RunAgainError) and tuple(part) not in again:
                # The memory rule now runs it with less: the same parts
                # again, so the gradient is the one they would give.
                again.add(tuple(part))
                continue
            if len(part) > 1:
                half = len(part) // 2
                at = parts.index(part)
                parts[at : at + 1] = [part[:half], part[half:]]
                continue
            if part[0] not in alone:
                log(
                    f"block {part[0]} ran out of memory alone; "
                    "running it again with its activations recomputed"
                )
                alone.add(part[0])
                continue
            held, need = others(), requested_bytes(error)
            runs = retried.get(part[0], 0)
            if runs >= OOM_WAITS:
                raise RuntimeError(
                    f"block {part[0]} is too large for memory even alone "
                    "with its activations recomputed"
                ) from error
            retried[part[0]] = runs + 1
        # Outside the handler, so the error's frames and their tensors are
        # gone before the memory is freed.
        zero()
        if held is not None and (held < OTHERS_MIN or held + free() < need):
            raise RuntimeError(
                f"block {part[0]} is too large for memory even alone with "
                "its activations recomputed, and no other process holds the "
                f"GPU memory it needs ({held / 2**30:.2f} GiB held by others)"
            )
        wait(runs + 1)


def finite_step(
    params: list[Any], optimiser: Any, value: float, scaler: Any = None
) -> bool:
    """Clip and apply the gradients unless any is not finite.

    The step is skipped if the loss or a gradient is not finite, and the
    gradients are cleared either way. With a `scaler`, the gradients are
    unscaled first, and its scale updated after, skipped or not, so a
    scale that overflows backs off.

    Returns
    -------
    bool
        Whether the step was applied.
    """
    import torch

    grads = [p.grad for p in params if p.grad is not None]
    # Unscaled in place; a step with no gradients has nothing to scale.
    scaled = scaler is not None and bool(grads)
    if scaled:
        scaler.unscale_(optimiser)
    # One check on the device, read back once, not once a tensor.
    finite = (
        np.isfinite(value)
        and bool(grads)
        and bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
    )
    if finite:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        if scaled:
            scaler.step(optimiser)
        else:
            optimiser.step()
    if scaled:
        scaler.update()
    optimiser.zero_grad()
    return finite


def validation_by_source(
    model: Any,
    blocks: list[dict[str, Any]],
    batch_size: int,
    n: int | None = None,
) -> dict[str, Any]:
    """Return validation loss by source (weekly, daily, 3day).

    Each source's loss is on its first `n` blocks, or all of them, so a
    source's curve compares across runs that cut it alike.
    """
    by: dict[str, list[dict[str, Any]]] = {}
    for block in blocks:
        by.setdefault(block["source"], []).append(block)
    return {
        source: validation_loss(model, group[:n], batch_size)
        for source, group in sorted(by.items())
    }


def _by_source(losses: dict[str, Any]) -> str:
    """Describe losses by source for the log."""
    return ", ".join(f"{s} {v:.4f}" for s, v in losses.items())


def validation_by_level(
    model: Any, blocks: list[dict[str, Any]], n: int
) -> dict[str, Any]:
    """Return validation loss by level (national, intermediate, leaf).

    Each of the first `n` blocks is scored once per level it holds, with
    the other rows' targets masked, so each level's loss is on its own
    series in the full block.
    """
    import torch
    from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode

    accepted = adapter.accepted_inputs()
    bias = series_bias.needs_rows(model)
    training = model.training
    model.eval()
    losses: dict[str, list[float]] = {}
    with torch.no_grad():
        for block in blocks[:n]:
            data = Chronos2Dataset(
                inputs=[tensors(block)],
                context_length=ft.CONTEXT,
                prediction_length=block["prediction_length"],
                batch_size=1,
                output_patch_size=ft.OUTPUT_PATCH,
                mode=DatasetMode.VALIDATION,
            )
            batch = next(iter(data))
            if bias:
                batch["series_rows"] = block_rows([block])
                batch["series_days"] = block_days([block])
            levels = np.array(block["levels"])
            for level in sorted(set(levels)):
                target = batch["future_target"].clone()
                keep = torch.zeros(len(target), dtype=torch.bool)
                keep[: len(levels)] = torch.from_numpy(levels == level)
                target[~keep] = float("nan")
                loss = float(
                    forward(
                        model, {**batch, "future_target": target}, accepted
                    ).loss
                )
                losses.setdefault(level, []).append(loss)
    model.train(training)
    return {k: float(np.mean(v)) for k, v in losses.items()}


def check_until(until: int | None, prefixes: list[int]) -> None:
    """Raise if `--until` is not one of the run's prefixes."""
    if until is not None and until not in prefixes:
        raise ValueError(f"--until {until} is not a prefix of {prefixes}")


def until_start(done: int, until: int | None, have_prefix: bool) -> str:
    """Return what a segment does with the state it resumes from.

    "train" while the state is short of `until`; "kept" if it is at
    `until` and prefix `until` is saved, so only the state is kept with
    it. A state past `until`, or at it without the prefix, cannot make
    that prefix again, so the segment stops with an error rather than
    train past it.
    """
    if until is None or done < until:
        return "train"
    if done > until:
        raise SystemExit(
            f"the state is at {done} outbreaks, past n{until}: that prefix "
            "cannot be made from it"
        )
    if not have_prefix:
        raise SystemExit(
            f"the state is at n{until} but n{until} is missing; retrain it "
            "from the state of the prefix before"
        )
    return "kept"


def keep_state(state: Path, where: Path) -> None:
    """Copy the trainer's state to `where/state`, replacing any there."""
    kept = where / "state"
    shutil.rmtree(kept, ignore_errors=True)
    shutil.copytree(state, kept)


STOP_MARGIN = 1.25
"""How many times the slowest chunk's time a trainer with `--stop-by`
leaves for the next chunk."""


def stops_before(
    stop_by: float | None,
    now: float,
    chunk_s: float,
    margin: float = STOP_MARGIN,
) -> bool:
    """Return whether the trainer stops before the next chunk.

    True when another chunk, at `margin` times `chunk_s`, the slowest
    chunk's time, would end past `stop_by`; never without a `stop_by`.
    """
    return stop_by is not None and now + margin * chunk_s > stop_by


TIMINGS = "timings"
"""The folder of each segment's chunk timings (`write_timings`), beside
the state."""

SPLIT_KEYS = ("wait_s", "cut_s", "train_s", "eval_s")
"""The parts of a chunk's time: waiting for outbreaks, cutting blocks,
training and evaluating, in seconds."""


def profile_name(stop: int, step: int) -> str:
    """Return the name of a profile of segment `n<stop>` from step `step`."""
    return f"n{stop}-step{step}"


def segment_timings(
    saved: dict[str, Any] | None, segment: str, now: float
) -> dict[str, Any]:
    """Return a segment's chunk timings: those saved if of `segment`.

    They are kept in the trainer's state, so a restart keeps the chunks
    timed before it and the open chunk's time so far. A state of another
    segment (the one kept with the previous checkpoint), or with no
    timings, starts new ones at `now`.
    """
    if saved and saved.get("segment") == segment:
        return saved
    return {"segment": segment, "started": now, "chunks": [], "open": None}


def open_chunk(
    timings: dict[str, Any], chunk: str, position: int, now: float
) -> dict[str, float]:
    """Start or resume timing `chunk` ("first-last") at batch `position`.

    Return its time so far: that saved if the chunk is open in the
    timings, else none. A chunk resumed with no saved time is timed from
    `position` on (`timed_from`).
    """
    current = timings.get("open")
    if position and current and current["chunk"] == chunk:
        current["resumed_at"].append(position)
        return dict(current["split"])
    timings["open"] = {
        "chunk": chunk,
        "started": now,
        "timed_from": position,
        "resumed_at": [position] if position else [],
        "split": dict.fromkeys(SPLIT_KEYS, 0.0),
    }
    return dict.fromkeys(SPLIT_KEYS, 0.0)


def note_split(timings: dict[str, Any], split: dict[str, float]) -> None:
    """Keep the open chunk's time so far, for the next save."""
    timings["open"]["split"] = dict(split)


def close_chunk(
    timings: dict[str, Any], split: dict[str, float], steps: int, now: float
) -> dict[str, Any]:
    """Record the open chunk's time over every attempt and return it."""
    current = timings["open"]
    first, last = (int(x) for x in current["chunk"].split("-"))
    record = {
        "chunk": current["chunk"],
        "first": first,
        "last": last,
        "steps": steps,
        "timed_from": current["timed_from"],
        "resumed_at": current["resumed_at"],
        **{k: split[k] for k in SPLIT_KEYS},
        "seconds": sum(split[k] for k in SPLIT_KEYS),
        "started": current["started"],
        "ended": now,
    }
    timings["chunks"].append(record)
    timings["open"] = None
    return record


def train_seconds(
    timings: dict[str, Any], split: dict[str, float] | None = None
) -> float:
    """Return the segment's training seconds over all its attempts.

    The finished chunks' time and the open chunk's, `split` if given,
    else as last saved. Time trained after a save and lost to a restart
    is not counted: those steps are trained again.
    """
    done = sum(float(c["seconds"]) for c in timings["chunks"])
    if split is None and timings.get("open"):
        split = timings["open"]["split"]
    return done + (sum(float(split[k]) for k in SPLIT_KEYS) if split else 0.0)


def wall_seconds(timings: dict[str, Any], now: float) -> float:
    """Return the wall time since the segment's first attempt started."""
    return now - float(timings["started"])


def write_timings(out: Path, timings: dict[str, Any]) -> Path:
    """Write the segment's timings to `out/TIMINGS/<segment>.json`.

    Rewritten whole from the state at each save, never appended or cut
    short, so it holds every attempt's chunks.
    """
    path = out / TIMINGS / f"{timings['segment']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({**timings, "train_seconds": train_seconds(timings)})
    )
    tmp.replace(path)
    return path


def save_rng(where: Path) -> None:
    """Save torch's random state (CPU and any GPU) to `where/rng.pt`.

    Chronos-3 trains with dropout, so a resumed run matches the run that
    did not stop only with the random state it stopped at.
    """
    import torch

    rng: dict[str, Any] = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        rng["mps"] = torch.mps.get_rng_state()
    torch.save(rng, where / "rng.pt")


def load_rng(where: Path) -> bool:
    """Restore torch's random state from `where/rng.pt`, if saved."""
    import torch

    path = where / "rng.pt"
    if not path.exists():
        return False
    rng = torch.load(path, weights_only=True)
    torch.set_rng_state(rng["cpu"])
    if "cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    if "mps" in rng and torch.backends.mps.is_available():
        torch.mps.set_rng_state(rng["mps"])
    return True


def save_state(
    where: Path,
    model: Any,
    optimiser: Any,
    state: dict[str, Any],
    scaler: Any = None,
) -> None:
    """Save the trainer's state: adapter, optimiser and position.

    With an enabled gradient `scaler` (fp16), its scale too, so a resumed
    segment carries on from it rather than from the start.
    """
    import torch
    from peft import get_peft_model_state_dict

    tmp = where.with_suffix(".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    torch.save(get_peft_model_state_dict(model), tmp / "adapter.pt")
    torch.save(optimiser.state_dict(), tmp / "optimiser.pt")
    if scaler is not None and scaler.is_enabled():
        torch.save(scaler.state_dict(), tmp / "scaler.pt")
    (tmp / "state.json").write_text(json.dumps(state))
    save_rng(tmp)
    # The last state is kept until the new one is in place.
    old = where.with_suffix(".old")
    if where.exists():
        shutil.rmtree(old, ignore_errors=True)
        where.rename(old)
    tmp.rename(where)
    shutil.rmtree(old, ignore_errors=True)


def backfill(
    train: Path,
    prefixes: Sequence[int],
    blocks: list[dict[str, Any]],
    device: str,
    batch_size: int,
    report: Callable[..., None],
) -> None:
    """Write each pending checkpoint's validation-loss sidecar, newest first.

    Each is scored on a copy of the base model with its adapter
    (`evaluate.write_checkpoint_sidecar`), freed before the next. Each
    sidecar holds the start loss: step 0's, scored here first
    (`backfill_start`) if no evaluator has scored it yet.
    """
    from nowcastfoundation.finetune import evaluate as fe

    todo = pending_checkpoints(train, prefixes)
    if not todo:
        return
    base = adapter.load_base("cpu", SIZE)
    backfill_start(train, base, blocks, device, report)
    for where in todo:
        report(stage=f"backfilling validation losses of {where.name}")
        got = fe.write_checkpoint_sidecar(
            where, base, blocks, device, batch_size
        )
        log(
            f"{where.name}: backfilled validation loss "
            f"{got['held_out_loss']:.4f} in {got['seconds']:.0f} s"
        )
        free_memory()


def backfill_start(
    train: Path,
    base: Any,
    blocks: list[dict[str, Any]],
    device: str,
    report: Callable[..., None],
) -> None:
    """Score step 0's snapshot, if the run has no start loss yet.

    An offloaded run's start loss is the evaluator's result for step 0
    (`evals/step-0000000.json`), scored beside training on its own
    schedule. A run that reaches its final checkpoint first scores the
    snapshot itself, as the evaluator would (`evaluate.snapshot_result`),
    and writes the same result. A run evaluated in the trainer has its
    start loss in its checkpoints' settings and no snapshot.
    """
    from nowcastfoundation.finetune import evaluate as fe

    snap = train / "evals" / "step-0000000"
    if sidecar.start_loss(train) is not None or not snap.is_dir():
        return
    report(stage="backfilling the validation loss at the start")
    got = fe.snapshot_result(base, snap, blocks, device)
    fe.write_json(snap.with_name(snap.name + ".json"), got)
    log(
        f"step 0: backfilled validation loss {got['held_out_loss']:.4f} "
        f"in {got['seconds']:.0f} s"
    )
    free_memory()


def pending_checkpoints(train: Path, prefixes: Sequence[int]) -> list[Path]:
    """Return the saved checkpoints without validation losses, newest first.

    A checkpoint has them in its settings (evaluated in the trainer) or in
    its sidecar (`sidecar.SIDECAR`, evaluated offloaded or backfilled).
    """
    out = []
    for n in sorted(prefixes, reverse=True):
        where = train / f"n{n}"
        settings = where / "settings.json"
        if not settings.exists() or (where / sidecar.SIDECAR).exists():
            continue
        if "held_out_loss" in json.loads(settings.read_text()):
            continue
        out.append(where)
    return out


def resume_progress(
    where: Path, until: int | None, outbreaks: int
) -> dict[str, Any]:
    """Return the step and outbreaks a run resumes from, and its segment.

    Read from the saved state (`save_state`) without loading it, so the
    status names them from the start, through the cuts before the first
    step. The segment and its target are `until`, else `outbreaks`.
    """
    target = outbreaks if until is None else until
    found = where / "state.json"
    if not found.exists():
        found = where.with_suffix(".old") / "state.json"
    state = json.loads(found.read_text()) if found.exists() else {}
    return {
        "step": int(state.get("step", 0)),
        "outbreaks": int(state.get("done", 0)),
        "segment": f"n{target}",
        "target": target,
    }


def load_state(
    where: Path,
    model: Any,
    optimiser: Any,
    scaler: Any = None,
    recipe: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Load the trainer's saved state into the model and optimiser.

    With a `recipe`, a state saved with another is refused before any of
    its weights load (`check_recipe`).

    If a save stopped between its renames, the last state is in `.old`.
    A gradient `scaler` takes the saved scale if there is one, and
    otherwise keeps its own.
    """
    import torch
    from peft import set_peft_model_state_dict

    if not (where / "state.json").exists():
        where = where.with_suffix(".old")
    if not (where / "state.json").exists():
        return None
    state: dict[str, Any] = json.loads((where / "state.json").read_text())
    if recipe is not None:
        check_recipe(state, recipe, where)
    saved = torch.load(where / "adapter.pt", weights_only=True)
    pairs = series_bias.pairs_in(saved)
    check_pairs(model, pairs, where)
    if pairs:
        check_shapes(model, saved, where)
    set_peft_model_state_dict(model, saved)
    optimiser.load_state_dict(
        torch.load(where / "optimiser.pt", weights_only=True)
    )
    if scaler is not None and (where / "scaler.pt").is_file():
        scaler.load_state_dict(
            torch.load(where / "scaler.pt", weights_only=True)
        )
    # A state saved without the random state resumes without it.
    load_rng(where)
    return state


RECIPE_FIX: Final = (
    "finetune.batch_size, and finetune.block_limit or BLOCK_LIMIT in "
    "config/local.env"
)
"""The settings that fix a realised value by hand."""


def release_recipe(layer: dict[str, Any] | None) -> dict[str, Any]:
    """Return the release layer as a saved state records it.

    The digest of the layer (`check_release_layer`), or None without one,
    so a run never resumes on blocks whose releases start by another rule.
    """
    if layer is None:
        return {"release_layer": None}
    text = json.dumps(layer, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return {"release_layer": digest}


def check_recipe(
    state: dict[str, Any] | None, recipe: dict[str, Any], where: Any
) -> None:
    """Refuse to resume a state saved with another realised recipe.

    `recipe` is what this run's settings resolve to on its device (the
    batch, the learning rates, the block limit, the precision); `auto`
    resolves by the device's memory, so a run resumed on another card
    may differ. An entry the state's recipe lacks is refused too, as the
    state was saved before it was kept, and so is a state with no recipe.

    Raises
    ------
    ValueError
        If any realised value differs from the state's or is not in it.
    """
    if state is None:
        return
    saved = state.get("recipe") or {}
    differ = [
        f"{k} {saved[k]}, not {recipe.get(k)}"
        if k in saved
        else f"{k} not recorded, now {recipe[k]}"
        for k in sorted({*saved, *recipe})
        if k not in saved or saved[k] != recipe.get(k)
    ]
    if differ:
        raise ValueError(
            f"{where} was trained with "
            + "; ".join(differ)
            + ": resume it where `auto` gives the same, or set "
            + RECIPE_FIX
            + " to the saved values, or start its training afresh with "
            + "FRESH=<run> (task workflow:train, workflow/README.md)"
        )


def code_commit() -> str:
    """Return the commit of the repository holding the trainer.

    The commit the workflow read with git where it plans the jobs
    (`BDBV_CODE_COMMIT`, for the checkout `BDBV_CODE_CHECKOUT`;
    workflow/flowlib/codestate.py), so a job on a node without git runs;
    else `git rev-parse HEAD` of the checkout.
    """
    passed = os.environ.get("BDBV_CODE_COMMIT", "")
    where = os.environ.get("BDBV_CODE_CHECKOUT", "")
    if passed and where and Path(where).resolve() == Path(ft.ROOT).resolve():
        return passed
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ft.ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


LEARNING_RATE = 1e-5
"""The LoRA adapter's starting learning rate, as the model's fine-tuning
(the workflow's `finetune.learning_rate`)."""

BIAS_LR = 1e-3
"""The series bias's starting learning rate, decaying to zero with the
adapter's."""


class _BiasPairs(argparse.Action):
    """Keep `--bias-pairs` as `series_bias.chosen` orders and checks them."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,  # noqa: ARG002
    ) -> None:
        try:
            setattr(namespace, self.dest, series_bias.chosen(values))
        except ValueError as error:
            parser.error(str(error))


def build_parser() -> argparse.ArgumentParser:
    """Return the trainer's command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--train-seeds", type=int, nargs=2)
    # The training seeds, one a line, in place of --train-seeds.
    parser.add_argument("--seed-list", type=Path)
    # Outbreaks per chunk: training starts once this many have landed.
    parser.add_argument("--chunk", type=int, default=CHUNK)
    # The size fine-tuned (`finetune.size`, `MODEL_SIZE` on a machine;
    # flowlib.runs.trainer_options).
    parser.add_argument("--size", choices=backend3.SIZES, default=backend3.SIZE)
    # Real-data training blocks (for example the German data's first 40%,
    # cut with `finetune.chronos` functions), spread over the chunks.
    parser.add_argument("--real-training", type=Path)
    parser.add_argument("--validation-seeds", type=int, nargs=2, required=True)
    parser.add_argument("--outbreaks", type=int, default=ft.PREFIXES[-1])
    parser.add_argument("--holdout", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    # Sources to train on: weekly, daily, and 3-day blocks summed from the
    # daily triangle; one of them trains an adapter for it alone.
    # Every layout of the block design (`ft.BLOCK_DESIGN`) by default.
    parser.add_argument("--sources", nargs="+")
    # The training blocks' layout: ragged (counts and lag series) or
    # complete (the same blocks without their lag series).
    parser.add_argument("--layout", choices=LAYOUTS, default="ragged")
    # The release layer's YAML file (ft.check_release_layer): late
    # release starts and cadences drawn per block; none by default.
    parser.add_argument("--release-layer", type=Path)
    # Draws of each simulation this pass trains on, all 16 snapshots
    # each, picked by --subset-seed; all draws if not given.
    parser.add_argument("--draws-per-simulation", type=int)
    parser.add_argument("--subset-seed", type=int, default=0)
    # Share of blocks that are one series (the country or one leaf).
    parser.add_argument(
        "--univariate-share", type=float, default=ft.UNIVARIATE_SHARE
    )
    # Days after the cut-off the training loss covers (and the validation
    # loss, cut the same way); none: the whole horizon.
    parser.add_argument("--loss-horizon-days", type=int)
    # Cases a block needs reported in the 28 days up to its cut-off to be
    # trained on (or scored for validation); none: every block.
    parser.add_argument("--quiet-min-cases", type=int)
    # Most series of a step of several blocks (`plan_batches`).
    parser.add_argument(
        "--batch-size",
        type=ft.batch_size_arg,
        default=ft.workflow_finetune("batch_size"),
    )
    # Where `auto`'s timed batch is cached for each card, size, block
    # limit and precision (`batchtune`); by default beside the run.
    parser.add_argument(
        "--batch-cache",
        type=Path,
        default=None,
    )
    # Most series in a block (`finetune.chronos.BLOCK_LIMIT`): a system
    # over it is cut into views that fit. `auto` is what the GPU fits
    # (`finetune.chronos.resolve_block_limit`).
    parser.add_argument(
        "--block-limit",
        type=ft.block_limit_arg,
        default=ft.workflow_finetune("block_limit"),
    )
    # Share of systems over the block limit cut as forecasts cut them
    # (`finetune.chronos.active_views`).
    parser.add_argument(
        "--active-view-share",
        type=float,
        default=ft.workflow_finetune("active_view_share"),
    )
    # Share of multi-tier systems within the limit laid out as forecasts
    # lay them out (`finetune.chronos.active_split`).
    parser.add_argument(
        "--active-view-share-fit",
        type=float,
        default=ft.workflow_finetune("active_view_share_fit"),
    )
    # Shares of systems of places by ages laid out by age, and cut by age
    # over the limit (`finetune.chronos.whole_system`, `system_views`).
    parser.add_argument(
        "--age-grouped-share",
        type=float,
        default=ft.workflow_finetune("age_grouped_share"),
    )
    parser.add_argument(
        "--age-view-share",
        type=float,
        default=ft.workflow_finetune("age_view_share"),
    )
    parser.add_argument("--device", default=os.environ.get("DEVICE", "auto"))
    # Training precision (`runtime.training_precision`): fp32, fp16,
    # bf16, or auto, the device's mixed precision on a CUDA GPU. fp32
    # unless given: the workflow passes it only when it is not
    # (`finetune.precision`; flowlib.runs.trainer_options).
    parser.add_argument(
        "--precision", choices=runtime.PRECISIONS, default="fp32"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--note", default="")
    parser.add_argument("--grid-file", type=Path, default=ft.GRID_FILE)
    parser.add_argument("--blocks-per-simulation", type=int, default=12)
    # The cut-off slots each draw is cut at (`chronos.CUTS`).
    parser.add_argument("--cuts", type=int, default=ft.CUTS)
    parser.add_argument(
        "--prefixes", type=int, nargs="+", default=list(ft.PREFIXES)
    )
    # Series above which a step recomputes activations in backward.
    # Memory only: the steps and blocks are the same.
    # `auto` is the most a step with nothing recomputed fits on the GPU
    # (`resolve_checkpoint_above`).
    parser.add_argument(
        "--checkpoint-above",
        type=checkpoint_above_arg,
        default=ft.workflow_finetune("checkpoint_above"),
    )
    # Processes cutting blocks a chunk ahead; they do not change the blocks.
    parser.add_argument("--cut-workers", type=int, default=3)
    parser.add_argument(
        "--block-store",
        type=Path,
        default=None,
        help=(
            "folder of cut blocks shared by runs (`blockstore`): each "
            "validation set and chunk is cut once for every run that cuts "
            "the same; without it the run keeps its own in OUT"
        ),
    )
    # The pair biases (nowcastfoundation.series_bias): one learned value
    # per layer and head, added to the group mask, for two rows of one
    # place, a child's row reading its parent's, and the other way.
    parser.add_argument("--series-bias", action="store_true")
    parser.add_argument("--bias-lr", type=float, default=BIAS_LR)
    # The delay layer (nowcastfoundation.delay_layer) at this rate; none
    # without it.
    parser.add_argument("--delay-lr", type=float, default=None)
    # Only some of its kinds of pair (series_bias.PAIRS), saved with the
    # adapter, which loads with them.
    parser.add_argument(
        "--bias-pairs",
        nargs="+",
        action=_BiasPairs,
        default=series_bias.PAIRS,
        metavar="PAIR",
    )
    # Each row scaled on its own context, or a place's rows on one loc
    # and scale (nowcastfoundation.place_scale). In the settings hash only
    # as `place`.
    parser.add_argument("--scale", choices=place_scale.MODES, default="place")
    # Whether the checkpoint forecasts through upstream's context
    # upsampling (`adapter.model_settings`); training never upsamples.
    parser.add_argument("--context-upsampling", action="store_true")
    # Whether the run trains its aggregation head through the
    # head's own loss over the forecast's weeks (`HEAD_LOSS`); off, the
    # head stays frozen, as released.
    parser.add_argument("--head-loss", action="store_true")
    # What trains: LoRA's rank, alpha and layers, or every weight
    # (`adapter.Update`).
    adapter.add_update_options(parser)
    # Start from a saved adapter's LoRA and series bias weights rather
    # than a fresh adapter (`start_from`), with a fresh optimiser and the
    # run's own learning rate schedule.
    parser.add_argument("--init-adapter", type=Path)
    # One segment of a continuous run: stop once prefix N is saved, with
    # the trainer's state beside it (`n<N>/state`), which the next
    # segment resumes from (workflow/rules/finetune.smk).
    parser.add_argument("--until", type=int)
    # Keep the trainer's state with each prefix it saves (`n<N>/state`),
    # as a segment keeps it with its own, so one process can train many
    # prefixes and any of them can be resumed from.
    parser.add_argument("--keep-states", action="store_true")
    # Stop at the end of a chunk once the next, at the slowest chunk's
    # time, would end past this time (seconds since the epoch): its state
    # is saved, and a run started again resumes from it (`stops_before`).
    parser.add_argument("--stop-by", type=float)
    # Evaluate in the trainer (local) or leave step 0's adapter and the
    # checkpoints for finetune.evaluate to score elsewhere (offload;
    # rules/evaluate.smk).
    # Training and the settings hash are the same either way.
    parser.add_argument("--eval", choices=EVAL_MODES, default="local")
    # Steps between validation-loss evaluations: the monitor, and by source on
    # a multiple of its steps. They only score, so the steps trained and
    # the settings hash are the same whatever they are.
    parser.add_argument("--eval-every", type=int, default=ft.EVAL_EVERY)
    parser.add_argument("--by-source-every", type=int, default=BY_SOURCE_EVERY)
    # Run the first chunk's costliest steps once before training, on
    # CUDA (`worst_block_check`). Training is the same either way.
    parser.add_argument(
        "--worst-block-check",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def save_snapshot(model: Any, where: Path, request: dict[str, Any]) -> None:
    """Save the adapter (and series bias) and what to evaluate on it.

    For `finetune.evaluate`. Written beside `where` and then
    moved into place, so an evaluator never reads part of one. Reading
    the weights changes nothing the training uses.
    """
    tmp = where.with_name(where.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp / "adapter")
    (tmp / "request.json").write_text(json.dumps(request))
    if place_scale.installed(model):
        # The evaluator scales as the trainer does (`adapter_mode`).
        (tmp / "settings.json").write_text(
            json.dumps(place_scale.settings("place"))
        )
    shutil.rmtree(where, ignore_errors=True)
    tmp.rename(where)


def offloaded_step(model: Any, optimiser: Any, step: int) -> dict[str, Any]:
    """Return an offloaded run's history entry at an evaluation step.

    Its learning rates and series bias. Only step 0 and the checkpoints
    are scored offloaded, so the step leaves no snapshot.
    """
    entry: dict[str, Any] = {"step": step, "lr": group_rates(optimiser)}
    bias = bias_summary(model)
    if bias:
        entry["bias"] = bias
    return entry


def save_blocks(blocks: list[dict[str, Any]], path: Path) -> None:
    """Save the validation blocks, so an evaluator scores exactly these."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(blocks, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)


def _chunk_slots(out: Path) -> list[tuple[Path, Path]]:
    """Return each saved chunk's blocks file and key file."""
    return [
        (out / f"chunk-blocks-{i}.pkl", out / f"chunk-blocks-{i}.json")
        for i in range(CHUNK_SLOTS)
    ]


def _saved_key(saved: Path) -> Any:
    return json.loads(saved.read_text()) if saved.is_file() else None


def save_chunk(
    out: Path,
    key: dict[str, Any],
    pairs: list[Any],
    empty: list[str],
    store: Path | None = None,
) -> None:
    """Save a cut chunk's blocks with their key, keeping the last saved.

    `key` holds the chunk's outbreaks and everything the cut depends on,
    as the validation key does (`validation_blocks`). With a `store` the
    chunk is kept there under its key, beside every other chunk, for any
    run that cuts the same. Else it takes its own slot in `out` if saved
    before, else an empty one, else the oldest, so the `CHUNK_SLOTS`
    chunks saved last stay.
    """
    if store is not None:
        blockstore.put(store, "chunk", key, (pairs, empty))
        return
    want = json.loads(json.dumps(key))
    slots = _chunk_slots(out)
    same = [s for s in slots if _saved_key(s[1]) == want]

    def age(slot: tuple[Path, Path]) -> float:
        return slot[1].stat().st_mtime if slot[1].is_file() else -1.0

    path, saved = same[0] if same else min(slots, key=age)
    saved.unlink(missing_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump((pairs, empty), f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    saved.write_text(json.dumps(want))


def load_chunk(
    out: Path, key: dict[str, Any], store: Path | None = None
) -> tuple[list[Any], list[Any]] | None:
    """Return a saved chunk's blocks and skipped blocks if `key` matches.

    With a `store`, from the store (`save_chunk`).
    """
    if store is not None:
        got = blockstore.get(store, "chunk", key)
        return None if got is None else (got[0], got[1])
    want = json.loads(json.dumps(key))
    for path, saved in _chunk_slots(out):
        if path.is_file() and _saved_key(saved) == want:
            with path.open("rb") as f:
                pairs, empty = pickle.load(f)
            return pairs, empty
    return None


def chunk_stored(store: Path | None, key: dict[str, Any]) -> bool:
    """Return whether a chunk's blocks are in `store` (`save_chunk`)."""
    return store is not None and blockstore.has(store, "chunk", key)


def validation_blocks(
    out: Path,
    key: dict[str, Any],
    cut: Callable[[], list[dict[str, Any]]],
    store: Path | None = None,
) -> list[dict[str, Any]]:
    """Return the validation blocks, cut once for each `key`.

    `key` holds everything the cut depends on: the outbreaks, seeds,
    settings and code. Blocks saved under the same key are loaded, so a
    restart or the next segment skips the cut (about 20 minutes on the
    CPU for the validation set); otherwise `cut()`'s are saved with the key.
    With a `store` they are saved there, once for every run that cuts
    the same, and `out`'s validation file, which its evaluators read, is a
    relative link to them.
    """
    key = json.loads(json.dumps(key))
    path, saved = out / VALIDATION_SET, out / VALIDATION_SET_KEY
    if store is not None:
        return _stored_validation(out, key, cut, store)
    if (
        path.is_file()
        and saved.is_file()
        and json.loads(saved.read_text()) == key
    ):
        return load_blocks(path)
    blocks = cut()
    saved.unlink(missing_ok=True)
    save_blocks(blocks, path)
    saved.write_text(json.dumps(key))
    return blocks


def _stored_validation(
    out: Path,
    key: dict[str, Any],
    cut: Callable[[], list[dict[str, Any]]],
    store: Path,
) -> list[dict[str, Any]]:
    """Return `validation_blocks` kept in `store`, linked from `out`.

    Files already as they should be are left alone, so evaluations that
    read them are not run again.
    """
    path, saved = out / VALIDATION_SET, out / VALIDATION_SET_KEY
    stored = blockstore.paths(store, "held-out", key)[0]
    if blockstore.has(store, "held-out", key):
        blocks = load_blocks(stored)
    else:
        blocks = cut()
        blockstore.put(store, "held-out", key, blocks)
    target = Path(os.path.relpath(stored, out))
    if not (path.is_symlink() and path.readlink() == target):
        saved.unlink(missing_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(target)
        tmp.replace(path)
    if not (saved.is_file() and json.loads(saved.read_text()) == key):
        saved.write_text(json.dumps(key))
    return blocks


def check_cadence(eval_every: int, by_source_every: int) -> None:
    """Raise unless both are positive and by source is on monitor steps."""
    if eval_every <= 0 or by_source_every <= 0:
        raise ValueError("evaluation steps must be positive")
    if by_source_every % eval_every:
        raise ValueError(
            f"--by-source-every {by_source_every} is not a multiple of "
            f"--eval-every {eval_every}"
        )


def _main(root: Path | None = None) -> None:
    """Train on the chunks as they are simulated.

    `root` is the checkout the trainer is launched from
    (`scripts/finetune_stream.py`'s), which must hold the imported
    package (`check_package`); None for the package's own.
    """
    global CHUNK, DRAWS_PER_PASS, HEAD_LOSS, SIZE, SUBSET_SEED
    import torch
    from chronos.chronos2.dataset import DatasetMode

    parser = build_parser()
    args = parser.parse_args()
    update = adapter.Update.of(args)
    check_cuda(torch_device(args.device), torch.cuda.is_available)
    CHUNK = args.chunk
    SIZE = args.size
    HEAD_LOSS = args.head_loss
    ft.use_grid(args.grid_file)
    ft.SOURCES = tuple(args.sources or ft.SOURCE_SHARES)
    ft.check_sources(ft.SOURCES)
    ft.check_package(ft.ROOT if root is None else root)
    ft.UNIVARIATE_SHARE = args.univariate_share
    ft.LOSS_HORIZON_DAYS = args.loss_horizon_days
    ft.QUIET_MIN_CASES = args.quiet_min_cases
    ft.BLOCK_LIMIT = ft.resolve_block_limit(
        args.block_limit, torch_device(args.device), size=args.size
    )
    log(f"block limit {ft.BLOCK_LIMIT} ({args.block_limit})")
    ft.CUTS = args.cuts
    ft.ACTIVE_VIEW_SHARE = args.active_view_share
    ft.ACTIVE_VIEW_SHARE_FIT = args.active_view_share_fit
    ft.AGE_GROUPED_SHARE = args.age_grouped_share
    ft.AGE_VIEW_SHARE = args.age_view_share
    ft.LAYOUT = args.layout
    ft.RELEASE_LAYER = (
        ft.read_release_layer(args.release_layer)
        if args.release_layer
        else None
    )
    DRAWS_PER_PASS, SUBSET_SEED = args.draws_per_simulation, args.subset_seed
    out, sim_dir = args.out, args.sim_dir
    # Read once at start: the worktree may move on while training.
    commit = code_commit()
    out.mkdir(parents=True, exist_ok=True)
    pause = out.parent / "PAUSE"
    status_file = out / "stream-status.json"
    status = {
        "stage": "starting",
        **resume_progress(out / "state", args.until, args.outbreaks),
    }

    def report(**kwargs: Any) -> None:
        status.update(kwargs, time=time.strftime("%Y-%m-%d %H:%M:%S"))
        status_file.write_text(json.dumps(status))

    if (args.seed_list is None) == (args.train_seeds is None):
        parser.error("give one of --train-seeds and --seed-list")
    try:
        check_cadence(args.eval_every, args.by_source_every)
    except ValueError as error:
        parser.error(str(error))
    offload = args.eval == "offload"

    def training_seeds() -> range | list[int]:
        if args.seed_list is not None:
            return read_seed_list(args.seed_list)
        return range(args.train_seeds[0], args.train_seeds[1] + 1)

    held_seeds = range(args.validation_seeds[0], args.validation_seeds[1] + 1)
    prefixes = [p for p in args.prefixes if p < args.outbreaks]
    prefixes.append(args.outbreaks)
    check_until(args.until, prefixes)
    k = args.blocks_per_simulation

    # Validation outbreaks first.
    report(stage="waiting for validation simulations")
    since = time.time()
    while len(held := ready_outbreaks(sim_dir, held_seeds)) < args.holdout:
        if all(seed_done(sim_dir, s) for s in held_seeds):
            raise RuntimeError(
                f"{len(held)} validation outbreaks, fewer than {args.holdout}"
            )
        check_wait(sim_dir, held_seeds, since)
        time.sleep(POLL)
    held = held[: args.holdout]
    (out / "outbreaks-held-out.txt").write_text("\n".join(held) + "\n")
    pool = cut_pool(
        args.cut_workers,
        (
            ft.MAX_SERIES,
            ft.SOURCES,
            ft.UNIVARIATE_SHARE,
            DRAWS_PER_PASS,
            SUBSET_SEED,
            args.grid_file,
            ft.LOSS_HORIZON_DAYS,
            ft.QUIET_MIN_CASES,
            ft.BLOCK_LIMIT,
            ft.LAYOUT,
            ft.RELEASE_LAYER,
            ft.CUTS,
            ft.ACTIVE_VIEW_SHARE,
            ft.ACTIVE_VIEW_SHARE_FIT,
            ft.AGE_GROUPED_SHARE,
            ft.AGE_VIEW_SHARE,
        ),
    )

    def cut_validation() -> list[dict[str, Any]]:
        what = f"cutting validation blocks of {len(held)} outbreaks"
        report(stage=what)
        held_pairs, empty = _join(
            submit_cut(pool, sim_dir, held, args.seed, k),
            lambda i, n: report(stage=f"{what}: {i} of {n} cut"),
        )
        log(f"validation: {record_views(out, held_pairs, 'held-out')}")
        if line := record_releases(out, held_pairs, "held-out"):
            log(f"validation: {line}")
        log(f"validation: {len(empty)} skipped with no rows")
        return [b for _, b in held_pairs]

    # Everything the cut depends on; the same key loads the saved blocks.
    key = {
        "outbreaks": held,
        "seed": args.seed,
        "blocks_per_simulation": k,
        "cuts": ft.CUTS,
        "max_series": ft.MAX_SERIES,
        "sources": list(ft.SOURCES),
        "univariate_share": ft.UNIVARIATE_SHARE,
        "draws": DRAWS_PER_PASS,
        "subset_seed": SUBSET_SEED,
        "grid_sha256": ft._sha256(Path(args.grid_file)),
        "loss_horizon_days": ft.LOSS_HORIZON_DAYS,
        "quiet_min_cases": ft.QUIET_MIN_CASES,
        "block_limit": ft.BLOCK_LIMIT,
        "active_view_share": ft.ACTIVE_VIEW_SHARE,
        "active_view_share_fit": ft.ACTIVE_VIEW_SHARE_FIT,
        **age_settings(ft.AGE_GROUPED_SHARE, ft.AGE_VIEW_SHARE),
        "truth": ft.TRUTH_RULE,
        **layout_settings(ft.LAYOUT),
        **release_settings(ft.RELEASE_LAYER),
        "code_sha256": cut_code_value(),
        "sims_sha256": sims_sha256(sim_dir, held),
    }
    val = validation_blocks(out, key, cut_validation, args.block_store)

    cut_key = dict(key)

    def chunk_key(ids: Sequence[str]) -> dict[str, Any]:
        # A training chunk's blocks depend on what the validation cut does.
        return cut_key | {
            "outbreaks": list(ids),
            "sims_sha256": sims_sha256(sim_dir, ids),
        }

    log(f"{len(held)} validation outbreaks, {len(val)} blocks")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)  # noqa: NPY002
    device = torch_device(args.device)
    precision = runtime.training_precision(device, args.precision)
    scaler = runtime.grad_scaler(device, precision)
    log(f"training precision {precision} ({args.precision})")
    log(f"device {speed.describe_device(str(device))}")
    cache_every = speed.cache_every()
    if cache_every:
        log(f"GPU memory cache emptied every {cache_every} steps")
    args.checkpoint_above = resolve_checkpoint_above(
        args.checkpoint_above, device, precision
    )
    log(f"group attention recomputed above {args.checkpoint_above} series")
    # Saved validation blocks load in seconds: say so, not still waiting.
    report(stage="loading the model")
    from peft import get_peft_model

    pretrained = adapter.load_base(device, SIZE)
    attach_attention(
        pretrained,
        args.series_bias,
        args.bias_pairs,
        args.checkpoint_above,
        args.delay_lr is not None,
    )
    place_scale.apply(pretrained, args.scale)
    model = get_peft_model(
        pretrained,
        adapter.lora_config(
            args.series_bias,
            args.head_loss,
            update,
            pretrained,
            args.delay_lr is not None,
        ),
    )
    if args.init_adapter is not None:
        start_from(model, args.init_adapter)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    # The batch, timed on this card where auto, and the rates for it.
    asked = args.batch_size
    tuning = tune_batch(
        args, model, val, device, precision, scaler, out / "state", SIZE
    )
    batchtune.realise(args, tuning["batch"])
    log(
        f"batch {args.batch_size} series ({asked}, {tuning['source']}), "
        f"learning rate {args.learning_rate:.3g}, bias {args.bias_lr:.3g}"
    )
    optimiser = make_optimiser(
        model, args.learning_rate, args.bias_lr, args.delay_lr
    )
    accepted = adapter.accepted_inputs()
    base = {
        **adapter.model_settings(SIZE, args.context_upsampling, args.head_loss),
        "code_sha256": code_value(args.series_bias, args.grid_file),
        "lags": ft.LAG_RULE,
        "truth": ft.TRUTH_RULE,
        "held_out_sha256": ft._sha256(out / "outbreaks-held-out.txt"),
        "n_validation": len(val),
        "chunk": CHUNK,
        "blocks_per_simulation": k,
        "cuts": ft.CUTS,
        "univariate_share": ft.UNIVARIATE_SHARE,
        "parent_mix": list(ft.PARENT_MIX),
        "source_shares": ft.SOURCE_SHARES,
        "release_cadences": ft.CADENCES,
        **(
            {
                "draws_per_simulation": DRAWS_PER_PASS,
                "subset_seed": SUBSET_SEED,
            }
            if DRAWS_PER_PASS
            else {}
        ),
        "block_sampling": (
            f"{k} of each simulation's draws x {ft.CUTS} cut-off slots, "
            "each with a source drawn at its share, seeded by the simulation"
        ),
        "lora": adapter.lora_settings(
            args.series_bias, update, args.delay_lr is not None
        ),
        **bias_settings(args.series_bias, args.bias_lr, args.bias_pairs),
        **delay_layer.settings(args.delay_lr),
        **place_scale.settings(args.scale),
        **init_settings(args.init_adapter),
        "learning_rate": args.learning_rate,
        **precision_settings(precision),
        **(
            {"seed_list_sha256": ft._sha256(args.seed_list)}
            if args.seed_list
            else {}
        ),
        **(
            {"real_training_sha256": ft._sha256(args.real_training)}
            if args.real_training
            else {}
        ),
        "lr_decay": f"linear to zero over {args.outbreaks} outbreaks",
        **source_settings(ft.SOURCES),
        "batch_size": args.batch_size,
        "context": ft.CONTEXT,
        **horizon_settings(ft.LOSS_HORIZON_DAYS),
        **quiet_settings(ft.QUIET_MIN_CASES),
        **view_settings(
            ft.BLOCK_LIMIT, ft.ACTIVE_VIEW_SHARE, ft.ACTIVE_VIEW_SHARE_FIT
        ),
        **age_settings(ft.AGE_GROUPED_SHARE, ft.AGE_VIEW_SHARE),
        **layout_settings(ft.LAYOUT),
        **release_settings(ft.RELEASE_LAYER),
        "seed": args.seed,
        "note": args.note,
    }
    consumed = out / "consumed.txt"
    state_dir = out / "state"
    recipe = {
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "bias_lr": args.bias_lr,
        **({} if args.delay_lr is None else {"delay_lr": args.delay_lr}),
        "block_limit": ft.BLOCK_LIMIT,
        "training_precision": precision,
        "lora": update.recipe(),
        **release_recipe(ft.RELEASE_LAYER),
    }
    state = load_state(state_dir, model, optimiser, scaler, recipe)
    # The rates are this run's, as hashed, not the saved state's.
    for group, base_lr in zip(
        optimiser.param_groups,
        (args.learning_rate, args.bias_lr, args.delay_lr),
        strict=False,
    ):
        group["base_lr"] = base_lr
    rule = memory_rule(model, device, (state or {}).get("memory"))
    # Checkpointing follows from the memory budget; the blocks and steps
    # do not, so every machine trains on the same ones.
    above = series_threshold(args.checkpoint_above, rule)
    group_attention.recompute_above(model, above)
    if rule is not None:
        log(
            f"memory: {rule.total / 1e9:.2f} GB on the device, "
            f"{rule.footprint / 1e9:.2f} GB held, {rule.budget / 1e9:.2f} GB "
            f"for a step's activations at {rule.cost} bytes a series token"
        )
    step, done, position = 0, 0, 0
    # The outbreaks trained on, in order, and those of the current chunk.
    trained: list[str] = []
    chunk: list[str] = []
    seen: dict[str, Any] = {"blocks": 0, "series": 0}
    history: list[dict[str, Any]]

    def request(kinds: list[str], **extra: Any) -> dict[str, Any]:
        """Return what an offloaded evaluation of the model now scores."""
        return {
            "step": step,
            "kinds": kinds,
            "batch_size": args.batch_size,
            "n_validation": len(val),
            **extra,
        }

    if state is None and offload:
        consumed.write_text("")
        step = 0
        start_loss = None
        history = [{"step": 0}]
        save_snapshot(model, out / "evals" / "step-0000000", request(["start"]))
        log("validation loss at the start left to the evaluator")
    elif state is None:
        consumed.write_text("")
        report(stage="validation at the start (the base model)")
        start_parts = validation_parts(model, val, args.batch_size)
        start_loss = start_parts["loss"]
        by_level = validation_by_level(model, val, LEVEL_BLOCKS)
        by_source = validation_by_source(
            model, val, args.batch_size, ft.EVAL_BLOCKS
        )
        history = [
            {
                "step": 0,
                "held_out_loss": start_loss,
                **loss_parts("held_out_loss", start_parts),
                "by_level": by_level,
                "by_source": by_source,
            }
        ]
        log(
            f"validation loss at the start {start_loss:.4f}"
            f"{_described(start_parts)}; first "
            f"{ft.EVAL_BLOCKS} blocks by source {_by_source(by_source)}"
        )
    else:
        step, done, position = state["step"], state["done"], state["position"]
        start_loss, history = state["start_loss"], state["history"]
        seen = state["seen"]
        trained = (
            state.get("trained")
            or ready_outbreaks(sim_dir, training_seeds())[:done]
        )
        chunk = state.get("chunk", []) if position else []
        lines = consumed.read_text().splitlines()[:step]
        consumed.write_text("".join(f"{line}\n" for line in lines))
        trim_memory(out, step)
        log(f"resumed at step {step}, outbreaks {done + 1}-, batch {position}")

    def snapshot() -> None:
        # The open chunk's time so far, so a restart carries it on.
        if timings["open"] is not None and train_from is not None:
            note_split(timings, split_now())
        save_state(
            state_dir,
            model,
            optimiser,
            {
                "step": step,
                "done": done,
                "position": position,
                "trained": trained,
                "chunk": chunk,
                "start_loss": start_loss,
                "recipe": recipe,
                "history": history,
                "seen": seen,
                "timings": timings,
                **({"memory": rule.state()} if rule is not None else {}),
            },
            scaler,
        )
        write_timings(out, timings)

    def split_now() -> dict[str, float]:
        """Return the open chunk's time so far, its training running."""
        if train_from is None:
            return dict(split)
        ran = time.perf_counter() - train_from - (split["eval_s"] - eval_from)
        return split | {"train_s": split["train_s"] + ran}

    def backward(part: list[int], share: float) -> float:
        """Accumulate the gradients of part of the open chunk's batch."""
        step = batch_backward(
            data, model, accepted, device, rule, precision, scaler
        )
        return step(part, share)

    def zero() -> None:
        optimiser.zero_grad()
        free_memory()

    # The next chunk's blocks are cut in `pool` while this one trains.
    ahead: dict[tuple[str, ...], list[Future[Any]]] = {}

    saved_ahead: set[tuple[str, ...]] = set()
    # Chunks found in the block store, or claimed there by another run
    # cutting them, which this run does not cut.
    stored: set[tuple[str, ...]] = set()
    store = args.block_store
    if store is not None:
        blockstore.sweep(store)

    def claim(ids: list[str]) -> bool:
        """Claim the cut of chunk `ids` in the store (always, without one)."""
        return store is None or blockstore.claim(store, "chunk", chunk_key(ids))

    def drop_ahead() -> None:
        """Cancel the cut-ahead chunks and end their claims."""
        for ids, futures in ahead.items():
            for f in futures:
                f.cancel()
            if store is not None and ids not in saved_ahead:
                blockstore.unclaim(store, "chunk", chunk_key(list(ids)))
        ahead.clear()

    def save_done_ahead() -> None:
        """Save each cut-ahead chunk once its cut is done (`save_ahead`)."""
        saved_ahead.update(
            save_ahead(
                ahead,
                saved_ahead,
                lambda ids, pairs, empty: save_chunk(
                    out, chunk_key(list(ids)), pairs, empty, store
                ),
            )
        )

    def cut_ahead(after: list[str]) -> None:
        """Start cutting the chunk after outbreaks `after` if it is ready."""
        size = min(CHUNK, args.outbreaks - len(after))
        if size <= 0:
            return
        ids = next_chunk(sim_dir, training_seeds(), after, size)
        if ids is None or tuple(ids) in ahead or tuple(ids) in stored:
            return
        if chunk_stored(store, chunk_key(ids)) or not claim(ids):
            stored.add(tuple(ids))
        else:
            ahead[tuple(ids)] = submit_cut(pool, sim_dir, ids, args.seed, k)

    real_training: list[dict[str, Any]] = []
    if args.real_training:
        real_training = load_blocks(args.real_training)
        log(f"{len(real_training)} real-data training blocks")
    t0 = time.perf_counter()
    # A segment stops at its prefix; one whose state is already there
    # only keeps it, and one past it fails (`until_start`).
    until_start(
        done, args.until, (out / f"n{args.until}" / "settings.json").exists()
    )
    stop = args.outbreaks if args.until is None else args.until
    # The segment's chunk times over every attempt, kept in its state.
    timings = segment_timings(
        state.get("timings") if state else None, f"n{stop}", time.time()
    )
    # While a chunk trains: when it began here and its evaluation then.
    train_from: float | None = None
    eval_from = 0.0
    split: dict[str, float] = dict.fromkeys(SPLIT_KEYS, 0.0)
    # A few steps profiled where asked (`speed.StepProfile`); speed only.
    # Named by the segment and the step it starts at, so neither another
    # segment nor a restart of this one overwrites it.
    profile = speed.StepProfile.from_env(
        out, str(device), name=profile_name(stop, step)
    )
    # Steps timed where asked, then the trainer stops (`speed.StepBench`).
    bench = speed.StepBench.from_env(
        out,
        sync=torch.cuda.synchronize if str(device).startswith("cuda") else None,
    )
    # The slowest chunk's time, and whether the run stops for `--stop-by`.
    slowest, stopped = 0.0, False
    while done < stop:
        began = time.time()
        hi = min(done + CHUNK, args.outbreaks)
        # A chunk resumed part way carries on its saved time.
        split = open_chunk(timings, f"{done + 1}-{hi}", position, time.time())
        tick = time.perf_counter()
        report(
            stage=f"waiting for outbreaks {done + 1}-{hi}",
            waiting_since=time.time(),
        )
        free_memory()
        since = time.time()
        while not chunk:
            ids = next_chunk(sim_dir, training_seeds(), trained, hi - done)
            if ids is not None:
                chunk = ids
                break
            done_all = all(seed_done(sim_dir, s) for s in training_seeds())
            if done_all:
                raise RuntimeError(f"fewer than {hi} training outbreaks")
            check_wait(sim_dir, training_seeds(), since)
            time.sleep(POLL)
        split["wait_s"] += time.perf_counter() - tick
        tick = time.perf_counter()
        what = f"cutting blocks of outbreaks {done + 1}-{hi}"
        report(stage=what, waiting_since=None)
        # Another run that claimed this chunk is cutting it: wait for it
        # in the store, or take the claim over once that run has exited.
        cached = load_chunk(out, chunk_key(chunk), store)
        while (
            cached is None
            and tuple(chunk) not in ahead
            and store is not None
            and not claim(chunk)
        ):
            report(stage=f"waiting for another run's cut of {done + 1}-{hi}")
            time.sleep(POLL)
            cached = load_chunk(out, chunk_key(chunk), store)
        if cached is not None:
            ahead.pop(tuple(chunk), None)
            pairs, empty = cached
            log(f"outbreaks {done + 1}-{hi}: saved blocks loaded")
        else:
            stored.discard(tuple(chunk))
            if tuple(chunk) not in ahead:
                drop_ahead()
                ahead[tuple(chunk)] = submit_cut(
                    pool, sim_dir, chunk, args.seed, k
                )

            def cut_progress(i: int, n: int, what: str = what) -> None:
                report(stage=f"{what}: {i} of {n} simulations")

            pairs, empty = _join(ahead.pop(tuple(chunk)), cut_progress)
            # Saved too, so a restart within this chunk loads it.
            if tuple(chunk) not in saved_ahead:
                save_chunk(
                    out, chunk_key(chunk), pairs, empty, args.block_store
                )
        log(
            f"outbreaks {done + 1}-{hi}: "
            f"{record_views(out, pairs, f'{done + 1}-{hi}')}"
        )
        if line := record_releases(out, pairs, f"{done + 1}-{hi}"):
            log(f"outbreaks {done + 1}-{hi}: {line}")
        pairs += [
            (f"real-{i}", b)
            for i, b in real_share(
                list(enumerate(real_training)),
                done // CHUNK,
                -(-args.outbreaks // CHUNK),
            )
        ]
        split["cut_s"] += time.perf_counter() - tick
        tick = time.perf_counter()
        train_from, eval_from = tick, split["eval_s"]
        blocks = [b for _, b in pairs]
        sizes = np.array([int(b["context"].shape[0]) for b in blocks])
        rng = np.random.default_rng([args.seed, done])
        lengths = np.array([b["prediction_length"] for b in blocks])
        plan = ft.plan_by_length(lengths, sizes, args.batch_size, rng)
        data = ByLength(
            blocks,
            args.batch_size,
            DatasetMode.TRAIN,
            series_bias.needs_rows(model),
        )
        settle_heap()
        log(
            f"outbreaks {done + 1}-{hi}: {len(blocks)} blocks, "
            f"{sizes.sum()} series, {len(plan)} steps"
        )
        # Once a process, before its first step: the costliest steps.
        worst_block_check(
            model,
            data,
            plan,
            accepted,
            device,
            precision,
            rule,
            params,
            args.worst_block_check,
        )
        while position < len(plan):
            _, indices = plan[position]
            while pause.exists():
                report(stage="paused")
                time.sleep(30)
            set_learning_rates(
                optimiser,
                sims_done(done, len(chunk), position, len(plan)),
                args.outbreaks,
            )
            # Cheap without `free_memory`; the step starts from no gradients
            # whatever ran before it.
            optimiser.zero_grad()
            cost = rule.cost if rule is not None else 0
            value = accumulate(list(indices), backward, zero)
            with speed.phase("update"):
                updated = finite_step(params, optimiser, value, scaler)
            if not updated:
                # The step still counts, so the schedule, the evaluation
                # steps and consumed.txt keep their step numbers.
                skipped = record_skipped(
                    history,
                    step + 1,
                    value,
                    [
                        f"{pairs[i][0]}:{'+'.join(sorted(set(blocks[i]['levels'])))}"
                        for i in indices
                    ],
                )
                share = skipped / (step + 1)
                log(
                    f"step {step + 1}: no update (loss {value}); "
                    f"{skipped} skipped, {share:.2%} of steps"
                    + (" (WARNING: above 1%)" if share > SKIPPED_WARN else "")
                )
                report(skipped_steps=skipped, skipped_share=round(share, 4))
            # Garbage is collected every step; the GPU memory cache is kept
            # for the next step unless `speed.cache_every` says otherwise.
            with speed.phase("free_memory"):
                free_memory(cache=speed.frees_cache(step + 1, cache_every))
            if profile is not None:
                profile.step()
            step += 1
            position += 1
            if bench is not None and bench.step(
                value, int(sizes[list(indices)].sum())
            ):
                log(f"step {step}: timed steps written to {bench.path}")
                if profile is not None:
                    profile.close()
                stop_pools()
                return
            with speed.phase("records"):
                if rule is not None:
                    record_memory(out, step, rule)
                    if rule.cost != cost:
                        log(
                            f"step {step}: activation cost now {rule.cost} "
                            "bytes a series token"
                        )
                with consumed.open("a") as f:
                    f.write(
                        f"{step}\t"
                        + ",".join(
                            f"{pairs[i][0]}:{'+'.join(sorted(set(blocks[i]['levels'])))}"
                            for i in indices
                        )
                        + "\n"
                    )
            if step % 10 == 0:
                with speed.phase("every_10_steps"):
                    cut_ahead(trained + chunk)
                    # Save the next chunk once its cut is done, for a
                    # restart.
                    save_done_ahead()
                    history.append({"step": step, "loss": value})
                    report(
                        stage="training",
                        step=step,
                        outbreaks=done,
                        gpu=memory(),
                    )
            if step % args.eval_every == 0 and offload:
                history.append(offloaded_step(model, optimiser, step))
                log(
                    f"step {step}: loss {value:.4f}, "
                    f"{time.perf_counter() - t0:.0f} s"
                )
                (out / "history.json").write_text(json.dumps(history))
            elif step % args.eval_every == 0:
                since = time.perf_counter()
                parts = validation_parts(
                    model, val[: ft.EVAL_BLOCKS], args.batch_size
                )
                monitor = parts["loss"]
                entry: dict[str, Any] = {
                    "step": step,
                    "eval_loss": monitor,
                    **loss_parts("eval_loss", parts),
                }
                described = ""
                if step % args.by_source_every == 0:
                    entry["by_source"] = validation_by_source(
                        model, val, args.batch_size, ft.EVAL_BLOCKS
                    )
                    described = f"by source {_by_source(entry['by_source'])}, "
                entry["lr"] = group_rates(optimiser)
                bias = bias_summary(model)
                if bias:
                    entry["bias"] = bias
                    described += f"bias {_bias_range(bias)}, "
                # The next batch starts without the evaluation's buffers.
                free_memory()
                split["eval_s"] += time.perf_counter() - since
                history.append(entry)
                log(
                    f"step {step}: loss {value:.4f}, validation "
                    f"(first {ft.EVAL_BLOCKS} blocks) {monitor:.4f}"
                    f"{_described(parts)}, "
                    f"{described}{time.perf_counter() - t0:.0f} s; {memory()}"
                )
                (out / "history.json").write_text(json.dumps(history))
            if step % SAVE_EVERY == 0:
                snapshot()
        trained.extend(chunk)
        chunk = []
        done, position = len(trained), 0
        split = split_now()
        train_from = None
        tick = time.perf_counter()
        seen["blocks"] += len(pairs)
        seen["series"] += int(sizes.sum())
        seen["tokens"] = seen.get("tokens", 0) + int(
            (sizes * (ft.CONTEXT + lengths)).sum() // ft.OUTPUT_PATCH
        )
        mix = seen.setdefault("mix", {})
        for block in blocks:
            mix[block["mix"]] = mix.get(block["mix"], 0) + 1
            parents = seen.setdefault("parents", {})
            kind = block.get("parent", "exact")
            parents[kind] = parents.get(kind, 0) + 1
            cadences = seen.setdefault("cadences", {})
            cell = f"{block['source']}:{block['cadence']}"
            cadences[cell] = cadences.get(cell, 0) + 1
        combinations.count(seen, blocks)
        # Blocks of strata with no cases by their cut are not laid out.
        mix["empty"] = mix.get("empty", 0) + len(empty)
        if done in prefixes:
            where = out / f"n{done}"
            where.mkdir(parents=True, exist_ok=True)
            # The release lists its outbreaks in the order trained.
            (where / "outbreaks.txt").write_text("\n".join(trained) + "\n")
            (where / "consumed.txt").write_text(consumed.read_text())
            # The blocks' layout and options so far, outside the hash.
            (where / combinations.FILE).write_text(
                json.dumps(seen.get("combinations", {}))
            )
            model.save_pretrained(where / "finetuned-ckpt")
            settings: dict[str, Any] = {
                **base,
                "n_outbreaks": done,
                "outbreaks_sha256": ft._sha256(where / "outbreaks.txt"),
                "consumed_sha256": ft._sha256(where / "consumed.txt"),
                "steps": step,
                "sims_done": done,
                "blocks": seen["blocks"],
                "series": seen["series"],
                "level_mix": seen.get("mix", {}),
                "cadence_mix": seen.get("cadences", {}),
                "tokens": seen.get("tokens", 0),
                "checkpoint_above": above,
                "worst_block_check": args.worst_block_check,
            }
            # Memory settings (checkpoint_above, worst_block_check) are
            # outside the hash.
            settings_key = verify.settings_hash(settings)
            settings["hash"] = settings_key
            # The commit the trainer ran from, outside the hash: the
            # checkpoint is rebuilt from it to the same hash.
            settings["code_commit"] = commit
            # The code key's variant, also outside the hash, so the key
            # recomputes from that commit (`verify`).
            settings["code_variant"] = code_variant(
                args.series_bias, args.grid_file
            )
            # The code every run of a chain shares, also outside the hash.
            settings["trainer_code"] = shared_code(args.grid_file)
            # How the batch was chosen, and its timings, outside the hash:
            # the realised batch and rates are in it.
            settings["batch_tuning"] = tuning
            settings["device"] = device
            entry = {"step": step, "n_outbreaks": done}
            if offload:
                # The evaluator scores the checkpoint's adapter.
                described = "left to the evaluator"
            else:
                settings["held_out_loss_start"] = start_loss
                report(stage=checkpoint_stage(done))
                parts = validation_parts(model, val, args.batch_size)
                settings["held_out_loss"] = parts["loss"]
                settings |= loss_parts("held_out_loss", parts)
                settings["held_out_loss_by_level"] = validation_by_level(
                    model, val, LEVEL_BLOCKS
                )
                settings["held_out_loss_by_source"] = validation_by_source(
                    model, val, args.batch_size
                )
                entry["held_out_loss"] = parts["loss"]
                entry |= loss_parts("held_out_loss", parts)
                described = (
                    f"{parts['loss']:.4f}{_described(parts)} "
                    f"(start {start_loss:.4f})"
                )
            entry["hash"] = settings_key
            # Over every attempt: the chunks' own time, and the wall time
            # since the segment's first attempt began.
            settings["train_seconds"] = train_seconds(
                timings,
                split
                | {"eval_s": split["eval_s"] + time.perf_counter() - tick},
            )
            settings["wall_seconds"] = wall_seconds(timings, time.time())
            write_whole(where / "settings.json", json.dumps(settings, indent=1))
            history.append(entry)
            (out / "history.json").write_text(json.dumps(history))
            log(
                f"checkpoint n{done}: hash {settings_key}, "
                f"validation loss {described}; {memory()}"
            )
            report(last_checkpoint=f"n{done} {settings_key}")
        split["eval_s"] += time.perf_counter() - tick
        log(
            "chunk time: "
            + ", ".join(f"{k[:-2]} {v:.0f} s" for k, v in split.items())
        )
        close_chunk(timings, split, len(plan), time.time())
        snapshot()
        if args.keep_states and done in prefixes:
            keep_state(state_dir, out / f"n{done}")
        report(stage="training", step=step, outbreaks=done, split=split)
        slowest = max(slowest, time.time() - began)
        if done < stop and stops_before(args.stop_by, time.time(), slowest):
            stopped = True
            break
    # A segment that ended before its profile did writes what it recorded.
    if profile is not None:
        profile.close()
    # The next chunk, cut ahead past this segment's end, is finished and
    # kept in the store, so the next segment loads it rather than cutting
    # it again with the GPU idle. A run stopped for `--stop-by` keeps only
    # the cuts already done.
    for ahead_ids, futures in ahead.items():
        if ahead_ids not in saved_ahead and not stopped:
            _join(
                futures,
                lambda i, n: report(
                    stage=f"cutting the next chunk ahead: {i} of {n} cut"
                ),
            )
    save_done_ahead()
    drop_ahead()
    pool.shutdown(cancel_futures=True)
    if stopped:
        report(stage=f"stopped at {done} outbreaks", step=step, outbreaks=done)
        log(f"stopped at {done} outbreaks (--stop-by): the state is saved")
        return
    if done == args.outbreaks:
        # After the final checkpoint, nothing else trains: score each saved
        # checkpoint still without validation losses, newest first.
        backfill(out, args.prefixes, val, str(device), args.batch_size, report)
    if args.until is not None and done == args.until:
        # A segment: the next one resumes from the state kept with n<N>.
        snapshot()
        keep_state(state_dir, out / f"n{done}")
        report(stage=f"stopped at n{done}", step=step, outbreaks=done)
        log(f"stopped at n{done} (--until)")
        return
    report(stage="finished", step=step, outbreaks=done)
    log("finished")


if __name__ == "__main__":
    main()
