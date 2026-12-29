# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Fine-tune Chronos-3 on real data alone, for `foundation_real`.

The workflow's `realdata` run (workflow/config.yaml `runs`, `data:
real`). It trains a LoRA adapter from base Chronos-3 on the German, BDBV
and Sierra Leone real-data blocks (`nowcastgermany.finetune_blocks
--realdata`, `bdbvhub.finetune_blocks`, `bdbvhub.sierra_leone_blocks`)
with the simulation fine-tune's recipe
(`finetune.stream`: its LoRA, series bias, optimiser and batches packed
by size). It trains in passes over every training block, each pass
shuffled with its own seed, with the learning rate falling linearly to
zero over the passes. It makes `--max-passes` passes, or
with `--series-from` (a checkpoint) or `--target-series` (a number) only
as many as give those series, whatever batch either trains at
(`choose_passes`). The
blocks of the last `--validation-dates` German nowcast dates validate:
their loss is logged and they are not trained on. Every earlier German
date trains, its blocks' targets on the days of the validation targets
masked out of the loss (`realtasks.mask_targets`), so no
validation target is a training target (`realtasks.check_masked`). The
Sierra Leone blocks of the cutter's last weeks validate with them
(`split_blocks`). The workflow reports the checkpoint with the lowest
loss on them (rule `select_checkpoint`).

    DEVICE=cuda uv run --group chronos finetune-real OUT \
        --blocks germany.pkl bdbv.pkl sierra-leone.pkl \
        --prefixes 125 250 500 1000 --until 125

Checkpoints are fractions of the whole training, in thousandths
(`checkpoint_steps`: 1/8, 1/4, 1/2 and all). Each `--until N` is saved
in `OUT/n<N>` as the simulation runs' are (settings with its hash,
adapter, `consumed.txt`), with the blocks it trained on in `blocks.txt`;
the next resumes from the state kept with it (`--prev OUT/n<N>/state`).
The workflow verifies, scores and releases them as it does the other
runs' (`finetune-verify`, `stage`, as `checkpoint-<hash>`).

With `--start-from TRAIN`, another run's train folder, it trains on from
that run's reported checkpoint (`start_adapter`) in place of base
Chronos-3, for `foundation_finetuned_real`, the workflow's
`realdata-finetuned` run. Everything else is as without it. The start's
hash and its weights' SHA-256 are in each checkpoint's settings, so in
its hash (`finetune.stream.init_settings`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nowcastfoundation import (
    delay_layer,
    group_attention,
    place_scale,
    series_bias,
)
from nowcastfoundation.backends import chronos3 as backend3
from nowcastfoundation.backends import runtime
from nowcastfoundation.backends.runtime import check_cuda, torch_device
from nowcastfoundation.finetune import adapter, batchtune, verify
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realtasks as rt
from nowcastfoundation.finetune import stream as fs
from nowcastfoundation.forecaster import staged_name
from nowcastfoundation.selection import selected_dir
from nowcastutils import stages

DATASETS = ("germany", "bdbv", "sierra_leone")
"""The real datasets, each block's `data`: the German and BDBV blocks and
the Sierra Leone Ebola line list's (`bdbvhub.sierra_leone_blocks`)."""

MAX_PASSES = 20
"""Most passes over the real-data blocks, however few steps a pass is."""

WHOLE = 1000
"""A checkpoint prefix of the whole training, in thousandths."""

LOG_EVERY = 10
"""Steps between logged training losses."""

BLOCKS_FILE = "blocks.txt"
"""The training blocks' ids, in a checkpoint's folder and its release."""


def log(message: str) -> None:
    """Print a timestamped line."""
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{stamp} [realdata] {message}", flush=True)


def block_id(block: Mapping[str, Any]) -> str:
    """Return a block's id: data, cut, source, places and lag."""
    places = block["places"]
    names = "+".join(places) if isinstance(places, tuple) else str(places)
    return (
        f"{block.get('data', 'germany')}:{block['cut']}:{block['source']}:"
        f"{names}:{block['lag']}"
    )


def split_blocks(
    blocks: Sequence[dict[str, Any]],
    validation_dates: int,
    data: str = "germany",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the training blocks and the validation blocks.

    The blocks of `data`'s last `validation_dates` cut dates validate and
    those of its earlier dates train (`realtasks.split_cuts`), their
    targets on the days of the validation targets masked
    (`realtasks.mask_targets`). A block of another dataset validates if
    its cutter gave it the `validation` role, as the Sierra Leone blocks'
    last weeks (`bdbvhub.sierra_leone_blocks.assign_roles`), and trains
    as it is otherwise.
    """
    cut_held = [b for b in blocks if b.get("role") == "validation"]
    blocks = [b for b in blocks if b.get("role") != "validation"]
    cuts = {b["cut"] for b in blocks if b.get("data", "germany") == data}
    _, val_cuts = rt.split_cuts(cuts, validation_dates)
    check = set(val_cuts)
    validation = [
        b
        for b in blocks
        if b.get("data", "germany") == data and b["cut"] in check
    ]
    span = rt.validation_span(validation)
    train = [
        rt.mask_targets(b, span) if b.get("data", "germany") == data else b
        for b in blocks
        if not (b.get("data", "germany") == data and b["cut"] in check)
    ]
    return train, validation + cut_held


def block_counts(blocks: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Return the blocks of each of `DATASETS`."""
    return {d: sum(b.get("data") == d for b in blocks) for d in DATASETS}


def choose_passes(per_pass: int, target: int | None, most: int) -> int:
    """Return the passes whose series come nearest `target`, 1 to `most`.

    With no `target`, `most`.
    """
    if target is None:
        return int(most)
    return int(min(most, max(1, round(target / max(1, per_pass)))))


def target_series(settings: Path | str | None, given: int | None) -> int | None:
    """Return the series the passes aim at, None for no aim.

    The `series` trained by the checkpoint whose `settings` are given,
    else `given`.
    """
    if settings is not None:
        return int(json.loads(Path(settings).read_text())["series"])
    return None if given is None else int(given)


def pass_plans(
    lengths: np.ndarray,
    sizes: np.ndarray,
    batch_size: int,
    seed: int,
    passes: int,
) -> list[list[tuple[int, list[int]]]]:
    """Return each pass's batches: every block once, shuffled per pass.

    As a simulation chunk is packed (`chronos.plan_by_length`), each pass
    with its own seed.
    """
    return [
        ft.plan_by_length(
            lengths,
            sizes,
            batch_size,
            np.random.default_rng([seed, p]),
        )
        for p in range(passes)
    ]


def check_fits(sizes: np.ndarray, limit: int | None) -> None:
    """Stop if a block holds more series than this card fits, `limit`.

    The blocks were cut for the trainer's card (`realtasks.block_limit`):
    one over what this card fits would run out of memory even recomputed.

    Raises
    ------
    SystemExit
        If the largest block is over `limit`.
    """
    largest = int(sizes.max()) if len(sizes) else 0
    if limit is not None and largest > limit:
        raise SystemExit(
            f"a real-data block holds {largest} series, over the {limit} "
            "this card fits: cut the blocks for this card (GPU_CARD_MB in "
            "config/local.env) and run again"
        )


def prev_batch(prev: Path | None) -> int | None:
    """Return the batch the checkpoint before trained at, None for none.

    `prev` is its state folder, beside its settings, so every segment of
    a run trains at one batch whatever card it resumes on.
    """
    if prev is None:
        return None
    path = Path(prev).parent / "settings.json"
    if not path.exists():
        return None
    batch = json.loads(path.read_text()).get("batch_size")
    return None if batch is None else int(batch)


def start_adapter(run: Path | None) -> Path | None:
    """Return the adapter a run's reported checkpoint holds, None for none.

    `run` is its train folder, whose selection record names the
    checkpoint (`nowcastfoundation.selection.selected_dir`).

    Raises
    ------
    FileNotFoundError
        If the run has not selected its reported checkpoint.
    """
    return None if run is None else selected_dir(run) / "finetuned-ckpt"


def check_start(state: Mapping[str, Any] | None, start: Any) -> None:
    """Stop if a resumed state was trained from another start.

    `start` is this run's entry of `finetune.stream.init_settings`, None
    from base Chronos-3.

    Raises
    ------
    SystemExit
        If the state's start is not `start`.
    """
    if state is None or state.get("init_adapter") == start:
        return
    raise SystemExit(
        f"the state to resume has the start {state.get('init_adapter')}, "
        f"not {start}: move the run's train folder aside to train it again "
        "from the new start"
    )


def checkpoint_steps(total: int, prefixes: Sequence[int]) -> dict[int, int]:
    """Return each checkpoint's step: its thousandths of `total` steps."""
    return {n: round(n * total / WHOLE) for n in prefixes}


def check_until(until: int, prefixes: Sequence[int]) -> None:
    """Raise if `until` is not one of the run's checkpoints."""
    if until not in prefixes:
        raise ValueError(f"--until {until} is not a checkpoint of {prefixes}")


def is_real(settings: Mapping[str, Any]) -> bool:
    """Return whether a checkpoint was trained on real data alone."""
    return settings.get("data") == "real"


def checkpoint_settings(
    base: Mapping[str, Any],
    steps: int,
    consumed_sha256: str,
    epochs: float,
) -> dict[str, Any]:
    """Return a checkpoint's hashed settings and its hash.

    `base` is the run's settings with its total `steps`, the learning
    rate's schedule (`lr_steps`); the checkpoint's are the steps trained.
    """
    settings = {
        **base,
        "lr_steps": base["steps"],
        "steps": steps,
        "epochs": epochs,
        "consumed_sha256": consumed_sha256,
    }
    settings["hash"] = verify.settings_hash(settings)
    return settings


def stage(where: Path, root: Path | str | None = None) -> str:
    """Stage checkpoint `where` as `checkpoint-<hash>`; return the tag.

    As the simulation checkpoints are staged (`finetune.stream.stage`),
    with the blocks it trained on in place of the outbreaks: its
    `sha256sums.txt` written and its folder linked under the local root
    (`nowcastutils.endpoints`). Nothing is uploaded; `task
    workflow:release-checkpoint RUN=realdata` releases it as the run's
    one release (`finetune.stream.release_run`). The fine-tuned models'
    latest lookup never takes it.
    """
    settings = json.loads((where / "settings.json").read_text())
    return fs.stage_as(where, staged_name(str(settings["hash"])), root)


def code_variant(bias: bool) -> str:
    """Return the trainer's code-key variant: whether the bias trains."""
    return "bias" if bias else "plain"


def code_value(bias: bool) -> Any:
    """Return a checkpoint's `code_sha256`: the trainer's code key.

    The parts of the repository's code the trainer reaches, with the
    real-data cut's config (`nowcastutils.stages`, "realdata-trainer").
    The blocks it reads are hashed as files (`blocks_sha256`).
    """
    return stages.stage_value("realdata-trainer", ft.ROOT, code_variant(bias))


def resume_from(live: Path, prev: Path | None, until: int) -> None:
    """Leave the state segment `until` resumes from in `live`.

    The run's own state if it is between the previous checkpoint and
    `until` (a restarted segment), else the previous checkpoint's
    (`prev`), else none (the first segment).
    """
    found = live / "state.json"
    step = json.loads(found.read_text())["step"] if found.exists() else None
    floor = 0
    if prev is not None and (prev / "state.json").exists():
        floor = json.loads((prev / "state.json").read_text())["step"]
    if step is not None and floor <= step <= until:
        return
    shutil.rmtree(live, ignore_errors=True)
    if prev is not None:
        shutil.copytree(prev, live)


def build_parser() -> argparse.ArgumentParser:
    """Return the trainer's command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--blocks", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--prefixes", type=int, nargs="+", default=[125, 250, 500, WHOLE]
    )
    # The checkpoint whose trained series the passes aim at, or a number.
    parser.add_argument("--series-from", type=Path)
    parser.add_argument("--target-series", type=int)
    parser.add_argument("--max-passes", type=int, default=MAX_PASSES)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--prev", type=Path)
    # The train folder of the run whose reported checkpoint it starts
    # from; unset, base Chronos-3 with a fresh adapter.
    parser.add_argument("--start-from", type=Path)
    parser.add_argument("--validation-dates", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--series-bias", action="store_true")
    parser.add_argument("--bias-lr", type=float, default=fs.BIAS_LR)
    parser.add_argument("--delay-lr", type=float, default=None)
    # What trains: LoRA's rank, alpha and layers, or every weight
    # (`adapter.Update`).
    adapter.add_update_options(parser)
    parser.add_argument("--batch-size", type=ft.batch_size_arg, default=256)
    # Where `auto`'s timed batch is cached (`batchtune`).
    parser.add_argument("--batch-cache", type=Path, default=None)
    # Series above which a step recomputes activations in backward, off
    # CUDA (memory only: not in the hash).
    parser.add_argument(
        "--checkpoint-above", type=fs.checkpoint_above_arg, default="auto"
    )
    parser.add_argument("--size", choices=backend3.SIZES, default=backend3.SIZE)
    parser.add_argument("--scale", choices=place_scale.MODES, default="place")
    parser.add_argument("--device", default=None)
    # Training precision, as the simulation trainer's (`fs.build_parser`):
    # fp32 unless given, the workflow passing `finetune.precision`.
    parser.add_argument(
        "--precision", choices=runtime.PRECISIONS, default="fp32"
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--note", default="")
    # Run the costliest steps once before training, on CUDA, as the
    # simulation trainer does (`worst_block_check`). Training is the same
    # either way.
    parser.add_argument(
        "--worst-block-check",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def worst_block_check(
    model: Any,
    data: Any,
    plans: Sequence[Sequence[tuple[int, Sequence[int]]]],
    accepted: Any,
    device: Any,
    precision: str,
    rule: Any,
    params: Sequence[Any],
    enabled: bool = True,
    size: str = backend3.SIZE,
    meter: Any = None,
) -> None:
    """Run the costliest steps of every pass once before training.

    The simulation trainer's check (`fs.worst_block_check`) over the
    steps of all the passes' `plans`, each packing the blocks its own
    way, with the memory model at the run's `size`.
    """
    steps = [step for plan in plans for step in plan]
    fs.worst_block_check(
        model,
        data,
        steps,
        accepted,
        device,
        precision,
        rule,
        params,
        enabled,
        meter=meter,
        size=size,
    )


def main() -> None:
    """Train the real-data checkpoint to checkpoint `--until` and save it."""
    import torch
    from chronos.chronos2.dataset import DatasetMode
    from peft import get_peft_model

    args = build_parser().parse_args()
    update = adapter.Update.of(args)
    prefixes = sorted(args.prefixes)
    try:
        check_until(args.until, prefixes)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    commit = fs.code_commit()
    device = torch_device(args.device)
    check_cuda(device, torch.cuda.is_available)
    precision = runtime.training_precision(device, args.precision)
    scaler = runtime.grad_scaler(device, precision)
    args.checkpoint_above = fs.resolve_checkpoint_above(
        args.checkpoint_above, device, precision
    )
    every = [b for path in args.blocks for b in fs.load_blocks(path)]
    train, held = split_blocks(every, args.validation_dates)
    german = [b for b in train if b.get("data", "germany") == "germany"]
    held_german = [b for b in held if b.get("data", "germany") == "germany"]
    rt.check_masked(german, held_german)
    span = rt.validation_span(held_german)
    masked = sum(b.get("masked_targets", 0) for b in train)
    emptied = sum(
        bool(np.isnan(b["context"][: b["n_targets"], ft.CONTEXT :]).all())
        for b in german
    )
    ids = [block_id(b) for b in train]
    (out / BLOCKS_FILE).write_text("\n".join(ids) + "\n")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)  # noqa: NPY002
    delay = args.delay_lr is not None
    pretrained = adapter.load_base(device, args.size)
    fs.attach_attention(pretrained, args.series_bias, delay=delay)
    place_scale.apply(pretrained, args.scale)
    model = get_peft_model(
        pretrained,
        adapter.lora_config(
            args.series_bias, update=update, model=pretrained, delay=delay
        ),
    )
    begin = start_adapter(args.start_from)
    init = fs.init_settings(begin)
    if begin is not None:
        fs.start_from(model, begin)
        log(f"starting from {begin.parent}: {init['init_adapter']}")
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    # Its batch, timed on this card where auto as the simulation
    # fine-tune's, a resumed segment's kept, and its rates for it.
    asked = args.batch_size
    tuning = fs.tune_batch(
        args,
        model,
        train,
        device,
        precision,
        scaler,
        out / "state",
        args.size,
        saved=prev_batch(args.prev),
    )
    batchtune.realise(args, tuning["batch"])
    log(
        f"batch {args.batch_size} series ({asked}, {tuning['source']}), "
        f"learning rate {args.learning_rate:.3g}, bias {args.bias_lr:.3g}"
    )
    sizes = np.array([int(b["context"].shape[0]) for b in train])
    lengths = np.array([b["prediction_length"] for b in train])
    # Every block, validation too, fits this card whole.
    card = (
        ft.gpu_memory(str(device)) if str(device).startswith("cuda") else None
    )
    fits = None if card is None else ft.auto_block_limit(card, size=args.size)
    check_fits(np.array([int(b["context"].shape[0]) for b in every]), fits)
    one = pass_plans(lengths, sizes, args.batch_size, args.seed, 1)[0]
    target = target_series(args.series_from, args.target_series)
    passes = choose_passes(int(sizes.sum()), target, args.max_passes)
    plans = pass_plans(lengths, sizes, args.batch_size, args.seed, passes)
    total = sum(len(plan) for plan in plans)
    until = checkpoint_steps(total, prefixes)[args.until]
    log(
        f"{len(train)} training blocks, {len(held)} validation, "
        f"{masked} training target cells masked on {span} "
        f"({emptied} blocks wholly), on {device} "
        f"at {precision} ({args.precision}); "
        f"{passes} passes of {sizes.sum()} series "
        f"({target or 'none'} aimed at), "
        f"about {len(one)} steps each, {total} steps; "
        f"checkpoint n{args.until} at step {until}"
    )
    optimiser = fs.make_optimiser(
        model, args.learning_rate, args.bias_lr, args.delay_lr
    )
    accepted = adapter.accepted_inputs()
    base = {
        "data": "real",
        "grid": "realdata",
        **adapter.model_settings(args.size, upsampling=False, head=False),
        "code_sha256": code_value(args.series_bias),
        "blocks_sha256": [ft._sha256(p) for p in args.blocks],
        "blocks_list_sha256": ft._sha256(out / BLOCKS_FILE),
        "n_blocks": block_counts(train),
        "n_validation": len(held),
        "validation_blocks": block_counts(held),
        "validation_dates": {"germany": args.validation_dates},
        "validation_span": {"germany": list(span) if span else None},
        "masked_targets": {"germany": masked},
        "lora": adapter.lora_settings(args.series_bias, update, delay),
        **fs.bias_settings(args.series_bias, args.bias_lr),
        **delay_layer.settings(args.delay_lr),
        **place_scale.settings(args.scale),
        **fs.precision_settings(precision),
        "learning_rate": args.learning_rate,
        "lr_decay": "linear to zero over the passes",
        "passes": passes,
        "pass_steps": [len(plan) for plan in plans],
        "target_series": target,
        "max_passes": args.max_passes,
        "steps": total,
        "batch_size": args.batch_size,
        # How the batch was chosen, outside the hash (`batchtune`).
        "batch_tuning": tuning,
        "context": ft.CONTEXT,
        "seed": args.seed,
        "note": args.note,
        **init,
    }
    live = out / "state"
    resume_from(live, args.prev, until)
    recipe = {"lora": update.recipe()}
    state = fs.load_state(live, model, optimiser, scaler, recipe)
    check_start(state, init.get("init_adapter"))
    for group, base_lr in zip(
        optimiser.param_groups,
        (args.learning_rate, args.bias_lr, args.delay_lr),
        strict=False,
    ):
        group["base_lr"] = base_lr
    rule = fs.memory_rule(model, device, (state or {}).get("memory"))
    above = fs.series_threshold(args.checkpoint_above, rule)
    group_attention.recompute_above(model, above)
    consumed = out / "consumed.txt"
    if state is None:
        consumed.write_text("")
        start = fs.validation_parts(model, held, args.batch_size)
        state = {
            "step": 0,
            "epoch": 0,
            "position": 0,
            "start": start,
            "history": [{"step": 0, "held_out_loss": start["loss"]}],
            "recipe": recipe,
            **init,
        }
        log(f"validation loss at the start {start['loss']:.4f}")
    else:
        lines = consumed.read_text().splitlines()[: state["step"]]
        consumed.write_text("".join(f"{line}\n" for line in lines))
        log(f"resumed at step {state['step']}")
    data = fs.ByLength(
        train, args.batch_size, DatasetMode.TRAIN, series_bias.needs_rows(model)
    )
    # Before the first step: the costliest steps, once.
    worst_block_check(
        model,
        data,
        plans,
        accepted,
        device,
        precision,
        rule,
        params,
        args.worst_block_check,
        args.size,
    )

    backward = fs.batch_backward(
        data, model, accepted, device, rule, precision, scaler
    )

    def zero() -> None:
        optimiser.zero_grad()
        fs.free_memory()

    def snapshot() -> None:
        memory = {"memory": rule.state()} if rule is not None else {}
        fs.save_state(live, model, optimiser, state | memory, scaler)

    t0 = time.perf_counter()
    plan: list[tuple[int, list[int]]] = []
    while state["step"] < until:
        plan = plans[state["epoch"]]
        while state["position"] < len(plan) and state["step"] < until:
            _, indices = plan[state["position"]]
            fs.set_learning_rates(optimiser, state["step"], total)
            optimiser.zero_grad()
            value = fs.accumulate(list(indices), backward, zero)
            if not fs.finite_step(params, optimiser, value, scaler):
                log(f"step {state['step'] + 1}: no update (loss {value})")
            fs.free_memory()
            state["step"] += 1
            state["position"] += 1
            with consumed.open("a") as f:
                f.write(
                    f"{state['step']}\t"
                    + ",".join(ids[i] for i in indices)
                    + "\n"
                )
            if state["step"] % LOG_EVERY == 0:
                state["history"].append({"step": state["step"], "loss": value})
                log(
                    f"step {state['step']}: loss {value:.4f}, epoch "
                    f"{state['epoch']}, {time.perf_counter() - t0:.0f} s"
                )
            if state["step"] % fs.SAVE_EVERY == 0:
                snapshot()
        if state["position"] >= len(plan):
            state["epoch"] += 1
            state["position"] = 0
    where = out / f"n{args.until}"
    where.mkdir(parents=True, exist_ok=True)
    shutil.copy(consumed, where / "consumed.txt")
    shutil.copy(out / BLOCKS_FILE, where / BLOCKS_FILE)
    model.save_pretrained(where / "finetuned-ckpt")
    parts = fs.validation_parts(model, held, args.batch_size)
    epochs = state["epoch"] + state["position"] / max(1, len(plan))
    settings = checkpoint_settings(
        base, until, ft._sha256(where / "consumed.txt"), epochs
    )
    settings["fraction"] = args.until / WHOLE
    start = state["start"]
    settings |= {
        "code_commit": commit,
        "code_variant": code_variant(args.series_bias),
        "device": device,
        "checkpoint_above": above,
        "worst_block_check": args.worst_block_check,
        "held_out_loss_start": start["loss"],
        "held_out_loss": parts["loss"],
        **fs.loss_parts("held_out_loss", parts),
        "seconds": time.perf_counter() - t0,
    }
    (where / "settings.json").write_text(json.dumps(settings, indent=1))
    state["history"].append(
        {
            "step": until,
            "held_out_loss": parts["loss"],
            "hash": settings["hash"],
        }
    )
    (out / "history.json").write_text(json.dumps(state["history"]))
    snapshot()
    fs.keep_state(live, where)
    log(
        f"checkpoint n{args.until}: hash {settings['hash']}, validation loss "
        f"{parts['loss']:.4f} (start {start['loss']:.4f})"
    )


if __name__ == "__main__":
    main()
