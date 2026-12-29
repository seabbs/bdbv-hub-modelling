"""Results of the attention biases' check (`check_biases.sh`).

    check_biases.py options NAME [VARIANT] [--size SIZE] [--no-biases]
                                             a configured run's options
    check_biases.py OUT speed RUN            a timed run's rate and memory
    check_biases.py OUT limit RUN SERIES     its step of SERIES series, timed
    check_biases.py OUT reload RUN N         checkpoint N against the state
    check_biases.py OUT resumed RUN N M      the biases at N, then at M
    check_biases.py OUT score RUN N          checkpoint N and base, scored
    check_biases.py OUT adapter RUN ADAPTER  a saved adapter's forecasts

Each but the first appends one line to OUT/results.jsonl with `ok` and what it
measured, and exits 1 where it is not ok. RUN is a trainer's folder in
OUT; its validation blocks are those forecast.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

MOST_SERIES = 300
"""The largest block forecast in a comparison, at full precision."""

BLOCKS = 12
"""The validation blocks forecast in a comparison."""

ROWS, CONTEXT, PATCHES = 8, 364, 3
"""A place's series, the steps of context and the output patches of the
block timed at the limit (`limit_step`): a training block's most."""

SCORED = ("base", "checkpoint", "validation", "validation-base")
"""What the scoring check runs (evaluate_offloaded.py's subcommands)."""

CLOSE = 1e-3
"""The largest difference allowed between two forecasts of one model with
its adapter merged or not, relative to the forecasts' largest value."""


def run_options(
    name: str, variant: str = "", size: str | None = None, biases: bool = True
) -> str:
    """Return the trainer options of the run `name` in the workflow's config.

    Those the trainer rule gives it (`flowlib.runs.trainer_options`), its
    LoRA settings among them, at another `size` where given and without
    the biases where not `biases`. `variant` is an overlay of the config
    (`workflow/variants`), whose runs keep their names there.

    Raises
    ------
    ValueError
        If the config has no such run.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from flowlib import runs, variants

    config = variants.apply(runs.load_config(), variant, [])
    found = runs.resolve(config, {"ROOT": "", "SIMS_FROM": ""})
    key = f"{variant}-{name}" if variant else name
    if key not in found:
        raise ValueError(f"{key} is not one of the runs {sorted(found)}")
    run = found[key]
    if size:
        run.ft["size"] = size
    if not biases:
        run.ft["series_bias"] = False
    return runs.trainer_options(run)


def speed(run: Path) -> dict[str, Any]:
    """Return a timed run's steps a minute, losses and memory."""
    log = (run / "run.log").read_text()
    bench = json.loads((run / "bench.json").read_text())
    steps: list[dict[str, str]] = []
    if (run / "memory.csv").exists():  # only on a GPU
        with (run / "memory.csv").open() as f:
            steps = list(csv.DictReader(f))
    held = [r for r in steps if r["recomputed"] == "False"]
    return {
        "ok": all(math.isfinite(x) for x in bench["losses"]),
        "steps_per_min": round(bench["steps_per_min"], 1),
        "series_per_s": round(bench["series_per_s"]),
        "steps": len(bench["losses"]),
        "mean_loss": sum(bench["losses"]) / len(bench["losses"]),
        "peak_gb": max((float(r["measured"]) for r in steps), default=0) / 1e9,
        "recomputed": len(steps) - len(held),
        "largest_held": max((int(r["series"]) for r in held), default=0),
        "out_of_memory": log.count("memory allocation failed"),
        "costliest_steps": re.findall(r"worst-block check: .*", log),
    }


def limit_step(
    options: str, series: int, device: str, steps: int = 4
) -> dict[str, Any]:
    """Return the memory and time of a training step at the block limit.

    One block of `series` series, places under one country with seven
    lags each, over the longest context, with every encoder block
    recomputed as the trainer recomputes one too large to hold. `options`
    are a run's (`run_options`), so it trains that run's LoRA and biases.
    The first step is not timed.
    """
    import time

    import torch
    from peft import get_peft_model

    from nowcastfoundation import series_bias
    from nowcastfoundation.backends import runtime
    from nowcastfoundation.finetune import adapter, stream

    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True)
    parser.add_argument("--series-bias", action="store_true")
    adapter.add_update_options(parser)
    args, _ = parser.parse_known_args(options.split())
    model = adapter.load_base(device, args.size)
    stream.attach_attention(model, args.series_bias)
    update = adapter.Update.of(args)
    config = adapter.lora_config(args.series_bias, update=update, model=model)
    model = get_peft_model(model, config).train()
    places = series // ROWS
    rows = series_bias.block_rows(
        range(places), (ROWS - 1) * places, [-1] + [0] * (places - 1)
    )
    n = rows.shape[1]
    context = torch.rand(n, CONTEXT, device=device) * 50
    future = torch.rand(n, 16 * PATCHES, device=device) * 50
    groups = torch.zeros(n, dtype=torch.long, device=device)
    precision = runtime.training_precision(device)
    cuda = device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    taken, losses = [], []
    for _ in range(steps):
        begin = time.perf_counter()
        with (
            stream.recompute_every_block(),
            series_bias.assigned(model, rows),
        ):
            with runtime.training_autocast(device, precision):
                loss = model(
                    context=context,
                    group_ids=groups,
                    num_output_patches=PATCHES,
                    future_target=future,
                ).loss
            loss.float().backward()
        losses.append(float(loss))
        model.zero_grad(set_to_none=True)
        taken.append(time.perf_counter() - begin)
    seconds = sum(taken[1:]) / len(taken[1:])
    return {
        "ok": all(math.isfinite(x) for x in losses),
        "series": n,
        "tokens": -(-CONTEXT // 16) + PATCHES,
        "precision": precision,
        "seconds_per_step": round(seconds, 3),
        "series_per_s": round(n / seconds),
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else 0,
        "card_gb": torch.cuda.get_device_properties(0).total_memory / 1e9
        if cuda
        else 0,
    }


def score(run: Path, n: int, device: str) -> dict[str, Any]:
    """Return whether checkpoint n and the base model score on `device`.

    By the scoring jobs' own command (evaluate_offloaded.py): the
    validation loss and forecasts of each. A command's failure is told
    by the last line it wrote.
    """
    import subprocess

    script = Path(__file__).with_name("evaluate_offloaded.py")
    failed = {}
    for what in SCORED:
        done = subprocess.run(
            [sys.executable, script, what, run / f"n{n}", "--device", device],
            capture_output=True,
            text=True,
        )
        if done.returncode:
            said = done.stderr.strip().splitlines()
            failed[what] = said[-1] if said else f"exit {done.returncode}"
    return {"ok": not failed, "scored": list(SCORED), "failed": failed}


def biases(adapter: Path) -> dict[str, Any]:
    """Return an adapter's bias values by kind of pair."""
    from safetensors import safe_open

    from nowcastfoundation import series_bias

    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        return {
            k.rsplit(".", 1)[-1]: f.get_tensor(k)
            for k in f.keys()  # noqa: SIM118
            if f".{series_bias.BIAS_MODULE}." in f".{k}"
        }


def moved(adapter: Path) -> dict[str, Any]:
    """Return whether every bias left zero and differs by layer (and head)."""
    found = biases(adapter)
    return {
        "ok": len(found) == 3
        and all(
            v.ndim in (1, 2)
            and min(v.shape) > 1
            and bool(v.isfinite().all())
            and bool((v != 0).all())
            and all(bool((v.amax(d) > v.amin(d)).all()) for d in range(v.ndim))
            for v in found.values()
        ),
        "shape": {k: list(v.shape) for k, v in found.items()},
        "values": {
            k: [[round(x, 5) for x in row] for row in v.tolist()]
            if v.ndim == 2
            else [round(x, 5) for x in v.tolist()]
            for k, v in found.items()
        },
    }


def forecasts(model: Any, run: Path, device: str) -> list[Any]:
    """Return a model's quantiles of the run's validation blocks."""
    import torch
    from chronos.chronos2.dataset import DatasetMode

    from nowcastfoundation import series_bias
    from nowcastfoundation.finetune import adapter, stream

    blocks = [
        b
        for b in stream.load_blocks(run / "held-out-blocks.pkl")
        if 20 <= len(b["context"]) <= MOST_SERIES
    ][:BLOCKS]
    data = stream.ByLength(
        blocks, 1, DatasetMode.VALIDATION, series_bias.needs_rows(model)
    )
    accepted = adapter.accepted_inputs()
    model.eval()
    out = []
    with torch.no_grad():
        for indices in data.indices():
            batch = data._build_batch(indices)
            got = stream.forward(model, batch, accepted, device)
            out.append(got.quantile_preds.float().cpu())
    if not out:
        raise ValueError(f"{run} has no validation block to forecast")
    return out


def apart(a: list[Any], b: list[Any]) -> float:
    """Return the largest relative difference between two forecasts."""
    import torch

    return max(
        float((x - y).abs().max() / torch.clamp(x.abs().max(), min=1e-9))
        for x, y in zip(a, b, strict=True)
    )


def _base(device: str, size: str) -> Any:
    from nowcastfoundation import group_attention
    from nowcastfoundation.finetune import adapter

    model = adapter.load_base(device, size)
    group_attention.install(model)
    return model


def as_saved(model: Any, saved: Path) -> Any:
    """Return `model` with a fresh adapter of the layout `saved` holds.

    Its LoRA config and biases, whatever the trainer's defaults.
    """
    from peft import PeftConfig, get_peft_model

    from nowcastfoundation import series_bias

    series_bias.attach_for(model, saved)
    config = PeftConfig.from_pretrained(str(saved))
    config.inference_mode = False
    return get_peft_model(model, config)


def lora(saved: Path) -> dict[str, Any]:
    """Return an adapter's LoRA rank and alpha and the layers it trains.

    `moved` is whether every layer's update left zero, where it starts
    (its B).
    """
    from safetensors import safe_open

    config = json.loads((saved / "adapter_config.json").read_text())
    with safe_open(str(saved / "adapter_model.safetensors"), "pt") as f:
        names = list(f.keys())
        ends = [f.get_tensor(k) for k in names if ".lora_B" in k]
    layers = {
        ".".join(k.split(".lora_A")[0].split(".")[-2:])
        for k in names
        if ".lora_A" in k
    }
    return {
        "rank": config["r"],
        "alpha": config["lora_alpha"],
        "layers": sorted(layers),
        "moved": all(bool((b != 0).any()) for b in ends) and bool(ends),
    }


def reload(run: Path, n: int, device: str) -> dict[str, Any]:
    """Compare checkpoint `n` with the trainer's state saved with it."""
    from nowcastfoundation import series_bias
    from nowcastfoundation.finetune import stream

    saved = run / f"n{n}" / "finetuned-ckpt"
    loaded = series_bias.load_adapter(_base(device, "tiny"), saved)
    got = forecasts(loaded, run, device)
    model = as_saved(_base(device, "tiny"), saved)
    optimiser = stream.make_optimiser(model, 1e-5, 1e-3)
    state = stream.load_state(run / "state", model, optimiser)
    want = forecasts(model, run, device)
    start = forecasts(_base(device, "tiny"), run, device)
    found = moved(saved)
    gap, change = apart(want, got), apart(start, got)
    adapters = lora(saved)
    return {
        **found,
        "ok": found["ok"]
        and adapters["moved"]
        and gap < CLOSE
        and change > gap,
        "lora": adapters,
        "state_step": None if state is None else state.get("step"),
        "checkpoint_from_state": gap,
        "checkpoint_from_base_model": change,
    }


def resumed(run: Path, first: int, second: int) -> dict[str, Any]:
    """Check a resumed run went on from its state to checkpoint `second`."""
    log = (run / "run.log").read_text()
    at = re.search(r"resumed at step (\d+)", log)
    settings = [
        json.loads((run / f"n{n}" / "settings.json").read_text())
        for n in (first, second)
    ]
    steps = [s["steps"] for s in settings]
    before, after = (
        biases(run / f"n{n}" / "finetuned-ckpt") for n in (first, second)
    )
    found = moved(run / f"n{second}" / "finetuned-ckpt")
    change = {k: float((after[k] - before[k]).abs().max()) for k in before}
    went_on = at is not None and int(at[1]) == steps[0] < steps[1]
    return {
        **found,
        "ok": found["ok"] and went_on and all(change.values()),
        "resumed_at": int(at[1]) if at else None,
        "steps": steps,
        "largest_change": change,
    }


def adapter_forecasts(run: Path, path: Path, device: str) -> dict[str, Any]:
    """Compare a saved adapter's forecasts with the group mask built whole.

    The reference adds each layer's saved bias to one mask of every head,
    in place of `group_attention`'s own.
    """
    import torch

    from nowcastfoundation import group_attention, series_bias
    from nowcastfoundation.backends import chronos3

    def whole(
        group: Any,
        attention_mask: Any,
        dtype: Any,
        pairs: Any = None,
        bias: Any = None,
    ) -> Any:
        observed = (attention_mask != 0).T[:, None, None, :]
        value = torch.zeros((), dtype=dtype, device=attention_mask.device)
        for i, pair in enumerate((pairs or {}).values()):
            value = value + bias[i].to(dtype) * pair.to(dtype)
        keep = observed & group[None, None]
        return torch.where(keep, value, torch.finfo(dtype).min).contiguous()

    size = str(chronos3.adapter_settings(path).get("size", chronos3.SIZE))
    model = series_bias.load_adapter(_base(device, size), path)
    got = forecasts(model, run, device)
    ours = group_attention.group_mask
    group_attention.group_mask = whole
    try:
        want = forecasts(model, run, device)
    finally:
        group_attention.group_mask = ours
    shape = series_bias.adapter_shape(path)
    same = all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    return {
        "ok": same and shape is not None and len(shape) == 1,
        "size": size,
        "shape": shape,
        "same_forecasts": same,
        "blocks": len(got),
    }


def main(argv: list[str] | None = None) -> int:
    """Run one check and record it."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["options"]:
        ask = argparse.ArgumentParser(description="A run's trainer options.")
        ask.add_argument("name")
        ask.add_argument("variant", nargs="?", default="")
        ask.add_argument("--size")
        ask.add_argument("--no-biases", action="store_true")
        given = ask.parse_args(argv[1:])
        print(
            run_options(
                given.name, given.variant, given.size, not given.no_biases
            )
        )
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "check",
        choices=["speed", "limit", "reload", "resumed", "score", "adapter"],
    )
    parser.add_argument("run")
    parser.add_argument("rest", nargs="*")
    args = parser.parse_args(argv)
    run = args.out / args.run
    try:
        if args.check == "speed":
            got = speed(run)
        elif args.check == "limit":
            options = (run / "options.txt").read_text()
            got = limit_step(options, int(args.rest[0]), args.device)
        elif args.check == "reload":
            got = reload(run, int(args.rest[0]), args.device)
        elif args.check == "resumed":
            got = resumed(run, *(int(n) for n in args.rest))
        elif args.check == "score":
            got = score(run, int(args.rest[0]), args.device)
        else:
            got = adapter_forecasts(run, Path(args.rest[0]), args.device)
    except Exception as error:  # each check's failure is its result
        got = {"ok": False, "error": repr(error)}
    line = json.dumps({"check": args.check, "run": args.run, **got})
    with (args.out / "results.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line)
    return 0 if got["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
