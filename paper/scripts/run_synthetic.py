"""Run the models on a set of simulated outbreaks for the synthetic study.

The workflow's `synthetic_forecasts_<mode>` rule runs it from `paper/` on
the run's seeds (`workflow/config.yaml`):

    PYTHONPATH=. python scripts/run_synthetic.py SIM_DIR OUT --seeds S...

SIM_DIR holds the simulator's `counts-<seed>.csv.gz` and
`settings-<seed>.csv`; only `--seeds` are read. OUT is the long sample
table (`schema.md`); beside it go the observations as of each release,
each series' grid cell and 98% delay, and each model's seconds per
outbreak, named as `paperdata.synthetic.outputs` reads them. Every
outbreak is forecast under the default aggregation by every model, and
the first `--aggregation-outbreaks` under each further one of
`--aggregations` by the main text's models (`FURTHER_MODELS`), at the
same origins, so the scores break down by aggregation at a fraction of
the cost. A model that
is not registered stops the run, and so does a fine-tuned checkpoint that
cannot be fetched, so give the run a token, `GH_TOKEN=$(gh auth token)`.

With `--workers N` the run's outbreaks are split over N processes, each
a shard of the run's shard, then gathered: what one process writes. On a
GPU of its own each pass is small, so one process leaves the card idle
while it prepares the next, and N keep it fed: they ask one model server,
which holds the model on the card, for their passes
(`nowcastfoundation.backends.served`).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from paperdata.synthetic import gather, write
from paperdata.synthetic_runner import (
    AGGREGATIONS,
    COLUMNS,
    DEFAULT_AGGREGATION,
    DRAW,
    FURTHER_MODELS,
    MODELS,
    OBSERVATION_COLUMNS,
    ORIGINS,
    evaluate,
    factor_table,
    first_draws,
    further_outbreaks,
    hub_codes,
    models_by_name,
    observation_table,
    simulation_files,
)


def _cpu(threads: int) -> None:
    """Run Chronos-3 on the CPU, with `threads` threads."""
    import torch

    def no_mps() -> bool:
        return False

    # torch._dynamo reads the original through `__wrapped__`.
    no_mps.__wrapped__ = torch.backends.mps.is_available  # type: ignore[attr-defined]
    torch.backends.mps.is_available = no_mps
    torch.set_num_threads(threads)


def _worker_argv(args: argparse.Namespace, k: int, out: Path) -> list[str]:
    """Return worker `k`'s command: shard `k` of the run's shard's outbreaks.

    The run's shard `s` of `S` is every `S`th outbreak from the `s`th; its
    worker `k` of `N` takes every `N`th of those from the `k`th, shard
    `s + S * k` of `S * N`, on its share of the threads.
    """
    n = args.workers
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        str(args.sim_dir),
        str(out),
        "--seeds",
        *map(str, args.seeds),
        "--models",
        *args.models,
        *(["--outbreaks", str(args.outbreaks)] if args.outbreaks else []),
        "--origins",
        str(args.origins),
        "--samples",
        str(args.samples),
        "--seed",
        str(args.seed),
        "--draw",
        str(args.draw),
        "--device",
        args.device,
        "--threads",
        str(max(1, args.threads // n)),
        "--aggregations",
        *args.aggregations,
        "--aggregation-outbreaks",
        str(args.aggregation_outbreaks),
        "--shard",
        str(args.shard + args.shards * k),
        "--shards",
        str(args.shards * n),
    ]


def _over_workers(args: argparse.Namespace) -> None:
    """Forecast the shard over `--workers` processes and gather them.

    Each worker writes its outbreaks beside `args.out`, in a folder the
    gather then removes. A failed worker stops the others and the run. On
    a GPU the workers ask one model server, which holds the model on the
    card, for their passes (`nowcastfoundation.backends.served`).
    """
    from nowcastfoundation.backends import served

    folder = args.out.parent / f".{args.out.name}.workers"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    parts = [folder / f"{k}.csv.gz" for k in range(args.workers)]
    serving = served.wanted(args.workers)
    with served.serve() if serving else contextlib.nullcontext():
        # The workers import `paperdata` as this process does.
        env = dict(os.environ)
        paper = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(
            p for p in (paper, env.get("PYTHONPATH")) if p
        )
        procs = [
            subprocess.Popen(_worker_argv(args, k, part), env=env)
            for k, part in enumerate(parts)
        ]
        while True:
            codes = [p.poll() for p in procs]
            failed = next((k for k, code in enumerate(codes) if code), None)
            if failed is not None or None not in codes:
                break
            time.sleep(1)
        if failed is not None:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
                p.wait()
    if failed is not None:
        shutil.rmtree(folder, ignore_errors=True)
        raise SystemExit(
            f"Worker {failed} of {len(procs)} failed ({codes[failed]})."
        )
    gather(parts, args.out)
    shutil.rmtree(folder)


def main() -> None:
    """Forecast each held-out outbreak with each model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--outbreaks", type=int, default=None)
    parser.add_argument("--origins", type=int, default=ORIGINS)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--draw", type=int, default=DRAW)
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--aggregations",
        nargs="*",
        choices=list(AGGREGATIONS),
        default=list(AGGREGATIONS),
    )
    parser.add_argument("--aggregation-outbreaks", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error(f"--shard must be in 0..{args.shards - 1}.")
    if args.workers < 1:
        parser.error("--workers must be 1 or more.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.workers > 1:
        _over_workers(args)
        return
    if args.device == "cpu":
        _cpu(args.threads)

    count_files, settings_files = simulation_files(args.sim_dir, args.seeds)
    counts = first_draws(
        hub_codes(pd.concat([pd.read_csv(p) for p in count_files])),
        args.draw,
    )
    ids = sorted(counts["outbreak"].unique())[: args.outbreaks]
    # The further aggregations' outbreaks are chosen from every outbreak,
    # so a shard forecasts under them what the whole run does.
    spread = set(further_outbreaks(ids, args.aggregation_outbreaks))
    ids = ids[args.shard :: args.shards]
    models, skipped = models_by_name(args.models)
    if skipped:
        raise SystemExit(f"Models not registered: {', '.join(skipped)}.")

    settings = pd.concat([pd.read_csv(p) for p in settings_files])
    tables, timings, observed, factors = [], [], [], []
    further = [a for a in args.aggregations if a != DEFAULT_AGGREGATION]
    for outbreak in ids:
        rows = counts.loc[counts["outbreak"] == outbreak]
        mine = [DEFAULT_AGGREGATION]
        if outbreak in spread:
            mine += further
        observed.append(observation_table(rows, outbreak, args.origins, mine))
        factors.append(factor_table(rows, settings))
        for aggregation in mine:
            for model in models:
                if (
                    aggregation != DEFAULT_AGGREGATION
                    and model.name not in FURTHER_MODELS
                ):
                    continue
                t0 = time.perf_counter()
                table = evaluate(
                    rows,
                    [model],
                    args.origins,
                    args.samples,
                    args.seed,
                    aggregation,
                )
                seconds = time.perf_counter() - t0
                n = table["origin_date"].nunique()
                logging.info(
                    "%s %s %s: %d origins in %.1f s",
                    outbreak,
                    model.name,
                    aggregation,
                    n,
                    seconds,
                )
                tables.append(table)
                timings.append(
                    {
                        "outbreak": outbreak,
                        "model": model.name,
                        "aggregation": aggregation,
                        "n_places": rows["location"].nunique(),
                        "origins": n,
                        "seconds": seconds,
                    }
                )
    write(
        args.out,
        tables,
        observed,
        factors,
        pd.DataFrame(timings),
        columns=(COLUMNS, OBSERVATION_COLUMNS),
    )


if __name__ == "__main__":
    main()
