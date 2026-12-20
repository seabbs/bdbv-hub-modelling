"""Fit the nowcasts a synthetic validation run reads, on the CPU.

The models forecasting on baselinenowcast's nowcast fit it with no
Chronos-3 weights (`FoundationModel.prime_nowcast`), so the workflow's
`validation_synthetic_nowcasts_shard` fits them here, on CPUs, into the
nowcast cache (`BASELINENOWCAST_CACHE`) before the forecast run on a GPU
(`run_synthetic.py`) only reads them. It takes `run_synthetic.py`'s
arguments, OUT aside, and primes the tasks that run forecasts: the same
outbreaks, shard, aggregations and origins. It forecasts nothing and
writes no table.

    PYTHONPATH=. python scripts/prime_synthetic.py SIM_DIR --seeds S...
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
from nowcastfoundation.forecaster import FoundationModel
from nowcastutils.base import ForecastModel, ModelUnavailableError

from paperdata.synthetic_runner import (
    AGGREGATIONS,
    DEFAULT_AGGREGATION,
    DRAW,
    FURTHER_MODELS,
    MODELS,
    ORIGINS,
    aggregation_model,
    first_draws,
    further_outbreaks,
    hub_codes,
    model_task,
    models_by_name,
    outbreak_tasks,
    simulation_files,
)

log = logging.getLogger(__name__)


def prime(
    counts: pd.DataFrame,
    model: ForecastModel,
    n_origins: int,
    n_samples: int,
    seed: int,
    aggregation: str,
) -> int:
    """Fit one outbreak's nowcasts of `model` under `aggregation`.

    The tasks `evaluate` forecasts (`outbreak_tasks`), as the model takes
    them (`aggregation_model`, `model_task`). A task the model cannot
    take is skipped, as `evaluate` skips it; the cache keeps it as one
    (`nowcastfoundation.forecaster.cached_nowcast`). Returns the tasks
    fitted.
    """
    mine = aggregation_model(model, aggregation)
    if not isinstance(mine, FoundationModel) or not mine.baselinenowcast:
        return 0
    outbreak = str(counts["outbreak"].iloc[0])
    tasks = outbreak_tasks(
        counts, outbreak, n_origins, n_samples, seed, aggregation
    )
    done = 0
    for task in tasks:
        try:
            mine.prime_nowcast(model_task(mine, task))
        except ModelUnavailableError as err:
            log.warning("%s skipped %s: %s", mine.name, task.vintage, err)
            continue
        done += 1
    return done


def main() -> None:
    """Fit the nowcasts of each outbreak of the shard, by model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--outbreaks", type=int, default=None)
    parser.add_argument("--origins", type=int, default=ORIGINS)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--draw", type=int, default=DRAW)
    parser.add_argument(
        "--aggregations",
        nargs="*",
        choices=list(AGGREGATIONS),
        default=list(AGGREGATIONS),
    )
    parser.add_argument("--aggregation-outbreaks", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error(f"--shard must be in 0..{args.shards - 1}.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    count_files, _settings = simulation_files(args.sim_dir, args.seeds)
    counts = first_draws(
        hub_codes(pd.concat([pd.read_csv(p) for p in count_files])),
        args.draw,
    )
    # The outbreaks and aggregations `run_synthetic.py` forecasts.
    ids = sorted(counts["outbreak"].unique())[: args.outbreaks]
    spread = set(further_outbreaks(ids, args.aggregation_outbreaks))
    ids = ids[args.shard :: args.shards]
    models, skipped = models_by_name(args.models)
    if skipped:
        raise SystemExit(f"Models not registered: {', '.join(skipped)}.")
    further = [a for a in args.aggregations if a != DEFAULT_AGGREGATION]
    for outbreak in ids:
        rows = counts.loc[counts["outbreak"] == outbreak]
        mine = [DEFAULT_AGGREGATION]
        if outbreak in spread:
            mine += further
        for aggregation in mine:
            for model in models:
                if (
                    aggregation != DEFAULT_AGGREGATION
                    and model.name not in FURTHER_MODELS
                ):
                    continue
                t0 = time.perf_counter()
                n = prime(
                    rows,
                    model,
                    args.origins,
                    args.samples,
                    args.seed,
                    aggregation,
                )
                logging.info(
                    "%s %s %s: %d nowcasts in %.1f s",
                    outbreak,
                    model.name,
                    aggregation,
                    n,
                    time.perf_counter() - t0,
                )


if __name__ == "__main__":
    main()
