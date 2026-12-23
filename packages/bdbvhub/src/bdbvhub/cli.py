# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Command line interface: `bdbvhub <command>`.

Commands:

- `data`: download the hub data and write the tidy tables.
- `backtest`: run the development backtest, or with `--lopo` the
  leave-one-province-out check.
- `nowcast`: forecast from a real vintage, write the hub file and check it.
  With `--config` (and `--fit`), forecast from a fit configuration.
  With `--stored`, write the fit store's forecast as it is.
- `zone-backtest`: score the random walks' stored zone runs.
- `digest`: hash what a backtest reads, to key its cached outputs.
- `concat-results`: stack the results files of runs made apart.
- `score`: score the forecasts of `--forecast-only` runs together.
- `fit`: fit a configuration and write the fit directory and its
  `diagnostics.json`, for the submission CI.
- `fit-store`: list the fitted models' fits the store lacks, make one,
  load the stored fits into the results (`bdbvhub.store.store`), or archive
  every candidate's forecasts for a round (`bdbvhub.store.archive`).
- `plot-submission`: plot a submitted hub file.
- `plot-rt-submission`: plot the `wk R_t` rows of a submitted hub file.
- `plot-ppc`: plot a fit's posterior predictive checks (`ppc.json`).
- `coherence`: compare the national data with the sum of the provinces.
- `rt-check`: write the Rt sense-check page of a renewal fit directory
  (`bdbvhub.reporting.rtcheck`).
- `validate`: run the hub's checks on files (`submission.validate`).
- `metadata`: write and check a model's metadata YAML.
- `finetuned-checkpoint`: print the settings hash of the fine-tuned
  checkpoint the `_ft` models load, resolved once for a run's jobs.
- `compare-hub`: score our forecasts against the hub's submitted ones.
- `report`: make the docs figures and tables.

`--version` prints the package version.
Paths to the tidy data default to `$BDBV_DATA_DIR` or `data/`, so the
submission CI can point every command at the data it pinned.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

# Registers `foundation_finetuned_real` where its checkpoint is set.
import nowcastfoundation.realdata_finetuned  # noqa: F401
from bdbvhub.store import archive as store_archive
from bdbvhub.store import store
from bdbvhub.store.store import stored_delays
from bdbvhub.submission.fitting import (
    COPULA_FILE,
    STORED_FORECASTS,
    get_config,
    run_fit,
    run_forecast,
    stored_forecast,
)
from bdbvhub.submission.hub import (
    ROUND_NAME,
    SUBMISSION_CONFIG,
    model_abbr_for,
    model_id,
    own_national,
    render_model_metadata,
    rt_end_dates,
    rt_table,
    to_hub_table,
    with_earlier_rt,
    write_model_metadata,
    write_submission,
    zones_need_not_sum,
)
from bdbvhub.submission.metadata import MODEL_METADATA
from bdbvhub.submission.validate import (
    Check,
    Hub,
    validate_metadata,
    validate_submission,
)
from bdbvhub.submission.validate import main as validate_main
from nowcastbaselines.zones import zones_for_model
from nowcastbdbv import backtest as bdbv_bt
from nowcastbdbv.data import tidy
from nowcastbdbv.data.tidy import (
    build_tidy_data,
    coherence_summary,
    fetch_hub_data,
    load_daily,
    load_daily_zones,
    load_delays,
    load_health_zones,
    load_target,
)
from nowcastbdbv.data.zones import (
    ZoneData,
    hub_places,
    hub_zones,
    load_zone_data,
)
from nowcasteval import backtest as bt
from nowcasteval.nowcast import (
    ReleaseBacktest,
    ReleaseForecasts,
    forecast_releases,
    release_backtest,
    resolve_truth_delay,
    score_releases,
)
from nowcastrenewal.forecaster import DELAY_SUMMARY_FILE
from nowcastrenewal.zones import ZONES_FILE
from nowcastutils.base import (
    NATIONAL,
    ForecastModel,
    ForecastTask,
    check_samples,
    get_model,
    list_models,
)
from nowcastutils.chunks import CHUNK_HELP, chunk
from nowcastutils.dates import as_date
from nowcastutils.devices import host_devices
from nowcastutils.files import write_csv
from nowcastutils.forecast import Forecast
from nowcastutils.hierarchy import is_zone

__all__ = ["build_parser", "chunk", "host_devices", "main", "paper_backtest"]

log = logging.getLogger(__name__)

_ABBR_HELP = (
    "Hub model abbreviation. Defaults to `randomwalk` for random walk and "
    "otherwise to the submission abbreviation in "
    "packages/bdbvhub/config/hub.toml."
)


_CHUNK_HELP = CHUNK_HELP


def _abbr(args: argparse.Namespace) -> str:
    if args.abbr:
        return str(args.abbr)
    if args.model == "randomwalk":
        return "randomwalk"
    return model_abbr_for(args.model, args.hub_toml)


def _abbr_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--abbr", default=None, help=_ABBR_HELP)
    p.add_argument("--hub-toml", default=str(SUBMISSION_CONFIG))


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(prog="bdbvhub")
    parser.add_argument(
        "--version", action="store_true", help="Print the version and exit."
    )
    sub = parser.add_subparsers(dest="command")
    data_dir = str(_data_root())

    data = sub.add_parser("data", help="Download and tidy the hub data.")
    data.add_argument(
        "--raw", default=os.environ.get("BDBV_RAW_DIR", f"{data_dir}/raw")
    )
    data.add_argument("--out", default=data_dir)
    data.add_argument("--ref", default="main")

    back = sub.add_parser("backtest", help="Run the backtest.")
    back.add_argument(
        "--config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    back.add_argument(
        "--samples",
        type=int,
        help="draws per forecast scored, in place of the config's "
        "[samples] backtest",
    )
    back.add_argument("--data", default=data_dir)
    back.add_argument("--models", nargs="*", default=None)
    back.add_argument("--results", default="results")
    _add_store_arg(back)
    back.add_argument(
        "--output",
        default="results",
        help="Where the forecasts go. The fitted models' rows there come "
        "from the fit store (`fit-store load`) and are kept.",
    )
    back.add_argument(
        "--forecast-only",
        action="store_true",
        help="Forecast without scoring, writing the forecasts to --parts, "
        "so each model can run apart; `score` scores them together.",
    )
    back.add_argument(
        "--parts",
        default="output/parts",
        help="Where --forecast-only writes the forecasts.",
    )
    back.add_argument(
        "--lopo",
        action="store_true",
        help="Run the leave-one-province-out check instead.",
    )
    back.add_argument(
        "--before",
        default=None,
        help="A hub round's reference date (YYYY-MM-DD): forecast only the "
        "releases of earlier rounds. Not with --forecast-only or --lopo.",
    )

    now = sub.add_parser("nowcast", help="Forecast and write a hub file.")
    now.add_argument(
        "--model",
        default="randomwalk",
        help="Model name. Without --config, the registered model to run.",
    )
    _abbr_args(now)
    _task_args(now, data_dir)
    now.add_argument(
        "--config",
        default=None,
        help="Fit configuration to forecast from, such as `main`.",
    )
    now.add_argument(
        "--fit", default=None, help="Fit directory written by `fit`."
    )
    now.add_argument("--out", default="output/submission")
    now.add_argument(
        "--stored",
        default=None,
        help="A stored forecast's directory (`fit-store unpack`), written "
        "as it is: no model is run. Its checkpoint and copula go in "
        "checkpoint.json and copula-source.json.",
    )
    now.add_argument(
        "--copula",
        default=None,
        help="A copula fit of the fine-tuned model, as `chronos-copula` "
        "writes it, drawn by in place of fitting it from "
        "the earlier releases, whatever round it is of; with none there, "
        "the draws are independent. Which it was goes in "
        "copula-source.json.",
    )
    now.add_argument(
        "--tasks",
        default=None,
        help="The hub's tasks.json, for the weeks of the wk R_t target "
        "(default: <data>/hub-config/tasks.json).",
    )
    now.add_argument(
        "--forecast-date",
        default=None,
        help="The file's forecast_date. Defaults to today (UTC), the day a "
        "submission's PR is opened.",
    )

    cop = sub.add_parser(
        "chronos-copula",
        help="Fit the fine-tuned model's copula for a round from its "
        "forecasts at the earlier releases, drawing nothing, and write it "
        "for `nowcast --copula`.",
    )
    cop.add_argument("--model", default="foundation")
    _task_args(cop, data_dir)
    cop.add_argument("--out", default="output/chronos-copula")

    zb = sub.add_parser(
        "zone-backtest",
        help="Score the random walks' zone runs, as the fit store holds "
        "them, on later releases.",
    )
    zb.add_argument("--data", default=data_dir)
    zb.add_argument(
        "--models",
        nargs="*",
        default=["randomwalk", "randomwalknowcast"],
    )
    zb.add_argument(
        "--chunk", default=None, help=_CHUNK_HELP.format(what="origins")
    )
    zb.add_argument(
        "--store",
        default="output/fit-store",
        help="The fit store checkout that `fit-store load` read.",
    )
    zb.add_argument(
        "--results",
        default="results",
        help="Where `fit-store load` wrote its status file, which names "
        "the fits whose zone runs are scored.",
    )
    zb.add_argument("--out", default="results/zone-scores.csv")
    zb.add_argument("--energy-out", default="results/zone-energy.csv")
    zb.add_argument("--quantiles-out", default="results/zone-quantiles.csv")
    zb.add_argument("--draws-out", default="results/zone-draws.csv.gz")
    zb.add_argument(
        "--backtest-config",
        default="packages/nowcastbdbv/config/backtest.toml",
        help="Gives `[forecast]` min_horizon and max_horizon, the weeks "
        "scored.",
    )

    pst = sub.add_parser(
        "pairing-sensitivity",
        help="Score the walk models (--models) with no pairing and "
        "with their provinces paired by the rolling rho_p, from one "
        "forecast each, on the BDBV release backtest "
        "(`bdbvhub.pairing`); the German study is `nowcastgermany "
        "pairing-sensitivity`.",
    )
    pst.add_argument("--study", choices=["bdbv"], default="bdbv")
    pst.add_argument("--data", default=None, help="The data directory.")
    pst.add_argument(
        "--config",
        default=None,
        help="packages/nowcastbdbv/config/backtest.toml.",
    )
    pst.add_argument(
        "--chunk", default=None, help=_CHUNK_HELP.format(what="origins")
    )
    pst.add_argument("--out", default="results/pairing")
    pst.add_argument(
        "--models",
        nargs="+",
        choices=["randomwalk", "randomwalknowcast"],
        default=["randomwalk", "randomwalknowcast"],
        help="The walk models compared (`nowcastbaselines.pairing.MODELS`).",
    )
    pst.add_argument(
        "--candidates",
        action="store_true",
        help="Score every copula.CANDIDATES setting instead, and print "
        "them best first (`bdbvhub.pairing.bdbv_candidates`).",
    )

    dig = sub.add_parser(
        "digest",
        help="Print a hash of what a backtest reads, to key its outputs.",
    )
    dig.add_argument("--root", default=".")
    dig.add_argument(
        "--with",
        dest="extra",
        nargs="*",
        default=[],
        help="Further files or directories the run reads.",
    )
    dig.add_argument("--text", default="", help="Such as the commands run.")
    dig.add_argument(
        "--model",
        default=None,
        help="Hash only this model's code (its import closure) with the "
        "data, for a --forecast-only run of it.",
    )

    sc = sub.add_parser(
        "score",
        help="Score the forecasts written by --forecast-only runs, every "
        "model together, and write the results as one run would.",
    )
    sc.add_argument(
        "--config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    sc.add_argument("--data", default=data_dir)
    sc.add_argument("--results", default="results")
    _add_store_arg(sc)
    sc.add_argument("--output", default="results")
    sc.add_argument(
        "parts",
        nargs="+",
        help="The runs' --parts directories, in the order one run takes "
        "the models.",
    )

    cat = sub.add_parser(
        "concat-results",
        help="Stack the results files of runs made apart, in the order given.",
    )
    cat.add_argument("--out", default="results")
    cat.add_argument(
        "--dedupe",
        nargs="*",
        default=[],
        help="Files every part writes in full, such as a truth table: "
        "one copy of each row is kept.",
    )
    cat.add_argument("parts", nargs="+", help="Each run's results directory.")

    fit = sub.add_parser(
        "fit", help="Fit a configuration and write its diagnostics."
    )
    fit.add_argument("--model", default="randomwalk")
    fit.add_argument("--config", required=True)
    _task_args(fit, data_dir)
    fit.add_argument(
        "--sampler-json",
        default="{}",
        help="Sampler settings as JSON (a candidate's `sampler` table).",
    )
    fit.add_argument("--out", required=True, help="Fit directory.")

    fst = sub.add_parser(
        "fit-store", help="Plan, make or load the fitted models' stored fits."
    )
    fst.add_argument(
        "action",
        choices=[
            "plan",
            "fit",
            "shard",
            "gather",
            "load",
            "unpack",
            "archive",
            "round-size",
        ],
    )
    fst.add_argument("--store", default="output/fit-store")
    fst.add_argument("--data", default=data_dir)
    fst.add_argument(
        "--config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    fst.add_argument("--policy", default="packages/bdbvsubmission/policy.toml")
    fst.add_argument(
        "--model",
        help="With `fit`, `shard`, `gather` or `unpack`: the model to fit "
        "or read.",
    )
    fst.add_argument(
        "--origin",
        help="With `fit`, `shard`, `gather`, `unpack`, `archive` or "
        "`round-size`: the real origin.",
    )
    fst.add_argument(
        "--reference-date",
        default=None,
        help="With `archive`: the round, as `nowcast --reference-date`.",
    )
    fst.add_argument(
        "--out",
        default=None,
        help="With `plan`: write the missing fits as a matrix JSON here. "
        "With `unpack`: the fit directory to write. "
        "With `archive`: the hub tables file to write.",
    )
    fst.add_argument(
        "--origins",
        nargs="*",
        default=None,
        help="With `plan` or `load`: only these origins (default: all).",
    )
    fst.add_argument("--results", default="results")
    fst.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="With `plan` or `load`: only these models (default: all "
        "fitted). With `archive`: default every candidate's model.",
    )
    fst.add_argument(
        "--retry-failed",
        action="store_true",
        help="With `plan`: plan the fits stored as failed again.",
    )
    fst.add_argument(
        "--usable",
        action="store_true",
        help="With `plan`: a pair with an older stored fit that `unpack` "
        "can use is not lacking.",
    )
    fst.add_argument(
        "--current-only",
        action="store_true",
        help="With `load`: load only the current code's fits; a pair not "
        "yet fitted for it loads none and is listed as pending. With "
        "`unpack`: only the current key's fit, never an older one.",
    )
    fst.add_argument(
        "--keys",
        default=None,
        help="With `plan`: write every current key here, for pruning.",
    )
    fst.add_argument(
        "--shard",
        type=int,
        default=None,
        help="With `shard`: the shard of the zones to fit, from 0.",
    )
    fst.add_argument(
        "--shards",
        type=int,
        default=None,
        help="With `shard` or `gather`: how many shards the zones are split "
        "into (bdbvhub.store.shards).",
    )
    fst.add_argument(
        "--parts",
        default="parts",
        help="With `shard` or `gather`: the directory of the shards' runs.",
    )

    plot = sub.add_parser("plot-submission", help="Plot a submitted hub file.")
    plot.add_argument("--submission", required=True)
    plot.add_argument("--vintage", default="latest")
    plot.add_argument("--data", default=data_dir)
    plot.add_argument("--out", required=True)

    prt = sub.add_parser(
        "plot-rt-submission",
        help="Plot the wk R_t rows of a submitted hub file.",
    )
    prt.add_argument("--submission", required=True)
    prt.add_argument(
        "--names",
        default=None,
        help="A CSV with `location` and `location_name`, for the titles.",
    )
    prt.add_argument("--out", required=True)

    ppc = sub.add_parser(
        "plot-ppc", help="Plot a fit's posterior predictive checks."
    )
    ppc.add_argument("--ppc", required=True, help="A ppc.json file.")
    ppc.add_argument("--out", required=True)
    ppc.add_argument("--stream", default="total")

    tsn = sub.add_parser(
        "truth-sensitivity",
        help="How the truth-final constants move what is scored "
        "(nowcasteval.nowcast.truth_sensitivity), as a Markdown table.",
    )
    tsn.add_argument("--data", default=data_dir)
    tsn.add_argument(
        "--config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    tsn.add_argument(
        "--out", default=None, help="Markdown file; stdout if not given."
    )

    rtc = sub.add_parser(
        "rt-check",
        help="Write the Rt sense-check page of a renewal fit directory: "
        "Rt by country, province and zone over their cases.",
    )
    rtc.add_argument("--fit", required=True, help="A fit directory.")
    rtc.add_argument("--data", default=data_dir)
    rtc.add_argument("--out", required=True, help="The HTML page to write.")

    coh = sub.add_parser(
        "coherence",
        help="Compare the national data with the sum of the provinces, and "
        "each province and the country with the sum of their zones.",
    )
    coh.add_argument("--vintage", default="latest")
    coh.add_argument("--data", default=data_dir)
    coh.add_argument("--out", default=None)

    sub.add_parser(
        "validate",
        help="Check hub files against the hub's rules (see `validate --help`).",
        add_help=False,
    )

    meta = sub.add_parser("metadata", help="Write model metadata YAML.")
    meta.add_argument(
        "--model", default="randomwalk", choices=sorted(MODEL_METADATA)
    )
    _abbr_args(meta)
    meta.add_argument("--out", default="packages/bdbvsubmission/model-metadata")
    meta.add_argument(
        "--data", default=data_dir, help="Data directory with hub-config/."
    )

    bvd = sub.add_parser(
        "bvd",
        help="Cache the BVDOutbreakSize releases each vintage may use.",
    )
    bvd.add_argument("--data", default=data_dir)
    bvd.add_argument(
        "--backtest-config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    bvd.add_argument(
        "--vintages",
        nargs="*",
        default=None,
        help="Defaults to every real backtest vintage.",
    )

    ftc = sub.add_parser(
        "finetuned-checkpoint",
        help="Print the fine-tuned checkpoint's settings hash, for "
        "BDBV_CHRONOS_FT. With --round, print that hub round's release "
        "foundation-hub-submission-<date> instead, failing if it is "
        "missing.",
    )
    ftc.add_argument(
        "--round",
        default="",
        help="A hub round's reference date (YYYY-MM-DD).",
    )
    hid = sub.add_parser(
        "hub-id", help="Print the hub model id that submissions use."
    )
    hid.add_argument("--hub-toml", default=str(SUBMISSION_CONFIG))
    hid.add_argument(
        "--model",
        default="",
        help="A model with its own hub id (`[models]` in "
        "packages/bdbvhub/config/hub.toml).",
    )

    cmp = sub.add_parser(
        "compare-hub", help="Compare our forecasts with hub submissions."
    )
    cmp.add_argument(
        "--config", default="packages/bdbvhub/config/hub-comparison.toml"
    )
    cmp.add_argument(
        "--backtest-config", default="packages/nowcastbdbv/config/backtest.toml"
    )
    cmp.add_argument("--data", default=data_dir)
    cmp.add_argument(
        "--hub-dir",
        default=f"{data_dir}/hub-submissions",
        help="Hub metadata and openly licensed forecasts.",
    )
    cmp.add_argument(
        "--cache-dir",
        default=f"{data_dir}/raw/hub-submissions",
        help="Uncommitted hub files, for other licences.",
    )
    cmp.add_argument("--out", default="results/hub-comparison")
    _add_store_arg(cmp)
    cmp.add_argument(
        "--results",
        default="results",
        help="Where `fit-store load` wrote its status file.",
    )
    cmp.add_argument(
        "--stored",
        nargs="*",
        default=None,
        help="Forecast files for the other models. Defaults to the config.",
    )
    cmp.add_argument(
        "--fetch",
        action="store_true",
        help="Download the hub files first.",
    )
    cmp.add_argument(
        "--submissions-table",
        default=None,
        help="Each round's submitted model per hub id "
        "(bdbvsubmission.submissions). Defaults to the config's.",
    )

    frz = sub.add_parser(
        "freeze-round",
        help="Write a round's docs page to the ledger once, after its PR "
        "merged.",
    )
    frz.add_argument("--ledger", required=True)
    frz.add_argument("--round", required=True)

    live = sub.add_parser(
        "live-checkpoint",
        help="Write the live fine-tuning run's preliminary summary.",
    )
    live.add_argument(
        "--scores",
        required=True,
        help="evidence/checkpoint-scores.csv from the checkpoint-scoring "
        "branch; a missing file writes a note.",
    )
    live.add_argument("--out", required=True)
    live.add_argument("--run", default=None, help="Defaults to LIVE_RUN.")

    ftc = sub.add_parser(
        "ft-check",
        help="The BDBV foundation-model check (bdbvhub.ftcheck): forecast "
        "every release with one model, or score the models and write the "
        "page.",
    )
    ftc.add_argument(
        "action",
        choices=["forecast", "score", "report", "unit", "skill"],
        help="score: one model folder's tables for the page, in a file "
        "(bdbvhub.reporting.ftcheck_scores); unit: the dashboard's Ebola "
        "development unit of the model folders (bdbvhub.devunit); skill: "
        "their pairwise relative skill with the checkpoints' "
        "(--label NAME=FOLDER) as a CSV.",
    )
    ftc.add_argument("--data", default=data_dir)
    ftc.add_argument("--model", help="forecast: the registered model.")
    ftc.add_argument(
        "--checkpoint",
        default="",
        help="The fine-tuned checkpoint (settings hash) the _ft model "
        "loads; packages/nowcastfoundation/config/finetune.toml's if empty.",
    )
    ftc.add_argument(
        "--out",
        required=True,
        help="forecast: the folder; score: the file; report: the page.",
    )
    ftc.add_argument("--reference", default="randomwalknowcast")
    ftc.add_argument(
        "--config",
        default="packages/nowcastbdbv/config/backtest.toml",
        help="forecast, score, report: the backtest config.",
    )
    ftc.add_argument(
        "--root",
        default=".",
        help="report: the repository root, holding docs/.",
    )
    ftc.add_argument(
        "--shard",
        default=None,
        type=_shard,
        help="forecast: K/S, only every S-th release from the K-th, by "
        "date, into the folder's release folders; a forecast without it "
        "then reuses them.",
    )
    ftc.add_argument(
        "--hub-only",
        action="store_true",
        help="forecast: keep only the hub's places and weeks, all the "
        "unit and skill read (bdbvhub.devunit.hub_weeks).",
    )
    ftc.add_argument(
        "--before",
        default=None,
        help="forecast, unit, skill: a round whose releases and later "
        "are left out.",
    )
    ftc.add_argument(
        "--label",
        action="append",
        default=[],
        help="skill: a checkpoint's NAME=FOLDER, repeatable.",
    )
    ftc.add_argument(
        "--save-scores",
        default=None,
        help="skill: also write the folders' complete-week scores here, "
        "for a later skill's --scores (bdbvhub.devskill.reference_scores).",
    )
    ftc.add_argument(
        "--scores",
        default=None,
        help="skill: reference scores a skill saved (--save-scores), in "
        "place of their folders; only the checkpoints are scored.",
    )
    ftc.add_argument(
        "parts",
        nargs="*",
        help="score, report, unit, skill: the models' forecast folders; "
        "report also takes the files score wrote.",
    )

    rep = sub.add_parser("report", help="Make the docs figures and tables.")
    _add_store_arg(rep)
    rep.add_argument("--figures", default="docs/figures")
    rep.add_argument("--generated", default="docs/generated")
    rep.add_argument(
        "--ledger",
        default=None,
        help="Checkout of the submission-ledger branch, for the pages of "
        "submitted rounds (docs/submission/rounds/).",
    )
    return parser


def _task_args(p: argparse.ArgumentParser, data_dir: str) -> None:
    p.add_argument(
        "--vintage", default="latest", help="Real vintage, or `latest`."
    )
    p.add_argument(
        "--reference-date",
        default=None,
        help="The round to forecast. Defaults to the vintage's own round; a "
        "later one forecasts that round from the vintage's data.",
    )
    p.add_argument("--data", default=data_dir)
    p.add_argument(
        "--backtest-config", default="packages/nowcastbdbv/config/backtest.toml"
    )


def _version() -> str:
    try:
        return version("bdbvhub")
    except PackageNotFoundError:  # pragma: no cover
        return "unknown"


def _vintage(target_vintages: Sequence[str], vintage: str | None) -> str:
    if vintage in (None, "", "latest"):
        return max(target_vintages)
    assert vintage is not None
    if vintage not in target_vintages:
        raise ValueError(
            f"No real data for vintage {vintage}; latest is "
            f"{max(target_vintages)}. Run `bdbvhub data` first."
        )
    return vintage


def _zone_data(data: Path | str) -> ZoneData | None:
    """Return the zone tables, or None if the data has none."""
    try:
        return load_zone_data(data)
    except FileNotFoundError:
        return None


def _task(args: argparse.Namespace) -> tuple[ForecastTask, list[str]]:
    """Build the forecast task, and notes on any stream that stood in."""
    return _round_task(
        load_target(args.data),
        load_delays(args.data),
        load_daily(args.data),
        bt.load_config(args.backtest_config),
        args.vintage,
        args.reference_date,
        zones=_zone_data(args.data),
        places=hub_places(args.data),
    )


def _round_task(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: bt.BacktestConfig,
    vintage: str | None,
    reference_date: str | None,
    zones: ZoneData | None = None,
    places: pd.DataFrame | None = None,
) -> tuple[ForecastTask, list[str]]:
    """Build a round's task, moved to `reference_date` if one is given.

    `zones` puts the health zones in the task, for models that read them,
    and `places` its places (`ForecastTask.places`).
    """
    real = target.loc[target["kind"] == "real"]
    vintage = _vintage([str(v) for v in real["vintage"].unique()], vintage)
    task, note = bdbv_bt.vintage_task(
        target, delays, config, vintage, daily, zones=zones, places=places
    )
    notes = [note] if note else []
    if reference_date and as_date(reference_date) != task.reference_date:
        ref = as_date(reference_date)
        weeks = dataclasses.replace(
            config, min_horizon=bdbv_bt.TASK_MIN_HORIZON
        )
        task = dataclasses.replace(
            task,
            reference_date=ref,
            target_end_dates=bt.forecast_weeks(ref, weeks),
        )
        notes.append(f"round {ref} forecast from the {vintage} release")
    return task, notes


def _fit(args: argparse.Namespace) -> int:
    try:
        config = get_config(args.config)
        sampler = json.loads(args.sampler_json or "{}")
        from nowcastrenewal.forecaster import sampler_settings

        host_devices(int(sampler_settings(sampler)["num_chains"]))
        task, _ = _task(args)
        result = run_fit(config, task, sampler, args.out, model=args.model)
    except (KeyError, ValueError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    diag = result.diagnostics
    print(
        f"Fitted config {config.name!r} on vintage {task.vintage} "
        f"(sampler {diag.get('sampler')}); wrote {result.fit_dir}."
    )
    return 0


def _add_store_arg(parser: argparse.ArgumentParser) -> None:
    """Add `--store`, the fit store the fitted models' samples come from."""
    parser.add_argument(
        "--store",
        default="output/fit-store",
        help="The fit store checkout that `fit-store load` read. The "
        "fitted models' samples come from its fits, every week.",
    )


def apply_sampler(config: bt.BacktestConfig) -> None:
    """Set the fitted models' NUTS settings from the backtest config.

    The settings go in the `SAMPLER_ENV` environment variable, which the
    renewal models read when they are built. Settings already there are
    kept.

    Parameters
    ----------
    config : BacktestConfig
        Gives `sampler`.
    """
    from nowcastrenewal.forecaster import SAMPLER_ENV

    if config.sampler and not os.environ.get(SAMPLER_ENV):
        os.environ[SAMPLER_ENV] = json.dumps(config.sampler)


def _models(names: Sequence[str] | None) -> list[str]:
    """Return the named models, else every model but the paper-only ones."""
    if names:
        return list(names)
    return [s.name for s in list_models() if not s.paper_only]


def paper_backtest(argv: Sequence[str]) -> int:
    """Run the paper's own release backtest of the models it names.

    The `backtest` command's options, but every named stored model that
    fits (not a walk, `store.SAMPLE_FREE`) is run here instead of read
    from the fit store, as the paper runs `foundation` from its final run's
    checkpoint in every study (`paper/scripts/ebola_backtest.py`). The
    submission's `backtest` command still leaves them to the store.

    Parameters
    ----------
    argv : sequence of str
        The `backtest` command's arguments.

    Returns
    -------
    int
        The exit code.
    """
    args = build_parser().parse_args(["backtest", *argv])
    names = _models(args.models)
    return _backtest(args, [n for n in names if n not in store.SAMPLE_FREE])


def _backtest(args: argparse.Namespace, run_here: Sequence[str] = ()) -> int:
    from nowcastrenewal.forecaster import sampler_settings

    config = bt.load_config(args.config)
    if args.samples is not None:
        config = dataclasses.replace(config, score_samples=args.samples)
    apply_sampler(config)
    host_devices(int(sampler_settings()["num_chains"]))
    target, delays = load_target(args.data), load_delays(args.data)
    names = _models(args.models)
    # The stored models' origin forecasts come from the fit store, never
    # from here. To make one locally, run `fit-store fit --model M
    # --origin D` for each origin, then `fit-store load`. The walks
    # (`store.SAMPLE_FREE`) still forecast each release's snapshots here,
    # which the store does not hold. `run_here` (the paper's backtest,
    # `paper_backtest`) runs stored models here all the same.
    stored = set() if args.lopo else set(store.stored_models())
    stored -= set(run_here)
    names = [n for n in names if n not in stored or n in store.SAMPLE_FREE]
    if not names:
        print(
            "ERROR: fitted models come from the fit store: run "
            "`task bdbvhub:fit-store`.",
            file=sys.stderr,
        )
        return 1
    if args.before and (args.forecast_only or args.lopo):
        print(
            "ERROR: --before cuts the release backtest only, not "
            "--forecast-only or --lopo.",
            file=sys.stderr,
        )
        return 1
    results, output = Path(args.results), Path(args.output)
    results.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    models = [get_model(n) for n in names]
    origins = [m for m in models if m.name not in stored]
    if args.forecast_only:
        return _forecast_parts(args, config, target, delays, models, origins)
    fits: list[pd.DataFrame] = []
    if args.lopo:
        lopo_fc, lopo_scores = bdbv_bt.run_lopo(
            models,
            target,
            delays,
            bt.for_scoring(config),
            fits=fits,
        )
        write_csv(lopo_fc, output / "lopo-forecasts.csv.gz")
        write_csv(lopo_scores, results / "lopo-scores.csv")
        _write_fits(fits, results / "lopo-fits.csv")
        print(f"Leave one province out: {len(lopo_scores)} scored forecasts.")
        return 0
    learnt: list[pd.DataFrame] = []
    forecasts = bdbv_bt.run_development(
        origins,
        target,
        delays,
        config,
        fits=fits,
        learnt=learnt,
        daily=load_daily(args.data),
        zones=_zone_data(args.data),
        before=args.before,
    )
    _write_fits(fits, results / "backtest-fits.csv")
    _write_fits(learnt, output / DELAY_SUMMARY_FILE)
    # Rows of models not run here are kept, so the fitted variants can be
    # run apart from the others, and every model is scored again.
    forecasts = bt.merge_by_model(output / "forecasts.csv.gz", forecasts)
    _release_backtest(args, config, target, delays, results, forecasts)
    write_csv(forecasts, output / "forecasts.csv.gz")
    print(f"Development: {len(forecasts)} forecast rows. Written to {results}.")
    return 0


def _forecast_parts(
    args: argparse.Namespace,
    config: bt.BacktestConfig,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    models: Sequence[ForecastModel],
    origins: Sequence[ForecastModel],
) -> int:
    """Forecast without scoring and write the forecasts to `args.parts`.

    The forecasting half of each backtest, so each model can run apart
    and be cached on its own code; `score` scores the parts together.
    `models` forecast each release's snapshots, and `origins`, the models
    the store does not hold, each origin.
    """
    parts = Path(args.parts)
    parts.mkdir(parents=True, exist_ok=True)
    daily = load_daily(args.data)
    fits: list[pd.DataFrame] = []
    learnt: list[pd.DataFrame] = []
    forecasts = bdbv_bt.run_development(
        origins, target, delays, config, fits=fits, learnt=learnt,
        daily=daily, zones=_zone_data(args.data),
    )  # fmt: skip
    write_csv(forecasts, parts / "forecasts.csv.gz")
    for name, frames in (
        ("backtest-fits.csv", fits),
        (DELAY_SUMMARY_FILE, learnt),
    ):
        table = pd.concat(frames, ignore_index=True) if frames else None
        write_csv(pd.DataFrame() if table is None else table, parts / name)
    tasks = list(
        store.origin_tasks(
            target, delays, config, daily, _zone_data(args.data)
        ).values()
    )
    forecast_releases(
        bt.tasks_for_scoring(tasks, config), target, models
    ).write(parts)
    print(f"Forecasts of {[m.name for m in models]} written to {parts}.")
    return 0


def _stack(parts: Sequence[Path], name: str) -> pd.DataFrame | None:
    """Stack one file across the parts that have it, or None if none do."""
    tables = [
        t
        for p in parts
        if (p / name).exists() and not (t := _read_or_empty(p / name)).empty
    ]
    return pd.concat(tables, ignore_index=True) if tables else None


def _order(table: pd.DataFrame) -> list[str]:
    """Return the models of a stacked table in the order they appear."""
    return [str(m) for m in pd.unique(table["model"])]


def _score(args: argparse.Namespace) -> int:
    """Score every model's forecasts from --forecast-only runs together.

    Writes the files the backtest writes when it runs every model at
    once.
    """
    parts = [Path(p) for p in args.parts]
    results, output = Path(args.results), Path(args.output)
    results.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    config = bt.load_config(args.config)
    target, delays = load_target(args.data), load_delays(args.data)
    dev = _stack(parts, "forecasts.csv.gz")
    release = [p for p in parts if (p / "release-runs.csv.gz").exists()]
    if dev is not None or release:
        # With no origin forecasts in the parts, every model's come from
        # the fit store (`fit-store load`).
        order = [] if dev is None else _order(dev)
        forecasts = bt.merge_by_model(
            output / "forecasts.csv.gz",
            pd.DataFrame() if dev is None else bt.joint_order(dev, order),
        )
        for name, path in (
            ("backtest-fits.csv", results / "backtest-fits.csv"),
            (DELAY_SUMMARY_FILE, output / DELAY_SUMMARY_FILE),
        ):
            table = _stack(parts, name)
            if table is not None and order:
                write_csv(
                    bt.merge_by_model(path, bt.joint_order(table, order)),
                    path,
                )
        _release_scores(
            args, config, target, delays, results, forecasts,
            ReleaseForecasts.read(release),
        )  # fmt: skip
        write_csv(forecasts, output / "forecasts.csv.gz")
    print(f"Scored the forecasts of {len(parts)} parts into {results}.")
    return 0


def _release_backtest(
    args: argparse.Namespace,
    config: bt.BacktestConfig,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    results: Path,
    forecasts: pd.DataFrame,
) -> None:
    """Score every model from every real release.

    The fitted models' final-count forecasts are taken from `forecasts`.
    """
    daily = load_daily(args.data)
    tasks = list(
        store.origin_tasks(
            target, delays, config, daily, _zone_data(args.data)
        ).values()
    )
    tasks = bdbv_bt.rounds_before(tasks, args.before)
    stored, learnt = _stored(args, target, forecasts)
    delay = resolve_truth_delay(config, target)
    # The baselines run here take `[samples] backtest` draws; the stored
    # fits keep the fit store's `n_samples`.
    out = release_backtest(
        bt.tasks_for_scoring(tasks, config),
        daily,
        target,
        stored=stored,
        delays=learnt,
        compare=[s.name for s in list_models()],
        truth_delay=delay,
    )
    _write_release(out, results, delay)


def _release_scores(
    args: argparse.Namespace,
    config: bt.BacktestConfig,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    results: Path,
    forecasts: pd.DataFrame,
    run: ReleaseForecasts,
) -> None:
    """Score stacked release forecasts with the stored models'."""
    daily = load_daily(args.data)
    tasks = list(
        store.origin_tasks(
            target, delays, config, daily, _zone_data(args.data)
        ).values()
    )
    stored, learnt = _stored(args, target, forecasts)
    delay = resolve_truth_delay(config, target)
    out = score_releases(
        bt.tasks_for_scoring(tasks, config),
        daily,
        target,
        run,
        stored=stored,
        delays=learnt,
        compare=[s.name for s in list_models()],
        truth_delay=delay,
    )
    _write_release(out, results, delay)


def _write_release(out: ReleaseBacktest, results: Path, delay: int) -> None:
    """Write the release backtest's tables to `results`.

    The origins say which stored fit each stored model was scored from,
    by the `fit-store load` record in `results` (`store.label_origins`).
    """
    status = results / store.STATUS_FILE
    origins = out.origins
    if status.exists() and not origins.empty:
        origins = store.label_origins(origins, json.loads(status.read_text()))
    for name, table in (
        ("scores", out.scores),
        ("quantiles", out.quantiles),
        ("energy", out.energy),
        ("origins", origins),
        ("fits", out.fits),
    ):
        write_csv(table, results / f"nowcast-{name}.csv")
    (results / "nowcast-truth.json").write_text(
        json.dumps({"truth_delay": delay}) + "\n"
    )
    scores = out.scores
    n = int((scores["target"] == "complete").sum()) if len(scores) else 0
    print(
        f"Release backtest: {len(out.scores)} scored forecasts, {n} on the "
        f"complete target of each week {delay} days on."
    )


def _fit_store_forecasts(
    args: argparse.Namespace,
    zones: bool = True,
    rounds: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return the real forecasts of every whole fit in the results' status.

    The fits are read from `--store` by the keys `fit-store load` wrote
    to `STATUS_FILE`, with a walk's zone run beside its fit
    (`store.read_zones`). Empty if either is missing. Without `zones`,
    each fit's zone rows, most of its rows, are dropped as it is read,
    and no zone run is read. With `rounds`, each fit keeps only those
    hub rounds' rows, in `_ROUND_COLUMNS` with `reference_date` as the
    day, and the fits are stacked with their text as categories
    (`compare.compact`).
    """
    status = Path(args.results) / store.STATUS_FILE
    root = Path(args.store)
    if not status.exists() or not root.is_dir():
        return pd.DataFrame()
    frames = []
    for entry in json.loads(status.read_text()):
        if not entry.get("used"):
            continue
        path = store.store_path(
            root, entry["model"], entry["origin"], entry["used"]
        )
        if not path.exists():
            continue
        fc = store.read_fit(path).forecasts
        keep = (fc["kind"] == "real") & fc["as_of"].isna()
        if not zones:
            keep &= ~fc["location"].map(is_zone)
        frames.append(_of_rounds(fc.loc[keep], rounds))
        if zones:
            run = store.read_zones(
                store.zones_path(
                    root, entry["model"], entry["origin"], entry["used"]
                )
            )
            frames.append(_of_rounds(run, rounds))
    frames = [f for f in frames if not f.empty]
    if rounds is not None:
        from bdbvhub import compare as hc

        return hc.compact(frames)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


_ROUND_COLUMNS = (
    "model",
    "kind",
    "reference_date",
    "location",
    "target_end_date",
    "sample",
    "value",
)
"""The columns of a fit the hub comparison reads (`_comparison_stored`)."""


def _day(col: pd.Series) -> pd.Series:
    """Return dates as their day, `YYYY-MM-DD`.

    A timestamp read back prints with its time. Categories stay
    categories.
    """
    if isinstance(col.dtype, pd.CategoricalDtype):
        return col.map(lambda v: str(v)[:10])
    return col.astype(str).str.slice(0, 10)


def _of_rounds(fc: pd.DataFrame, rounds: Sequence[str] | None) -> pd.DataFrame:
    """Keep `rounds`' rows of a fit in `_ROUND_COLUMNS`; all if None."""
    if rounds is None or fc.empty:
        return fc
    fc = fc.assign(reference_date=_day(fc["reference_date"]))
    on = fc["reference_date"].isin(list(rounds))
    return fc.loc[on, list(_ROUND_COLUMNS)].reset_index(drop=True)


def _with_whole_fits(
    rows: pd.DataFrame, whole: pd.DataFrame, by: str
) -> pd.DataFrame:
    """Replace each model and `by`'s rows with the whole fit's, if any."""
    if whole.empty:
        return rows
    pairs = whole[["model", by]].drop_duplicates()
    have = set(zip(pairs["model"], pairs[by].astype(str), strict=True))
    keep = [
        (m, str(v)) not in have
        for m, v in zip(rows["model"], rows[by], strict=True)
    ]
    cols = [c for c in rows.columns if c in whole.columns]
    parts = [whole[cols], rows.loc[keep, cols]]
    if any(isinstance(whole[c].dtype, pd.CategoricalDtype) for c in cols):
        from bdbvhub import compare as hc

        return hc.compact([p for p in parts if not p.empty])
    return pd.concat(parts, ignore_index=True)


def _comparison_stored(
    stored: pd.DataFrame, whole: pd.DataFrame, rounds: Sequence[str]
) -> pd.DataFrame:
    """Put the whole fits of the hub rounds in place of the stored rows.

    Only rounds in `rounds` are taken, in the comparison's sample
    columns, with `kind` as `source`.
    """
    from bdbvhub import compare as hc

    if whole.empty:
        return stored
    whole = whole.assign(reference_date=_day(whole["reference_date"]))
    whole = whole.loc[whole["reference_date"].isin(list(rounds))].rename(
        columns={"kind": "source"}
    )
    return _with_whole_fits(
        stored, whole[list(hc.SAMPLE_COLUMNS)], "reference_date"
    )


def _stored(
    args: argparse.Namespace, target: pd.DataFrame, forecasts: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Final-count samples and delays of the models not run here.

    The fitted models' samples come from their stored fits, every week
    of the origin task as the baselines forecast it (`_fit_store_forecasts`),
    or from the backtest forecasts if no store is checked out. Their
    delays from the delay summaries `fit-store load` writes to the
    results, none if it loaded no fits. Hub teams' forecasts are matched
    to the real vintage serving their round, and have no delay. Zones are
    left out, as the release backtest scores provinces and the nation.
    """
    from bdbvhub import compare as hc

    cols = [
        "model",
        "vintage",
        "location",
        "target_end_date",
        "sample",
        "value",
    ]
    fitted = [s.name for s in list_models() if s.fitted]
    if "model" not in forecasts:
        # No origin forecasts at all: the walks' release backtest alone.
        need = [*cols, "kind", "as_of"]
        forecasts = pd.DataFrame(columns=need)
    ours = _with_whole_fits(
        forecasts.loc[
            forecasts["model"].isin(fitted)
            & (forecasts["kind"] == "real")
            & forecasts["as_of"].isna()
            & ~forecasts["location"].map(is_zone)
        ],
        _fit_store_forecasts(args, zones=False),
        "vintage",
    )
    data = Path(args.data)
    hub = hc.load_hub_submissions(
        data / "hub-submissions", data / "raw" / "hub-submissions"
    )
    vintages = sorted(set(target.loc[target["kind"] == "real", "vintage"]))
    hub["vintage"] = [
        hc.match_vintage(r, vintages) for r in hub["reference_date"]
    ]
    samples = pd.concat([ours[cols], hub.dropna(subset=["vintage"])[cols]])
    # Empty when no fits are loaded and no hub files fetched.
    samples = samples.astype({"value": float})
    return samples, stored_delays(args.results)


def _read_or_empty(path: Path) -> pd.DataFrame:
    """Read a results file, or an empty table if it has no columns."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _concat_results(args: argparse.Namespace) -> int:
    """Stack each results file across the parts, in the order given.

    A file in one part only is copied, and empty parts (a block with no
    forecast) are skipped. The parts' rows are kept as they are: unlike
    `merge_by_model`, rows of the same model in two parts are both kept,
    as each block has every model.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = [Path(p) for p in args.parts]
    names = sorted({f.name for p in parts for f in p.glob("*.csv*")})
    for name in names:
        tables = [
            t
            for p in parts
            if (p / name).exists() and not (t := _read_or_empty(p / name)).empty
        ]
        table = (
            pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
        )
        if name in args.dedupe:
            table = table.drop_duplicates(ignore_index=True)
        write_csv(table, out / name)
        print(f"{out / name}: {len(tables)} parts.")
    return 0


def _write_fits(fits: list[pd.DataFrame], path: Path) -> None:
    """Merge the fit summaries of a run into a results file."""
    if fits:
        table = pd.concat(fits, ignore_index=True)
        write_csv(bt.merge_by_model(path, table), path)


def _zones(
    data: str,
    task: ForecastTask,
    samples: pd.DataFrame,
    own: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """Return the zones, or say why there are none.

    A model whose zones are apart from its samples (`own`: the zone
    renewal fits' and the walks' stored zone runs, from the fit
    directory, or the model's) gives those, for the hub's zones.
    Otherwise the zones are those in its samples (`zones_for_model`).
    No zone samples, or none of the hub's zones or target dates (a stale
    `ZONES_FILE`), give no zones, and a note.
    """
    hub_config = Path(data) / "hub-config" / "tasks.json"
    if own is not None:
        codes = set(hub_zones(hub_config))
        own = own.loc[
            own["location"].isin(codes)
            & own["target_end_date"].astype(str).isin(task.target_end_dates)
        ]
        if own.empty:
            return None, (
                "the fit's zone samples have none of the hub's zones or "
                "target dates, so the file has no health zones"
            )
        return own.reset_index(drop=True), ""
    zones = zones_for_model(samples)
    if zones.empty:
        return None, (
            "the forecast has no health-zone samples, so the file has no "
            "health zones"
        )
    return zones, ""


def _hub_forecast(
    task: ForecastTask,
    *,
    data: str,
    model: str | None,
    config: str | None = None,
    fit: Path | str | None = None,
    forecast: Forecast | None = None,
    forecast_date: str | None = None,
    stored_copula: Path | str | None = None,
    copula_source: dict[str, Any] | None = None,
) -> tuple[
    pd.DataFrame,
    Forecast,
    pd.DataFrame | None,
    str,
    Any,
    dict[str, object] | None,
]:
    """Return the hub table `nowcast` writes, with its forecast and zones.

    A `forecast` given is used as it is. Otherwise, with `config` it
    forecasts from the fit directory `fit`, else `model` forecasts. Given
    `stored_copula` (`chronos-copula`'s record), it draws by that fit, and
    which fit it was goes in `copula_source` (`_stored_copula`). The
    zones come from `_zones`, with the zone renewal fits' own zone samples
    (`ZONES_FILE` in `fit`, or the model's `zone_samples`) when there are.

    Returns
    -------
    tuple
        The hub table, the forecast, the zone samples (or None), why
        there are no zones ("" if there are), the fine-tuned checkpoint
        the model loaded (or None) and the copula a walk or foundation
        model joined its draws by (`copula_fit`, or None).
    """
    checkpoint, copula = None, None
    own = None
    if forecast is not None:
        result = forecast
    elif config:
        result = run_forecast(get_config(config), task, fit)
        # A stored walk's copula, from its fit directory.
        record = None if fit is None else Path(fit) / COPULA_FILE
        if record is not None and record.exists():
            copula = json.loads(record.read_text())
    else:
        start = time.monotonic()
        log.info(
            "%s: vintage %s, reference date %s, %d locations, %d samples",
            model,
            task.vintage,
            task.reference_date,
            len(task.locations),
            task.n_samples,
        )
        loaded = get_model(str(model))
        if stored_copula is not None:
            loaded, source = _stored_copula(loaded, task, Path(stored_copula))
            if copula_source is not None:
                copula_source.update(source)
        checkpoint = getattr(loaded, "checkpoint", None)
        if checkpoint is not None:
            from nowcastfoundation.forecaster import ADAPTER_FILES

            log.info(
                "%s: checkpoint %s, adapter SHA-256 %s",
                model,
                checkpoint.tag,
                dict(checkpoint.sha256)[ADAPTER_FILES[1]][:12],
            )
        samples = loaded.forecast(task)
        log.info("%s: forecast done in %.1f s", model, time.monotonic() - start)
        copula = getattr(loaded, "copula_fit", None)
        check_samples(samples, task)
        result = Forecast(samples)
        own = getattr(loaded, "zone_samples", None)
    if fit is not None and (Path(fit) / ZONES_FILE).exists():
        # A zone fit's own zones, given a fit directory or stored samples.
        own = pd.read_csv(
            Path(fit) / ZONES_FILE, dtype={"target_end_date": str}
        )
    name = get_config(config).model if config else model
    zones, zone_note = _zones(data, task, result.samples, own)
    # A model that forecasts zones itself gives them through `zones`.
    own_zones = result.samples["location"].map(is_zone)
    table = to_hub_table(
        result.samples.loc[~own_zones],
        task.reference_date,
        unassigned=result.unassigned,
        zones=zones,
        forecast_date=forecast_date,
        zones_sum=not zones_need_not_sum(name),
        national="own" if own_national(name) else "sum",
    )
    return table, result, zones, zone_note, checkpoint, copula


COPULA_OF = ("model", "checkpoint", "sha256", "vintage", "reference_date")
"""What a stored copula fit (`_copula_record`) must match to be drawn by."""


def _stored_forecast(
    fit_dir: Path, model: str, task: ForecastTask
) -> tuple[Forecast, dict[str, Any] | None, dict[str, Any]]:
    """Return a stored forecast, the checkpoint it loaded and its copula.

    From the directory `fit-store unpack` wrote for a model in
    `store.ROUND_MODELS`: the forecast for the task's weeks
    (`stored_forecast`), the checkpoint (`store.CHECKPOINT_FILE`, or None)
    and which copula its draws were joined by, `store` for the one fitted
    with the stored forecast, `none` for independent draws.

    Raises
    ------
    FileNotFoundError
        If the directory holds no stored forecast.
    """
    rows = pd.read_csv(
        fit_dir / STORED_FORECASTS, dtype={"target_end_date": str}
    )
    forecast = stored_forecast(rows, task, own_national(model))
    path = fit_dir / store.CHECKPOINT_FILE
    checkpoint = json.loads(path.read_text()) if path.exists() else None
    copula = fit_dir / COPULA_FILE
    where = json.loads((fit_dir / store.UNPACKED_FILE).read_text())
    drawn: dict[str, Any] = {
        "checkpoint": None if checkpoint is None else checkpoint["tag"],
        "vintage": where["origin"],
        "reference_date": str(task.reference_date),
    }
    if copula.exists():
        drawn |= {"source": "store", "fit": json.loads(copula.read_text())}
    else:
        drawn |= {"source": "none", "fit": None}
    if checkpoint is not None:
        # Which checkpoint made it: its release, settings hash and size
        # (base from the HPC, or the small one CI falls back to).
        keep = ("tag", "hash", "size", "sha256")
        checkpoint = {k: checkpoint[k] for k in keep if k in checkpoint}
    return forecast, checkpoint, drawn


def _copula_record(
    model: Any, task: ForecastTask, fit: dict[str, Any]
) -> dict[str, Any]:
    """Return what a copula fit is of, with the fit.

    The model, the checkpoint's adapter files' SHA-256, the vintage and
    the round: the fit is drawn by only in a forecast of those.
    """
    checkpoint = getattr(model, "checkpoint", None)
    return {
        "model": model.name,
        "checkpoint": None if checkpoint is None else checkpoint.tag,
        "sha256": {} if checkpoint is None else dict(checkpoint.sha256),
        "vintage": str(task.vintage),
        "reference_date": str(task.reference_date),
        "fit": fit,
    }


COPULA_SOURCE_FILE = "copula-source.json"
"""Which stored copula fit `nowcast --copula` drew by, beside the file."""


def _stored_copula(
    model: Any, task: ForecastTask, path: Path
) -> tuple[Any, dict[str, Any]]:
    """Return `model` drawing by the stored copula fit at `path`, and which.

    The fit is one `chronos-copula` wrote. It is
    drawn by whether or not it is of this model, checkpoint, vintage and
    round (`_copula_record`), so no copula is fitted here: `source` says
    `stored` if it is, `latest` if not. With none stored, the draws are
    independent (`none`).
    """
    import numpy as np

    from nowcastutils.trajectories import fit_coupling

    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        record = {}
    fit = record.get("fit")
    if fit is None:
        log.warning(
            "%s: no stored copula fit at %s; the draws are independent",
            model.name,
            path,
        )
        fit = fit_coupling(np.empty((0, 0, 2)))
        source: dict[str, Any] = {"source": "none", "fit": fit}
        return dataclasses.replace(model, copula=fit), source
    want = _copula_record(model, task, {})
    own = all(record.get(k) == want[k] for k in COPULA_OF)
    of = {k: record.get(k) for k in ("checkpoint", "vintage", "reference_date")}
    if not own:
        log.warning(
            "%s: no stored copula fit of this forecast; drawn by the latest, "
            "of %s",
            model.name,
            of,
        )
    source = {"source": "stored" if own else "latest", **of, "fit": fit}
    return dataclasses.replace(model, copula=fit), source


def _chronos_copula(args: argparse.Namespace) -> int:
    from nowcastfoundation.forecaster import (
        QUANTILE_CACHE_ENV,
        FoundationModel,
        cached_quantiles,
        fit_copula,
    )

    try:
        task, _ = _task(args)
        model = get_model(args.model)
        if not isinstance(model, FoundationModel):
            raise ValueError(f"{args.model}: not a Chronos-3 model")
        fit = fit_copula(model, task)
    except (LookupError, ValueError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    record = _copula_record(model, task, fit)
    # The quantiles kept for its checkpoint, relative to the cache: the
    # fit store keeps only these.
    root = os.environ.get(QUANTILE_CACHE_ENV)
    checkpoint = getattr(model, "checkpoint", None)
    if root and checkpoint is not None:
        folder = cached_quantiles(repr(checkpoint)).folder
        assert folder is not None
        record["quantiles"] = folder.relative_to(root).as_posix()
    (out / COPULA_FILE).write_text(json.dumps(record, default=str) + "\n")
    print(
        f"{args.model} copula at {task.vintage} for {task.reference_date}: "
        f"rho {fit['rho']:.2f}, s {fit['s']:.2f} from {fit['n_origins']} "
        "earlier releases."
    )
    return 0


def _fit_store_archive(args: argparse.Namespace) -> int:
    """Run `fit-store archive` (`bdbvhub.store.archive`).

    Returns 1 if an argument is missing, the origin is no real one, a
    policy candidate (or a model in `--models`) is missing, or any model
    fails to archive. The others are written all the same.
    """
    if not (args.out and args.origin):
        print("ERROR: archive needs --out and --origin.", file=sys.stderr)
        return 1
    target, delays = load_target(args.data), load_delays(args.data)
    daily, config = load_daily(args.data), bt.load_config(args.config)
    try:
        task, _ = _round_task(
            target,
            delays,
            daily,
            config,
            args.origin,
            args.reference_date,
            zones=_zone_data(args.data),
        )
    except (KeyError, ValueError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    stored_task = store_archive.store_task(
        target, delays, config, daily, task.vintage, zones=_zone_data(args.data)
    )

    def hub(
        model: str,
        *,
        config: str | None = None,
        fit_dir: Path | None = None,
        forecast: Forecast | None = None,
    ) -> pd.DataFrame:
        return _hub_forecast(
            task,
            data=args.data,
            model=model,
            config=config,
            fit=fit_dir,
            forecast=forecast,
        )[0]

    models = store_archive.candidate_models(args.policy)
    required = set(store_archive.policy_candidates(args.policy))
    if args.models:
        models = {m: models.get(m) for m in args.models}
        required = set(args.models)
    try:
        table = store_archive.archive(
            args.store,
            task,
            stored_task,
            models,
            store.samplers(args.policy),
            hub,
        )
        failed: list[str] = []
    except store_archive.ArchiveError as err:
        table, failed = err.table, sorted(err.failed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(table, out)
    for row in table.drop_duplicates("model").itertuples():
        print(f"{row.model}: key {row.key}, made {row.fitted_at}.")
    n = table["model"].nunique()
    print(f"Archived {n} of {len(models)} models' forecasts in {out}.")
    missing = sorted(required - set(table["model"]) - set(failed))
    if missing:
        print(f"ERROR: candidates not archived: {missing}.", file=sys.stderr)
    if failed:
        print(f"ERROR: models not archived: {failed}.", file=sys.stderr)
    return 1 if missing or failed else 0


def _bvd_weekly_rt(
    fit: Path, cache: Path, vintage: str, levels: Sequence[float]
) -> pd.DataFrame | None:
    """Return the weekly Rt quantiles of the BVD release behind a fit.

    A BVD-informed fit records the release its BVD term used in its
    `diagnostics.json` (`nowcastrenewal.forecaster.bvd_record`), and that
    release is read from the cache, so the weeks before the fit's Rt are
    the Rt the fit was informed by. A fit with no BVD term takes the
    release a vintage's BVD-informed fit uses (`bvd_for_vintage`, chosen by
    the vintage's cut-off). None, with a warning, if the fit used no
    release, the release is not in the cache or cannot be read, or it has
    no daily Rt series.
    """
    from nowcastrenewal import bvd

    def warn(why: str) -> None:
        # The fit's own Rt is still submitted.
        print(f"WARNING: no BVDOutbreakSize Rt: {why}.", file=sys.stderr)

    diagnostics = fit / bvd.DIAGNOSTICS_FILE
    record = json.loads(diagnostics.read_text()) if diagnostics.exists() else {}
    release: bvd.BvdRelease | None
    try:
        if "bvd" in record:
            tag = record["bvd"].get("tag")
            if tag is None:
                warn("the fit used no release")
                return None
            if not (cache / tag).is_dir():
                warn(f"the fit's release {tag} is not in {cache}")
                return None
            release = bvd.load_release(cache / tag)
        elif bvd.load_releases(cache) is None:
            warn(f"no release cache in {cache}")
            return None
        else:
            release = bvd.bvd_for_vintage(vintage, cache)
    except (OSError, ValueError, LookupError) as err:
        warn(str(err))
        return None
    if release is None or release.rt_series is None:
        warn("the release has no daily Rt series")
        return None
    return bvd.weekly_rt_quantiles(release.rt_series, levels)


def _with_rt(
    table: pd.DataFrame,
    fit: Path,
    tasks: Path,
    reference_date: str,
    forecast_date: str,
    bvd_cache: Path | None = None,
    vintage: str | None = None,
) -> pd.DataFrame:
    """Add a fit's Rt quantiles as `wk R_t` rows, for the round's weeks.

    A renewal fit writes `nowcastrenewal.forecaster.RT_FILE`. The rows are
    every week of the hub's `wk R_t` task for this round up to the
    reference week (`rt_end_dates`) that the file covers; with no such
    file, no tasks.json or no such weeks, `table` is returned as it is.
    With `bvd_cache` and `vintage`, the weeks before each place's first
    fitted week take the Rt of the BVDOutbreakSize release the fit used
    (`_bvd_weekly_rt`, `with_earlier_rt`).
    """
    from nowcastrenewal.forecaster import RT_FILE

    rt_file = fit / RT_FILE
    if not (rt_file.exists() and tasks.exists()):
        return table
    weeks = rt_end_dates(tasks, reference_date)
    if not weeks:
        return table
    rt = pd.read_csv(rt_file, dtype={"target_end_date": str})
    if bvd_cache is not None and vintage is not None:
        levels = sorted(rt["output_type_id"].astype(float).unique())
        earlier = _bvd_weekly_rt(fit, bvd_cache, vintage, levels)
        if earlier is not None:
            rt = with_earlier_rt(rt, earlier)
    rows = rt_table(rt, reference_date, weeks, forecast_date)
    return pd.concat([table, rows], ignore_index=True)


def _nowcast(args: argparse.Namespace) -> int:
    from nowcastrenewal.forecaster import sampler_settings

    # A renewal model given by --model is fitted here.
    host_devices(int(sampler_settings()["num_chains"]))
    drawn_by: dict[str, Any] = {}
    stored: Forecast | None = None
    loaded: dict[str, Any] | None = None
    try:
        task, handled = _task(args)
        if args.stored:
            stored, loaded, drawn_by = _stored_forecast(
                Path(args.stored), args.model, task
            )
        table, result, zones, zone_note, checkpoint, copula = _hub_forecast(
            task,
            data=args.data,
            model=args.model,
            config=args.config,
            fit=args.fit,
            forecast=stored,
            forecast_date=args.forecast_date,
            stored_copula=args.copula,
            copula_source=drawn_by,
        )
        if stored is not None:
            copula = drawn_by["fit"]
        if zone_note:
            handled.append(zone_note)
        if args.fit:
            tasks = Path(
                args.tasks or Path(args.data) / "hub-config/tasks.json"
            )
            table = _with_rt(
                table,
                Path(args.fit),
                tasks,
                str(task.reference_date),
                str(table["forecast_date"].iloc[0]),
                bvd_cache=Path(args.data) / "bvd",
                vintage=str(task.vintage),
            )
        path = write_submission(table, args.out, model_id(_abbr(args)))
    except (LookupError, ValueError, OSError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    name = get_config(args.config).model if args.config else args.model
    source = "own" if own_national(name) else "sum"
    _write_national_sidecar(Path(args.out), task, result, source)
    # Problems handled on the way, for the PR's `Handled:` line.
    (Path(args.out) / "handled.json").write_text(json.dumps(handled) + "\n")
    # Whether the file has health zones, for the CI's zone check.
    n_zones = 0 if zones is None else int(zones["location"].nunique())
    zone_record = {"zones": n_zones > 0, "n_zones": n_zones, "note": zone_note}
    (Path(args.out) / "zones.json").write_text(json.dumps(zone_record) + "\n")
    # The copula a walk or foundation model joined its draws by, for the
    # PR body.
    if copula is not None:
        (Path(args.out) / "copula.json").write_text(
            json.dumps(copula, default=str) + "\n"
        )
    # Which stored copula fit it drew by, for the PR body and the ledger.
    if drawn_by:
        (Path(args.out) / COPULA_SOURCE_FILE).write_text(
            json.dumps(drawn_by, default=str) + "\n"
        )
    # The fine-tuned checkpoint the model loaded, for the PR body.
    if checkpoint is not None:
        loaded = {
            "tag": checkpoint.tag,
            "sha256": dict(checkpoint.sha256),
        }
    if loaded is not None:
        (Path(args.out) / store.CHECKPOINT_FILE).write_text(
            json.dumps(loaded) + "\n"
        )
    for note in handled:
        print(f"Handled: {note}")
    print(f"Wrote {path} ({len(table)} rows, locations incl. {NATIONAL}).")
    hub = Hub.load(args.data)
    rnd = hub.find_round(task.reference_date.isoformat())
    if rnd is None or rnd.name != ROUND_NAME:
        print(
            f"Note: reference date {task.reference_date} is not an open round "
            "in tasks.json, so the hub's checks were skipped."
        )
        return 0
    log.info("Hub checks of %s started.", path.name)
    report = validate_submission(path, hub, skip_window=True)
    # `metadata` writes and checks the model metadata.
    failed = [c for c in report.failed if c.check != "metadata_exists"]
    log.info("Hub checks done: %d failed.", len(failed))
    return _print_failed(failed)


def _print_failed(failed: list[Check]) -> int:
    """Print failed hub checks as `ERROR:` lines, and return 1 if any."""
    for c in failed:
        print(f"ERROR: {c.check}: {c.message}", file=sys.stderr)
    return 1 if failed else 0


def _zone_origins(args: argparse.Namespace) -> list[str] | None:
    """Return the origins of `--chunk`, or None for all."""
    if not args.chunk:
        return None
    real = load_target(args.data).query("kind == 'real'")
    config = bt.load_config(args.backtest_config)
    return chunk(bt.backtest_origins(real, config)[:-1], args.chunk)


def _zone_backtest(args: argparse.Namespace) -> int:
    """Score the walks' zone runs of the fits `fit-store load` used."""
    from nowcastbdbv.zones import score_zones

    daily_zones = load_daily_zones(args.data)
    config = bt.load_config(args.backtest_config)
    run = store.stored_zone_forecasts(
        args.store,
        args.results,
        daily_zones,
        args.models,
        _zone_origins(args),
        config.min_horizon,
        config.max_horizon,
    )
    scores, energy, forecasts = score_zones(
        load_target(args.data),
        load_delays(args.data),
        load_daily(args.data),
        daily_zones,
        run,
    )
    _write_zone_results(
        scores,
        energy,
        forecasts,
        Path(args.out),
        Path(args.energy_out),
        Path(args.quantiles_out),
        Path(args.draws_out),
    )
    return 0


def _write_zone_results(
    scores: pd.DataFrame,
    energy: pd.DataFrame,
    forecasts: pd.DataFrame,
    out: Path,
    energy_out: Path,
    quantiles_out: Path,
    draws_out: Path,
) -> None:
    """Write the zone backtest's tables."""
    from bdbvhub.compare import forecast_quantiles
    from nowcastbdbv.zones import zone_relative_skill
    from nowcasteval.explorer import draw_subset

    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(scores, out)
    write_csv(energy, energy_out)
    if scores.empty:
        # A block of origins every model skips: empty files, which
        # `concat-results` skips when the blocks are stacked.
        for path in (quantiles_out, draws_out):
            write_csv(pd.DataFrame(), path)
        print(f"Wrote {out} (no origin forecast).")
        return
    # The zone forecasts as submitted, for the Backtest explorer: their
    # plotted quantiles and a fixed subset of draws for the trajectories.
    write_csv(
        forecast_quantiles(forecasts.assign(source="ours"), by=("origin",)),
        quantiles_out,
    )
    write_csv(draw_subset(forecasts).drop(columns="draw"), draws_out)
    rel = zone_relative_skill(scores, by=("horizon",))
    print(rel.round(3).to_string(index=False))
    print(f"Wrote {out} ({len(scores)} scores).")


def _write_national_sidecar(
    out: Path, task: ForecastTask, result: Forecast, source: str = "sum"
) -> Path:
    """Write `national.json`, which the CI's national check reads.

    `source` is `"own"` when the national rows are the model's own
    forecast (`own_national`), which the check does not sum.
    """
    unassigned = []
    if result.unassigned is not None:
        unassigned = [
            {
                "target_end_date": str(r["target_end_date"]),
                "sample": int(r["sample"]),
                "value": float(round(float(r["value"]))),
            }
            for r in result.unassigned.to_dict("records")
        ]
    path = out / "national.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "national": NATIONAL,
        "modelled_provinces": list(
            task.locations if result.modelled is None else result.modelled
        ),
        "unassigned": unassigned,
        "national_source": source,
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def _plot_submission(args: argparse.Namespace) -> int:
    from bdbvhub.reporting.data_plots import plot_submission

    target = load_target(args.data)
    real = target.loc[target["kind"] == "real"]
    vintage = _vintage([str(v) for v in real["vintage"].unique()], args.vintage)
    fig = plot_submission(args.submission, vintage, target=target)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # The light theme is transparent, which is unreadable in dark mode PRs.
    fig.savefig(out, dpi=100, facecolor="white", transparent=False)
    print(f"Wrote {out}.")
    return 0


def _plot_rt_submission(args: argparse.Namespace) -> int:
    from bdbvhub.reporting.rtcheck import plot_submitted_rt

    names = None
    if args.names:
        table = pd.read_csv(args.names, dtype=str)
        names = dict(
            zip(table["location"], table["location_name"], strict=True)
        )
    fig = plot_submitted_rt(args.submission, names)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor="white", transparent=False)
    print(f"Wrote {out}.")
    return 0


def _plot_ppc(args: argparse.Namespace) -> int:
    from nowcasteval.ppc import plot_ppc, read_ppc

    ppc = read_ppc(args.ppc)
    if not ppc.get("available"):
        print(
            f"No posterior predictive checks to plot: {ppc.get('reason')}.",
            file=sys.stderr,
        )
        return 1
    fig = plot_ppc(ppc, stream=args.stream)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100)
    print(f"Wrote {out}.")
    return 0


def _coherence(args: argparse.Namespace) -> int:
    target = load_target(args.data)
    real = target.loc[target["kind"] == "real"]
    vintage = _vintage([str(v) for v in real["vintage"].unique()], args.vintage)
    try:
        zones = load_health_zones(args.data)
    except OSError:
        zones = None
    summary = coherence_summary(target, vintage, zones=zones)
    _print_coherence(summary)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


def _print_coherence(summary: dict[str, object]) -> None:
    zones = summary.get("zones")
    if isinstance(zones, dict):
        if zones["coherent"]:
            print(
                f"Zone coherence ({summary['as_of']}): each province equals "
                "the sum of its zones, and the country the sum of all zones."
            )
        else:
            print(
                f"WARNING: zone coherence ({summary['as_of']}): "
                f"{zones['province_weeks_with_gap']} province-weeks and "
                f"{zones['national_weeks_with_gap']} national weeks differ "
                f"from their zones; {zones['unassigned_cases']} cases "
                f"({100 * zones['unassigned_share']:.1f}%) are in no zone.",
                file=sys.stderr,
            )
    if summary["coherent"]:
        print(
            f"National coherence ({summary['as_of']}): the national counts "
            "equal the sum of the provinces in every week and stream."
        )
        return
    print(
        f"WARNING: national coherence ({summary['as_of']}): the national "
        "counts differ from the sum of the provinces.",
        file=sys.stderr,
    )
    streams = summary["streams"]
    assert isinstance(streams, dict)
    for name, s in streams.items():
        print(
            f"  {name}: {s['weeks_with_gap']} weeks with a gap, largest "
            f"{s['max_abs_gap']}, net {s['total_gap']}",
            file=sys.stderr,
        )


def _metadata(args: argparse.Namespace) -> int:
    text = MODEL_METADATA[args.model]
    methods_long = text["methods_long"]
    if "{release}" in methods_long:
        # The release of the checkpoint the model loads now.
        checkpoint = get_model(args.model).checkpoint  # type: ignore[attr-defined]
        methods_long = methods_long.format(release=checkpoint.tag)
    record = render_model_metadata(
        _abbr(args),
        model_name=text["model_name"],
        methods=text["methods"],
        methods_long=methods_long,
        data_inputs=text["data_inputs"],
        overrides={"citation": text["citation"]}
        if "citation" in text
        else None,
    )
    path = write_model_metadata(record, args.out)
    print(f"Wrote {path}.")
    return _print_failed(validate_metadata(path, Hub.load(args.data)).failed)


def _bvd(args: argparse.Namespace) -> int:  # pragma: no cover - network
    from nowcastrenewal import bvd

    config = bt.load_config(args.backtest_config)
    vintages = args.vintages
    if not vintages:
        target = load_target(args.data)
        real = target.loc[target["kind"] == "real", "vintage"].astype(str)
        vintages = sorted(set(real))
    token = os.environ.get("GITHUB_TOKEN")
    chosen = bvd.refresh_cache(
        Path(args.data) / "bvd",
        vintages,
        bvd.list_releases(token),
        max_rhat=(
            bvd.MAX_RHAT if config.bvd_max_rhat is None else config.bvd_max_rhat
        ),
    )
    for vintage, choice in chosen.items():
        if choice is None:
            print(f"{vintage}: no release")
            continue
        print(
            f"{vintage}: {choice.tag} (joint R-hat "
            f"{choice.joint_max_rhat:.3f}, limit {choice.max_rhat:g})"
        )
        for tag, reason in choice.skipped:
            print(f"  skipped {tag}: {reason}")
    return 0


def _compare_hub(args: argparse.Namespace) -> int:
    from bdbvhub import compare as hc
    from nowcasteval.explorer import TRAJECTORY_DRAWS

    cfg = hc.load_comparison_config(args.config)
    hub_dir, cache = Path(args.hub_dir), Path(args.cache_dir)
    if args.fetch:  # pragma: no cover - network
        hc.fetch_hub_submissions(hub_dir, cache, ref=cfg.ref)
        if args.submissions_table is None:
            hc.fetch_submissions_table(cfg.submissions_table)
    hub = hc.load_hub_submissions(hub_dir, cache)
    target, delays = load_target(args.data), load_delays(args.data)
    daily = load_daily(args.data)
    config = bt.load_config(args.backtest_config)
    rounds = sorted(set(hub["reference_date"]))
    codes = hub_zones(Path(args.data) / "hub-config" / "tasks.json")
    # Every model of ours is the fit store's, the walks with their zone
    # runs: none is run here.
    stored = hc.stored_forecasts(
        cfg.stored if args.stored is None else args.stored, rounds
    )
    stored = _comparison_stored(
        stored, _fit_store_forecasts(args, rounds=rounds), rounds
    )
    hub_ids = hc.own_hub_ids()
    hub_models = set(hub["model"])
    # Text as categories, and no other copy of the samples kept: tens of
    # millions of rows, on a runner with 16 GB.
    forecasts = hc.as_submitted(
        hc.compact([f for f in (hub, stored) if not f.empty]), hub_ids
    )
    del hub, stored
    table_file = Path(args.submissions_table or cfg.submissions_table)
    if table_file.exists():
        table = pd.read_csv(table_file, dtype=str, keep_default_na=False)
    else:
        print(f"No {table_file} (run with --fetch): no week is split.")
        table = pd.DataFrame()
    forecasts = hc.compact(
        [hc.split_substituted(forecasts, table, cfg.substituted)]
    )
    zones = hc.zone_truth(load_health_zones(args.data), codes, target)
    scores, energy, pending = hc.score_comparison(
        forecasts, target, delays, config, daily, zones
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(scores, out / "scores.csv")
    write_csv(energy, out / "energy.csv")
    write_csv(pending, out / "pending.csv")
    write_csv(hc.forecast_quantiles(forecasts), out / "quantiles.csv.gz")
    teams = hc.load_team_metadata(hub_dir)
    write_csv(teams.loc[teams["model"].isin(hub_models)], out / "teams.csv")
    write_csv(
        hc.trajectory_samples(forecasts, teams, TRAJECTORY_DRAWS),
        out / "samples.csv.gz",
    )
    manifest = hub_dir / "manifest.json"
    accessed = dt.date.today().isoformat()
    if manifest.exists():
        accessed = str(json.loads(manifest.read_text())["accessed"])
    real = target.loc[target["kind"] == "real"]
    summary = {
        "truth_vintage": str(real["vintage"].max()),
        "complete_after_weeks": config.complete_after_weeks,
        "samples": config.n_samples,
        "baseline": hc.resolve_baseline(cfg.baseline),
        "preferred_baseline": cfg.baseline,
        "locations": list(cfg.locations),
        "hub_ids": hub_ids,
        "substituted": cfg.substituted,
        "accessed": accessed,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Hub comparison: {len(scores)} scored forecasts, "
        f"{len(pending)} rounds pending. Written to {out}."
    )
    return 0


def _pairing_sensitivity(args: argparse.Namespace, data_dir: str) -> int:
    from bdbvhub import pairing
    from nowcasteval.pairing import best_candidate

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"pairing-{args.study}"
    config = args.config or "packages/nowcastbdbv/config/backtest.toml"
    data = args.data or data_dir
    real = load_target(data).query("kind == 'real'")
    origins = bt.backtest_origins(real, bt.load_config(config))[:-1]
    if args.chunk:
        origins = chunk(origins, args.chunk)
    if args.candidates:
        name += "-candidates"
        from nowcastbaselines.copula import CANDIDATES

        scores = pairing.bdbv_candidates(CANDIDATES, data, config, origins)
        print(best_candidate(scores).to_string(index=False))
        rho = None
    else:
        scores, rho = pairing.bdbv_sensitivity(
            data, config, origins, args.models
        )
    if args.chunk:
        name += "-" + args.chunk.replace("/", "of")
    path = out / f"{name}.csv.gz"
    write_csv(scores, path)
    if rho is not None:
        # Each origin's rolling rho_p, as the German study writes it.
        write_csv(rho, out / f"{name}-rho.csv.gz")
    print(f"Pairing sensitivity ({args.study}): {len(scores)} rows in {path}.")
    return 0


def _data_root() -> Path:
    """Return the tidy data directory, `$BDBV_DATA_DIR` or `data/`."""
    return Path(os.environ.get("BDBV_DATA_DIR") or "data")


def _shard(text: str) -> tuple[int, int]:
    """Return `--shard K/S` as `(K, S)`, with `0 <= K < S`."""
    k, _, n = text.partition("/")
    if not (k.isdigit() and n.isdigit() and int(k) < int(n)):
        raise argparse.ArgumentTypeError(f"{text}: not K/S with 0 <= K < S")
    return int(k), int(n)


def _ft_check(args: argparse.Namespace) -> int:
    from bdbvhub import ftcheck
    from nowcastfoundation.forecaster import finetuned_label

    if args.action == "forecast":
        if not args.model:
            print("ERROR: forecast needs --model.", file=sys.stderr)
            return 1
        ftcheck.forecast(
            args.model,
            args.data,
            args.out,
            args.checkpoint,
            args.config,
            before=args.before,
            shard=args.shard,
            hub_only=args.hub_only,
        )
        print(f"Forecasts of {args.model} written to {args.out}.")
        return 0
    if args.action in ("unit", "skill"):
        from bdbvhub import devunit

        if args.action == "unit":
            files = devunit.unit(
                args.parts, args.data, args.out, args.before, args.config
            )
            print(f"Wrote {len(files)} releases to {args.out}.")
            return 0
        labels = dict(lb.split("=", 1) for lb in args.label)
        if args.scores and (args.save_scores or args.parts):
            print(
                "ERROR: --scores stands for the folders and --save-scores.",
                file=sys.stderr,
            )
            return 1
        if args.save_scores or args.scores:
            from bdbvhub import devskill

            stored = args.scores or devskill.reference_scores(
                args.parts,
                args.data,
                args.save_scores,
                args.before,
                args.config,
            )
            table = devskill.skill(
                stored,
                labels,
                args.data,
                args.reference,
                args.before,
                args.config,
            )
        else:
            table = devunit.skill(
                args.parts,
                labels,
                args.data,
                args.reference,
                args.before,
                args.config,
            )
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.out, index=False)
        print(f"Wrote {args.out}.")
        return 0
    if args.action == "score":
        from bdbvhub.reporting import ftcheck_scores

        (folder,) = args.parts
        out = ftcheck_scores.store(folder, args.data, args.out, args.config)
        print(f"Wrote {out}.")
        return 0
    from bdbvhub.reporting import ftcheck_report

    tables = ftcheck_report.skill_tables(
        args.parts, args.data, args.reference, args.config
    )
    out = ftcheck_report.write_report(
        tables,
        args.out,
        args.reference,
        args.checkpoint or finetuned_label(),
        args.root,
    )
    print(f"Wrote {out}.")
    return 0


def _live_checkpoint(args: argparse.Namespace) -> int:
    from nowcastfoundation.live_checkpoint import LIVE_RUN
    from nowcastfoundation.live_checkpoint_page import docs_page

    path = Path(args.scores)
    # The Pages step leaves an empty file when the branch has no table.
    has = path.is_file() and path.stat().st_size > 0
    scores = pd.read_csv(path) if has else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(docs_page(scores, args.run or LIVE_RUN))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments. Defaults to `sys.argv[1:]`.

    Returns
    -------
    int
        Exit status.

    Examples
    --------
    From the shell, download the data, forecast with the random walk
    nowcast and write its hub file under `output/submission/`:

        bdbvhub data
        bdbvhub nowcast --model randomwalknowcast --vintage latest
        bdbvhub <command> --help

    The same from Python:

    >>> from bdbvhub.cli import main
    >>> main(["nowcast", "--model", "randomwalknowcast", "--vintage", "latest"])
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    # JAX logs its backend search at INFO, which is noise here.
    logging.getLogger("jax").setLevel(logging.WARNING)
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["validate"]:
        return validate_main(argv[1:])
    # For loaders called with no directory, as inside a renewal fit.
    tidy._DEFAULT_DATA_DIR = _data_root()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(_version())
        return 0
    if args.command is None:
        parser.error("a command is required")
    if args.command == "data":
        fetch_hub_data(args.raw, ref=args.ref)
        tables = build_tidy_data(args.raw, args.out)
        print(f"Tidy data written to {args.out} on {dt.date.today()}.")
        target = tables["target"]
        latest = str(target.loc[target["kind"] == "real", "vintage"].max())
        _print_coherence(coherence_summary(target, latest))
        return 0
    if args.command == "fit":
        return _fit(args)
    if args.command == "fit-store":
        if args.action == "archive":
            return _fit_store_archive(args)
        return store.command(args)
    if args.command == "plot-submission":
        return _plot_submission(args)
    if args.command == "coherence":
        return _coherence(args)
    if args.command == "truth-sensitivity":
        from nowcasteval.nowcast import truth_sensitivity, truth_skip

        conf = bt.load_config(args.config)
        target = load_target(args.data)
        got = truth_sensitivity(
            target,
            load_daily(args.data),
            skip=truth_skip(target.query("kind == 'real'"), conf),
        )
        text = (
            got["delays"].to_markdown(index=False)
            + "\n\n"
            + got["complete"].round(3).to_markdown(index=False)
            + "\n"
        )
        if args.out:
            Path(args.out).write_text(text)
        else:
            print(text)
        return 0
    if args.command == "rt-check":
        from bdbvhub.reporting.rtcheck import rt_check_from_fit

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rt_check_from_fit(args.fit, args.data))
        print(f"Wrote {out}")
        return 0
    if args.command == "plot-rt-submission":
        return _plot_rt_submission(args)
    if args.command == "plot-ppc":
        return _plot_ppc(args)
    if args.command == "backtest":
        return _backtest(args)
    if args.command == "nowcast":
        return _nowcast(args)
    if args.command == "zone-backtest":
        return _zone_backtest(args)
    if args.command == "pairing-sensitivity":
        return _pairing_sensitivity(args, str(_data_root()))
    if args.command == "live-checkpoint":
        return _live_checkpoint(args)
    if args.command == "ft-check":
        return _ft_check(args)
    if args.command == "digest":
        from bdbvhub.store.digest import backtest_digest, model_digest

        if args.model:
            print(model_digest(args.model, args.root, args.extra, args.text))
        else:
            print(backtest_digest(args.root, args.extra, args.text))
        return 0
    if args.command == "concat-results":
        return _concat_results(args)
    if args.command == "score":
        return _score(args)
    if args.command == "metadata":
        return _metadata(args)
    if args.command == "bvd":  # pragma: no cover - network
        return _bvd(args)
    if args.command == "chronos-copula":
        return _chronos_copula(args)
    if args.command == "finetuned-checkpoint":
        from nowcastfoundation.forecaster import (
            finetuned_checkpoint,
            round_checkpoint,
        )

        if args.round:
            # The round's own release, never another checkpoint.
            try:
                print(round_checkpoint(args.round).tag)
            except (LookupError, ValueError) as err:
                print(f"error: {err}", file=sys.stderr)
                return 1
            return 0
        print(finetuned_checkpoint().hash)
        return 0
    if args.command == "hub-id":
        print(model_id(model_abbr_for(args.model, args.hub_toml)))
        return 0
    if args.command == "compare-hub":
        return _compare_hub(args)
    if args.command == "freeze-round":
        from bdbvhub.submission.rounds import freeze_round

        wrote = freeze_round(args.ledger, args.round)
        print(
            f"Round {args.round}: "
            + ("page frozen." if wrote else "already frozen.")
        )
        return 0
    from bdbvhub.reporting.report import make_report

    make_report(
        figures=args.figures,
        generated=args.generated,
        data_dir=_data_root(),
        store=args.store,
    )
    from bdbvhub.submission.rounds import make_round_pages

    done = make_round_pages(args.ledger)
    print(f"Round pages: {len(done)} submitted rounds.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
