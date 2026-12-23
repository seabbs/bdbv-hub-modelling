r"""Compare Mantis 2 with our models and zero-shot Chronos-3 (SI).

Every model forecasts the same tasks from weekly counts released weekly,
the only cadence Mantis 2 takes, on two inputs:

- `complete`: the weeks the random walk would start from, at least 95%
  reported, with the later weeks left out. The delays are not needed.
- `triangle`: every week, with each place's counts by report lag, as our
  fine-tuned model is given them.

The models are Mantis 2, the Chronos-2 it was trained from, and zero-shot
and fine-tuned Chronos-3 at each size. Scores are the WIS over Mantis 2's
21 quantile levels, on the forecasts every model made, relative to the
random walk nowcast. Run from the repository root:

    export PYTHONPATH=paper RUN=paper/scripts/mantis_comparison.py
    python $RUN forecast ebola --model mantis2_complete --out DIR
    python $RUN forecast synthetic --model mantis2_complete --out DIR \
        --sims SIM_DIR --outbreaks 100
    python $RUN score DIR/*.csv.gz --out CSV --table MD

The workflow's rules `mantis_forecasts` and `mantis_comparison` run it. A
development run reads the validation simulations, which chose the
fine-tuned models' checkpoints, the German development half and the Ebola
rounds before the first prospective one (`--before`); only a paper run
reads the test simulations, the German test period (`--held-out`) and
every Ebola round.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from nowcasteval.marginals import forecast_quantiles
from nowcasteval.scoring import score_quantiles
from nowcastutils.base import ForecastModel, ForecastTask, get_model

ROOT: Final = Path(__file__).resolve().parents[2]

LEVELS: Final = (0.01, *np.round(np.arange(0.05, 0.951, 0.05), 2), 0.99)
"""Mantis 2's quantile levels, which every model has as its own."""

SATURDAY: Final = 5
"""The weekday the hub's weeks end on."""

REFERENCE: Final = "randomwalknowcast"
SIZES: Final = ("tiny", "mini", "base")
PLACES: Final = {
    ("synthetic", "provinces"): "strata",
    ("synthetic", "zones"): "nested strata",
    ("germany", "age"): "age groups",
}
"""What a simulated outbreak's levels are called: its strata are places
or age groups, under hub-style codes."""

STUDIES: Final = {
    "ebola": "Ebola",
    "germany": "Germany",
    "synthetic": "Simulated",
}
WAITING: Final = (
    "*Not yet available: waits on the forecasts of the Mantis 2 comparison, "
    "which the workflow's hosts make.*\n"
)
LABELS: Final = {
    REFERENCE: "Random walk nowcast",
    "mantis2": "Mantis 2",
    "chronos2": "Chronos-2, zero-shot",
    **{f"chronos3_{s}": f"Chronos-3 {s}, zero-shot" for s in SIZES},
    **{f"finetuned_{s}": f"Chronos-3 {s}, fine-tuned (ours)" for s in SIZES},
}
KEYS: Final = ("study", "model", "group", "vintage", "location", "level",
               "target_end_date")  # fmt: skip


def names() -> list[str]:
    """Return every model of the comparison, the reference first."""
    zero = [f"chronos3_{s}" for s in SIZES]
    both = [
        f"{m}_{x}"
        for m in ("mantis2", "chronos2", *zero)
        for x in ("complete", "triangle")
    ]
    return [REFERENCE, *both, *(f"finetuned_{s}_triangle" for s in SIZES)]


def build(name: str, finetuned: dict[str, str]) -> ForecastModel:
    """Return a model of the comparison.

    The Chronos-3 size of a zero-shot model is the process's
    (`CHRONOS_SIZE`), so one process runs one model.

    Parameters
    ----------
    name : str
        One of `names`.
    finetuned : dict
        Each size's fine-tuned checkpoint: a release, or a training
        segment's folder.
    """
    if name == REFERENCE:
        import nowcastbaselines.randomwalk  # noqa: F401  (registers it)

        return get_model(REFERENCE)
    from nowcastfoundation.backends.chronos2 import CHRONOS2, MANTIS2
    from nowcastfoundation.forecaster import (
        _zeroshot,
        local_checkpoint,
        resolve_checkpoint,
    )

    base, _, given = name.rpartition("_")
    checkpoint: Any = None
    if base in ("mantis2", "chronos2"):
        checkpoint = MANTIS2 if base == "mantis2" else CHRONOS2
    else:
        kind, size = base.split("_")
        os.environ["CHRONOS_SIZE"] = size
        if kind == "finetuned":
            spec = finetuned[size]
            checkpoint = (
                local_checkpoint(spec)
                if Path(spec).is_dir()
                else resolve_checkpoint(spec)
            )
    layout = "ragged" if given == "triangle" else given
    model = _zeroshot(name, layout, checkpoint=checkpoint)
    # The quantiles are each model's own, so nothing is drawn or coupled.
    return dataclasses.replace(model, source="weekly", coupling=False)


def dated(model: ForecastModel, task: ForecastTask) -> ForecastModel:
    """Return Mantis 2 told the ISO week a task's history starts in.

    It reads the time of year from that week. Any other model is as given.
    """
    from nowcastfoundation.backends.chronos2 import Chronos2Weights

    weights = getattr(model, "checkpoint", None)
    if not isinstance(weights, Chronos2Weights) or weights.name != "mantis2":
        return model
    run = model.for_task(task)
    rows, places, weeks = run._rows(task)
    first = run._triangle(rows, places, weeks[-1]).times[0]
    week = pd.Timestamp(first).isocalendar().week
    return dataclasses.replace(
        model, checkpoint=dataclasses.replace(weights, start_week=int(week))
    )


def _ebola(
    args: argparse.Namespace,
) -> Iterator[tuple[str, list[ForecastTask], pd.DataFrame, Any]]:
    """Give the Ebola rounds' tasks and their truth."""
    from nowcastbdbv.backtest import development_tasks, rounds_before
    from nowcastbdbv.data.tidy import load_daily, load_delays, load_target
    from nowcasteval.backtest import load_config
    from nowcasteval.nowcast import resolve_truth_delay, rolling_truth

    data = ROOT / "data"
    config = load_config(ROOT / "packages/nowcastbdbv/config/backtest.toml")
    target = load_target(data)
    tasks = rounds_before(
        # Without the health zones, which the random walk nowcast is not
        # scored on: one block of the country and its provinces.
        development_tasks(
            target, load_delays(data), config, daily=load_daily(data)
        ),
        args.before,
    )
    truth = rolling_truth(target, resolve_truth_delay(config, target))
    yield "ebola", tasks, truth, None


def _germany(
    args: argparse.Namespace,
) -> Iterator[tuple[str, list[ForecastTask], pd.DataFrame, Any]]:
    """Give the German nowcast dates that end a hub week, and their truth.

    A Saturday's 7-day sums are hub weeks, so these dates need no shift.
    The data are the releases of Saturdays only, as weekly reporting has
    them. The states and the age groups are a task each, with Germany in
    both and scored from the first.
    """
    from nowcasteval.nowcast import rolling_truth
    from nowcastgermany.data import (
        hub_target,
        hub_triangle,
        nowcast_tasks,
        within_delay,
    )
    from nowcastgermany.evaluation import (
        _german,
        load_germany_config,
        nowcast_dates,
    )

    config = load_germany_config(args.germany_config)
    triangle = hub_triangle(args.germany_data / Path(config.triangle).name)
    weekly = pd.to_datetime(triangle["report_date"]).dt.day_of_week == SATURDAY
    # Back to the truth's delay, and up to four weeks ahead.
    horizons = tuple(range(-28, 29, 7))
    dates = [
        d
        for d in nowcast_dates(config, held_out=args.held_out)
        if pd.Timestamp(d).weekday() == SATURDAY
    ]
    ends = sorted(
        {
            (pd.Timestamp(d) + pd.Timedelta(days=h)).date().isoformat()
            for d in dates
            for h in horizons
        }
    )
    truth = rolling_truth(hub_target(triangle, ends), config.truth_delay)
    truth = truth.dropna(subset=["truth"])
    if not args.held_out:
        # A target in the test period is not development data.
        truth = truth.loc[truth["target_end_date"] < config.split_date]
    # The models see the counts the truth holds, as the German study's do.
    releases = within_delay(triangle.loc[weekly], config.truth_delay)

    def fit(
        model: ForecastModel, task: ForecastTask
    ) -> tuple[ForecastModel, ForecastTask]:
        return _german(model), task

    for date in dates:
        states, ages = nowcast_tasks(
            releases,
            date,
            config.n_samples,
            config.seed,
            horizons,
            config.truth_delay,
        )
        yield "states", [states], truth, fit
        yield "ages", [ages], truth.loc[truth["location"] != "DE"], fit


def _synthetic(
    args: argparse.Namespace,
) -> Iterator[tuple[str, list[ForecastTask], pd.DataFrame, Any]]:
    """Give each simulated outbreak's tasks and its final counts."""
    from paperdata.synthetic_runner import (
        aggregation_model,
        first_draws,
        further_outbreaks,
        hub_codes,
        model_task,
        outbreak_model,
        outbreak_tasks,
        simulation_files,
        truth_table,
    )

    files = (
        simulation_files(args.sims, args.seeds)[0]
        if args.seeds
        else sorted(args.sims.glob("counts-*.csv.gz"))
    )
    counts = first_draws(pd.concat([pd.read_csv(f) for f in files]))
    chosen = further_outbreaks(counts["outbreak"].unique(), args.outbreaks)
    kept = counts.loc[counts["outbreak"].isin(chosen)]
    for name, rows in kept.groupby("outbreak"):
        mine = hub_codes(rows)

        def fit(
            model: ForecastModel, task: ForecastTask, mine: pd.DataFrame = mine
        ) -> tuple[ForecastModel, ForecastTask]:
            weekly = aggregation_model(model, "weekly_counts")
            return outbreak_model(weekly, mine), model_task(weekly, task)

        tasks = outbreak_tasks(
            mine, str(name), args.origins, aggregation="weekly_counts"
        )
        yield str(name), tasks, truth_table(mine, "weekly_counts"), fit


def _level(location: str, study: str) -> str:
    """Return a location's level, a code's or a German place's."""
    if study == "germany":
        from nowcastgermany.data import level

        return level(location)
    return ("national", "provinces", "zones")[min(location.count("-"), 2)]


def forecast(args: argparse.Namespace) -> None:
    """Score one model's forecasts of one study and write them."""
    finetuned = dict(p.split("=", 1) for p in args.finetuned)
    model = build(args.model, finetuned)
    study = {
        "ebola": _ebola,
        "germany": _germany,
        "synthetic": _synthetic,
    }[args.study]
    frames = []
    for group, tasks, truth, fit in study(args):
        for task in tasks:
            mine, own = (model, task) if fit is None else fit(model, task)
            if args.study != "synthetic":
                # A simulated outbreak has no season.
                mine = dated(mine, own)
            got = forecast_quantiles(mine, own, LEVELS)
            if got.empty:
                continue
            on = ["location", "target_end_date"]
            if args.study == "germany":
                from nowcastgermany.data import _place

                got = got.assign(location=got["location"].map(_place))
            got = got.assign(target_end_date=got["target_end_date"].astype(str))
            known = truth[[*on, "truth"]].astype({"target_end_date": str})
            if args.study == "synthetic":
                # A week the simulation has no row for had no cases.
                known = (
                    got[on].drop_duplicates().merge(known, on=on, how="left")
                )
                known["truth"] = known["truth"].fillna(0.0)
            scores = score_quantiles(
                got, known, ["model", "vintage", *on], LEVELS
            )
            log = score_quantiles(
                got.assign(value=np.log1p(got["value"].clip(lower=0))),
                known.assign(truth=np.log1p(known["truth"])),
                ["model", "vintage", *on],
                LEVELS,
            )
            scores["log_wis"] = log["wis"].to_numpy()
            frames.append(scores.assign(study=args.study, group=group))
    if not frames:
        raise ValueError(f"{args.model} forecast no task of {args.study}.")
    out = pd.concat(frames, ignore_index=True)
    out["level"] = [_level(x, args.study) for x in out["location"]]
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / f"{args.study}-{args.model}.csv.gz", index=False)
    print(f"{args.study} {args.model}: {len(out)} forecasts scored")


def table(scores: pd.DataFrame) -> pd.DataFrame:
    """Return each model's scores relative to the reference.

    On the forecasts every model made, by study, level and part of the
    horizon: the nowcast (weeks to the reference week) and the forecast.

    Parameters
    ----------
    scores : pandas.DataFrame
        The rows `forecast` writes, of every model.

    Returns
    -------
    pandas.DataFrame
    """
    on = [k for k in KEYS if k != "model"]
    frames = []
    for study, rows in scores.groupby("study"):
        n_models = rows["model"].nunique()
        shared = rows.groupby(on)["model"].transform("nunique") == n_models
        rows = rows.loc[shared].assign(
            part=lambda d: np.where(d["horizon"] <= 0, "nowcast", "forecast")
        )
        for frame in (rows.assign(part="all"), rows):
            mean = frame.groupby(["level", "part", "model"])[
                ["wis", "log_wis", "coverage_50", "coverage_90"]
            ].mean()
            size = frame.groupby(["level", "part", "model"]).size()
            base = mean.xs(REFERENCE, level="model")
            for col in ("wis", "log_wis"):
                mean[f"rel_{col}"] = (
                    mean[col]
                    / base[col]
                    .reindex(mean.index.droplevel("model"))
                    .to_numpy()
                )
            mean["n"] = size
            frames.append(mean.reset_index().assign(study=study))
    out = pd.concat(frames, ignore_index=True)
    order = {m: i for i, m in enumerate(names())}
    return out.sort_values(
        ["study", "level", "part", "model"],
        key=lambda c: c.map(order) if c.name == "model" else c,
    ).reset_index(drop=True)


def _ratio(value: float) -> str:
    """Return a relative score to two decimals, a very large one as such."""
    if np.isnan(value):
        return ""
    return ">1000" if value > 1000 else f"{value:.2f}"


def markdown(scores: pd.DataFrame, part: str = "all") -> str:
    """Return the SI's table: relative WIS on the log and natural scales.

    A row for each model, and for each study and level a column giving the
    log scale's ratio, then the natural scale's.

    Parameters
    ----------
    scores : pandas.DataFrame
        The rows of `table`.
    part : str
        `all`, `nowcast` or `forecast`.
    """
    rows = scores.loc[scores["part"] == part]
    columns = list(rows.groupby(["study", "level"], sort=True).groups)
    ratios = rows.set_index(["study", "level", "model"])
    counts = rows.groupby(["study", "level"])["n"].first()
    heads = [
        f"{STUDIES[study]}, {PLACES.get((study, level), level)} "
        f"(n = {counts[study, level]:,})"
        for study, level in columns
    ]
    lines = [
        "| " + " | ".join(["Model", "Input", *heads]) + " |",
        "|" + "---|" * (2 + len(heads)),
    ]
    present = set(rows["model"])
    for name in (n for n in names() if n in present):
        base, _, given = name.rpartition("_")
        cells = [LABELS[base or name], (given if base else "triangle").title()]
        for study, level in columns:
            if (study, level, name) not in ratios.index:
                cells.append("")
                continue
            row = ratios.loc[(study, level, name)]
            cells.append(f"{_ratio(row.rel_log_wis)} / {_ratio(row.rel_wis)}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("forecast", help="score one model on one study")
    one.add_argument("study", choices=("ebola", "germany", "synthetic"))
    one.add_argument("--model", required=True, choices=names())
    one.add_argument("--out", type=Path, required=True)
    one.add_argument(
        "--before", help="score the Ebola rounds before this one only"
    )
    one.add_argument("--sims", type=Path)
    one.add_argument(
        "--germany-data", type=Path, default=ROOT / "data/raw/germany"
    )
    one.add_argument(
        "--germany-config",
        type=Path,
        default=ROOT / "packages/nowcastgermany/config/germany.toml",
    )
    one.add_argument(
        "--held-out",
        action="store_true",
        help="score the German test period: the paper run only",
    )
    one.add_argument(
        "--seeds", type=int, nargs="+", help="read these batches of --sims"
    )
    one.add_argument("--outbreaks", type=int, default=100)
    one.add_argument("--origins", type=int, default=2)
    one.add_argument(
        "--finetuned",
        nargs="*",
        default=[
            "tiny=checkpoint-tiny-finetuned",
            "mini=checkpoint-mini-finetuned",
            # Until the base run's Chronos-3 checkpoint is released, the one
            # its hub submission loaded, part way through training.
            "base=foundation-hub-submission-2026-12-26",
        ],
        help="each size's checkpoint, SIZE=RELEASE or SIZE=FOLDER",
    )
    all_ = sub.add_parser("score", help="gather the models into one table")
    all_.add_argument("files", type=Path, nargs="*")
    all_.add_argument("--out", type=Path, required=True)
    all_.add_argument("--table", type=Path, help="the SI's Markdown table")
    get = sub.add_parser("weights", help="download Mantis 2 and Chronos-2")
    get.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.command == "forecast":
        forecast(args)
        return
    if args.command == "weights":
        from nowcastfoundation.backends.chronos2 import fetch

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(fetch(), indent=2) + "\n")
        return
    files = args.files
    if not files:
        pd.DataFrame(columns=[*KEYS, "wis", "log_wis"]).to_csv(
            args.out, index=False
        )
        if args.table:
            args.table.write_text(WAITING)
        return
    out = table(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    out.to_csv(args.out, index=False)
    if args.table:
        args.table.write_text(markdown(out))
    for part in ("all", "nowcast", "forecast"):
        print(f"{part}\n\n{markdown(out, part)}")


if __name__ == "__main__":
    main()
