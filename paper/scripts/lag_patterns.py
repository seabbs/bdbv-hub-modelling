r"""Compare the lag series given to the synthetic reporting model (SI).

The model is one fine-tuned checkpoint, given every lag (`all`, as it was
trained) or fewer lag series a place (`PATTERNS`), with no further
training. Every pattern forecasts the same tasks from daily counts with
the same maximum delay and last complete date, so only the lag series
differ. The studies differ in when releases fall:

- `weekly`: simulated outbreaks released weekly;
- `daily`: the same outbreaks at the same origins, released daily;
- `ebola`: the Ebola hub's weekly releases, country and provinces;
- `germany`: the German hub's daily releases, country and states.

Scores are the WIS over the hub's quantile levels, relative to every lag.
Run from the repository root:

    export PYTHONPATH=paper RUN=paper/scripts/lag_patterns.py
    python $RUN forecast ebola --pattern merge --before DATE --out DIR
    python $RUN forecast weekly --pattern merge --sims SIM_DIR --out DIR
    python $RUN score DIR/*.csv.gz --out CSV --table MD

Only development data are read: the validation simulations, the Ebola
rounds before `--before` and the German development half.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from nowcasteval.marginals import forecast_quantiles
from nowcasteval.scoring import QUANTILE_LEVELS, score_quantiles
from nowcastfoundation.forecaster import FoundationModel, LagPattern
from nowcastutils.base import ForecastTask

ROOT: Final = Path(__file__).resolve().parents[2]

PATTERNS: Final = {
    "all": LagPattern(),
    "skip": LagPattern(step=7),
    "dense-skip": LagPattern(step=7, dense=7),
    "merge": LagPattern(step=7, merge=True),
    "dense-merge": LagPattern(step=7, dense=7, merge=True),
    "tail": LagPattern(starts=tuple(range(15)), merge=True),
    "widening": LagPattern(starts=(0, 1, 2, 4, 8, 16, 32, 64), merge=True),
}
"""The lag series compared, every lag first."""

LABELS: Final = {
    "all": "Every lag",
    "skip": "Every seventh lag",
    "dense-skip": "Every lag to 6 days, then every seventh",
    "merge": "Weeks of lags merged",
    "dense-merge": "Every lag to 6 days, then weeks merged",
    "tail": "Every lag to 13 days, then the rest merged",
    "widening": "Merged in widening groups of lags",
}

STUDIES: Final = {
    "weekly": "Simulated, weekly releases",
    "ebola": "Ebola, weekly releases",
    "daily": "Simulated, daily releases",
    "germany": "Germany, daily releases",
}

KEYS: Final = ("study", "group", "vintage", "location", "target_end_date")

Study = Iterator[tuple[str, FoundationModel, list[ForecastTask], pd.DataFrame]]


def build(pattern: str, size: str, checkpoint: str) -> FoundationModel:
    """Return the checkpoint's model given a pattern's lag series.

    Its quantiles are its own, so nothing is drawn or coupled.
    """
    from nowcastfoundation.forecaster import (
        _zeroshot,
        local_checkpoint,
        resolve_checkpoint,
    )

    os.environ["CHRONOS_SIZE"] = size
    weights = (
        local_checkpoint(checkpoint)
        if Path(checkpoint).is_dir()
        else resolve_checkpoint(checkpoint)
    )
    return dataclasses.replace(
        _zeroshot(pattern, checkpoint=weights),
        coupling=False,
        lag_pattern=PATTERNS[pattern],
    )


def _spread[T](items: Sequence[T], n: int | None) -> list[T]:
    """Return `n` of the items spread evenly over them, or all of them."""
    if n is None or len(items) <= n:
        return list(items)
    at = np.linspace(0, len(items) - 1, n)
    return [items[round(i)] for i in at]


def _simulated(args: argparse.Namespace, model: FoundationModel) -> Study:
    """Give each simulated outbreak's tasks and its final counts."""
    from paperdata.synthetic_runner import (
        aggregation_model,
        first_draws,
        further_outbreaks,
        hub_codes,
        outbreak_model,
        outbreak_tasks,
        truth_table,
    )

    aggregation = {"weekly": "weekly", "daily": "weekly_daily_releases"}[
        args.study
    ]
    files = sorted(args.sims.glob("counts-*.csv.gz"))
    counts = first_draws(pd.concat([pd.read_csv(f) for f in files]))
    places = counts.groupby("outbreak")["location"].nunique()
    if args.max_places is not None:
        places = places.loc[places <= args.max_places]
    chosen = further_outbreaks(places.index, args.outbreaks)
    kept = counts.loc[counts["outbreak"].isin(chosen)]
    for name, rows in kept.groupby("outbreak"):
        mine = hub_codes(rows)
        yield (
            str(name),
            outbreak_model(aggregation_model(model, aggregation), mine),
            outbreak_tasks(
                mine, str(name), args.origins, aggregation=aggregation
            ),
            truth_table(mine, aggregation),
        )


def _ebola(args: argparse.Namespace, model: FoundationModel) -> Study:
    """Give the Ebola rounds' tasks, country and provinces, and truth."""
    from nowcastbdbv.backtest import development_tasks, rounds_before
    from nowcastbdbv.data.tidy import load_daily, load_delays, load_target
    from nowcasteval.backtest import load_config
    from nowcasteval.nowcast import resolve_truth_delay, rolling_truth

    data = args.ebola_data
    config = load_config(ROOT / "packages/nowcastbdbv/config/backtest.toml")
    target = load_target(data)
    tasks = rounds_before(
        development_tasks(
            target, load_delays(data), config, daily=load_daily(data)
        ),
        args.before,
    )
    truth = rolling_truth(target, resolve_truth_delay(config, target))
    yield "ebola", model, _spread(tasks, args.dates), truth


def _germany(args: argparse.Namespace, model: FoundationModel) -> Study:
    """Give the German development dates' tasks for the states, and truth."""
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

    config = load_germany_config(
        ROOT / "packages/nowcastgermany/config/germany.toml"
    )
    triangle = hub_triangle(args.germany_data / Path(config.triangle).name)
    dates = _spread(nowcast_dates(config, held_out=False), args.dates)
    # Whole weeks back over the hub's nowcast horizons.
    horizons = tuple(range(-28, 1, 7))
    ends = sorted(
        {
            (pd.Timestamp(d) + pd.Timedelta(days=h)).date().isoformat()
            for d in dates
            for h in horizons
        }
    )
    truth = rolling_truth(hub_target(triangle, ends), config.truth_delay)
    truth = truth.dropna(subset=["truth"])
    releases = within_delay(triangle, config.truth_delay)
    for date in dates:
        states, _ = nowcast_tasks(
            releases,
            date,
            config.n_samples,
            config.seed,
            horizons,
            config.truth_delay,
        )
        yield "states", _german(model), [states], truth


def _level(location: str) -> str:
    """Return whether a location is the country or below it."""
    return "strata" if "-" in location else "national"


def forecast(args: argparse.Namespace) -> None:
    """Score one pattern's forecasts of one study and write them."""
    from nowcastfoundation.forecaster import _chronos

    model = build(args.pattern, args.size, args.checkpoint)
    # Loaded first, so the seconds are the forecasts' alone.
    _chronos(model.checkpoint)
    study = {"ebola": _ebola, "germany": _germany}.get(args.study, _simulated)
    on = ["location", "target_end_date"]
    frames = []
    for group, mine, tasks, truth in study(args, model):
        for task in tasks:
            start = time.monotonic()
            got = forecast_quantiles(mine, task, QUANTILE_LEVELS)
            seconds = time.monotonic() - start
            if got.empty:
                continue
            if args.study == "germany":
                from nowcastgermany.data import _place

                got = got.assign(location=got["location"].map(_place))
            got = got.assign(target_end_date=got["target_end_date"].astype(str))
            known = truth[[*on, "truth"]].astype({"target_end_date": str})
            if args.study in ("weekly", "daily"):
                # A week the simulation has no row for had no cases.
                known = (
                    got[on].drop_duplicates().merge(known, on=on, how="left")
                )
                known["truth"] = known["truth"].fillna(0.0)
            by = ["model", "vintage", *on]
            scores = score_quantiles(got, known, by, QUANTILE_LEVELS)
            log = score_quantiles(
                got.assign(value=np.log1p(got["value"].clip(lower=0))),
                known.assign(truth=np.log1p(known["truth"])),
                by,
                QUANTILE_LEVELS,
            )
            frames.append(
                scores.assign(
                    log_wis=log["wis"].to_numpy(),
                    study=args.study,
                    group=group,
                    series=int(mine.block_sizes(task)["series"].max()),
                    seconds=seconds,
                )
            )
    if not frames:
        raise ValueError(f"{args.pattern} forecast no task of {args.study}.")
    out = pd.concat(frames, ignore_index=True)
    out["level"] = [_level(x) for x in out["location"]]
    args.out.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out / f"{args.study}-{args.pattern}.csv.gz", index=False)
    print(f"{args.study} {args.pattern}: {len(out)} forecasts scored")


def table(
    scores: pd.DataFrame, draws: int = 1000, seed: int = 1
) -> pd.DataFrame:
    """Return each pattern's cost and scores relative to every lag.

    On the forecasts every pattern made. The 90% interval of a relative
    score resamples whole outbreaks, or whole nowcast dates in the case
    studies, as the forecasts of one share their data.

    Parameters
    ----------
    scores : pandas.DataFrame
        The rows `forecast` writes, of every pattern.
    draws, seed : int
        Resamples, and their seed.

    Returns
    -------
    pandas.DataFrame
        A row per study, level and pattern, `all` among the levels.
    """
    rng = np.random.default_rng(seed)
    order = list(PATTERNS)
    out = []
    for study, rows in scores.groupby("study"):
        models = [m for m in order if m in set(rows["model"])]
        shared = rows.groupby(list(KEYS))["model"].transform("nunique")
        rows = rows.loc[shared == len(models)]
        tasks = rows.drop_duplicates(["model", "group", "vintage"])
        cost = tasks.groupby("model")[["series", "seconds"]].mean()
        rows = rows.assign(
            unit=rows["group"]
            if study in ("weekly", "daily")
            else rows["vintage"]
        )
        for level in ("all", "national", "strata"):
            part = rows if level == "all" else rows.loc[rows["level"] == level]
            if part.empty:
                continue
            row: dict[str, dict[str, float]] = {m: {} for m in models}
            for col in ("wis", "log_wis"):
                sums = part.pivot_table(
                    index="unit", columns="model", values=col, aggfunc="sum"
                )[models].to_numpy()
                at = rng.integers(len(sums), size=(draws, len(sums)))
                drawn = sums[at].sum(axis=1)
                ratios = drawn / drawn[:, [0]]
                low, high = np.quantile(ratios, (0.05, 0.95), axis=0)
                rel = sums.sum(axis=0) / sums[:, 0].sum()
                for i, m in enumerate(models):
                    row[m] |= {
                        f"rel_{col}": rel[i],
                        f"rel_{col}_low": low[i],
                        f"rel_{col}_high": high[i],
                    }
            cover = part.groupby("model")[["coverage_50", "coverage_90"]].mean()
            for m in models:
                out.append(
                    {
                        "study": study,
                        "level": level,
                        "pattern": m,
                        "n": len(part) // len(models),
                        "units": part["unit"].nunique(),
                        **row[m],
                        **cover.loc[m],
                        **cost.loc[m],
                    }
                )
    return pd.DataFrame(out)


def markdown(scores: pd.DataFrame) -> str:
    """Return the SI's table: a row per pattern, a pair of columns a study.

    Parameters
    ----------
    scores : pandas.DataFrame
        The rows of `table`.
    """
    rows = scores.loc[scores["level"] == "all"].set_index(["study", "pattern"])
    studies = [s for s in STUDIES if s in rows.index.get_level_values(0)]
    heads = [
        f"{STUDIES[s]} (n = {int(rows.loc[(s, 'all'), 'n']):,})"
        for s in studies
    ]
    lines = [
        "| " + " | ".join(["Lag series", *heads]) + " |",
        "|" + "---|" * (1 + len(heads)),
    ]
    run = set(rows.index.get_level_values(1))
    for pattern, label in LABELS.items():
        if pattern not in run:
            continue
        cells = [label]
        for s in studies:
            if (s, pattern) not in rows.index:
                cells.append("")
                continue
            r = rows.loc[(s, pattern)]
            share = r["series"] / rows.loc[(s, "all"), "series"]
            score = f"{r['rel_log_wis']:.2f}"
            if pattern != "all":
                score += (
                    f" ({r['rel_log_wis_low']:.2f} to "
                    f"{r['rel_log_wis_high']:.2f})"
                )
            cells.append(f"{score} / {r['rel_wis']:.2f} / {share:.0%}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("forecast", help="score one pattern on one study")
    one.add_argument("study", choices=tuple(STUDIES))
    one.add_argument("--pattern", required=True, choices=tuple(PATTERNS))
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--size", default="base")
    one.add_argument(
        "--checkpoint",
        default="foundation-hub-submission-2026-12-26",
        help="the fine-tuned checkpoint, a release or a folder",
    )
    one.add_argument("--sims", type=Path)
    one.add_argument("--outbreaks", type=int, default=100)
    one.add_argument("--origins", type=int, default=2)
    one.add_argument(
        "--max-places", type=int, help="leave out larger simulated outbreaks"
    )
    one.add_argument("--ebola-data", type=Path, default=ROOT / "data")
    one.add_argument("--before", help="score the Ebola rounds before this one")
    one.add_argument(
        "--germany-data", type=Path, default=ROOT / "data/raw/germany"
    )
    one.add_argument(
        "--dates",
        type=int,
        help="case-study nowcast dates, spread evenly (every one by default)",
    )
    all_ = sub.add_parser("score", help="gather the patterns into one table")
    all_.add_argument("files", type=Path, nargs="+")
    all_.add_argument("--out", type=Path, required=True)
    all_.add_argument("--table", type=Path, help="the SI's Markdown table")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.command == "forecast":
        forecast(args)
        return
    files = [pd.read_csv(f) for f in args.files]
    out = table(pd.concat(files, ignore_index=True))
    out.to_csv(args.out, index=False)
    if args.table:
        args.table.write_text(markdown(out))
    print(markdown(out))


if __name__ == "__main__":
    main()
