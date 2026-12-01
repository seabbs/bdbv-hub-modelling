"""Ebola development scores for the fine-tuning dashboard.

The fine-tuning workflow scores each run's saved checkpoints on the
Ebola hub's development rounds beside the random walk nowcast and
zero-shot Chronos-2, as it scores the German development half. The
forecasts are the BDBV check's (`bdbvhub.ftcheck.forecast`): every
release with a later one, one model to a folder. From those:

- `development`: the releases of rounds before the test part's first
  round (`heldout.ebola_from` in paper/workflow/config.yaml), every
  release while it is unset.
- `unit_rows`, `write_unit`, `unit`: each forecast as the dashboard's
  quantile files (`flowlib.dashboard.nowcasts`), one file a release, on
  the hub's targets (weeks -4 to +3 from the release's round), each week
  against its truth: the first release at least `truth_delay` days after
  it ends (packages/nowcastbdbv/config/backtest.toml, 42 days).
- `skill_rows`, `skill`: each model's and checkpoint's pairwise relative
  CRPS and log CRPS on the forecasts it shares with the others
  (`nowcasteval.scoring.pairwise_skill`), scaled to the random walk
  nowcast, over every place and by level.

No release of the test part is written or scored.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from nowcastutils.dates import reference_date_for_vintage

__all__ = [
    "QUANTILES",
    "TARGET",
    "TRUTH_FILE",
    "UNIT",
    "development",
    "first_release",
    "relabel",
    "round_of",
    "skill",
    "skill_rows",
    "unit",
    "unit_rows",
    "write_unit",
]

UNIT: Final = "ebola-hub"
"""The Ebola units' folder in a scoring cache, as the German units'
`germany-days`."""
TARGET: Final = "weekly"
"""The dashboard's target name for the hub's weekly counts."""
QUANTILES: Final = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
"""The dashboard's seven levels and the 90% interval's ends."""
TRUTH_FILE: Final = "truth.csv.gz"
"""The truth context beside a unit's label folders, as the German units'."""
HORIZONS: Final = (-4, 3)
"""The hub's horizons, weeks from a round's reference date."""
LEVELS: Final = {0: "national", 1: "provinces"}
"""Place levels by the dashes in the code; deeper places are left out."""
METRICS: Final = ("crps", "log_crps")
MATCH: Final = (
    "origin",
    "target",
    "truth_vintage",
    "location",
    "target_end_date",
)
"""What makes two models' scores the same forecast (`ftcheck_report`)."""
COLUMNS: Final = [
    "model",
    "target",
    "origin",
    "location",
    "target_end_date",
    "horizon",
    "quantile",
    "value",
    "truth",
    "truth_vintage",
]


def round_of(release: str) -> str:
    """Return the hub round a release feeds, its reference date."""
    return f"{reference_date_for_vintage(str(release)):%Y-%m-%d}"


def first_release(round_: str) -> str:
    """Return the first release day that feeds round `round_` or later.

    The round before closes on the Tuesday eleven days before `round_`'s
    Saturday, so a release from the Wednesday after feeds `round_`.
    """
    day = pd.Timestamp(round_) - pd.Timedelta(days=10)
    return f"{day:%Y-%m-%d}"


def development(releases: Iterable[str], before: str | None) -> list[str]:
    """Return the releases of rounds before `before`, all if it is None."""
    return [r for r in releases if before is None or round_of(r) < str(before)]


def unit_rows(
    samples: pd.DataFrame,
    truth: pd.DataFrame,
    before: str | None = None,
    horizons: tuple[int, int] = HORIZONS,
) -> pd.DataFrame:
    """Return forecasts as the dashboard's quantile rows.

    Parameters
    ----------
    samples : pandas.DataFrame
        `ReleaseForecasts.samples`: `model`, `origin`, `location`,
        `target_end_date`, `sample` and `value`.
    truth : pandas.DataFrame
        Each week's truth (`nowcasteval.nowcast.rolling_truth`):
        `location`, `target_end_date`, `truth` and `truth_vintage`.
    before : str, optional
        The test part's first round; releases of it and later are left
        out (`development`).
    horizons : tuple of int
        The hub's first and last week from a release's round.

    Returns
    -------
    pandas.DataFrame
        `COLUMNS`: one row per model, release, place, week and level of
        `QUANTILES` (as text, `0.025`), the horizon in days from the
        release, and the truth where a release has reached it.
    """
    s = samples.astype({"origin": str, "target_end_date": str})
    s = s.loc[s["origin"].isin(development(s["origin"].unique(), before))]
    rounds = {o: pd.Timestamp(round_of(o)) for o in s["origin"].unique()}
    week = pd.to_datetime(s["target_end_date"])
    ahead = (week - s["origin"].map(rounds)).dt.days // 7
    s = s.loc[ahead.between(*horizons)]
    keys = ["model", "origin", "location", "target_end_date"]
    q = s.groupby(keys)["value"].quantile(np.array(QUANTILES)).reset_index()
    q = q.rename(columns={f"level_{len(keys)}": "quantile"})
    q["quantile"] = q["quantile"].map(lambda p: f"{p:g}")
    q["horizon"] = (
        pd.to_datetime(q["target_end_date"]) - pd.to_datetime(q["origin"])
    ).dt.days
    t = truth[["location", "target_end_date", "truth", "truth_vintage"]]
    q = q.merge(
        t.astype({"target_end_date": str}),
        on=["location", "target_end_date"],
        how="left",
    )
    rows: pd.DataFrame = q.assign(target=TARGET).reindex(columns=COLUMNS)
    return rows


def write_unit(
    rows: pd.DataFrame, truth: pd.DataFrame, out: Path | str
) -> list[Path]:
    """Write a label's unit: one file a release, the truth beside it.

    `out` is the label's folder (`<cache>/ebola-hub/<label>`); its files of
    releases `rows` no longer holds go. The truth context is written to
    its parent as `TRUTH_FILE`. Returns the files written.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    keep = set()
    for origin, part in rows.groupby("origin"):
        path = out / f"{origin}.csv.gz"
        tmp = path.with_name(f".{path.name}.tmp")
        part.to_csv(tmp, index=False, compression="gzip")
        tmp.replace(path)
        keep.add(path)
    for old in out.glob("*.csv.gz"):
        if old not in keep:
            old.unlink()
    context = truth.assign(target=TARGET)[
        ["location", "target", "target_end_date", "truth", "truth_vintage"]
    ]
    context.to_csv(out.parent / TRUTH_FILE, index=False, compression="gzip")
    return sorted(keep)


def _level(location: pd.Series) -> pd.Series:
    return location.str.count("-").map(LEVELS)


def skill_rows(
    scores: pd.DataFrame,
    reference: str,
    before: str | None = None,
    horizons: tuple[int, int] = HORIZONS,
) -> pd.DataFrame:
    """Return each model's pairwise relative skill, overall and by level.

    Parameters
    ----------
    scores : pandas.DataFrame
        Complete-week scores (`score_releases`): `model`, the `MATCH`
        columns and the `METRICS`.
    reference : str
        The model the skills are scaled to.
    before, horizons
        As for `unit_rows`.

    Returns
    -------
    pandas.DataFrame
        `level` (`all`, `national`, `provinces`), `model`, `rel_crps`,
        `rel_log_crps`, the mean `crps` and `log_crps`, `n` (the model's
        forecasts) and its `first_origin` and `last_origin`.
    """
    from nowcasteval.scoring import pairwise_skill

    s = scores.astype({"origin": str, "target_end_date": str})
    s = s.loc[s["origin"].isin(development(s["origin"].unique(), before))]
    rounds = {o: pd.Timestamp(round_of(o)) for o in s["origin"].unique()}
    ahead = (
        pd.to_datetime(s["target_end_date"]) - s["origin"].map(rounds)
    ).dt.days // 7
    s = s.loc[ahead.between(*horizons)]
    s = s.assign(level=_level(s["location"])).dropna(subset=["level"])
    parts = []
    for level, part in [("all", s), *s.groupby("level")]:
        rel = pairwise_skill(
            part, reference, metrics=METRICS, match_on=MATCH, rounds="origin"
        )
        rel = rel.set_index("model")
        own = part.groupby("model").agg(
            crps=("crps", "mean"),
            log_crps=("log_crps", "mean"),
            n=("crps", "size"),
            first_origin=("origin", "min"),
            last_origin=("origin", "max"),
        )
        got = own.join(
            rel.rename(columns={f"relative_{m}": f"rel_{m}" for m in METRICS})[
                [f"rel_{m}" for m in METRICS]
            ]
        )
        parts.append(got.reset_index().assign(level=level))
    if not parts:
        return pd.DataFrame(columns=["level", "model", "rel_crps"])
    out = pd.concat(parts, ignore_index=True)
    first = ["level", "model", *(f"rel_{m}" for m in METRICS)]
    table: pd.DataFrame = out.reindex(
        columns=first + [c for c in out.columns if c not in first]
    )
    return table


def relabel(run, name: str):  # type: ignore[no-untyped-def]
    """Return a model folder's forecasts with every model named `name`.

    A checkpoint's folder holds `foundation` (or its layout's model);
    named by its run and size, checkpoints are told apart when scored
    together.
    """
    tables = {f.name: getattr(run, f.name) for f in dataclasses.fields(run)}
    for key, table in tables.items():
        if isinstance(table, pd.DataFrame) and "model" in table:
            tables[key] = table.assign(model=name)
    return dataclasses.replace(run, **tables)


def _truth(data: Path | str, config: Path | str) -> pd.DataFrame:
    from nowcastbdbv.data.tidy import load_target
    from nowcasteval import backtest as bt
    from nowcasteval.nowcast import resolve_truth_delay, rolling_truth

    target = load_target(data)
    real = target.loc[target["kind"] == "real"]
    delay = resolve_truth_delay(bt.load_config(config), target)
    return rolling_truth(real, delay)


def unit(
    parts: Sequence[Path | str],
    data: Path | str,
    out: Path | str,
    before: str | None = None,
    config: Path | str | None = None,
) -> list[Path]:
    """Write the dashboard's unit of model folders `parts` to `out`.

    Parameters
    ----------
    parts : sequence of pathlib.Path or str
        Model folders of `bdbvhub.ftcheck.forecast`.
    data : pathlib.Path or str
        The tidy hub data.
    out : pathlib.Path or str
        The label's folder, `<cache>/ebola-hub/<label>`.
    before : str, optional
        The test part's first round (`development`).
    config : pathlib.Path or str, optional
        The backtest config, for the truth delay.

    Returns
    -------
    list of pathlib.Path
        The files written.
    """
    from bdbvhub.ftcheck import BACKTEST_CONFIG
    from nowcasteval.nowcast import ReleaseForecasts

    truth = _truth(data, config or BACKTEST_CONFIG)
    run = ReleaseForecasts.read([Path(p) for p in parts])
    return write_unit(unit_rows(run.samples, truth, before), truth, out)


def skill(
    parts: Sequence[Path | str],
    checkpoints: Mapping[str, Path | str],
    data: Path | str,
    reference: str = "randomwalknowcast",
    before: str | None = None,
    config: Path | str | None = None,
) -> pd.DataFrame:
    """Score reference and checkpoint folders together, pairwise.

    Parameters
    ----------
    parts : sequence of pathlib.Path or str
        The reference models' folders.
    checkpoints : mapping of str to pathlib.Path or str
        Each checkpoint's folder by the name its rows take.
    data, before, config
        As for `unit`.
    reference : str
        The model the skills are scaled to.

    Returns
    -------
    pandas.DataFrame
        `skill_rows`.
    """
    from bdbvhub.ftcheck import BACKTEST_CONFIG, release_tasks
    from nowcasteval.nowcast import (
        ReleaseForecasts,
        resolve_truth_delay,
        score_releases,
    )

    tasks, target, daily, conf = release_tasks(data, config or BACKTEST_CONFIG)
    keep = set(development([t.vintage for t in tasks], before))
    tasks = [t for t in tasks if t.vintage in keep]
    folders = [ReleaseForecasts.read([Path(p) for p in parts])] + [
        relabel(ReleaseForecasts.read([Path(p)]), name)
        for name, p in checkpoints.items()
    ]
    run = dataclasses.replace(
        folders[0],
        **{
            f.name: pd.concat(
                [getattr(r, f.name) for r in folders], ignore_index=True
            )
            for f in dataclasses.fields(folders[0])
        },
    )
    result = score_releases(
        tasks,
        daily,
        target,
        run,
        truth_delay=resolve_truth_delay(conf, target),
    )
    scores = result.scores
    if scores.empty:
        empty = pd.DataFrame(columns=[*MATCH, "model", *METRICS])
        return skill_rows(empty, reference)
    return skill_rows(
        scores.loc[scores["target"] == "complete"], reference, before
    )
