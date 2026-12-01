"""Ebola development forecasts and skill for the fine-tuning dashboard.

Turns the BDBV check's forecast folders (`bdbvhub.ftcheck.forecast`) into
the dashboard's quantile files and pairwise relative skill tables (see
workflow/README.md, "Ebola development rounds"). No release of the test
part (`heldout.ebola_from`) is written or scored.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from nowcasteval.nowcast import ReleaseForecasts
from nowcastutils.base import ForecastTask
from nowcastutils.dates import reference_date_for_vintage

__all__ = [
    "QUANTILES",
    "TARGET",
    "TRUTH_FILE",
    "UNIT",
    "development",
    "development_tasks",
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
"""The Ebola units' folder in a scoring cache."""
TARGET: Final = "weekly"
"""The dashboard's target name for the hub's weekly counts."""
QUANTILES: Final = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
"""The dashboard's seven levels and the 90% interval's ends."""
TRUTH_FILE: Final = "truth.csv.gz"
"""The truth context beside a unit's label folders."""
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


def development_tasks(
    tasks: Sequence[ForecastTask], before: str | None
) -> list[ForecastTask]:
    """Return the tasks whose release (`vintage`) is `development`."""
    keep = set(development([t.vintage for t in tasks], before))
    return [t for t in tasks if t.vintage in keep]


def _level(location: pd.Series) -> pd.Series:
    return location.str.count("-").map(LEVELS)


def hub_weeks(
    frame: pd.DataFrame,
    before: str | None = None,
    horizons: tuple[int, int] = HORIZONS,
) -> pd.DataFrame:
    """Return the rows of development releases on the hub's horizons.

    `frame` has `origin` (a release), `location` and `target_end_date`; a
    row is kept when its place is the country or a province (`LEVELS`,
    not a health zone) and its week is `horizons` weeks from its
    release's round.
    """
    f = frame.astype({"origin": str, "target_end_date": str})
    f = f.loc[f["origin"].isin(development(f["origin"].unique(), before))]
    f = f.loc[_level(f["location"]).notna()]
    rounds = {o: pd.Timestamp(round_of(o)) for o in f["origin"].unique()}
    week = pd.to_datetime(f["target_end_date"])
    ahead = (week - f["origin"].map(rounds)).dt.days // 7
    kept: pd.DataFrame = f.loc[ahead.between(*horizons)]
    return kept


def unit_rows(
    samples: pd.DataFrame,
    truth: pd.DataFrame,
    before: str | None = None,
    horizons: tuple[int, int] = HORIZONS,
) -> pd.DataFrame:
    """Return `ReleaseForecasts.samples` as the dashboard's quantile rows.

    One row per model, release, place, week and level of `QUANTILES`
    (as text), with the horizon in days from the release and the week's
    truth (`nowcasteval.nowcast.rolling_truth`) where a release has
    reached it.
    """
    s = hub_weeks(samples, before, horizons)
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


def skill_rows(
    scores: pd.DataFrame,
    reference: str,
    before: str | None = None,
    horizons: tuple[int, int] = HORIZONS,
) -> pd.DataFrame:
    """Return each model's pairwise relative skill, overall and by level.

    `scores` are complete-week scores (`score_releases`). Rows are by
    `level` (`all`, `national`, `provinces`) and `model`: `rel_crps` and
    `rel_log_crps` scaled to `reference` on shared forecasts, the mean
    scores, `n` forecasts and the first and last release.
    """
    from nowcasteval.scoring import pairwise_skill

    first = ["level", "model", *(f"rel_{m}" for m in METRICS)]
    if scores.empty:
        return pd.DataFrame(columns=first)
    s = hub_weeks(scores, before, horizons)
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
    out = pd.concat(parts, ignore_index=True)
    table: pd.DataFrame = out.reindex(
        columns=first + [c for c in out.columns if c not in first]
    )
    return table


def relabel(run: ReleaseForecasts, name: str) -> ReleaseForecasts:
    """Return a model folder's forecasts with every model named `name`.

    So checkpoints, each `foundation` in its folder, are told apart when
    scored together.
    """
    tables = {n: getattr(run, n) for n in ReleaseForecasts._NAMES}
    return ReleaseForecasts(
        **{
            n: t.assign(model=name) if "model" in t else t
            for n, t in tables.items()
        }
    )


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
    """Write model folders `parts` as a label's unit `out` (`write_unit`).

    `data` is the tidy hub data; `config` the backtest config giving the
    truth delay.
    """
    from bdbvhub.ftcheck import BACKTEST_CONFIG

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
    """Score reference folders `parts` and `checkpoints` together.

    Each checkpoint's folder is named by its key; see `skill_rows`.
    """
    from bdbvhub.ftcheck import BACKTEST_CONFIG, release_tasks
    from nowcasteval import nowcast

    tasks, target, daily, conf = release_tasks(data, config or BACKTEST_CONFIG)
    folders = [ReleaseForecasts.read([Path(p) for p in parts])] + [
        relabel(ReleaseForecasts.read([Path(p)]), name)
        for name, p in checkpoints.items()
    ]
    run = ReleaseForecasts(
        **{
            n: nowcast.stack_parts([getattr(r, n) for r in folders])
            for n in ReleaseForecasts._NAMES
        }
    )
    scores = nowcast.score_releases(
        development_tasks(tasks, before),
        daily,
        target,
        run,
        truth_delay=nowcast.resolve_truth_delay(conf, target),
    ).scores
    if not scores.empty:
        scores = scores.loc[scores["target"] == "complete"]
    return skill_rows(scores, reference, before)
