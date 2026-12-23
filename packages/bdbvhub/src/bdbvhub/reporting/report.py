# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Build the docs figures and tables from the data and backtest results.

`make_report` writes light and dark SVGs to `docs/figures/` and Markdown
tables to `docs/generated/`, which the docs pages include, and every
model's hub tables to `results/hub/`, which the round releases attach.
Nothing it writes is committed.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Final

import pandas as pd

from bdbvhub.reporting.chain_plots import baseline_share
from bdbvhub.reporting.data_plots import (
    plot_cutoff_days,
    plot_delays_over_time,
    plot_downward_updates,
    plot_imputed_by_release,
    plot_imputed_share,
    plot_newly_missing,
    plot_release_counts,
    plot_revisions,
)
from bdbvhub.reporting.hubtables import hub_tables, write_hub_tables
from bdbvhub.reporting.site import site_baseline, site_models
from bdbvhub.store.store import (
    ZONE_FITS_FILE,
    stored_models,
    stored_zones,
)
from nowcastbdbv.backtest import make_tasks
from nowcastbdbv.data.delays import delay_summary
from nowcastbdbv.data.tidy import (
    COHERENCE_STREAMS,
    downward_summary,
    load_daily,
    load_delays,
    load_health_zones,
    load_target,
    national_coherence,
    newly_missing,
    release_updates,
)
from nowcastbdbv.data.zones import load_zone_data
from nowcasteval.backtest import (
    backtest_origins,
    check_distinct,
    load_config,
    run_forecasts,
)
from nowcasteval.plots import (
    location_names,
    model_style,
    plot_delay_distribution,
    plot_renewal_delay,
    plot_target,
    save_light_dark,
)
from nowcasteval.scorechart import (
    write_score_chart,
)
from nowcasteval.scoresummary import (
    summary_rows,
)
from nowcasteval.tables import sortable_table
from nowcastgermany.evaluation import load_germany_config
from nowcastgermany.reporting import germany_page
from nowcastrenewal.forecaster import DELAY_SUMMARY_FILE
from nowcastutils.base import NATIONAL, ForecastTask, get_model, list_models
from nowcastutils.dates import reference_date_for_vintage

__all__ = ["make_report"]


def _table(df: pd.DataFrame, digits: int = 2) -> str:
    return sortable_table(df, digits)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def make_report(
    figures: Path | str = "docs/figures",
    generated: Path | str = "docs/generated",
    data_dir: Path | str = "data",
    results: Path | str = "results",
    config_path: Path | str = "packages/nowcastbdbv/config/backtest.toml",
    germany: Path | str = "results/germany",
    germany_config: Path | str = "packages/nowcastgermany/config/germany.toml",
    store: Path | str = "output/fit-store",
) -> None:
    """Write every docs figure and table, and the hub tables.

    Parameters
    ----------
    figures : pathlib.Path or str
        Where SVGs go.
    generated : pathlib.Path or str
        Where Markdown tables go.
    data_dir : pathlib.Path or str
        The tidy data.
    results : pathlib.Path or str
        Where the backtest score tables are.
    config_path : pathlib.Path or str
        Backtest settings.
    germany : pathlib.Path or str
        Output of `nowcastgermany backtest`, if it has been run.
    germany_config : pathlib.Path or str
        The German benchmark's settings.
    store : pathlib.Path or str
        The fit store checkout `fit-store load` read, which holds the
        walks' zone runs (`stored_zones`).
    """
    fig, gen = Path(figures), Path(generated)
    res = Path(results)
    config = load_config(config_path)
    target = load_target(data_dir)
    delays = load_delays(data_dir)
    real = target.loc[target["kind"] == "real"]
    latest = real["vintage"].max()
    latest_delays = delays.loc[delays["vintage"] == delays["vintage"].max()]

    # Data page.
    save_light_dark(
        lambda mode: plot_target(real, mode=mode), fig / "target.svg"
    )
    save_light_dark(
        lambda mode: plot_revisions(real, mode=mode), fig / "revisions.svg"
    )
    save_light_dark(
        lambda mode: plot_release_counts(real, mode=mode),
        fig / "release-counts.svg",
    )
    daily = load_daily(data_dir)
    recent = sorted(real["vintage"].unique())[-4:]
    save_light_dark(
        lambda mode: plot_cutoff_days(daily, recent, mode=mode),
        fig / "cutoff-days.svg",
    )
    save_light_dark(
        lambda mode: plot_imputed_share(real, mode=mode),
        fig / "imputed-share.svg",
    )
    save_light_dark(
        lambda mode: plot_imputed_by_release(real, mode=mode),
        fig / "imputed-by-release.svg",
    )
    save_light_dark(
        lambda mode: plot_newly_missing(real, mode=mode),
        fig / "newly-missing.svg",
    )
    zones = load_health_zones(data_dir)
    save_light_dark(
        lambda mode: plot_downward_updates(real, zones, mode=mode),
        fig / "downward-updates.svg",
    )
    _write(gen / "downward-updates.md", _downward_table(real, zones))
    save_light_dark(
        lambda mode: plot_delay_distribution(latest_delays, mode=mode),
        fig / "delay-distribution.svg",
    )
    save_light_dark(
        lambda mode: plot_delays_over_time(delays, mode=mode),
        fig / "delays-time.svg",
    )
    summary = real.groupby("vintage").agg(
        cutoff=("cutoff", "first"),
        weeks=("target_end_date", "nunique"),
        first_week=("target_end_date", "min"),
        last_week=("target_end_date", "max"),
    )
    nat = (
        real.loc[real["location"] == NATIONAL]
        .groupby("vintage")[["observed", "imputed", "total"]]
        .sum()
    )
    prov = real.loc[(real["location"] != NATIONAL) & (real["total"] > 0)]
    summary["provinces_with_cases"] = prov.groupby("vintage")[
        "location"
    ].nunique()
    summary = summary.join(nat).reset_index()
    summary.insert(
        2,
        "days_to_release",
        (
            pd.to_datetime(summary["vintage"])
            - pd.to_datetime(summary["cutoff"])
        ).dt.days,
    )
    summary["delay_rows"] = summary["vintage"].map(
        delays.groupby("vintage").size()
    )
    _write(gen / "vintages.md", _table(summary))
    coherence = national_coherence(real)
    by_vintage = (
        coherence.assign(with_gap=coherence["gap"] != 0)
        .pivot_table(
            index="vintage",
            columns="stream",
            values="with_gap",
            aggfunc="sum",
        )[list(COHERENCE_STREAMS)]
        .rename(columns=lambda s: f"{s} weeks with a gap")
        .reset_index()
    )
    _write(gen / "national-coherence.md", _table(by_vintage))
    dsum = delay_summary(latest_delays, by=("location_name",))
    _write(gen / "delays.md", _table(dsum.sort_values("n", ascending=False)))
    new = newly_missing(real)
    new = new.loc[new["location"] == NATIONAL]
    _write(gen / "newly-missing.md", _table(new.drop(columns=["kind"])))

    # The backtest scores of each deploy, which the score history reads.
    # They come from the fit store, once its backtests job has stored any.
    if (res / "nowcast-scores.csv").exists():
        _score_summaries(fig, res, real, _page_models())
    germany_page(
        fig,
        gen,
        Path(germany),
        load_germany_config(germany_config),
        site_models,
    )
    # Every model's forecast at the latest real vintage.
    rows = real.loc[real["vintage"] == latest]
    zone_data = load_zone_data(data_dir)
    tasks = make_tasks(
        rows, delays, config, history=real, daily=daily, zones=zone_data
    )
    forecasts_now = _nowcast_forecasts(tasks, latest, res)
    # Every model's hub tables at every real origin, for the round
    # releases, so a round released after later hub releases still gets
    # its own.
    zone_fits = res / ZONE_FITS_FILE
    zone_samples = (
        pd.read_csv(zone_fits, dtype={"vintage": str, "target_end_date": str})
        if zone_fits.exists()
        else None
    )
    for vintage in backtest_origins(real, config):
        if vintage == latest:
            task, at = tasks[0], forecasts_now
        else:
            task = make_tasks(
                real.loc[real["vintage"] == vintage],
                delays,
                config,
                history=real,
                daily=daily,
                zones=zone_data,
            )[0]
            at = _stored_at(res, vintage)
        # The walks' zones are their stored zone runs, read one origin
        # at a time.
        walks = stored_zones(store, res, origins=[str(vintage)])
        both = [
            f for f in (zone_samples, walks) if f is not None and not f.empty
        ]
        zone_runs = pd.concat(both, ignore_index=True) if both else None
        write_hub_tables(
            hub_tables(at, task, zone_data.codes, zone_runs),
            res / "hub" / str(vintage),
        )
    # Written by `fit-store load` from the stored fits.
    learnt = pd.read_csv(res / DELAY_SUMMARY_FILE)
    fitted = sorted(set(learnt["location"]) - {"shared"})
    baseline = baseline_share(
        daily, str(learnt["vintage"].max()), [NATIONAL, *fitted]
    )
    save_light_dark(
        partial(plot_renewal_delay, learnt, baseline, location_names(real)),
        fig / "renewal-delay.svg",
    )


_TARGET_LABELS: Final = {
    "reported": "Reported by each later release",
    "complete": "Complete weeks",
}


def _downward_table(real: pd.DataFrame, zones: pd.DataFrame) -> str:
    """Tabulate falls between consecutive releases, by place."""
    nat = real["location"] == NATIONAL
    names = location_names(real)
    provinces = release_updates(real.loc[~nat])
    each = provinces.assign(
        place=[f"{names.get(p, p)} ({p})" for p in provinces["location"]]
    ).sort_values("place")
    updates = pd.concat(
        [
            release_updates(real.loc[nat]).assign(place="Country"),
            provinces.assign(place="Provinces"),
            each,
            release_updates(zones).assign(place="Health zones"),
        ]
    )
    table = downward_summary(updates, ("place",)).set_index("place")
    table = table.loc[list(dict.fromkeys(updates["place"]))]
    table[["share_fell", "downward_share"]] = table[
        ["share_fell", "downward_share"]
    ].round(3)
    table = table.astype(object).where(table.notna(), "")
    return _table(
        table.reset_index().rename(
            columns={
                "place": "Place",
                "weeks": "Place-weeks",
                "fell": "Fell",
                "share_fell": "Share that fell",
                "cases_down": "Cases removed",
                "cases_up": "Cases added",
                "downward_share": "Removed share of all change",
                "largest_fall": "Largest fall",
            }
        )
    )


def _page_models() -> list[str]:
    """Return the registered models the site shows (`docs/site.toml`)."""
    return site_models(s.name for s in list_models())


def _ours(frame: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Keep our models, without the hub teams."""
    return frame.loc[frame["model"].isin(names)]


def _score_summaries(
    fig: Path, res: Path, real: pd.DataFrame, names: Sequence[str]
) -> None:
    """Write the backtest's per-forecast scores, one file per target.

    `scoresummary-backtest-latest.json` scores what each later release
    reported and `scoresummary-backtest-complete.json` complete weeks.
    Each deploy publishes them under `figures/`, where the score history
    (`nowcasteval.score_history`) reads them. A target the baseline has
    no score for yet is left out.
    """
    scores = _ours(
        _with_horizon(pd.read_csv(res / "nowcast-scores.csv")), names
    )
    national = scores["location"] == NATIONAL
    scores["pool"] = national.map({True: "national", False: "provinces"})
    zones = pd.read_csv(res / "zone-scores.csv", low_memory=False)
    pooled = pd.concat([scores, zones.assign(pool="zones")])
    # Rounds are named by their reference date.
    pooled = pooled.assign(
        origin=pooled["origin"].map(
            lambda v: str(reference_date_for_vintage(v))
        )
    )
    energy = _ours(
        pd.concat(
            [
                pd.read_csv(res / "nowcast-energy.csv"),
                pd.read_csv(res / "zone-energy.csv"),
            ]
        ),
        names,
    )
    base = site_baseline()
    for name, target in (("complete", "complete"), ("latest", "reported")):
        rows = pooled.loc[pooled["target"] == target]
        if base not in set(rows["model"]):
            continue
        write_score_chart(
            fig / f"scoresummary-backtest-{name}.json",
            summary_rows(
                rows.assign(target=_TARGET_LABELS[target]),
                names,
                {m: model_style(m, names) for m in names},
                location_names(real),
                baseline=base,
                default_on=[m for m in names if m != base],
                energy=energy.loc[energy["target"] == target].assign(
                    target=_TARGET_LABELS[target]
                ),
            ),
        )


def _stored_at(res: Path, vintage: str) -> pd.DataFrame:
    """Every model's final-count forecasts from one origin in the results."""
    rows = pd.read_csv(res / "forecasts.csv.gz", dtype={"as_of": object})
    rows = rows.loc[(rows["vintage"] == vintage) & rows["as_of"].isna()]
    return rows.reset_index(drop=True)


def _nowcast_forecasts(
    tasks: list[ForecastTask], latest: str, res: Path
) -> pd.DataFrame:
    """Forecasts at the latest vintage, from every source that has them.

    Models the fit store does not hold are run on the latest vintage
    here. The stored models, the walks among them, are taken from the
    backtest, which `fit-store load` fills, at the latest real origin it
    has.
    """
    stored = set(stored_models())
    quick = [
        get_model(s.name)
        for s in list_models()
        if not s.fitted and s.name not in stored
    ]
    frames = []
    if quick:
        ran = run_forecasts(quick, tasks)
        silent = {m.name for m in quick} - set(ran["model"])
        if silent:
            raise RuntimeError(
                f"No forecast from {sorted(silent)} on the latest vintage "
                f"{latest}, so the hub tables would show another model's."
            )
        check_distinct(ran)
        frames.append(ran)
    have = {m.name for m in quick}
    backtest = res / "forecasts.csv.gz"
    rows = pd.read_csv(backtest, dtype={"as_of": object})
    if "as_of" in rows:
        rows = rows.loc[rows["as_of"].isna()]
    rows = rows.loc[(rows["kind"] == "real") & ~rows["model"].isin(have)]
    for _, grp in rows.groupby("model"):
        frames.append(grp.loc[grp["vintage"] == grp["vintage"].max()])
    return pd.concat(frames, ignore_index=True)


def _with_horizon(scores: pd.DataFrame) -> pd.DataFrame:
    """Add each origin as a real vintage, and the horizon.

    `horizon` is in weeks from the reference date, a week after the origin.
    """
    weeks = (
        pd.to_datetime(scores["target_end_date"])
        - pd.to_datetime(scores["origin"])
    ).dt.days // 7
    return scores.assign(
        kind="real", vintage=scores["origin"], horizon=weeks - 1
    )
