from __future__ import annotations

import dataclasses
import datetime as dt
import gzip
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.compare import (
    ATTRIBUTION,
    OPEN_LICENCES,
    forecast_quantiles,
    load_comparison_config,
    load_hub_submissions,
    load_team_metadata,
    match_vintage,
    resolve_baseline,
    score_comparison,
    stored_forecasts,
    submission_dir,
    summarise_comparison,
)
from nowcastbdbv.data.zones import hub_zones
from nowcasteval.backtest import BacktestConfig
from nowcasteval.plots import comparison_colours, plot_hub_round
from nowcastutils.dates import reference_date_for_vintage

ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.usefixtures("flat_model")
WEEKS = ["2026-09-19", "2026-09-26", "2026-10-03", "2026-10-10"]
DATA = ROOT / "tests" / "fixtures" / "data"
ZONES = hub_zones(DATA / "hub-config" / "tasks.json")
NO_ZONES = pd.DataFrame(
    {
        **{c: pd.Series(dtype=str) for c in ("kind", "vintage", "location")},
        "target_end_date": pd.Series(dtype=str),
        "total": pd.Series(dtype="int64"),
    }
)


def _hub_rows(
    ref: str = "2026-10-24", weeks: list[str] = WEEKS
) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        [
            {
                "reference_date": ref,
                "target": "wk inc confirmed cases",
                "target_end_date": w,
                "location": loc,
                "output_type": "sample",
                "output_type_id": s,
                "value": float(rng.poisson(400 if loc == "CD" else 100)),
            }
            for loc in ("CD", "CD-IT")
            for w in weeks
            for s in range(1, 101)
        ]
    )


def _write_hub(root: Path) -> None:
    out = root / "model-output"
    (out / "teamA-weekly").mkdir(parents=True)
    _hub_rows().to_csv(
        out / "teamA-weekly" / "2026-10-24-teamA-weekly.csv", index=False
    )
    # A gzipped file, as committed, for a second team.
    (out / "teamB-late").mkdir(parents=True)
    with gzip.open(
        out / "teamB-late" / "2026-10-24-teamB-late.csv.gz", "wt"
    ) as fh:
        _hub_rows(weeks=WEEKS[2:]).to_csv(fh, index=False)
    (out / "epiforecasts-renewal").mkdir(parents=True)
    pd.DataFrame(
        {
            "reference_date": "2026-10-12",
            "target": "cumulative cases",
            "location": "CD",
            "output_type": "quantile",
            "output_type_id": [0.025, 0.5, 0.975],
            "value": [12605, 18575, 32062],
        }
    ).to_csv(
        out / "epiforecasts-renewal" / "2026-10-12-epiforecasts-renewal.csv",
        index=False,
    )
    meta = root / "model-metadata"
    meta.mkdir()
    (meta / "teamA-weekly.yml").write_text(
        'team_name: "Team A"\nmodel_name: "Weekly"\nlicense: "CC0-1.0"\n'
    )
    (meta / "teamB-late.yml").write_text(
        'team_name: "Team B"\nmodel_name: "Late"\nlicense: "CC-BY-4.0"\n'
    )


_CONFIG = BacktestConfig(n_samples=100, seed=1)


def _ours(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    rounds: tuple[str, ...] = ("2026-10-24",),
    min_horizon: int = -4,
    models: tuple[str, ...] = ("flat",),
) -> pd.DataFrame:
    """Our models' forecasts of hub rounds, as the fit store holds them."""
    from bdbvhub.models import get_model
    from nowcastbdbv.backtest import make_tasks
    from nowcasteval.backtest import run_forecasts

    config = dataclasses.replace(_CONFIG, min_horizon=min_horizon)
    real = target.loc[target["kind"] == "real"]
    vintages = sorted(set(real["vintage"]))
    frames = []
    for ref in rounds:
        vintage = match_vintage(ref, vintages)
        if vintage is None:
            continue
        rows = real.loc[real["vintage"] == vintage]
        tasks = make_tasks(rows, delays, config, daily=daily)
        frames.append(run_forecasts([get_model(m) for m in models], tasks))
    return pd.concat(frames, ignore_index=True).assign(source="real")


def test_load_hub_submissions_keeps_weekly_samples(tmp_path: Path) -> None:
    _write_hub(tmp_path)
    weekly = load_hub_submissions(tmp_path)
    assert set(weekly["model"]) == {"teamA-weekly", "teamB-late"}
    assert weekly["sample"].max() == 100
    assert set(weekly["source"]) == {"hub"}
    # Reads several roots, as the committed and cached files are apart.
    assert len(load_hub_submissions(tmp_path, tmp_path / "none")) == len(weekly)


def test_load_hub_submissions_keeps_latest_resubmission(
    tmp_path: Path,
) -> None:
    # A resubmission appends a later forecast_date to the same file.
    first = _hub_rows().assign(forecast_date="2026-10-20")
    again = first.assign(forecast_date="2026-10-21", value=first["value"] + 1)
    out = tmp_path / "model-output" / "teamA-weekly"
    out.mkdir(parents=True)
    with gzip.open(out / "2026-10-24-teamA-weekly.csv.gz", "wt") as fh:
        pd.concat([first, again]).to_csv(fh, index=False)
    hub = load_hub_submissions(tmp_path)
    keys = ["model", "reference_date", "location", "target_end_date", "sample"]
    assert not hub.duplicated(keys).any()
    assert len(hub) == len(first)
    expected = again["value"].to_numpy()
    assert (hub["value"].to_numpy() == expected).all()


def test_load_hub_submissions_ignores_rows_with_no_forecast_date(
    tmp_path: Path,
) -> None:
    # A row with no forecast_date must not count as the latest one.
    first = _hub_rows().assign(forecast_date=np.nan)
    dated = first.assign(forecast_date="2026-10-21", value=first["value"] + 1)
    out = tmp_path / "model-output" / "teamA-weekly"
    out.mkdir(parents=True)
    pd.concat([first, dated]).to_csv(
        out / "2026-10-24-teamA-weekly.csv", index=False
    )
    hub = load_hub_submissions(tmp_path)
    assert len(hub) == len(first)
    assert (hub["value"].to_numpy() == dated["value"].to_numpy()).all()


def test_load_hub_submissions_stops_on_repeated_samples(
    tmp_path: Path,
) -> None:
    rows = _hub_rows()
    out = tmp_path / "model-output" / "teamA-weekly"
    out.mkdir(parents=True)
    pd.concat([rows, rows]).to_csv(
        out / "2026-10-24-teamA-weekly.csv", index=False
    )
    # `_hub_rows` has no forecast_date column, as older hub files do, so
    # both copies are read and the repeat stops the load.
    with pytest.raises(ValueError, match="teamA-weekly has"):
        load_hub_submissions(tmp_path)


def test_load_hub_submissions_stops_on_a_round_in_two_files(
    tmp_path: Path,
) -> None:
    # The same round as `.csv` and `.csv.gz` in one model directory.
    rows = _hub_rows()
    out = tmp_path / "model-output" / "teamA-weekly"
    out.mkdir(parents=True)
    rows.to_csv(out / "2026-10-24-teamA-weekly.csv", index=False)
    with gzip.open(out / "2026-10-24-teamA-weekly.csv.gz", "wt") as fh:
        rows.to_csv(fh, index=False)
    with pytest.raises(ValueError, match="teamA-weekly has"):
        load_hub_submissions(tmp_path)


def test_load_team_metadata(tmp_path: Path) -> None:
    _write_hub(tmp_path)
    meta = load_team_metadata(tmp_path)
    assert dict(zip(meta["model"], meta["license"], strict=True)) == {
        "teamA-weekly": "CC0-1.0",
        "teamB-late": "CC-BY-4.0",
    }


def test_submission_dir_follows_the_licence(tmp_path: Path) -> None:
    assert set(OPEN_LICENCES) == {"CC0-1.0", "CC-BY-4.0"}
    keep, cache = tmp_path / "keep", tmp_path / "cache"
    assert submission_dir("CC-BY-4.0", keep, cache) == keep
    assert submission_dir("CC0-1.0", keep, cache) == keep
    assert submission_dir("Proprietary", keep, cache) == cache
    assert submission_dir("", keep, cache) == cache


def test_attribution_names_the_hub() -> None:
    assert "BDBV Modeling Hub" in ATTRIBUTION


def test_load_comparison_config() -> None:
    cfg = load_comparison_config(
        ROOT / "packages" / "bdbvhub" / "config" / "hub-comparison.toml"
    )
    assert cfg.baseline == "randomwalknowcast"
    assert "CD" in cfg.locations
    # Substituted weeks are scored apart from chain-start weeks.
    assert cfg.substituted == "apart"
    assert cfg.submissions_table.endswith("submissions.csv")


def test_resolve_baseline() -> None:
    # Falls back to the registry baseline until the preferred one exists.
    assert resolve_baseline("randomwalk") == "randomwalk"
    assert resolve_baseline("not-registered") == "randomwalk"


def test_match_vintage(target: pd.DataFrame) -> None:
    real = target.loc[target["kind"] == "real"]
    vintages = sorted(set(real["vintage"]))
    assert match_vintage("2026-10-31", vintages) == "2026-10-24"
    assert match_vintage("2026-10-03", vintages) is None
    # The latest release serves its round, and no release the next one.
    latest = reference_date_for_vintage(vintages[-1])
    assert match_vintage(latest, vintages) == vintages[-1]
    assert match_vintage(latest + dt.timedelta(days=7), vintages) is None


def test_stored_forecasts_pick_matching_rounds(tmp_path: Path) -> None:
    stored = pd.DataFrame(
        {
            "model": ["renewal", "renewal", "randomwalk", "renewal", "renewal"],
            "kind": ["real", "real", "real", "simulated", "real"],
            "vintage": [
                "2026-10-24",
                "2026-10-17",
                "2026-10-24",
                "2026-10-24",
                "2026-10-24",
            ],
            "reference_date": [
                "2026-10-31",
                "2026-10-24",
                "2026-10-31",
                "2026-10-31",
                "2026-10-31",
            ],
            "as_of": [None, None, None, None, "2026-11-01"],
            "location": "CD",
            "target_end_date": "2026-10-31",
            "horizon": 0,
            "sample": 1,
            "value": 1.0,
        }
    )
    path = tmp_path / "forecasts.csv.gz"
    stored.to_csv(path, index=False)
    out = stored_forecasts(
        [path, tmp_path / "missing.csv.gz"],
        ["2026-10-31"],
        exclude=["randomwalk"],
    )
    # Only final counts of real vintages are taken.
    assert list(out["model"]) == ["renewal"]
    assert list(out["source"]) == ["real"]


def test_stored_forecasts_take_a_round_from_one_file(tmp_path: Path) -> None:
    # The fit store and the candidate file both hold renewal's 2026-11-07
    # round from different fits, as when that round first became scored.
    def forecasts(model: str, value: float, lag: object) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": model,
                "kind": "real",
                "vintage": "2026-11-01",
                "reference_date": "2026-11-07",
                "as_of": None,
                "location": "CD",
                "target_end_date": ["2026-11-07", "2026-11-14"],
                "sample": 1,
                "value": value,
                "lag_prior": lag,
            }
        )

    first, second = tmp_path / "store.csv.gz", tmp_path / "cand.csv.gz"
    forecasts("renewal", 1.0, "fixed").to_csv(first, index=False)
    pd.concat(
        [forecasts("renewal", 2.0, None), forecasts("renewalsp", 3.0, None)]
    ).to_csv(second, index=False)
    out = stored_forecasts([first, second], ["2026-11-07"])
    keys = ["model", "location", "target_end_date", "sample"]
    assert not out.duplicated(keys).any()
    # The first file holding a model's round gives it; later files fill
    # only the rounds it lacks.
    values = out.groupby("model")["value"].unique().to_dict()
    assert list(values["renewal"]) == [1.0]
    assert list(values["renewalsp"]) == [3.0]


def test_score_comparison_scores_each_later_release(
    tmp_path: Path,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    _write_hub(tmp_path)
    forecasts = pd.concat(
        [load_hub_submissions(tmp_path), _ours(target, delays, daily)]
    )
    scores, energy, pending = score_comparison(
        forecasts, target, delays, _CONFIG, daily, NO_ZONES
    )
    assert pending.empty
    # Hub teams have no modelled delay we can see, so every model is scored
    # on complete weeks only. teamB-late forecast only the last two weeks,
    # so it is scored only once the latest release completes one of them,
    # as teamA-weekly's scores for those weeks show.
    assert set(scores["target"]) == {"complete"}
    teama = scores.loc[scores["model"] == "teamA-weekly"]
    late = teama["target_end_date"].astype(str).isin(WEEKS[2:]).any()
    assert set(scores["model"]) == {"teamA-weekly", "flat"} | (
        {"teamB-late"} if late else set()
    )
    # The 2026-10-24 round is made from the 2026-10-17 release.
    assert set(scores["origin"]) == {"2026-10-17"}
    assert set(scores["reference_date"]) == {"2026-10-24"}
    assert set(scores.loc[scores["model"] == "flat", "source"]) == {"real"}
    # The energy score compares every model of a round on shared cells.
    assert set(energy["target"]) == {"complete"}
    unit = ["reference_date", "target", "truth_vintage", "scale"]
    assert (energy.groupby(unit)["n_cells"].nunique() == 1).all()


def test_zone_truth_fills_missing_zone_weeks_with_zero(
    target: pd.DataFrame,
) -> None:
    from bdbvhub.compare import zone_truth

    zones = pd.DataFrame(
        {
            "vintage": "2026-10-24",
            "location": ["CD-IT-01"],
            "target_end_date": ["2026-10-10"],
            "total": [3],
        }
    )
    out = zone_truth(zones, ("CD-IT-01", "CD-IT-02"), target)
    week = out.loc[out["vintage"] == "2026-10-24"].set_index(
        ["location", "target_end_date"]
    )["total"]
    assert week[("CD-IT-01", "2026-10-10")] == 3
    assert week[("CD-IT-02", "2026-10-10")] == 0
    assert set(out["kind"]) == {"real"}
    assert set(out["vintage"]) == set(target["vintage"])


def test_reported_counts_hold_every_zone_and_its_zero_weeks(
    tmp_path: Path, target: pd.DataFrame
) -> None:
    # The hub lists every zone and week, zeros included. The tidy table
    # drops the zeros, so a week it lacks was reported as none.
    from bdbvhub.compare import reported_counts
    from nowcasteval.explorer import explorer_data

    (tmp_path / "hub-config").mkdir()
    codes = ["CD-IT-01", "CD-IT-02"]
    task = {"task_ids": {"location": {"optional": ["CD", "CD-IT", *codes]}}}
    (tmp_path / "hub-config" / "tasks.json").write_text(
        json.dumps({"rounds": [{"model_tasks": [task]}]})
    )
    target.to_csv(tmp_path / "target.csv", index=False)
    pd.DataFrame(
        {
            "vintage": ["2026-10-24", "2026-10-17"],
            "location": "CD-IT-01",
            "target_end_date": "2026-10-10",
            "total": [3, 9],
        }
    ).to_csv(tmp_path / "health_zones.csv.gz", index=False)
    got = reported_counts(tmp_path, "2026-10-24")
    assert set(got["vintage"].astype(str)) == {"2026-10-24"}
    real = target.loc[
        (target["kind"] == "real")
        & (target["vintage"].astype(str) == "2026-10-24")
    ]
    assert set(got["location"]) == {*real["location"], *codes}
    weeks = sorted(set(real["target_end_date"].astype(str)))
    q = pd.DataFrame(
        {
            "model": "m",
            "ours": True,
            "reference_date": "2026-10-24",
            "location": ["CD", *codes],
            "target_end_date": "2026-10-24",
            **dict.fromkeys(("q05", "q25", "q50", "q75", "q95"), 1.0),
        }
    )
    drawn = explorer_data(q, got, {}, 0, {"m": ("#000", "#fff", "")})["data"]
    assert dict(drawn["CD-IT-01"])["2026-10-10"] == 3
    assert drawn["CD-IT-02"] == [[w, 0] for w in weeks]
    assert set(drawn) == {"CD", *codes}


def test_score_comparison_scores_hub_zones(
    target: pd.DataFrame, delays: pd.DataFrame, daily: pd.DataFrame
) -> None:
    from bdbvhub.compare import zone_truth

    hub = _hub_rows().assign(model="teamA-weekly", source="hub")
    zone = hub.loc[hub["location"] == "CD-IT"].assign(location="CD-IT-01")
    hub = pd.concat([hub, zone]).rename(columns={"output_type_id": "sample"})
    real = target.loc[target["kind"] == "real"]
    counts = real.loc[real["location"] == "CD-IT"].assign(location="CD-IT-01")
    zones = zone_truth(counts, ("CD-IT-01",), target)
    scores, _, _ = score_comparison(hub, target, delays, _CONFIG, daily, zones)
    assert "CD-IT-01" in set(scores["location"])
    assert {"reported", "complete"} >= set(
        scores.loc[scores["location"] == "CD-IT-01", "target"]
    )


def test_score_comparison_waits_for_later_data(
    target: pd.DataFrame, delays: pd.DataFrame, daily: pd.DataFrame
) -> None:
    # The round the latest release serves has no later release to score it.
    real = target.loc[target["kind"] == "real"]
    latest = max(real["vintage"].astype(str))
    ref = reference_date_for_vintage(latest).isoformat()
    hub = _hub_rows(ref=ref).assign(model="teamA-weekly")
    hub = hub.rename(columns={"output_type_id": "sample"}).assign(source="hub")
    scores, _, pending = score_comparison(
        hub, target, delays, _CONFIG, daily, NO_ZONES
    )
    assert scores.empty
    assert list(pending["reference_date"]) == [ref]
    assert pending["vintage"].iloc[0] == latest


def test_summarise_comparison(
    tmp_path: Path,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    _write_hub(tmp_path)
    forecasts = pd.concat(
        [load_hub_submissions(tmp_path), _ours(target, delays, daily)]
    )
    scores, _, _ = score_comparison(
        forecasts, target, delays, _CONFIG, daily, NO_ZONES
    )
    table = summarise_comparison(scores, "flat")
    rows = table.set_index("model")
    assert rows.loc["flat", "rel_crps"] == pytest.approx(1)
    assert rows.loc["teamA-weekly", "n"] > 0
    assert {"coverage_50", "coverage_90", "bias", "crps"} <= set(table.columns)


def test_trajectory_samples_keep_open_teams_and_first_draws() -> None:
    from bdbvhub.compare import trajectory_samples

    rows = [
        {
            "model": m,
            "source": src,
            "reference_date": "2026-10-24",
            "location": "CD",
            "target_end_date": "2026-10-10",
            "sample": i,
            "value": 1.0,
        }
        for m, src in (("ours", "real"), ("open", "hub"), ("closed", "hub"))
        for i in (3, 1, 2)
    ]
    teams = pd.DataFrame(
        {"model": ["open", "closed"], "license": ["CC-BY-4.0", "other"]}
    )
    out = trajectory_samples(pd.DataFrame(rows), teams, 2)
    assert set(out["model"]) == {"ours", "open"}
    assert set(out["sample"]) == {1, 2}


def test_forecast_quantiles(tmp_path: Path) -> None:
    _write_hub(tmp_path)
    q = forecast_quantiles(load_hub_submissions(tmp_path))
    assert {"q05", "q25", "q50", "q75", "q95"} <= set(q.columns)
    assert (q["q05"] <= q["q50"]).all()
    assert (q["q50"] <= q["q95"]).all()
    assert len(q) == q[["model", "location", "target_end_date"]].shape[0]


def test_plot_hub_round(
    tmp_path: Path,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    _write_hub(tmp_path)
    forecasts = pd.concat(
        [load_hub_submissions(tmp_path), _ours(target, delays, daily)]
    )
    q = forecast_quantiles(forecasts)
    colours = comparison_colours(
        {"flat (main build)": "randomwalk"}, {}, ["teamA-weekly", "teamB-late"]
    )
    fig = plot_hub_round(
        q, target, "2026-10-24", colours, locations=("CD", "CD-IT")
    )
    # Ours above the hub teams, one column per location.
    assert len(fig.axes) == 4
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Still being reported" in labels
    assert {"teamA-weekly", "teamB-late"} <= set(labels)
    hub_ax = fig.axes[2]
    assert hub_ax.get_title().endswith("Hub teams")
    lines = {ln.get_label(): ln for ln in hub_ax.get_lines()}
    # A hub team keeps its style in a round it alone forecast.
    later = q.loc[q["model"] == "teamB-late"].assign(
        reference_date="2026-10-31"
    )
    both = pd.concat([q, later])
    again = plot_hub_round(
        both, target, "2026-10-31", colours, locations=("CD", "CD-IT")
    )
    again_lines = {ln.get_label(): ln for ln in again.axes[2].get_lines()}
    assert (
        again_lines["teamB-late"].get_color() == lines["teamB-late"].get_color()
    )


def test_the_hub_copy_of_our_submissions_is_marked_submitted() -> None:
    from bdbvhub.compare import as_submitted

    def rows(model: str, source: str, ref: str, value: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": model,
                "source": source,
                "reference_date": ref,
                "location": "CD",
                "target_end_date": "2026-11-07",
                "sample": [1, 2],
                "value": value,
            }
        )

    ids = {"randomwalknowcast": "seabbs-rwnowcast"}
    forecasts = pd.concat(
        [
            rows("randomwalknowcast", "real", "2026-11-07", 2.0),
            rows("seabbs-rwnowcast", "hub", "2026-11-07", 3.0),
            rows("seabbs-rwnowcast", "hub", "2026-11-14", 5.0),
            rows("teamA", "hub", "2026-11-07", 4.0),
        ]
    )
    out = as_submitted(forecasts, ids)
    got = out.groupby(["model", "source", "reference_date"])["value"].first()
    # Every round of ours the hub holds is ours as submitted; the main
    # build and the other teams stay as they are.
    assert got.to_dict() == {
        ("randomwalknowcast", "real", "2026-11-07"): 2.0,
        ("seabbs-rwnowcast", "submitted", "2026-11-07"): 3.0,
        ("seabbs-rwnowcast", "submitted", "2026-11-14"): 5.0,
        ("teamA", "hub", "2026-11-07"): 4.0,
    }


def test_the_hub_copy_is_marked_submitted_with_compact_text() -> None:
    from bdbvhub.compare import as_submitted

    forecasts = pd.DataFrame(
        {
            "model": ["seabbs-rwnowcast", "teamA"],
            "source": pd.Categorical(["hub", "hub"]),
            "sample": [1, 1],
        }
    )
    out = as_submitted(forecasts, {"randomwalknowcast": "seabbs-rwnowcast"})
    assert list(out["source"].astype(str)) == ["submitted", "hub"]


def test_compact_stacks_text_columns_as_shared_categories() -> None:
    # Tens of millions of sample rows: each text cell as its own string
    # does not fit a CI runner's memory, so the stack keeps codes.
    from bdbvhub.compare import compact

    a = pd.DataFrame({"model": ["m1", "m1"], "sample": [1, 2], "value": 1.0})
    b = pd.DataFrame(
        {
            "model": pd.Categorical(["m2"]),
            "sample": [1],
            "value": 2.0,
        }
    )
    out = compact([a, b])
    assert isinstance(out["model"].dtype, pd.CategoricalDtype)
    assert list(out["model"].astype(str)) == ["m1", "m1", "m2"]
    assert list(out["sample"]) == [1, 2, 1]
    assert out["sample"].dtype == "int64"
    assert compact([]).empty


def test_comparison_label_names_our_hub_models() -> None:
    from nowcasteval.plots import comparison_label

    assert (
        comparison_label("seabbs-rwnowcast", "submitted")
        == "seabbs-rwnowcast (submitted)"
    )
    assert comparison_label("randomwalk", "real") == "randomwalk (main build)"
    assert comparison_label("OHTJHU-BM", "hub") == "OHTJHU-BM"


def test_own_hub_ids() -> None:
    from bdbvhub.compare import own_hub_ids

    ids = own_hub_ids(ROOT / "packages" / "bdbvhub" / "config" / "hub.toml")
    assert ids["randomwalknowcast"] == "seabbs-rwnowcast"
    # The renewal track's id carries the model the chain submits first.
    track = tomllib.loads(
        (ROOT / "packages" / "bdbvhub" / "config" / "hub.toml").read_text()
    )
    assert ids[track["submission"]["model"]] == "seabbs-renewal"
    # Only models set to submit have a hub id.
    off = [m for m, t in track.get("models", {}).items() if not t["submit"]]
    assert not set(off) & set(ids)


def test_comparison_colours_are_fixed_per_model() -> None:
    from nowcasteval.plots import (
        DASHES,
        HUB_GREYS,
        MODEL_COLOURS,
        comparison_colours,
    )

    teams = ["teamA", "teamB"]
    got = comparison_colours(
        {"randomwalk (main build)": "randomwalk"},
        {"seabbs-x (submitted)": "randomwalknowcast"},
        teams,
    )
    first = (MODEL_COLOURS["light"][0], MODEL_COLOURS["dark"][0], "")
    assert got["randomwalk (main build)"] == first
    # A submitted series takes the colour of the model it submits, dashed.
    assert got["seabbs-x (submitted)"] == (
        MODEL_COLOURS["light"][1],
        MODEL_COLOURS["dark"][1],
        DASHES["dashed"],
    )
    assert {got[t][0] for t in teams} <= set(HUB_GREYS["light"])
    assert {got[t][1] for t in teams} <= set(HUB_GREYS["dark"])
    # A team keeps its grey whichever of our models are shown.
    assert comparison_colours({}, {}, teams)["teamB"] == got["teamB"]


def _cells(frame: pd.DataFrame) -> set[tuple[str, ...]]:
    keys = ["reference_date", "target", "location", "target_end_date"]
    return set(frame[keys].astype(str).itertuples(index=False, name=None))


def test_our_models_are_scored_only_on_the_hub_cells(
    tmp_path: Path,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    # Our run forecasts every place and week of its task, and a round no
    # hub team forecast. Only the hub teams' cells are scored, so a model
    # that forecast all of them has the hub's n.
    _write_hub(tmp_path)
    ours = _ours(
        target, delays, daily, ("2026-10-24", "2026-10-31"), min_horizon=-6
    )
    hub = load_hub_submissions(tmp_path)
    scores, energy, _ = score_comparison(
        pd.concat([hub, ours]), target, delays, _CONFIG, daily, NO_ZONES
    )
    hub_scores = scores.loc[scores["source"] == "hub"]
    full = scores.loc[scores["model"] == "teamA-weekly"]
    flat = scores.loc[scores["model"] == "flat"]
    assert _cells(scores) == _cells(hub_scores)
    assert _cells(flat) == _cells(full)
    assert set(flat["reference_date"]) == {"2026-10-24"}
    assert len(flat) == len(full)
    # The energy score sees the same cells: our model's matches teamA's.
    joint = energy.set_index(["model", "scale"])["n_cells"]
    for scale in set(energy["scale"]):
        assert joint[("flat", scale)] == joint[("teamA-weekly", scale)]
    table = summarise_comparison(scores, "flat").set_index("model")
    assert table.loc["flat", "n"] == table.loc["teamA-weekly", "n"]
    # Each row shows the hub's cells, so a team that missed some shows it.
    assert (table["hub_cells"] == len(full)).all()
    late = table.loc[table.index == "teamB-late"]
    assert (late["n"] < late["hub_cells"]).all()


def test_summarise_comparison_scores_crps(
    tmp_path: Path,
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    _write_hub(tmp_path)
    forecasts = pd.concat(
        [load_hub_submissions(tmp_path), _ours(target, delays, daily)]
    )
    scores, _, _ = score_comparison(
        forecasts, target, delays, _CONFIG, daily, NO_ZONES
    )
    assert {"crps", "log_crps"} <= set(scores.columns)
    table = summarise_comparison(scores, "flat")
    rows = table.set_index("model")
    assert rows.loc["flat", "rel_crps"] == pytest.approx(1)
    assert rows.loc["flat", "rel_log_crps"] == pytest.approx(1)
    assert {"crps", "log_crps"} <= set(table.columns)
    assert not any("wis" in c for c in table.columns)


def _submitted(model: str, ref: str, source: str = "submitted") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "model": model,
            "source": source,
            "reference_date": ref,
            "location": "CD",
            "target_end_date": "2026-11-21",
            "sample": [1, 2],
            "value": 1.0,
        }
    )


SUBMISSIONS = pd.DataFrame(
    {
        "reference_date": ["2026-11-14", "2026-11-21", "2026-11-21"],
        "hub_id": ["seabbs-renewal", "seabbs-renewal", "seabbs-rwnowcast"],
        "model": ["renewalbvd", "renewalsp", "randomwalknowcast"],
        "chain_start": ["renewalbvd", "renewalbvd", "randomwalknowcast"],
        "substituted": ["false", "true", "false"],
    }
)


def test_substituted_weeks_are_scored_under_their_own_label() -> None:
    """A week a fallback went out under seabbs-renewal is not scored as
    the chain's start."""
    from bdbvhub.compare import split_substituted, substituted_label

    forecasts = pd.concat(
        [
            _submitted("seabbs-renewal", "2026-11-14"),
            _submitted("seabbs-renewal", "2026-11-21"),
            _submitted("seabbs-rwnowcast", "2026-11-21"),
            _submitted("teamA", "2026-11-21", source="hub"),
            _submitted("renewalbvd", "2026-11-21", source="real"),
        ]
    )
    out = split_substituted(forecasts, SUBMISSIONS, "apart")
    got = set(zip(out["model"], out["reference_date"], strict=True))
    label = substituted_label("seabbs-renewal", "renewalsp")
    assert label == "seabbs-renewal [renewalsp]"
    assert got == {
        ("seabbs-renewal", "2026-11-14"),
        (label, "2026-11-21"),
        ("seabbs-rwnowcast", "2026-11-21"),
        ("teamA", "2026-11-21"),
        ("renewalbvd", "2026-11-21"),
    }
    assert len(out) == len(forecasts)


def test_substituted_weeks_can_be_kept_together() -> None:
    from bdbvhub.compare import split_substituted

    forecasts = _submitted("seabbs-renewal", "2026-11-21")
    out = split_substituted(forecasts, SUBMISSIONS, "together")
    assert out["model"].unique().tolist() == ["seabbs-renewal"]


def test_an_unknown_substituted_mode_stops() -> None:
    from bdbvhub.compare import split_substituted

    with pytest.raises(ValueError, match="substituted"):
        split_substituted(_submitted("x", "2026-11-21"), SUBMISSIONS, "mix")


def _git(cwd: Path, *args: str) -> None:
    import subprocess

    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def test_fetch_submissions_table_goes_on_without_a_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until main records a round the ledger has no submissions.csv, and
    `compare-hub --fetch` (Pages) must not stop on it."""
    from bdbvhub.compare import fetch_submissions_table

    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "submission-ledger")
    (origin / "state.json").write_text("{}")
    _git(origin, "add", "state.json")
    _git(origin, "commit", "-q", "-m", "ledger")
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    monkeypatch.chdir(clone)
    dest = tmp_path / "out" / "submissions.csv"
    assert fetch_submissions_table(dest) is None
    assert not dest.exists()
    (origin / "submissions.csv").write_text("reference_date,hub_id\n")
    _git(origin, "add", "submissions.csv")
    _git(origin, "commit", "-q", "-m", "table")
    assert fetch_submissions_table(dest) == dest
    assert dest.read_text() == "reference_date,hub_id\n"
