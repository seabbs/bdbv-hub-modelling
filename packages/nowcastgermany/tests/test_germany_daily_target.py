"""The German daily counts reach the paper's table beside the 7-day sums.

The checkpoint units forecast both views (`TARGETS`); the paper's table
carries each row's `target`, its data give each day's count as each
release reported it, and the page's scores stay on the 7-day sums.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nowcastgermany.data import hub_target, read_triangle
from nowcastgermany.evaluation import (
    PAPER_COLUMNS,
    asof_sums,
    paper_forecasts,
    score_germany,
)
from nowcastgermany.store import read_unit, units_forecasts

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = (
    ROOT / "tests" / "fixtures" / "germany" / "germany_covid19_hosp.csv.gz"
)
LEVELS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)


def _rows(origin: str, model: str = "randomwalknowcast") -> pd.DataFrame:
    rows = []
    for target in ("7day", "daily"):
        for h in (0, -7):
            end = pd.Timestamp(origin) + pd.Timedelta(days=h)
            for q in LEVELS:
                rows.append(
                    {
                        "model": model,
                        "target": target,
                        "origin": origin,
                        "location": "DE",
                        "target_end_date": str(end)[:10],
                        "horizon": h,
                        "quantile": q,
                        "value": 100.0 * q,
                        "truth": 50.0,
                        "truth_vintage": str(end + pd.Timedelta(days=40))[:10],
                    }
                )
    return pd.DataFrame(rows)


def test_hub_target_of_one_day_is_each_day_as_each_release_reports_it():
    triangle = read_triangle(FIXTURE)
    out = hub_target(triangle, ["2021-10-01"], days=1).set_index(
        ["location", "vintage"]
    )
    rows = triangle.loc[
        (triangle["location"] == "DE-BY")
        & (triangle["age_group"] == "00+")
        & (triangle["reference_date"] == "2021-10-01")
        & (triangle["report_date"] <= "2021-10-05")
    ]
    want = rows.sort_values("report_date")["confirm"].iloc[-1]
    assert out.loc[("DE-BY", "2021-10-05"), "total"] == want


def test_asof_sums_of_one_day_are_the_daily_counts():
    triangle = read_triangle(FIXTURE)
    got = asof_sums(triangle, ["2021-10-04"], weeks=1, days=1)
    want = hub_target(triangle, sorted(set(got["target_end_date"])), days=1)
    want = want.loc[want["vintage"] == "2021-10-04"]
    both = got.merge(want, on=["location", "target_end_date"])
    assert len(both) == len(got) == len(want)
    assert (both["total_x"] == both["total_y"]).all()


def test_the_paper_table_carries_each_rows_target():
    assert "target" in PAPER_COLUMNS
    paper = paper_forecasts(_rows("2021-12-01"))
    assert list(paper.columns) == list(PAPER_COLUMNS)
    assert sorted(paper["target"].unique()) == ["7day", "daily"]


def test_a_table_without_targets_is_of_the_7_day_sums():
    paper = paper_forecasts(_rows("2021-12-01").drop(columns="target"))
    assert set(paper["target"]) == {"7day"}


def test_the_pages_scores_stay_on_the_7_day_sums():
    # The daily rows first, so a pooled score would take them.
    rows = _rows("2021-12-01").sort_values("target", ascending=False)
    daily = rows["target"] == "daily"
    rows.loc[daily, "value"] = rows.loc[daily, "value"] / 7
    got = score_germany(rows, truth_delay=40)
    want = score_germany(rows.loc[~daily], truth_delay=40)
    pd.testing.assert_frame_equal(
        got.reset_index(drop=True), want.reset_index(drop=True)
    )


def _unit(root: Path, origins: tuple[str, ...]) -> Path:
    root.mkdir(parents=True)
    for origin in origins:
        _rows(origin).to_csv(root / f"{origin}.csv.gz", index=False)
    return root


def test_a_unit_keeps_the_targets_asked_for(tmp_path: Path):
    unit = _unit(tmp_path / "reference", ("2021-11-22",))
    assert "target" not in read_unit(unit).columns
    both = read_unit(unit, targets=("7day", "daily"))
    assert sorted(both["target"].unique()) == ["7day", "daily"]
    stacked = units_forecasts(
        [unit], "2022-02-10", ["randomwalknowcast"], ("7day", "daily")
    )
    assert sorted(stacked["target"].unique()) == ["7day", "daily"]


def test_units_and_paper_write_the_targets_asked_for(tmp_path: Path):
    from nowcastgermany import cli

    config = ROOT / "packages" / "nowcastgermany" / "config" / "germany.toml"
    unit = _unit(tmp_path / "reference", ("2021-11-22",))
    out = tmp_path / "results"
    args = ["units", str(unit), "--out", str(out), "--config", str(config)]
    assert cli.main([*args, "--targets", "7day", "daily"]) == 0
    forecasts = pd.read_csv(out / "forecasts.csv.gz")
    assert sorted(forecasts["target"].unique()) == ["7day", "daily"]
    scores = pd.read_csv(out / "scores.csv.gz")
    assert len(scores) == len(score_germany(_rows("2021-11-22"), 40))
    assert (
        cli.main(["paper", "--config", str(config), "--results", str(out)]) == 0
    )
    paper = pd.read_csv(out / "paper-forecasts.csv.gz")
    assert sorted(paper["target"].unique()) == ["7day", "daily"]
