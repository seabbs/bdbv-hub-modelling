"""Each study's scores broken down by target and level, plus overall."""

import pandas as pd
import pytest

from paperdata.synthetic_runner import AGGREGATIONS
from paperfigs.dummy import dummy_study
from paperfigs.scores import score_forecasts
from paperpipe.breakdowns import (
    LEVEL_ALL,
    TARGET_ALL,
    breakdown_summary,
    breakdown_table,
    key_breakdown,
    score_levels,
)
from paperpipe.outputs import REFERENCE

THREE_DAY = {k for k, a in AGGREGATIONS.items() if a.days == 3}


@pytest.fixture(scope="module")
def germany():
    fc, _ = dummy_study("germany", targets=True)
    return score_forecasts(fc)


@pytest.fixture(scope="module")
def synthetic():
    fc, _ = dummy_study("synthetic", n_samples=20, targets=True)
    return score_forecasts(fc)


def test_dummy_studies_give_every_target_only_when_asked():
    fc, obs = dummy_study("germany")
    assert set(fc["target"]) == set(obs["target"]) == {"7day"}
    fc, obs = dummy_study("germany", targets=True)
    assert set(fc["target"]) == set(obs["target"]) == {"7day", "daily"}


def test_dummy_synthetic_targets_are_the_aggregations_scored():
    fc, _ = dummy_study("synthetic", n_samples=5, targets=True)
    assert set(fc["target"]) == {
        "weekly",
        "weekly_counts",
        "weekly_daily_releases",
        "7day",
        "daily",
        *THREE_DAY,
    }


def test_levels_follow_each_studys_hierarchy():
    rows = pd.DataFrame(
        {
            "study": ["germany"] * 3 + ["ebola"] * 3 + ["synthetic"] * 4,
            "location": [
                "DE",
                "DE-BY",
                "DE",
                "CD",
                "CD-KS",
                "CD-KS-01",
                "1-0001_CD",
                "1-0001_CD-01",
                "1-0001_CD-A1",
                "1-0001_CD-01-A1",
            ],
            "stratum": ["all", "all", "80+", *["all"] * 7],
        }
    )
    assert list(score_levels(rows)) == [
        "national",
        "states",
        "age groups",
        "national",
        "provinces",
        "zones",
        "national",
        "places",
        "age groups",
        "places by age",
    ]


def test_germany_is_broken_down_by_level_within_each_target(germany):
    table = breakdown_table(germany)
    assert set(table["target"]) == {"7day", "daily"}
    assert set(table["level"]) == {
        LEVEL_ALL,
        "national",
        "states",
        "age groups",
    }
    # The two German targets are never pooled.
    assert TARGET_ALL not in set(table["target"])
    ref = table.loc[table["model"] == REFERENCE, "rel_score"]
    assert ref.eq(1.0).all()


def test_synthetic_scores_are_also_pooled_over_its_aggregations(synthetic):
    table = breakdown_table(synthetic)
    assert TARGET_ALL in set(table["target"])
    overall = table.loc[table["level"] == LEVEL_ALL]
    pooled = overall.loc[overall["target"] == TARGET_ALL]
    shared = overall.loc[
        (overall["target"] != TARGET_ALL)
        & overall["model"].isin(set(pooled["model"]))
    ]
    assert pooled["n"].sum() == shared["n"].sum()


def test_the_key_breakdown_is_by_level_or_by_aggregation(germany, synthetic):
    de = key_breakdown(breakdown_table(germany), "germany")
    assert list(de.columns[:2]) == ["model", LEVEL_ALL]
    assert {"national", "states", "age groups"} <= set(de.columns)
    sy = key_breakdown(breakdown_table(synthetic), "synthetic")
    assert {TARGET_ALL, "weekly", "daily", "7day", *THREE_DAY} <= set(
        sy.columns
    )


def test_the_synthetic_breakdown_table_has_the_three_day_aggregations(
    synthetic,
):
    table = breakdown_table(synthetic)
    assert set(table["target"]) >= THREE_DAY
    for target in THREE_DAY:
        rows = table.loc[table["target"] == target]
        assert set(rows["level"]) >= {LEVEL_ALL, "national"}
        ref = rows.loc[rows["model"] == REFERENCE, "rel_score"]
        assert ref.eq(1.0).all()


def test_the_summary_quotes_each_breakdown_against_the_random_walk(germany):
    out = breakdown_summary(breakdown_table(germany))
    assert out["7day"]["national"]["randomwalknowcast"] == 1.0
    assert isinstance(out["daily"]["age_groups"]["foundation"], float)
    assert out["7day"]["all"]["foundation"] > 0


def test_the_si_figure_has_a_grid_per_target_or_level(germany, synthetic):
    from nowcasteval.labels import model_label

    from paperfigs.breakdowns import breakdown_figure

    fig = breakdown_figure(breakdown_table(germany), "germany")
    titles = [ax.get_title() for ax in fig.axes]
    assert titles == ["7-day rolling sums", "Daily counts"]
    # Models are rows named on the axis, the reference first.
    names = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert names[0] == model_label(REFERENCE)
    fig = breakdown_figure(breakdown_table(synthetic), "synthetic")
    assert fig.axes[0].get_title() == "All levels"


def test_every_study_has_the_si_breakdown_figure():
    from paperpipe.outputs import figure_names

    for study in ("synthetic", "germany", "ebola"):
        assert "si-breakdown" in figure_names(study, "si")


def test_the_summary_step_writes_each_studys_breakdown(germany, tmp_path):
    import yaml

    from paperpipe.__main__ import main

    main_dir, si_dir = tmp_path / "main", tmp_path / "si"
    from paperpipe.outputs import score_tables

    locations = pd.DataFrame({"location": ["DE"], "delay_days": [40]})
    score_tables("germany", germany, locations, main_dir, si_dir)
    meta = tmp_path / "germany-meta.json"
    meta.write_text('{"study": "germany", "source": "dummy", "note": ""}')
    out = tmp_path / "results.yml"
    main(
        [
            "summary",
            "--mode",
            "development",
            "--meta",
            str(meta),
            "--scores",
            str(main_dir / "germany-scores.csv"),
            "--out",
            str(out),
        ]
    )
    got = yaml.safe_load(out.read_text())["results"]["germany"]["breakdown"]
    assert got["7day"]["states"]["randomwalknowcast"] == 1.0
    assert "foundation" in got["daily"]["age_groups"]


def test_the_summary_quotes_the_outbreaks_of_the_further_aggregations(
    synthetic, tmp_path
):
    import yaml

    from paperpipe.__main__ import main
    from paperpipe.outputs import score_tables

    main_dir, si_dir = tmp_path / "main", tmp_path / "si"
    locations = pd.DataFrame(
        {"location": ["x"], "delay_days": [7], "trajectory": ["growth"]}
    )
    score_tables("synthetic", synthetic, locations, main_dir, si_dir)
    meta = tmp_path / "synthetic-meta.json"
    meta.write_text('{"study": "synthetic", "source": "dummy", "note": ""}')
    out = tmp_path / "results.yml"
    main(
        [
            "summary",
            "--mode",
            "development",
            "--meta",
            str(meta),
            "--scores",
            str(main_dir / "synthetic-scores.csv"),
            "--out",
            str(out),
            "--aggregation-outbreaks",
            "20",
        ]
    )
    got = yaml.safe_load(out.read_text())["results"]["synthetic"]
    assert got["aggregation_outbreaks"] == 20
    assert "7day" in got["breakdown"]


def test_the_synthetic_main_table_is_of_its_default_aggregation(
    synthetic, tmp_path
):
    from paperpipe.outputs import score_tables

    main_dir, si_dir = tmp_path / "main", tmp_path / "si"
    locations = pd.DataFrame(
        {"location": ["x"], "delay_days": [7], "trajectory": ["growth"]}
    )
    score_tables("synthetic", synthetic, locations, main_dir, si_dir)
    got = pd.read_csv(main_dir / "synthetic-scores.csv")
    weekly = synthetic.loc[synthetic["target"] == "weekly"]
    score_tables("synthetic", weekly, locations, tmp_path / "m", tmp_path / "s")
    want = pd.read_csv(tmp_path / "m" / "synthetic-scores.csv")
    pd.testing.assert_frame_equal(got, want)


def test_the_pooled_aggregations_share_their_outbreaks_and_models(synthetic):
    # Only the main text's models have every aggregation; the rest are
    # left out of the pooled score rather than scored on fewer.
    table = breakdown_table(synthetic)
    pooled = table.loc[table["target"] == TARGET_ALL]
    assert set(pooled["model"]) == {
        "randomwalknowcast",
        "foundation_zeroshot_complete",
        "foundation_zeroshot",
        "foundation",
    }
    one = synthetic.loc[synthetic["model"] == "foundation"]
    n = pooled.loc[
        (pooled["model"] == "foundation") & (pooled["level"] == LEVEL_ALL), "n"
    ]
    assert int(n.iloc[0]) == len(one)


def test_a_study_without_the_baseline_is_pending(germany):
    # Only the hub teams scored, as before our models' scores exist.
    teams = germany.loc[germany["model"] != REFERENCE]
    table = breakdown_table(teams)
    assert table.empty


def test_tables_of_a_study_without_the_baseline_are_pending(germany, tmp_path):
    from paperpipe.outputs import ABLATIONS_PENDING, PENDING, score_tables

    teams = germany.loc[germany["model"] != REFERENCE]
    locations = pd.DataFrame({"location": ["DE"], "delay_days": [40]})
    written = score_tables(
        "germany", teams, locations, tmp_path / "main", tmp_path / "si"
    )
    assert written
    for path in written:
        pending = (
            ABLATIONS_PENDING
            if path.name == "germany-ablations.csv"
            else PENDING["germany"]
        )
        assert path.with_suffix(".md").read_text() == pending


def test_the_breakdown_figure_of_a_pending_study_says_so():
    from paperpipe.outputs import breakdown_or_pending

    fig = breakdown_or_pending(pd.DataFrame(), "germany")
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert any("Waiting" in t for t in texts)


def test_figures_of_a_study_without_the_baseline_are_pending(germany, tmp_path):
    from paperpipe.outputs import figure_names, write_figures

    teams = germany.loc[germany["model"] != REFERENCE]
    written = write_figures(
        "germany",
        pd.DataFrame(columns=["model"]),
        pd.DataFrame(),
        teams,
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        truth=pd.DataFrame(),
        nowcasts={},
        baseline=REFERENCE,
    )
    names = [*figure_names("germany", "main"), *figure_names("germany", "si")]
    assert len(written) == len(names)
    # Each has a vector copy beside it, for the paper's PDF.
    assert all(path.suffix == ".png" for path in written)
    assert all(path.with_suffix(".pdf").stat().st_size for path in written)


def test_the_summary_of_a_pending_score_table_is_pending():
    from paperpipe.summary import study_summary

    meta = {"study": "germany", "source": "real", "note": ""}
    pending = pd.DataFrame(columns=["study", "model", "period"])
    got = study_summary(meta, pending, mode="development")
    assert got["models"] in ("pending", {}) or all(
        v == "pending" for v in got["models"].values()
    )
