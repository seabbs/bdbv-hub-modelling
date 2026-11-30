"""Each study's scores broken down by target and level, plus overall."""

import pandas as pd
import pytest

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
    pooled = table.loc[
        (table["target"] == TARGET_ALL) & (table["level"] == LEVEL_ALL)
    ]
    assert (
        pooled["n"].sum()
        == table.loc[
            (table["target"] != TARGET_ALL) & (table["level"] == LEVEL_ALL), "n"
        ].sum()
    )


def test_the_key_breakdown_is_by_level_or_by_aggregation(germany, synthetic):
    de = key_breakdown(breakdown_table(germany), "germany")
    assert list(de.columns[:2]) == ["model", LEVEL_ALL]
    assert {"national", "states", "age groups"} <= set(de.columns)
    sy = key_breakdown(breakdown_table(synthetic), "synthetic")
    assert {TARGET_ALL, "weekly", "daily", "7day"} <= set(sy.columns)


def test_the_summary_quotes_each_breakdown_against_the_random_walk(germany):
    out = breakdown_summary(breakdown_table(germany))
    assert out["7day"]["national"]["randomwalknowcast"] == 1.0
    assert isinstance(out["daily"]["age_groups"]["foundation"], float)
    assert out["7day"]["all"]["foundation"] > 0
