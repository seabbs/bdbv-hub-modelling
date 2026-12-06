"""A forecast's target is one of its keys, defaulting by study."""

import pandas as pd
import pytest

from paperfigs.schema import (
    DEFAULT_TARGETS,
    FORECAST_KEYS,
    validate_forecasts,
    validate_observations,
)
from paperfigs.scores import relative_scores, score_forecasts
from paperfigs.truth import attach_truth, rolling_truth


def _quantiles(model, target, value, truth=float("nan")):
    return pd.DataFrame(
        {
            "study": "germany",
            "model": model,
            "location": "DE",
            "stratum": "all",
            "target": target,
            "origin_date": pd.Timestamp("2021-12-01"),
            "target_date": pd.Timestamp("2021-11-30"),
            "horizon": -1,
            "quantile_level": [0.25, 0.5, 0.75],
            "sample_id": pd.array([pd.NA] * 3, dtype="Int64"),
            "value": [value - 1, value, value + 1],
            "truth": truth,
        }
    )


def test_target_is_a_forecast_key():
    assert "target" in FORECAST_KEYS


def test_a_table_without_targets_takes_its_studys_default():
    fc = _quantiles("a", "7day", 10.0).drop(columns="target")
    out = validate_forecasts(fc)
    assert set(out["target"]) == {DEFAULT_TARGETS["germany"]}


def test_two_targets_with_the_same_other_keys_are_two_forecasts():
    fc = pd.concat(
        [_quantiles("a", "7day", 70.0), _quantiles("a", "daily", 10.0)],
        ignore_index=True,
    )
    out = validate_forecasts(fc)
    assert sorted(out["target"].unique()) == ["7day", "daily"]


def test_each_target_takes_its_own_truth():
    obs = pd.DataFrame(
        {
            "study": "germany",
            "location": "DE",
            "stratum": "all",
            "target": ["7day", "daily"],
            "target_date": pd.Timestamp("2021-11-30"),
            "as_of_date": pd.Timestamp("2021-11-30"),
            "value": [70.0, 10.0],
        }
    )
    truth = rolling_truth(validate_observations(obs), delay_days=0)
    fc = pd.concat(
        [_quantiles("a", "7day", 70.0), _quantiles("a", "daily", 10.0)],
        ignore_index=True,
    )
    out = attach_truth(validate_forecasts(fc), truth)
    got = out.drop_duplicates("target").set_index("target")["truth"]
    assert got.to_dict() == {"7day": 70.0, "daily": 10.0}


def test_relative_scores_pair_forecasts_within_a_target():
    fc = pd.concat(
        [
            _quantiles("base", "7day", 60.0, truth=70.0),
            _quantiles("base", "daily", 10.0, truth=10.0),
            _quantiles("a", "7day", 70.0, truth=70.0),
        ],
        ignore_index=True,
    )
    sc = score_forecasts(validate_forecasts(fc))
    assert set(sc["target"]) == {"7day", "daily"}
    pooled = relative_scores(sc, baseline="base").set_index("model")
    week = sc.loc[sc["target"] == "7day"].set_index("model")["score"]
    # Paired with the baseline's 7-day forecast only, not its daily one.
    assert pooled.loc["a", "rel_score"] == pytest.approx(
        week["a"] / week["base"]
    )
    assert pooled.loc["a", "n"] == 1


def test_german_data_give_the_daily_counts_beside_the_7_day_sums(
    monkeypatch,
):
    from pathlib import Path

    from nowcastgermany.data import read_triangle

    from paperdata import germany

    # The fixture is the triangle as read, not the hub's raw file.
    monkeypatch.setattr(germany, "hub_triangle", read_triangle)

    fixture = (
        Path(__file__).resolve().parents[2]
        / "tests"
        / "fixtures"
        / "germany"
        / "germany_covid19_hosp.csv.gz"
    )
    obs = germany.observations(
        fixture, pd.Timestamp("2021-10-04"), pd.Timestamp("2021-10-05")
    )
    assert sorted(obs["target"].unique()) == ["7day", "daily"]
    one = obs.loc[
        (obs["location"] == "DE")
        & (obs["stratum"] == "all")
        & (obs["as_of_date"] == pd.Timestamp("2021-10-05"))
    ].pivot_table(index="target_date", columns="target", values="value")
    # A 7-day sum is the sum of its days as the same release gave them.
    week = one["daily"].rolling(7).sum().dropna()
    assert (week == one.loc[week.index, "7day"]).all()
    validate_observations(obs)


def test_the_german_rules_ask_for_both_targets():
    from pathlib import Path

    snakefile = (
        Path(__file__).resolve().parents[1] / "workflow" / "Snakefile"
    ).read_text()
    # germany_development and germany_heldout, and their ablation
    # counterparts.
    assert snakefile.count("--targets 7day daily") == 4
