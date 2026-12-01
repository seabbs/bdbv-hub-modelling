"""The hub ensemble pools the teams' trajectories with equal weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from paperpipe.ensemble import ENSEMBLE, pool_trajectories


def _team(model: str, n: int, value: float, dates=("d1", "d2")) -> pd.DataFrame:
    rows = [
        {
            "model": model,
            "location": "CD",
            "origin_date": "r1",
            "target_date": date,
            "quantile_level": np.nan,
            "sample_id": k + 1,
            "value": value + k,
        }
        for date in dates
        for k in range(n)
    ]
    return pd.DataFrame(rows)


def test_the_pool_takes_the_same_number_of_draws_from_each_team() -> None:
    teams = pd.concat([_team("a", 4, 0.0), _team("b", 6, 100.0)])
    pool = pool_trajectories(teams)
    assert set(pool["model"]) == {ENSEMBLE}
    assert list(pool.columns) == list(teams.columns)
    for _, cell in pool.groupby("target_date"):
        # Four draws from each, so the teams weigh the same.
        assert (cell["value"] < 50).sum() == 4
        assert (cell["value"] >= 100).sum() == 4
        assert cell["sample_id"].is_unique


def test_a_trajectory_keeps_one_id_over_its_dates() -> None:
    teams = pd.concat([_team("a", 3, 0.0), _team("b", 3, 100.0)])
    pool = pool_trajectories(teams)
    wide = pool.pivot_table(
        index="sample_id", columns="target_date", values="value"
    )
    assert len(wide) == 6
    # Each team's draw k is the same trajectory at both dates.
    assert (wide["d1"] == wide["d2"]).all()


def test_a_forecast_one_team_made_is_not_pooled() -> None:
    teams = pd.concat([_team("a", 3, 0.0), _team("b", 3, 100.0, dates=("d1",))])
    pool = pool_trajectories(teams)
    assert set(pool["target_date"]) == {"d1"}
    assert pool_trajectories(teams.iloc[:0]).empty


def test_trajectories_stay_whole_when_teams_number_their_draws_apart() -> None:
    # One team numbers its draws from 11, and the two share no id.
    late = _team("b", 3, 100.0)
    late = late.assign(sample_id=late["sample_id"] + 10)
    pool = pool_trajectories(pd.concat([_team("a", 3, 0.0), late]))
    for _, cell in pool.groupby("target_date"):
        assert cell["sample_id"].is_unique
        assert len(cell) == 6
    wide = pool.pivot_table(
        index="sample_id", columns="target_date", values="value"
    )
    assert (wide["d1"] == wide["d2"]).all()
