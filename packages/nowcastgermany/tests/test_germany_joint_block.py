"""Chronos-2 forecasts each German nowcast date as one joint block."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster as foundation
from nowcastgermany import evaluation as de
from nowcastgermany.data import (
    AGE_GROUPS,
    ALL_AGES,
    GERMANY,
    PLACE_NAMES,
    joint_task,
    level,
    nowcast_tasks,
    place_code,
    read_triangle,
)
from nowcastutils.base import NATIONAL

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "germany"
    / "germany_covid19_hosp.csv.gz"
)
DATE = "2021-10-16"
HORIZONS = range(-14, 8, 7)
STATE = "DE-BY"


@pytest.fixture(scope="module")
def triangle() -> pd.DataFrame:
    """The fixture with Bavaria's age groups, as the hub has every state's."""
    rows = read_triangle(FIXTURE)
    ages = rows.loc[
        (rows["location"] == GERMANY) & (rows["age_group"] != ALL_AGES)
    ]
    bavaria = ages.assign(location=STATE, confirm=ages["confirm"] // 5)
    return pd.concat([rows, bavaria], ignore_index=True)


def test_one_task_holds_germany_states_ages_and_state_ages(
    triangle: pd.DataFrame,
) -> None:
    task = joint_task(triangle, DATE, 20, 1, HORIZONS, max_delay=40)
    states = {place_code(s) for s in ("DE-BE", "DE-BY")}
    ages = {place_code(GERMANY, a) for a in AGE_GROUPS}
    zones = {place_code(STATE, a) for a in AGE_GROUPS}
    assert set(task.locations) == states | ages
    assert set(task.zone_codes) == zones
    assert set(task.daily_history["location"]) == {NATIONAL} | states | ages
    assert set(task.zone_daily_history["location"]) == zones
    assert set(task.zone_history["location"]) == zones
    assert task.max_delay == 40
    # The tree tasks are those of the comparison models, unchanged.
    tree = nowcast_tasks(triangle, DATE, 20, 1, HORIZONS, max_delay=40)
    assert [set(t.locations) for t in tree] == [states, ages]
    assert task.target_end_dates == tree[0].target_end_dates


class _Pipeline:
    """Quantiles set by each group's own values."""

    quantiles = (0.1, 0.5, 0.9)

    def predict_quantiles(
        self, inputs, prediction_length, quantile_levels, **_kw
    ):
        import torch

        out = []
        for g in inputs:
            own = np.atleast_2d(g["target"]).mean(axis=1)
            week = np.arange(prediction_length)
            q = own[:, None, None] + week[None, :, None]
            q = q + np.asarray(quantile_levels)[None, None]
            out.append(torch.tensor(q, dtype=torch.float32))
        return out, None


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_chronos_forecasts_one_block_and_the_hub_rows_are_unchanged(
    triangle: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _Pipeline())
    seen: dict[str, list] = {}
    real = de.forecast_quantiles

    def record(model, task, *args, **kwargs):
        seen.setdefault(model.name, []).append(task)
        return real(model, task, *args, **kwargs)

    monkeypatch.setattr(de, "forecast_quantiles", record)
    models = ["randomwalknowcast", "foundation_zeroshot"]
    out = de.germany_forecasts(
        models, triangle, [DATE], 20, 1, horizons=HORIZONS, max_delay=40
    )
    # Chronos-2 sees one block: Germany, the states, the national age
    # groups and the state age groups; the walk the two tree tasks.
    (block,) = seen["foundation_zeroshot"]
    assert set(block.zone_codes) == {place_code(STATE, a) for a in AGE_GROUPS}
    assert len(seen["randomwalknowcast"]) == 2
    # Each model has one row per hub place, sum and level: Germany once,
    # the states and the national age groups, no state age groups.
    places = {GERMANY, "DE-BE", "DE-BY", *AGE_GROUPS}
    for name in models:
        rows = out.loc[(out["model"] == name) & (out["target"] == "7day")]
        assert set(rows["location"]) == places
        key = ["location", "target_end_date", "quantile"]
        assert not rows.duplicated(key).any()
        assert set(rows["location"]) <= set(PLACE_NAMES)
    assert {level(p) for p in out["location"]} == {"national", "states", "age"}


def _baselinenowcast_inputs(triangle: pd.DataFrame):
    from nowcastutils.base import get_model

    task = joint_task(triangle, DATE, 20, 1, HORIZONS, max_delay=40)
    model = get_model("foundation_zeroshot_baselinenowcast").for_task(task)
    rows, places, weeks = model._rows(task)
    return model._triangle(rows, places, weeks[-1]), places, task


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_baselinenowcast_nowcasts_every_series_of_the_block(
    triangle: pd.DataFrame,
) -> None:
    # The states' age groups are zones of the block, with their own
    # releases: each is nowcast from its own triangle.
    tri, places, task = _baselinenowcast_inputs(triangle)
    assert {place_code(STATE, a) for a in AGE_GROUPS} <= set(places)
    _, draws = foundation.baselinenowcast_draws(tri, places, task, "s")
    assert np.isfinite(draws).all()


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="needs jax")
def test_the_7_day_nowcast_of_germany_is_its_own(
    triangle: pd.DataFrame,
) -> None:
    # Germany is not the sum of the block's provinces, which hold the
    # states and the age groups, each summing to it.
    tri, places, task = _baselinenowcast_inputs(triangle)
    context, _ = foundation.seven_day_nowcast(task, places, tri)
    ages = [places.index(place_code(GERMANY, a)) for a in AGE_GROUPS]
    germany = context[places.index(NATIONAL)]
    have = ~np.isnan(germany)
    assert have.any()
    # The fixture's states are two of sixteen, so only the age groups sum
    # to Germany: its nowcast is near theirs, not theirs and the states'.
    ratio = germany[have] / context[ages].sum(axis=0)[have]
    assert 0.9 < np.median(ratio) < 1.1


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_the_joint_block_has_training_s_block_limit(
    triangle: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Over the limit the block is cut into views, as training cuts it.
    from nowcastfoundation.finetune.chronos import workflow_finetune

    monkeypatch.setattr(foundation, "_chronos", lambda *_: _Pipeline())
    monkeypatch.delenv(foundation.BLOCK_LIMIT_ENV, raising=False)
    limits = []
    real = de.forecast_quantiles

    def record(model, task, *args, **kwargs):
        limits.append(model.block_limit)
        return real(model, task, *args, **kwargs)

    monkeypatch.setattr(de, "forecast_quantiles", record)
    de.germany_forecasts(
        ["foundation_zeroshot"], triangle, [DATE], 20, 1, horizons=HORIZONS
    )
    assert limits == [workflow_finetune("block_limit")]


def test_a_checkpoint_s_forecasts_take_its_training_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from nowcastfoundation import forecaster
    from nowcastfoundation.finetune.chronos import workflow_finetune

    (tmp_path / "settings.json").write_text(json.dumps({"block_limit": 700}))
    monkeypatch.setattr(forecaster, "finetuned_adapter", lambda _c: tmp_path)
    assert de.training_limit(object()) == 700
    (tmp_path / "settings.json").write_text(json.dumps({}))
    assert de.training_limit(object()) == workflow_finetune("block_limit")
    assert de.training_limit(None) == workflow_finetune("block_limit")
