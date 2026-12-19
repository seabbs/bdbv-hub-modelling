"""A block over the limit is cut into views at inference, as in training."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("jax")

from test_foundation_baselinenowcast import HORIZONS, NOWCAST, _triangle

from nowcastfoundation.forecaster import FoundationModel, block_views
from nowcastutils.base import NATIONAL


def _owners(views):
    return [p for _, owned in views for p in owned]


def test_a_nested_block_is_its_top_and_each_province_with_its_zones():
    zones = [f"XX-AA-0{i}" for i in range(1, 6)] + ["XX-BB-01"]
    places = (NATIONAL, "XX-AA", "XX-BB", *zones)
    views = block_views(places, 3)
    assert views[0] == ((NATIONAL, "XX-AA", "XX-BB"),) * 2
    assert all(len(v) <= 3 for v, _ in views)
    # Every place is forecast by exactly one view.
    assert sorted(_owners(views)) == sorted(places)
    assert ("XX-AA", "XX-AA-01", "XX-AA-02") in [v for v, _ in views]
    assert {p: v for v, o in views for p in o}["XX-BB-01"] == (
        "XX-BB",
        "XX-BB-01",
    )


def test_a_nested_block_whose_top_does_not_fit_has_the_country_alone():
    # As training's `system_views`: the country alone on top, and each
    # province forecast by the first of its own views.
    zones = ["XX-AA-01", "XX-AA-02", "XX-AA-03", "XX-BB-01", "XX-CC-01"]
    places = (NATIONAL, "XX-AA", "XX-BB", "XX-CC", *zones)
    views = block_views(places, 3)
    assert views[0] == ((NATIONAL,), (NATIONAL,))
    assert [v for v, _ in views[1:]] == [
        ("XX-AA", "XX-AA-01", "XX-AA-02"),
        ("XX-AA", "XX-AA-03"),
        ("XX-BB", "XX-BB-01"),
        ("XX-CC", "XX-CC-01"),
    ]
    owner = {p: v for v, o in views for p in o}
    assert sorted(_owners(views)) == sorted(places)
    assert owner["XX-AA"] == ("XX-AA", "XX-AA-01", "XX-AA-02")
    assert owner["XX-AA-03"] == ("XX-AA", "XX-AA-03")


def test_a_nested_block_s_views_are_training_s_system_views():
    from nowcastfoundation.finetune.chronos import system_views

    # Training's places are `<group>-<leaf>`; the forecasts' zones are
    # `<province>-<zone>`, the province `XX-<group>`.
    groups = {"A": 4, "B": 1, "C": 2}
    leaves = [f"{g}-{i}" for g, n in groups.items() for i in range(n)]
    trained = (NATIONAL, *groups, *leaves)
    rename = {NATIONAL: NATIONAL} | {g: f"XX-{g}" for g in groups}
    rename |= {leaf: f"XX-{leaf}" for leaf in leaves}
    places = tuple(rename[p] for p in trained)
    for cap in (2, 3, 4, 5):
        expected = [
            tuple(rename[p] for p in view)
            for _, view, _ in system_views(trained, cap)
        ]
        assert [v for v, _ in block_views(places, cap)] == expected


def test_a_flat_block_is_the_country_and_chunks_under_it():
    places = (NATIONAL, "A", "B", "C", "D", "E")
    views = block_views(places, 3)
    assert views == [
        ((NATIONAL,), (NATIONAL,)),
        ((NATIONAL, "A", "B"), ("A", "B")),
        ((NATIONAL, "C", "D"), ("C", "D")),
        ((NATIONAL, "E"), ("E",)),
    ]
    assert block_views(places, 6) == [(places, places)]


def test_forecasts_have_no_block_limit_by_default(monkeypatch):
    import yaml

    from nowcastfoundation.finetune.chronos import ROOT
    from nowcastfoundation.forecaster import BLOCK_LIMIT_ENV

    monkeypatch.delenv(BLOCK_LIMIT_ENV, raising=False)
    config = yaml.safe_load((ROOT / "workflow/config.yaml").read_text())
    # Training's limit applies to training only.
    assert config["forecast"]["block_limit"] == "none"
    assert config["finetune"]["block_limit"] not in (None, "none")
    model = FoundationModel("x", "daily", "ragged")
    assert model.block_limit is None
    assert model.resolved_block_limit() is None


def test_the_environment_or_config_sets_a_forecast_block_limit(
    monkeypatch, tmp_path
):
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.forecaster import (
        BLOCK_LIMIT_ENV,
        forecast_block_limit,
    )

    monkeypatch.setenv(BLOCK_LIMIT_ENV, "4000")
    model = FoundationModel("x", "daily", "ragged")
    assert model.resolved_block_limit() == 4000
    monkeypatch.setenv(BLOCK_LIMIT_ENV, "none")
    assert forecast_block_limit() is None
    monkeypatch.delenv(BLOCK_LIMIT_ENV)
    (tmp_path / "workflow").mkdir()
    (tmp_path / "workflow" / "config.yaml").write_text(
        "forecast:\n  block_limit: 2500\n"
    )
    monkeypatch.setattr(ft, "ROOT", tmp_path)
    assert forecast_block_limit() == 2500
    # An explicit limit wins.
    model = FoundationModel("x", "daily", "ragged", block_limit=300)
    assert model.resolved_block_limit() == 300


def test_a_checkpoint_forecasts_with_no_block_limit(tmp_path, monkeypatch):
    import json

    from nowcastfoundation.forecaster import BLOCK_LIMIT_ENV, local_checkpoint

    monkeypatch.delenv(BLOCK_LIMIT_ENV, raising=False)
    adapter = tmp_path / "train" / "n1000" / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter.parent / "settings.json").write_text(
        json.dumps({"hash": "a", "block_limit": 1000})
    )
    # Training's limit, in the checkpoint's settings, does not cap forecasts.
    model = FoundationModel(
        "x", "daily", "ragged", local_checkpoint(adapter.parent)
    )
    assert model.resolved_block_limit() is None


def _own_sampler(seen):
    # Each series' draws are its own last context value: a sampler under
    # which cutting a block into views must change nothing.
    def sample(groups, horizon, n, _seed):
        out = []
        for g in groups:
            seen.append(g)
            target = np.atleast_2d(g["target"])
            last = target[:, -1][None, :, None]
            out.append(np.broadcast_to(last, (n, target.shape[0], horizon)))
        return out

    return sample


@pytest.mark.usefixtures("zero_head")
def test_cutting_a_block_changes_nothing_a_series_forecasts_alone():
    from bdbvhub.models import get_model
    from nowcastgermany.data import nowcast_tasks

    task = nowcast_tasks(_triangle(), NOWCAST, 4, 7, horizons=HORIZONS)[0]
    model: FoundationModel = get_model("foundation_zeroshot")
    whole_seen, cut_seen = [], []
    whole = dataclasses.replace(model, sample=_own_sampler(whole_seen))
    per = 2 + whole.lag_count(task)
    cut = dataclasses.replace(
        model, sample=_own_sampler(cut_seen), block_limit=2 * per
    )
    a = whole.forecast_both(task)
    b = cut.forecast_both(task)
    assert len(whole_seen) < len(cut_seen)
    for g in cut_seen:
        series = np.atleast_2d(g["target"]).shape[0]
        series += len(g.get("past_covariates", {}))
        assert series <= 2 * per
    for x, y in zip(a, b, strict=True):
        assert (
            x.sort_values(list(x.columns[:-1]))
            .reset_index(drop=True)
            .equals(y.sort_values(list(y.columns[:-1])).reset_index(drop=True))
        )
