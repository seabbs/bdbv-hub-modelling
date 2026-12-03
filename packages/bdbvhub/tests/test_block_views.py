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


def test_zero_shot_forecasts_with_the_workflow_s_block_limit(monkeypatch):
    from nowcastfoundation.finetune.chronos import workflow_finetune
    from nowcastfoundation.forecaster import BLOCK_LIMIT_ENV

    monkeypatch.delenv(BLOCK_LIMIT_ENV, raising=False)
    model = FoundationModel("x", "daily", "ragged")
    assert model.block_limit is None
    assert model.resolved_block_limit() == workflow_finetune("block_limit")


def test_the_environment_sets_the_zero_shot_block_limit(monkeypatch):
    from nowcastfoundation.forecaster import BLOCK_LIMIT_ENV

    monkeypatch.setenv(BLOCK_LIMIT_ENV, "4000")
    model = FoundationModel("x", "daily", "ragged")
    assert model.resolved_block_limit() == 4000


def test_an_auto_block_limit_is_resolved_for_the_machine(monkeypatch):
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.forecaster import (
        BLOCK_LIMIT_ENV,
        configured_block_limit,
    )

    monkeypatch.delenv(BLOCK_LIMIT_ENV, raising=False)
    monkeypatch.setattr(ft, "workflow_finetune", lambda _key: "auto")
    monkeypatch.delattr(ft, "resolve_block_limit", raising=False)
    with pytest.raises(ValueError, match="resolve_block_limit"):
        configured_block_limit()
    monkeypatch.setattr(ft, "resolve_block_limit", lambda _v: 2500, False)
    assert configured_block_limit() == 2500


def _segment(tmp_path, settings):
    import json

    adapter = tmp_path / "train" / "n1000" / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter.parent / "settings.json").write_text(json.dumps(settings))
    return adapter.parent


def test_a_checkpoint_forecasts_with_the_block_limit_it_trained_with(
    tmp_path, monkeypatch
):
    from nowcastfoundation.forecaster import (
        BLOCK_LIMIT_ENV,
        configured_block_limit,
        local_checkpoint,
    )

    monkeypatch.setenv(BLOCK_LIMIT_ENV, "4000")
    trained = local_checkpoint(
        _segment(tmp_path / "a", {"hash": "a", "block_limit": 1215})
    )
    model = FoundationModel("x", "daily", "ragged", trained)
    assert model.resolved_block_limit() == 1215
    # A checkpoint trained with no limit forecasts with the configured one.
    untrained = local_checkpoint(_segment(tmp_path / "b", {"hash": "b"}))
    model = FoundationModel("x", "daily", "ragged", untrained)
    assert model.resolved_block_limit() == configured_block_limit() == 4000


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
