"""Chronos-3's quantiles of each group kept and read again
(`forecaster.QUANTILE_CACHE_ENV`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.models import get_model
from nowcastbdbv.backtest import make_tasks
from nowcastbdbv.data.zones import ZoneData, hub_zones
from nowcasteval.backtest import BacktestConfig
from nowcastfoundation import forecaster as foundation
from nowcastutils.base import ForecastTask

pytestmark = [
    pytest.mark.skipif(
        importlib.util.find_spec("torch") is None, reason="needs torch"
    ),
    # The aggregation head stands in for Chronos-3 too.
    pytest.mark.usefixtures("zero_head"),
]


class _Pipeline:
    """Quantiles set by each group's own values, the step and the level.

    Counts the rows it predicts. `cache_identity` names its weights, as
    `_chronos` names a checkpoint's.
    """

    quantiles = (0.1, 0.25, 0.5, 0.75, 0.9)

    def __init__(self, identity: str = "fake") -> None:
        self.rows = 0
        self.cache_identity = identity

    def predict_quantiles(
        self,
        inputs,
        prediction_length,
        quantile_levels,
        batch_size=256,  # noqa: ARG002
    ):
        import torch

        out = []
        for g in inputs:
            target = np.atleast_2d(g["target"])
            self.rows += target.shape[0]
            own = np.nan_to_num(target[:, -7:]).mean(axis=1) + 1.0
            step = 1.0 + 0.1 * np.arange(prediction_length)
            z = np.asarray(quantile_levels) - 0.5
            q = own[:, None, None] * step[None, :, None] * (1 + z)[None, None]
            out.append(torch.tensor(q, dtype=torch.float32))
        return out, None


def _group(value: float, n: int = 2) -> dict:
    return {
        "target": np.full((n, 9), value),
        "places": [f"P{i}" for i in range(n)],
    }


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(foundation.QUANTILE_CACHE_ENV, raising=False)
    foundation.clear_quantiles()
    yield
    foundation.clear_quantiles()


def _files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file())


def test_native_predicts_each_distinct_group_once() -> None:
    pipe = _Pipeline()
    groups = [_group(1.0), _group(2.0), _group(1.0)]
    out = foundation._native(pipe, groups, 3)
    assert pipe.rows == 4
    np.testing.assert_array_equal(out[0], out[2])
    for g, q in zip(groups, out, strict=True):
        alone = foundation._native(_Pipeline("other"), [g], 3)[0]
        np.testing.assert_array_equal(q, alone)


def test_a_group_is_predicted_once_a_process() -> None:
    pipe = _Pipeline()
    first = foundation._native(pipe, [_group(1.0), _group(2.0)], 3)
    again = foundation._native(pipe, [_group(2.0), _group(3.0)], 3)
    # Only the new group is predicted; the kept one is as it was.
    assert pipe.rows == 6
    np.testing.assert_array_equal(again[0], first[1])


def test_weights_horizons_and_levels_are_kept_apart() -> None:
    a, b = _Pipeline("a"), _Pipeline("b")
    group = _group(1.0)
    foundation._native(a, [group], 3)
    foundation._native(b, [group], 3)
    # 20 steps take another output patch than 3; 4 take the same.
    foundation._native(a, [group], 20)
    foundation._native(a, [group], 4)
    foundation._native(a, [group], 3, levels=[0.5])
    assert a.rows == 6
    assert b.rows == 2


def test_a_pipeline_without_an_identity_keeps_nothing() -> None:
    pipe = _Pipeline()
    del pipe.cache_identity
    foundation._native(pipe, [_group(1.0)], 3)
    foundation._native(pipe, [_group(1.0)], 3)
    assert pipe.rows == 4


def test_the_folder_serves_other_processes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(tmp_path))
    pipe = _Pipeline()
    groups = [_group(1.0), _group(2.0)]
    want = foundation._native(pipe, groups, 3)
    files = _files(tmp_path)
    assert len(files) == 2
    assert not [p for p in files if p.name.startswith(".")]
    # Another process: nothing in memory, the folder read.
    foundation.clear_quantiles()
    fresh = _Pipeline()
    got = foundation._native(fresh, groups, 3)
    assert fresh.rows == 0
    for w, g in zip(want, got, strict=True):
        assert w.dtype == g.dtype
        np.testing.assert_array_equal(w, g)


def test_a_torn_entry_is_predicted_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(tmp_path))
    pipe = _Pipeline()
    want = foundation._native(pipe, [_group(1.0)], 3)[0]
    (entry,) = _files(tmp_path)
    entry.write_bytes(entry.read_bytes()[:20])
    foundation.clear_quantiles()
    fresh = _Pipeline()
    got = foundation._native(fresh, [_group(1.0)], 3)[0]
    assert fresh.rows == 2
    np.testing.assert_array_equal(got, want)
    # And kept whole again.
    foundation.clear_quantiles()
    third = _Pipeline()
    foundation._native(third, [_group(1.0)], 3)
    assert third.rows == 0


def test_memory_drops_the_least_recently_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = _Pipeline()
    one = foundation._native(pipe, [_group(1.0)], 3)[0]
    # Room for about one group: the first is dropped for the second.
    monkeypatch.setattr(foundation, "QUANTILE_MEMORY", one.nbytes * 7)
    foundation._native(pipe, [_group(2.0)], 3)
    assert len(foundation._QUANTILES) == 1
    foundation._native(pipe, [_group(1.0)], 3)
    assert pipe.rows == 6


def test_a_folder_that_cannot_be_written_keeps_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(blocked))
    pipe = _Pipeline()
    want = foundation._native(_Pipeline("other"), [_group(1.0)], 3)[0]
    got = foundation._native(pipe, [_group(1.0)], 3)[0]
    np.testing.assert_array_equal(got, want)
    assert _files(tmp_path) == [blocked]


def test_the_entry_is_keyed_by_the_quantile_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(tmp_path))
    foundation._native(_Pipeline(), [_group(1.0)], 3)
    foundation.clear_quantiles()
    monkeypatch.setattr(foundation, "_quantile_code", lambda: "other-code")
    pipe = _Pipeline()
    foundation._native(pipe, [_group(1.0)], 3)
    assert pipe.rows == 2


@pytest.fixture(scope="module")
def tasks(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    daily_zones: pd.DataFrame,
    health_zones: pd.DataFrame,
    tasks_json,
) -> list[ForecastTask]:
    out = []
    for vintage in ("2026-10-17", "2026-10-24"):
        rows = target.loc[target["vintage"] == vintage]
        real = target.loc[target["kind"] == "real"]
        out += make_tasks(
            rows,
            delays,
            BacktestConfig(seed=3),
            history=real,
            daily=daily,
            zones=ZoneData(health_zones, daily_zones, hub_zones(tasks_json)),
        )
    return out


def _run(tasks: list[ForecastTask]) -> tuple[list[pd.DataFrame], list]:
    model = get_model("foundation_zeroshot")
    draws, fits = [], []
    for t in tasks:
        draws.append(model.forecast(t))
        fits.append(model.copula_fit)
    return draws, fits


def test_the_kept_quantiles_draw_and_couple_as_predicting_them(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    tasks: list[ForecastTask],
) -> None:
    # Each release's own block and the copula fit's earlier blocks read
    # from the cache give the draws and the copula fit of predicting
    # every one.
    pipe = _Pipeline()
    del pipe.cache_identity
    monkeypatch.setattr(foundation, "_chronos", lambda *_: pipe)
    want_draws, want_fits = _run(tasks)
    every = pipe.rows
    assert every > 0
    assert any(f["n_origins"] > 0 for f in want_fits)

    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(tmp_path))
    kept = _Pipeline()
    monkeypatch.setattr(foundation, "_chronos", lambda *_: kept)
    got_draws, got_fits = _run(tasks)
    assert 0 < kept.rows <= every
    assert got_fits == want_fits
    for want, got in zip(want_draws, got_draws, strict=True):
        pd.testing.assert_frame_equal(got, want)

    # A second run, in another process, reads them all and predicts none.
    foundation.clear_quantiles()
    again = _Pipeline()
    monkeypatch.setattr(foundation, "_chronos", lambda *_: again)
    second_draws, second_fits = _run(tasks)
    assert again.rows == 0
    assert second_fits == want_fits
    for want, got in zip(want_draws, second_draws, strict=True):
        pd.testing.assert_frame_equal(got, want)


def test_a_stored_copula_fit_draws_as_fitting_it_and_skips_the_releases(
    monkeypatch: pytest.MonkeyPatch, tasks: list[ForecastTask]
) -> None:
    # The copula fitted on its own (`fit_copula`), as the fit store fits
    # it, is the one a forecast fits; given back (`copula`), the forecast
    # predicts its own block only and draws as fitting it inline does.
    from dataclasses import replace

    task = tasks[-1]
    pipe = _Pipeline()
    del pipe.cache_identity
    monkeypatch.setattr(foundation, "_chronos", lambda *_: pipe)
    model = get_model("foundation_zeroshot")
    want = model.forecast(task)
    fit = model.copula_fit
    assert fit["n_origins"] > 0

    alone = _Pipeline()
    del alone.cache_identity
    monkeypatch.setattr(foundation, "_chronos", lambda *_: alone)
    assert foundation.fit_copula(get_model("foundation_zeroshot"), task) == fit

    own = _Pipeline()
    del own.cache_identity
    monkeypatch.setattr(foundation, "_chronos", lambda *_: own)
    replace(get_model("foundation_zeroshot"), coupling=False).forecast(task)

    given = _Pipeline()
    del given.cache_identity
    monkeypatch.setattr(foundation, "_chronos", lambda *_: given)
    stored = replace(get_model("foundation_zeroshot"), copula=fit)
    got = stored.forecast(task)
    assert given.rows == own.rows
    assert stored.copula_fit == fit
    pd.testing.assert_frame_equal(got, want)
    # The stored fit is not part of the model's identity.
    assert repr(stored) == repr(get_model("foundation_zeroshot"))
