"""Shards of a zone model's fit, fitted apart and gathered."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bdbvhub.store import shards, store
from nowcastbdbv.data.zones import load_zone_data
from nowcasteval.backtest import BacktestConfig
from nowcastrenewal import forecaster as rn
from nowcastrenewal import zones as zr
from nowcastutils.base import ForecastTask

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "fixtures" / "data"
MODEL = "renewalsp"


@pytest.fixture
def task(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> ForecastTask:
    """The newest stored origin's task, with its three busiest zones fitted.

    The other zones are silent and take zero introductions, so the test
    fits three zones, not every zone with a recent case.
    """
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        "nowcastrenewal.forecaster.bvd_release", lambda *_: None
    )
    tasks = store.origin_tasks(
        target, delays, config, daily, load_zone_data(DATA)
    )
    task = replace(tasks[max(tasks)], n_samples=20)
    zones = zr.task_zones(task)
    counts = zr.zone_target(task).groupby("location")["total"].sum()
    busy = set(counts.sort_values().index[-3:])
    silent = {z for z in zones if z not in busy}
    rows = pd.DataFrame(
        [
            (z, date, k, 0.0)
            for z in sorted(silent)
            for date in task.target_end_dates
            for k in range(1, task.n_samples + 1)
        ],
        columns=["location", "target_end_date", "sample", "value"],
    )
    monkeypatch.setattr(zr, "_silent_walk", lambda _: (rows, silent))
    return task


TINY = {
    MODEL: {
        "num_chains": 1,
        "num_warmup": 4,
        "num_samples": 4,
        "target_accept": 0.8,
        "max_tree_depth": 2,
        "seed": 1,
    }
}


def _stand_in(self: rn.RenewalModel, t: ForecastTask) -> rn.RenewalRun:
    """A run as `RenewalModel.run` gives it, with no sampling."""
    from test_zonerenewal import _fake_run

    run = _fake_run(t, self.variant)
    draws = {**run.draws, "draw": np.arange(t.n_samples)[::-1]}
    return replace(run, draws=draws)


def _files(stored: store.StoredFit) -> dict[str, Any]:
    """Decoded fit files, without their clocks."""
    out: dict[str, Any] = {}
    for name, body in stored.files.items():
        raw = base64.b64decode(body)
        if name == "diagnostics.json":
            record = json.loads(raw)
            # The clocks of the fit and its sampling.
            for clock in (
                "runtime_seconds",
                "sampling_seconds",
                "sampling_cpu_seconds",
            ):
                record.pop(clock)
            out[name] = record
        else:
            out[name] = raw
    return out


def _assert_same(got: store.StoredFit, want: store.StoredFit) -> None:
    clock = {"fitted_at"}
    assert {k: v for k, v in got.meta.items() if k not in clock} == {
        k: v for k, v in want.meta.items() if k not in clock
    }
    pd.testing.assert_frame_equal(got.forecasts, want.forecasts)
    pd.testing.assert_frame_equal(got.delays, want.delays)
    pd.testing.assert_frame_equal(
        got.fits.drop(columns="seconds"), want.fits.drop(columns="seconds")
    )
    assert _files(got) == _files(want)


def _sharded(
    task: ForecastTask, parts: Path, n: int, skip: tuple[int, ...] = ()
) -> store.StoredFit:
    for i in range(n):
        if i not in skip:
            shards.fit_shard(MODEL, task, TINY, "c", i, n, parts)
    return shards.gather(MODEL, task, TINY, "c", n, parts)


def test_shards_split_the_zones_by_size_and_cover_each_once(
    task: ForecastTask,
) -> None:
    zones = {z: replace(task, locations=(z,)) for z in zr.task_zones(task)[:7]}
    owner = shards.assign(zones, 3)
    assert set(owner) == set(zones)
    assert set(owner.values()) == {0, 1, 2}
    # The same zones give the same shards, in any order.
    assert shards.assign(dict(reversed(zones.items())), 3) == owner
    # No shard holds more than one more zone than another.
    counts = pd.Series(owner).value_counts()
    assert counts.max() - counts.min() <= 1


@pytest.mark.slow
def test_gathered_shards_are_the_joint_fit(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    joint = store.fit(MODEL, task, TINY, "c")
    assert joint.meta["status"] == "ok"
    # More shards than fitted zones leaves one shard with none.
    for n in (2, 4):
        gathered = _sharded(task, tmp_path / f"parts{n}", n)
        _assert_same(gathered, joint)
    # Zones fitted two at a time, in worker processes, as on CI.
    monkeypatch.setenv(rn.PROVINCE_WORKERS_ENV, "2")
    _assert_same(_sharded(task, tmp_path / "workers", 1), joint)


def test_gathered_shards_of_stand_in_runs_are_the_joint_fit(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rn.RenewalModel, "run", _stand_in)
    joint = store.fit(MODEL, task, TINY, "c")
    assert joint.meta["status"] == "ok"
    _assert_same(_sharded(task, tmp_path, 2), joint)


def test_a_missing_shard_stores_the_fit_as_failed(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rn.RenewalModel, "run", _stand_in)
    gathered = _sharded(task, tmp_path, 3, skip=(1,))
    joint = store.fit(MODEL, task, TINY, "c")
    # Failed at the current key, so it is not planned again.
    assert gathered.meta["status"] == "failed"
    assert gathered.meta["key"] == joint.meta["key"]
    assert "shard 2 of 3" in gathered.meta["error"]
    assert gathered.forecasts.empty


def test_a_zone_that_fails_in_a_shard_fails_the_gathered_fit(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = sorted(set(zr.task_zones(task)) - zr._silent_walk(task)[1])[0]

    def run(self: rn.RenewalModel, t: ForecastTask) -> rn.RenewalRun:
        if t.locations == (bad,):
            raise RuntimeError(f"{bad} did not fit")
        return _stand_in(self, t)

    monkeypatch.setattr(rn.RenewalModel, "run", run)
    joint = store.fit(MODEL, task, TINY, "c")
    assert joint.meta["status"] == "failed"
    gathered = _sharded(task, tmp_path, 2)
    assert gathered.meta["status"] == "failed"
    assert gathered.meta["error"] == joint.meta["error"]


def test_a_shard_of_other_data_is_not_gathered(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rn.RenewalModel, "run", _stand_in)
    shards.fit_shard(MODEL, task, TINY, "c", 0, 2, tmp_path)
    shards.fit_shard(MODEL, task, TINY, "old", 1, 2, tmp_path)
    gathered = shards.gather(MODEL, task, TINY, "c", 2, tmp_path)
    assert gathered.meta["status"] == "failed"
    assert "shard 2 of 2" in gathered.meta["error"]


def test_the_shard_code_keys_no_stored_fit() -> None:
    # Sharding changes where a fit runs, not what it fits: the module is
    # in no model's key, so no stored fit is made again.
    module = "packages/bdbvhub/src/bdbvhub/store/shards.py"
    for name in store.stored_models():
        assert module not in store.fit_code(name, ROOT), name


def test_a_shard_s_model_can_go_to_worker_processes(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With more than one zone fit at a time, `_run_all` sends the model
    # to worker processes, so it must pickle while the shard fits.
    import pickle

    joint = zr.SingleZoneRenewalModel._run_all
    sent: list[bytes] = []

    def run_all(
        self: zr.SingleZoneRenewalModel, tasks: dict[str, ForecastTask]
    ) -> dict[str, Any]:
        sent.append(pickle.dumps(self.run))
        return joint(self, tasks)

    monkeypatch.setattr(zr.SingleZoneRenewalModel, "_run_all", run_all)
    monkeypatch.setattr(rn.RenewalModel, "run", _stand_in)
    path = shards.fit_shard(MODEL, task, TINY, "c", 0, 2, tmp_path)
    with path.open("rb") as fh:
        record = pickle.load(fh)
    assert record["error"] is None
    assert record["runs"]
    assert sent


def test_the_gathered_run_time_is_the_slowest_shard_s_and_more(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pickle

    monkeypatch.setattr(rn.RenewalModel, "run", _stand_in)
    for i in range(2):
        path = shards.fit_shard(MODEL, task, TINY, "c", i, 2, tmp_path)
        with path.open("rb") as fh:
            record = pickle.load(fh)
        record["seconds"] = 1000.0 * (i + 1)
        with path.open("wb") as fh:
            pickle.dump(record, fh)
    gathered = shards.gather(MODEL, task, TINY, "c", 2, tmp_path)
    diag = json.loads(base64.b64decode(gathered.files["diagnostics.json"]))
    assert 2000.0 <= diag["runtime_seconds"] < 2000.0 + 600


def test_an_error_that_will_not_pickle_is_kept_as_its_repr(
    task: ForecastTask, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StuckError(Exception):
        def __init__(self, a: int, b: int) -> None:
            super().__init__(f"{a} {b}")

    def run(*_: object) -> rn.RenewalRun:
        raise StuckError(1, 2)

    monkeypatch.setattr(rn.RenewalModel, "run", run)
    for i in range(2):
        shards.fit_shard(MODEL, task, TINY, "c", i, 2, tmp_path)
    gathered = shards.gather(MODEL, task, TINY, "c", 2, tmp_path)
    assert gathered.meta["status"] == "failed"
    assert "StuckError" in gathered.meta["error"]
