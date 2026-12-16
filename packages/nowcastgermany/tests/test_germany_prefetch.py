"""German nowcasts predict Chronos-3 for every date in a few passes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster as foundation
from nowcastgermany.data import read_triangle
from nowcastgermany.evaluation import germany_forecasts

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "tests"
    / "fixtures"
    / "germany"
    / "germany_covid19_hosp.csv.gz"
)
DATES = ["2021-10-04", "2021-10-05", "2021-10-06", "2021-10-09"]
MODELS = ["foundation_zeroshot"]


class _Pipeline:
    """Quantiles set by each group's own values; records each pass.

    Asked for the aggregation head's totals, each window's sum of the
    steps' quantiles.
    """

    quantiles = (0.1, 0.5, 0.9)
    model = None
    windows = None

    def __init__(self) -> None:
        self.calls = 0
        self.head_calls = 0

    def predict_quantiles(
        self, inputs, prediction_length, quantile_levels, **kw
    ):
        import torch

        self.calls += 1
        self.head_calls += kw.get("aggregation") == "sum"
        out = []
        for g in inputs:
            own = np.atleast_2d(g["target"]).mean(axis=1)
            week = np.arange(prediction_length)
            level = np.asarray(quantile_levels)
            q = own[:, None, None] + week[None, :, None] + level[None, None]
            if kw.get("aggregation") == "sum":
                q = np.einsum("kh,vhl->vkl", self.windows, q)
            out.append(torch.tensor(q, dtype=torch.float32))
        return out, None


def test_dates_share_chronos_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    triangle = read_triangle(FIXTURE)
    pipe = _Pipeline()
    monkeypatch.setattr(foundation, "_chronos", lambda *_: pipe)
    # One pass holds every row of a model, task schema and horizon.
    monkeypatch.setenv("CHRONOS_BATCH", str(10**6))
    alone = []
    calls = []
    for d in DATES:
        pipe.calls = 0
        alone.append(germany_forecasts(MODELS, triangle, [d], 30, 1))
        calls.append(pipe.calls)
    pipe.calls = 0
    together = germany_forecasts(MODELS, triangle, DATES, 30, 1)
    pd.testing.assert_frame_equal(
        together.reset_index(drop=True),
        pd.concat(alone, ignore_index=True)
        .sort_values([*together.columns[:5], "quantile"], kind="stable")
        .reset_index(drop=True),
    )
    # Dates whose tasks share a schema share passes. Each date's lags
    # come from its own reporting delay and each daily block its
    # own context, so the schemas, and so the passes, need not be shared:
    # never more passes than the dates alone.
    assert max(calls) <= pipe.calls <= sum(calls)


def test_tasks_are_built_once_and_reused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Every checkpoint scores the same German tasks: built once into
    # `tasks_dir`, then read back, with the same forecasts.
    from nowcastgermany import evaluation as de

    triangle = read_triangle(FIXTURE)
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _Pipeline())
    first = germany_forecasts(MODELS, triangle, DATES, 30, 1, tmp_path)
    # gzip-compressed: a date's 7 offsets would be 7 times the plain
    # pickle's disk.
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        f"{d}.pkl.gz" for d in sorted(DATES)
    ]

    def no_build(*_a, **_k):
        raise AssertionError("tasks rebuilt")

    monkeypatch.setattr(de, "nowcast_tasks", no_build)
    again = germany_forecasts(MODELS, triangle, DATES, 30, 1, tmp_path)
    pd.testing.assert_frame_equal(first, again)


def test_the_task_store_is_keyed_on_its_inputs(tmp_path: Path) -> None:
    from nowcastgermany.checkpoint import german_tasks_dir

    data = tmp_path / "triangle.csv"
    data.write_text("a\n")
    one = german_tasks_dir(tmp_path, data, 1000, 1)
    assert one == german_tasks_dir(tmp_path, data, 1000, 1)
    assert one != german_tasks_dir(tmp_path, data, 1000, 2)
    assert one != german_tasks_dir(tmp_path, data, 100, 1)
    data.write_text("ab\n")
    assert one != german_tasks_dir(tmp_path, data, 1000, 1)


def test_the_task_store_key_covers_the_code_the_tasks_depend_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses
    import inspect

    from nowcastgermany import checkpoint as ck
    from nowcastutils import base, dates

    data = tmp_path / "triangle.csv"
    data.write_text("a\n")
    one = ck.german_tasks_dir(tmp_path, data, 1000, 1)
    real = inspect.getsource

    def edited(obj):
        text = real(obj)
        return text + "# edit" if obj is dates else text

    monkeypatch.setattr(inspect, "getsource", edited)
    assert ck.german_tasks_dir(tmp_path, data, 1000, 1) != one
    monkeypatch.setattr(inspect, "getsource", real)

    @dataclasses.dataclass(frozen=True)
    class Wider(base.ForecastTask):
        extra: int = 0

    monkeypatch.setattr(base, "ForecastTask", Wider)
    assert ck.german_tasks_dir(tmp_path, data, 1000, 1) != one


def test_forecasts_read_every_quantile_from_the_prefetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The prefetch covers the levels the forecasts are read at, so no
    # task asks for the steps' quantiles again. The aggregation head's
    # weekly totals are a pass of each task's own.
    from nowcastgermany import evaluation as de

    triangle = read_triangle(FIXTURE)
    pipe = _Pipeline()
    monkeypatch.setattr(foundation, "_chronos", lambda *_: pipe)
    done = []
    fetch = de.prefetch

    def prefetch_then_count(*args, **kwargs):
        out = fetch(*args, **kwargs)
        pipe.calls = pipe.head_calls = 0
        done.append(True)
        return out

    monkeypatch.setattr(de, "prefetch", prefetch_then_count)
    forecasts = germany_forecasts(MODELS, triangle, DATES[:1], 30, 1)
    assert done
    assert set(forecasts["quantile"].round(6)) == set(de.FORECAST_LEVELS)
    assert pipe.calls == pipe.head_calls
