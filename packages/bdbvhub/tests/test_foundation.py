"""The Chronos-3 forecasters, with a stand-in for Chronos-3."""

from __future__ import annotations

import dataclasses
import datetime as dt
import functools
import hashlib
import importlib.util
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub.models import get_model, list_models
from nowcastbaselines.baselinenowcast.nowcast import NoWalkSpread
from nowcastbaselines.randomwalk import RandomWalk
from nowcastbaselines.zones import (
    check_zone_coherence,
    zones_for_model,
)
from nowcastbdbv.backtest import make_tasks
from nowcastbdbv.data.zones import ZoneData, hub_zones
from nowcasteval.backtest import BacktestConfig
from nowcasteval.labels import base_model
from nowcastfoundation import forecaster as foundation
from nowcastfoundation.forecaster import (
    LAYOUTS,
    MAX_LAG,
    SOURCES,
    FoundationModel,
    chronos_sampler,
    hub_triangle,
)
from nowcastutils import base
from nowcastutils.base import (
    NATIONAL,
    ForecastTask,
    ModelUnavailableError,
    add_national,
    check_samples,
)
from nowcastutils.dates import as_date
from nowcastutils.hierarchy import is_zone, province_of

# The samplers here stand in for Chronos-3; so does the aggregation head.
pytestmark = pytest.mark.usefixtures("zero_head")
_CHRONOS = foundation._chronos
"""The model loader, as `zero_head` replaces it."""

FINETUNED_MODELS = ("foundation",)
MODELS = (
    "foundation_zeroshot",
    "foundation_zeroshot_complete",
    *FINETUNED_MODELS,
)
BY_LAYOUT = {
    "ragged": "foundation_zeroshot",
    "complete": "foundation_zeroshot_complete",
}
"""The zero-shot model of each layout."""


def _model(name: str, source: str) -> FoundationModel:
    """A registered model on a fixed source instead of the task's."""
    return dataclasses.replace(get_model(name), source=source)


def _constant(value: float):
    """A sampler whose every draw is `value`."""

    def sample(groups, horizon, n, seed):
        assert seed >= 0
        return [
            np.full((n, np.atleast_2d(g["target"]).shape[0], horizon), value)
            for g in groups
        ]

    return sample


def _recording(store: list):
    """A sampler that keeps its inputs and draws zeros."""

    def sample(groups, horizon, n, seed):
        store.append((groups, horizon))
        return _constant(0.0)(groups, horizon, n, seed)

    return sample


@pytest.fixture(scope="module")
def task(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    daily_zones: pd.DataFrame,
    health_zones: pd.DataFrame,
    tasks_json,
) -> ForecastTask:
    rows = target.loc[target["vintage"] == "2026-10-24"]
    real = target.loc[target["kind"] == "real"]
    return make_tasks(
        rows,
        delays,
        BacktestConfig(seed=3),
        history=real,
        daily=daily,
        zones=ZoneData(health_zones, daily_zones, hub_zones(tasks_json)),
    )[0]


def _zones(task: ForecastTask) -> list[str]:
    return [z for z in task.zone_codes if province_of(z) in task.locations]


def _reported(task: ForecastTask, out: pd.DataFrame) -> np.ndarray:
    keys = pd.MultiIndex.from_frame(out[["location", "target_end_date"]])
    assert task.zone_history is not None
    zones = task.zone_history.loc[task.zone_history["vintage"] == task.vintage]
    rows = pd.concat([task.target, zones])
    return (
        rows.groupby(["location", "target_end_date"])["total"]
        .sum()
        .reindex(keys)
        .fillna(0.0)
        .to_numpy()
    )


def _with_cases(task: ForecastTask) -> set[str]:
    """The task's places with a case in its release."""
    assert task.zone_history is not None
    zones = task.zone_history.loc[task.zone_history["vintage"] == task.vintage]
    rows = pd.concat([task.target, zones])
    places = {NATIONAL, *task.locations, *_zones(task)}
    return set(rows.loc[rows["total"] > 0, "location"]) & places


def test_registered_as_fitted_models() -> None:
    specs = {s.name: s for s in list_models()}
    for name in MODELS:
        assert specs[name].fitted
        assert not specs[name].baseline
        model = get_model(name)
        assert isinstance(model, FoundationModel)
        # The fit store keys a fit on the repr, so it must not hold an
        # address.
        assert "0x" not in repr(model)


def test_only_the_hub_model_is_fitted_by_the_store() -> None:
    # One Chronos-3 model in the Fit store and the submission;
    # the zero-shot and layout comparisons run only in the paper's
    # workflow, which names them.
    from bdbvhub.cli import _models
    from bdbvhub.store import store

    specs = {s.name: s for s in list_models()}
    chronos = {n for n, s in specs.items() if n.startswith("foundation")}
    assert not specs["foundation"].paper_only
    assert all(specs[n].paper_only for n in chronos - {"foundation"})
    assert chronos & set(store.stored_models()) == {"foundation"}
    assert chronos & set(_models(None)) == {"foundation"}
    # Named, a paper model still runs.
    assert _models(["foundation_zeroshot"]) == ["foundation_zeroshot"]


@pytest.mark.parametrize(("source", "steps"), [("daily", 28), ("weekly", 4)])
def test_ragged_lags_stop_below_the_truth_delay(
    source: str, steps: int, task: ForecastTask
) -> None:
    # With the fixed cap, the lag series stop at 28 days or 4 weeks, short
    # of the 35-day truth delay. Zone releases begin on 2026-10-09, so at 5
    # weeks no lag 0 to 2 value of a zone falls in the context. The models
    # estimate the lag count from the data by default
    # (test_foundation_lags.py); this is the fixed cap the SI compares.
    store: list = []
    model = dataclasses.replace(
        _model("foundation_zeroshot", source),
        sample=_recording(store),
        lags=MAX_LAG[source],
    )
    model.forecast(task)
    groups, _ = store[0]
    names = groups[0]["future_covariates"]
    assert len({name.rsplit("_lag_", 1)[1] for name in names}) == steps
    assert MAX_LAG[source] == steps


def _history() -> pd.DataFrame:
    """Two weekly releases of one place, the second a week later."""
    return pd.DataFrame(
        {
            "vintage": ["2026-10-17"] * 2 + ["2026-10-24"] * 3,
            "location": ["A"] * 5,
            "target_end_date": [
                "2026-10-10",
                "2026-10-17",
                "2026-10-10",
                "2026-10-17",
                "2026-10-24",
            ],
            "total": [5, 1, 7, 4, 2],
            "cutoff": ["2026-10-17"] * 2 + ["2026-10-24"] * 3,
        }
    )


def test_weekly_triangle_puts_each_release_at_its_lag() -> None:
    tri = hub_triangle(_history(), "weekly", ("A",), "2026-10-31")
    assert tri.times == ["2026-10-10", "2026-10-17", "2026-10-24", "2026-10-31"]
    assert tri.last == 2
    assert tri.final[0].tolist() == [7.0, 4.0, 2.0, 0.0]
    partial = tri.partial[0]
    assert partial.shape == (4, MAX_LAG["weekly"])
    # Week 10-10 was 5 at lag 1 and 7 at lag 2; 10-17 1 then 4.
    assert partial[0, 1] == 5.0
    assert partial[0, 2] == 7.0
    assert partial[1, 0] == 1.0
    assert partial[1, 1] == 4.0
    assert partial[2, 0] == 2.0
    # No release saw week 10-10 at lag 0, or any week after the data.
    assert np.isnan(partial[0, 0])
    assert np.isnan(partial[3]).all()
    assert tri.n_context == tri.last - MAX_LAG["weekly"] + 1


def test_daily_triangle_lags_are_days() -> None:
    daily = pd.DataFrame(
        {
            "vintage": ["2026-10-17", "2026-10-24", "2026-10-24"],
            "location": ["A"] * 3,
            "onset_date": ["2026-10-15", "2026-10-15", "2026-10-20"],
            "observed": [1, 2, 1],
            "imputed": [0, 1, 0],
            "cutoff": ["2026-10-16", "2026-10-23", "2026-10-23"],
        }
    )
    tri = hub_triangle(daily, "daily", ("A",), "2026-10-24")
    # The latest release gives the final counts and the last step.
    assert tri.times[0] == "2026-10-15"
    assert tri.times[-1] == "2026-10-24"
    assert tri.last == tri.times.index("2026-10-23")
    # Observed plus imputed, at lag 1 day then 8 days.
    assert tri.partial[0, 0, 1] == 1.0
    assert tri.partial[0, 0, 8] == 3.0
    assert tri.final[0, 0] == 3.0


@pytest.mark.parametrize("name", MODELS)
def test_draws_are_kept_as_drawn_at_zero_or_above(
    name: str, task: ForecastTask
) -> None:
    # Chronos-3's output is kept as it is, at zero or above, not rounded.
    for value in (-50.0, 0.0, 3.5):
        model = dataclasses.replace(get_model(name), sample=_constant(value))
        out = model.forecast(task)
        check_samples(out, task)
        assert set(out["location"]) == {
            NATIONAL,
            *task.locations,
            *_zones(task),
        }
        values = out["value"].to_numpy()
        assert (values >= 0).all()
    # The draws set the weekly totals of the weekly source; the daily
    # source's weeks past the context are the aggregation head's. A draw
    # of 3.5 stays 3.5 where it is read, a draw below what is reported
    # stays below it.
    weekly = _model(name, "weekly")
    out = dataclasses.replace(weekly, sample=_constant(3.5)).forecast(task)
    assert (out["value"] % 1 != 0).any()
    low = dataclasses.replace(weekly, sample=_constant(0.0))
    out = low.forecast(task)
    assert (out["value"].to_numpy() < _reported(task, out)).any()
    # Draws above the reported counts raise the forecast past them.
    high = dataclasses.replace(weekly, sample=_constant(1e4))
    out = high.forecast(task)
    assert (out["value"].to_numpy() > _reported(task, out)).any()


@pytest.mark.parametrize("name", MODELS)
def test_gives_no_delay(name: str, task: ForecastTask) -> None:
    model = dataclasses.replace(get_model(name), sample=_constant(0.0))
    model.forecast(task)
    # With no delay the release backtest scores it on the complete
    # target only, as for any model with none.
    assert getattr(model, "delay_summary", None) is None


@pytest.mark.parametrize("source", SOURCES)
def test_one_block_holds_every_target(source: str, task: ForecastTask) -> None:
    lags = _model("foundation_zeroshot", source).lag_count(task)
    # The country, the provinces and their zones are each a target.
    n_places = 1 + len(task.locations) + len(_zones(task))
    seen: dict[str, tuple] = {}
    for layout in LAYOUTS:
        store: list = []
        # Every zone in one block: no active-zone rule.
        model = dataclasses.replace(
            _model(BY_LAYOUT[layout], source),
            sample=_recording(store),
            active_zone_cases=None,
        )
        model.forecast(task)
        groups, horizon = store[0]
        assert len(groups) == 1
        seen[layout] = (groups[0], horizon)
    # The targets are one count series a place, in both layouts; the
    # complete block has no lag series.
    complete, _ = seen["complete"]
    assert complete["target"].shape[0] == n_places
    assert "future_covariates" not in complete
    ragged, horizon = seen["ragged"]
    # The lag series are covariates of every place, those with no cases
    # too, as the fine-tuned model has.
    assert ragged["target"].shape[0] == n_places
    future = ragged["future_covariates"]
    assert ragged["past_covariates"].keys() == future.keys()
    lagged = {name.rsplit("_lag_", 1)[0] for name in future}
    assert lagged == set(ragged["places"])
    assert _with_cases(task) < lagged
    assert len(future) == len(lagged) * lags
    for name, values in future.items():
        d = int(name.rsplit("_", 1)[1])
        assert len(values) == horizon
        # Lag d of a step after the context is known only if it is no
        # later than the cut-off, the last `lags` steps of the context.
        assert np.isnan(values[lags - d :]).all()
    assert any(not np.isnan(v).all() for v in future.values())


@pytest.mark.parametrize("source", SOURCES)
def test_complete_starts_from_the_random_walk_week(
    source: str, task: ForecastTask
) -> None:
    store: list = []
    model = dataclasses.replace(
        _model("foundation_zeroshot_complete", source), sample=_recording(store)
    )
    model.forecast(task)
    origin = RandomWalk().origin_at(task, errors=False)
    # randomwalk's start: the latest week 95% complete, the earliest
    # over places.
    start = origin.start.min()
    week = pd.Timestamp(origin.snap.week_ends[start])
    groups, _ = store[0]
    n_context = groups[0]["target"].shape[1]
    if source == "3day":
        # The context is the 3-day steps that end by that week.
        rows, places, weeks = model._rows(task)
        times = pd.to_datetime(model._triangle(rows, places, weeks[-1]).times)
        assert times[n_context - 1] <= week < times[n_context]
        return
    rows = task.target_history if source == "weekly" else task.daily_history
    assert rows is not None
    column = "target_end_date" if source == "weekly" else "onset_date"
    first = pd.Timestamp(rows[column].min())
    step = 7 if source == "weekly" else 1
    assert n_context == (week - first).days // step + 1


def test_weekly_ragged_needs_no_daily_releases(task: ForecastTask) -> None:
    bare = dataclasses.replace(task, daily_history=None)
    model = dataclasses.replace(
        _model("foundation_zeroshot", "weekly"), sample=_constant(0.0)
    )
    # It reads no release snapshots, so it forecasts without them.
    assert not model.needs_snapshots
    check_samples(model.forecast(bare), bare)


def _flat(task: ForecastTask) -> ForecastTask:
    """The task with one case a day in every place and release."""
    daily = task.daily_history
    assert daily is not None
    first = daily["onset_date"].min()
    rows = [
        pd.DataFrame(
            {
                "vintage": vintage,
                "location": place,
                "onset_date": pd.date_range(first, cutoff).strftime("%Y-%m-%d"),
                "observed": 1,
                "imputed": 0,
                "cutoff": cutoff,
            }
        )
        for (vintage, cutoff), _ in daily.groupby(["vintage", "cutoff"])
        for place in daily["location"].unique()
    ]
    return dataclasses.replace(
        task, daily_history=pd.concat(rows, ignore_index=True)
    )


@pytest.mark.parametrize("source", SOURCES)
def test_complete_forecasts_with_no_walk_spread(
    source: str, task: ForecastTask
) -> None:
    flat = _flat(task)
    # A flat series gives the walk no spread, so randomwalk cannot run.
    with pytest.raises(NoWalkSpread):
        RandomWalk().origin_at(flat, errors=False)
    model = dataclasses.replace(
        _model("foundation_zeroshot_complete", source), sample=_constant(0.0)
    )
    check_samples(model.forecast(flat), flat)


def test_no_daily_releases_is_unavailable(task: ForecastTask) -> None:
    bare = dataclasses.replace(task, daily_history=None)
    model = dataclasses.replace(
        get_model("foundation_zeroshot_complete"), sample=_constant(0.0)
    )
    with pytest.raises(ModelUnavailableError):
        model.forecast(bare)


@pytest.mark.parametrize("source", SOURCES)
def test_complete_with_a_walk_start_off_the_grid_is_unavailable(
    source: str, task: ForecastTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A walk that starts before the first release step is off the grid.
    monkeypatch.setattr(foundation, "_walk_start", lambda _: "1900-01-06")
    model = dataclasses.replace(
        _model("foundation_zeroshot_complete", source), sample=_constant(0.0)
    )
    with pytest.raises(ModelUnavailableError, match="1900-01-06"):
        model.forecast(task)


def test_complete_with_no_walk_start_is_unavailable(
    task: ForecastTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A sparse simulation can leave the walk no place to start from: the
    # model is unavailable for that task, not a failed run.
    monkeypatch.setattr(
        foundation, "start_weeks", lambda *_a, **_k: np.array([], int)
    )
    model = dataclasses.replace(
        get_model("foundation_zeroshot_complete"), sample=_constant(0.0)
    )
    with pytest.raises(ModelUnavailableError, match="no week"):
        model.forecast(task)


class _FakePipeline:
    """Quantiles that grow with the level and the week."""

    quantiles = (0.1, 0.5, 0.9)

    def predict_quantiles(
        self, groups, prediction_length, quantile_levels, **_kw
    ):
        import torch

        out = []
        for g in groups:
            n_var = np.atleast_2d(g["target"]).shape[0]
            week = torch.arange(prediction_length, dtype=torch.float32)
            level = torch.tensor(quantile_levels, dtype=torch.float32)
            q = week[:, None] + level[None, :]
            out.append(q.expand(n_var, -1, -1))
        return out, None


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_draws_are_independent_across_series_and_weeks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _FakePipeline())
    groups = [{"target": np.zeros((2, 5))}, {"target": np.zeros((1, 5))}]
    draws = chronos_sampler(groups, 4, 200, 1)
    assert [d.shape for d in draws] == [(200, 2, 4), (200, 1, 4)]
    # Each draw is the week index plus a level between 0.1 and 0.9.
    level = draws[0] - np.arange(4)
    assert ((level > 0.1 - 1e-6) & (level < 0.9 + 1e-6)).all()
    assert abs(np.corrcoef(level[:, 0, 0], level[:, 0, 1])[0, 1]) < 0.2
    assert abs(np.corrcoef(level[:, 0, 0], level[:, 1, 0])[0, 1]) < 0.2


@pytest.mark.skipif(
    importlib.util.find_spec("chronos") is not None,
    reason="Chronos-3 is installed",
)
def test_chronos_missing_fails() -> None:
    # A fit without the chronos group fails, so the store records it as
    # failed, not as a fit with no forecast.
    with pytest.raises(ImportError):
        chronos_sampler([{"target": np.zeros((1, 5))}], 3, 10, 0)


@pytest.mark.parametrize("name", FINETUNED_MODELS)
def test_finetuned_models_are_the_ragged_models_with_the_checkpoint(
    name: str, fake_checkpoint
) -> None:
    model = get_model(name)
    zero_shot = get_model(base_model(name))
    assert model.checkpoint == foundation.resolve_checkpoint("latest")
    assert model.checkpoint.hash == fake_checkpoint
    assert zero_shot.checkpoint is None
    assert (model.source, model.layout) == (zero_shot.source, "ragged")
    # The resolved checkpoint is in the repr, so it keys the stored fit.
    assert fake_checkpoint in repr(model)
    assert model.checkpoint.sha256[1][1] in repr(model)


def test_latest_is_the_checkpoint_the_main_run_s_release_holds(
    releases: Path, write_release, point_main
) -> None:
    for tag_hash in ("old", "new", "other"):
        write_release(releases, tag_hash, _ADAPTER, tag_hash)
    point_main(releases, "new")
    got = foundation.resolve_checkpoint("latest")
    assert got == _checkpoint("new")
    # A pinned hash takes the main run's release when it holds it, and
    # no release is derived from another hash.
    assert foundation.resolve_checkpoint("new") == _checkpoint("new")
    foundation.resolve_checkpoint.cache_clear()
    with pytest.raises(FileNotFoundError, match="checkpoint-<run>"):
        foundation.resolve_checkpoint("old")


def test_a_new_main_checkpoint_changes_the_models_fit_key(
    releases: Path, write_release, point_main
) -> None:
    for tag_hash in ("one", "two"):
        write_release(releases, tag_hash, _ADAPTER, tag_hash)
    point_main(releases, "one")
    before = repr(get_model("foundation"))
    point_main(releases, "two")
    foundation.resolve_checkpoint.cache_clear()
    after = repr(get_model("foundation"))
    assert "'one'" in before
    assert "'two'" in after
    assert before != after


def test_unreachable_github_fails_loudly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def offline() -> dict:
        raise ConnectionError("GitHub cannot be reached")

    monkeypatch.setattr(foundation, "_latest_settings", offline)
    # Even with a checkpoint cached, no older one is used in its place.
    cache = tmp_path / "cache"
    (cache / "checkpoint-finetuned").mkdir(parents=True)
    monkeypatch.setattr(foundation, "FINETUNED_CACHE", str(cache))
    foundation.resolve_checkpoint.cache_clear()
    with pytest.raises(ConnectionError):
        get_model("foundation")


def test_no_main_run_checkpoint_fails(releases: Path, write_release) -> None:
    # Another run's release is never taken in its place.
    write_release(releases, "ablation", _ADAPTER, "ablation")
    with pytest.raises(LookupError, match="checkpoint-finetuned"):
        foundation.resolve_checkpoint("latest")


def test_a_release_with_no_checksums_fails(releases: Path, point_main) -> None:
    point_main(releases, "nosums")
    with pytest.raises(FileNotFoundError, match=r"sha256sums\.txt"):
        foundation.resolve_checkpoint("latest")


def test_checksums_must_cover_the_adapter(
    releases: Path, write_release, point_main
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    point_main(releases, "abc")
    sums = releases / "checkpoint-abc" / "sha256sums.txt"
    sums.write_text(
        "".join(
            line + "\n"
            for line in sums.read_text().splitlines()
            if "adapter_config" not in line
        )
    )
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        foundation.resolve_checkpoint("abc")


def test_a_checksum_line_with_one_token_is_skipped(
    releases: Path, write_release, point_main
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    point_main(releases, "abc")
    sums = releases / "checkpoint-abc" / "sha256sums.txt"
    sums.write_text("sha256sums\n" + sums.read_text())
    assert foundation.resolve_checkpoint("abc") == _checkpoint("abc")


def test_a_truncated_checksum_line_names_the_missing_file(
    releases: Path, write_release, point_main
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    point_main(releases, "abc")
    sums = releases / "checkpoint-abc" / "sha256sums.txt"
    sums.write_text(
        "".join(
            (line.split()[0] if "adapter_config" in line else line) + "\n"
            for line in sums.read_text().splitlines()
        )
    )
    with pytest.raises(ValueError, match=r"adapter_config\.json"):
        foundation.resolve_checkpoint("abc")


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_sampler_loads_the_model_of_the_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list = []

    def chronos(checkpoint=None):
        loaded.append(checkpoint)
        return _FakePipeline()

    monkeypatch.setattr(foundation, "_chronos", chronos)
    ckpt = _checkpoint("abc")
    chronos_sampler([{"target": np.zeros((1, 5))}], 3, 10, 0)
    chronos_sampler([{"target": np.zeros((1, 5))}], 3, 10, 0, ckpt)
    assert loaded == [None, ckpt]


CHRONOS3_CONFIG = json.dumps(
    {"base_model_name_or_path": "amazon/chronos-3-base"}
).encode()
"""A Chronos-3 adapter's adapter_config.json."""


_ADAPTER = {
    "adapter_config.json": CHRONOS3_CONFIG,
    "adapter_model.safetensors": b"weights",
}


def _checkpoint(settings_hash: str) -> foundation.Checkpoint:
    """The checkpoint of the fake release's adapter files."""
    return foundation.Checkpoint(
        settings_hash,
        tuple(
            (name, hashlib.sha256(data).hexdigest())
            for name, data in _ADAPTER.items()
        ),
    )


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty fake release store and an empty adapter cache."""
    root = tmp_path / "releases"
    root.mkdir()
    monkeypatch.setattr(foundation, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(foundation, "FINETUNED_CACHE", str(tmp_path / "cache"))
    foundation.resolve_checkpoint.cache_clear()
    return root


def test_adapter_is_downloaded_once_and_cached(
    releases: Path, tmp_path: Path, write_release
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    adapter = foundation.finetuned_adapter(_checkpoint("abc"))
    assert adapter == tmp_path / "cache" / "checkpoint-abc"
    assert (adapter / "adapter_model.safetensors").read_bytes() == b"weights"
    assert (adapter / "adapter_config.json").exists()
    # With the release gone, the cached copy is used.
    for path in (releases / "checkpoint-abc").iterdir():
        path.unlink()
    assert foundation.finetuned_adapter(_checkpoint("abc")) == adapter


@pytest.mark.usefixtures("releases")
def test_missing_release_fails_and_caches_nothing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint-abc"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert not (tmp_path / "cache" / "checkpoint-abc").exists()


def test_release_of_another_hash_fails_and_caches_nothing(
    releases: Path, tmp_path: Path, write_release
) -> None:
    write_release(releases, "abc", _ADAPTER, "def")
    with pytest.raises(ValueError, match="def"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert not (tmp_path / "cache" / "checkpoint-abc").exists()


def test_adapter_of_another_sha256_fails_and_caches_nothing(
    releases: Path, tmp_path: Path, write_release
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    (releases / "checkpoint-abc" / "adapter_model.safetensors").write_bytes(
        b"other weights"
    )
    with pytest.raises(ValueError, match=r"adapter_model\.safetensors"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert not (tmp_path / "cache" / "checkpoint-abc").exists()


def test_missing_adapter_is_stored_as_failed(
    task: ForecastTask, fake_checkpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bdbvhub.store import store

    # The latest release lists its checksums but the adapter cannot be
    # downloaded. As a missing Chronos-3: a failed fit, not a fit with no
    # forecast. The model is loaded as a run loads it, the adapter first.
    monkeypatch.setattr(foundation, "_chronos", _CHRONOS)
    stored = store.fit("foundation", task, {}, "c")
    assert stored.meta["status"] == "failed"
    assert "checkpoint-finetuned" in stored.meta["error"]
    # The stored fit records the checkpoint it was keyed on.
    assert fake_checkpoint in stored.meta["settings"]


def test_interrupted_download_fails_and_caches_nothing(
    releases: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_release,
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")

    def drop(*_: object, **__: object) -> None:
        raise ConnectionResetError("reset")

    monkeypatch.setattr(foundation.urllib.request, "urlopen", drop)
    # A dropped connection is not a missing file.
    with pytest.raises(ConnectionError, match="checkpoint-abc"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert not (tmp_path / "cache" / "checkpoint-abc").exists()


def test_settings_with_no_hash_fail(releases: Path, write_release) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    (releases / "checkpoint-abc" / "settings.json").write_text("{}")
    with pytest.raises(ValueError, match="checkpoint-abc"):
        foundation.finetuned_adapter(_checkpoint("abc"))


def test_a_changed_cached_adapter_is_downloaded_again(
    releases: Path, write_release
) -> None:
    write_release(releases, "abc", _ADAPTER, "abc")
    adapter = foundation.finetuned_adapter(_checkpoint("abc"))
    (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
    assert foundation.finetuned_adapter(_checkpoint("abc")) == adapter
    assert (adapter / "adapter_model.safetensors").read_bytes() == b"weights"


def test_the_main_run_s_release_is_read_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    settings = foundation._latest_settings()

    def count() -> dict:
        calls.append(1)
        return settings

    monkeypatch.setattr(foundation, "_latest_settings", count)
    foundation.resolve_checkpoint.cache_clear()
    for _ in range(3):
        for name in FINETUNED_MODELS:
            get_model(name)
    assert len(calls) == 1


def test_a_run_passes_its_resolved_checkpoint_down(
    monkeypatch: pytest.MonkeyPatch, fake_checkpoint: str
) -> None:
    # A job given the hash its run resolved takes the main run's release,
    # which holds it.
    monkeypatch.setenv(foundation.FINETUNED_ENV, fake_checkpoint)
    foundation.resolve_checkpoint.cache_clear()
    model = get_model("foundation")
    assert model.checkpoint.hash == fake_checkpoint


def test_a_github_api_request_sends_a_token_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list = []

    class Response:
        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b"[]"

    def urlopen(request, **_: object):  # type: ignore[no-untyped-def]
        seen.append(request)
        return Response()

    monkeypatch.undo()
    monkeypatch.setattr(foundation.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("GH_TOKEN", "secret")
    api = "https://api.github.com/repos/seabbs/bdbv-hub-modelling/releases"
    assert foundation._get(api) == b"[]"
    assert seen[0].get_header("Authorization") == "Bearer secret"
    monkeypatch.delenv("GH_TOKEN")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    foundation._get(api)
    assert seen[1].get_header("Authorization") is None


def test_a_failed_lookup_says_how_to_set_a_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise OSError("HTTP Error 403: rate limit exceeded")

    monkeypatch.undo()
    monkeypatch.setattr(foundation, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.setattr(foundation.urllib.request, "urlopen", refuse)
    with pytest.raises(ConnectionError, match="GH_TOKEN"):
        foundation.latest_spec()


def _by_series(groups, horizon, n, _seed):
    """A sampler whose draws of series $i$ are $i$, so each differs."""
    return [
        np.broadcast_to(
            np.arange(len(g["target"]), dtype=float)[None, :, None],
            (n, len(g["target"]), horizon),
        ).copy()
        for g in groups
    ]


@pytest.fixture(scope="module")
def zoned(task: ForecastTask) -> pd.DataFrame:
    """Samples with the zones, from a stand-in that draws each series apart."""
    model = dataclasses.replace(
        _model("foundation_zeroshot", "weekly"), sample=_by_series
    )
    return model.forecast(task)


def _provinces(samples: pd.DataFrame) -> pd.DataFrame:
    return samples.loc[
        ~samples["location"].map(is_zone) & (samples["location"] != NATIONAL)
    ]


def test_samples_hold_every_zone_of_the_tasks_provinces(
    task: ForecastTask, zoned: pd.DataFrame
) -> None:
    check_samples(zoned, task)
    zone = zoned["location"].map(is_zone)
    assert set(zoned.loc[zone, "location"]) == set(_zones(task))
    first = zoned.loc[zone, "location"].iloc[0]
    stray = zoned.copy()
    stray.loc[stray["location"] == first, "location"] = "CD-XX-01"
    with pytest.raises(ValueError, match="zones"):
        check_samples(stray, task)
    missing = zoned.loc[zoned["location"] != first]
    with pytest.raises(ValueError, match="zones"):
        check_samples(missing, task)


def test_national_sums_provinces_not_zones(zoned: pd.DataFrame) -> None:
    rows = zoned.loc[zoned["location"] != NATIONAL]
    out = add_national(rows)
    national = out.loc[out["location"] == NATIONAL, "value"].sum()
    assert national == _provinces(rows)["value"].sum()


def test_zone_samples_come_straight_from_the_block(
    zoned: pd.DataFrame,
) -> None:
    own = zoned.loc[zoned["location"].map(is_zone)]
    provinces = _provinces(zoned)
    # The block's own zone series: nothing sums them to the provinces
    # (the stand-in draws each series apart, so they do not sum).
    assert check_zone_coherence(provinces, own)
    # The hub file takes them as they are.
    split = zones_for_model(zoned)
    keys = ["location", "target_end_date", "sample"]
    a = split.set_index(keys)["value"].sort_index()
    pd.testing.assert_series_equal(a, own.set_index(keys)["value"].sort_index())


@pytest.mark.parametrize("layout", LAYOUTS)
def test_daily_zones_are_forecast_with_no_weekly_zone_releases(
    layout: str, task: ForecastTask
) -> None:
    bare = dataclasses.replace(task, zone_history=None)
    model = dataclasses.replace(
        get_model(BY_LAYOUT[layout]), sample=_constant(-50.0)
    )
    out = model.forecast(bare)
    check_samples(out, bare)
    own = out.loc[out["location"].map(is_zone)]
    assert set(own["location"]) == set(_zones(task))
    # The zones are forecast from their daily counts alone.
    assert (own["value"].to_numpy() >= 0).all()


def test_a_passing_github_error_is_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error

    calls: list[int] = []

    class Response:
        def __enter__(self):  # type: ignore[no-untyped-def]
            return self

        def __exit__(self, *_: object) -> None:
            return None

        def read(self) -> bytes:
            return b"[]"

    def flaky(request, **_: object):  # type: ignore[no-untyped-def]
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.HTTPError(
                request.full_url, 502, "Bad Gateway", {}, None
            )
        return Response()

    monkeypatch.undo()
    monkeypatch.setattr(foundation, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.setattr(foundation.urllib.request, "urlopen", flaky)
    assert foundation._get(foundation.FINETUNED_URL) == b"[]"
    assert len(calls) == 3


def test_a_missing_asset_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error

    calls: list[str] = []

    def missing(request, **_: object):  # type: ignore[no-untyped-def]
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url, 404, "Not Found", {}, None
        )

    monkeypatch.undo()
    monkeypatch.setattr(foundation, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.setattr(foundation.urllib.request, "urlopen", missing)
    with pytest.raises(FileNotFoundError):
        foundation.resolve_checkpoint("abc")
    # Only the main run's release, which could hold the checkpoint, asked
    # once; no release is derived from the hash.
    main = f"{foundation.FINETUNED_URL}/{foundation.latest_release()}"
    assert calls == [f"{main}/settings.json"]


def test_zone_releases_without_a_target_release_add_no_lag_cells(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    health_zones: pd.DataFrame,
    daily_zones: pd.DataFrame,
    tasks_json,
) -> None:
    # With no history, the task has one weekly target release but every
    # zone release, as the hub comparison builds it.
    rows = target.loc[target["vintage"] == "2026-10-24"]
    task = make_tasks(
        rows,
        delays,
        BacktestConfig(seed=3),
        daily=daily,
        zones=ZoneData(health_zones, daily_zones, hub_zones(tasks_json)),
    )[0]
    store: list = []
    model = dataclasses.replace(
        _model("foundation_zeroshot", "weekly"), sample=_recording(store)
    )
    model.forecast(task)
    group = store[0][0][0]
    for name, past in group["past_covariates"].items():
        cells = np.concatenate([past, group["future_covariates"][name]])
        # One release gives each lag one cell.
        assert np.sum(~np.isnan(cells)) <= 1, name


def test_weeks_before_the_first_onset_are_forecast(
    task: ForecastTask,
) -> None:
    first = min(task.target_end_dates)
    early = (as_date(first) - dt.timedelta(weeks=60)).isoformat()
    longer = dataclasses.replace(
        task, target_end_dates=(early, *task.target_end_dates)
    )
    model = dataclasses.replace(
        _model("foundation_zeroshot", "weekly"), sample=_constant(0.0)
    )
    out = model.forecast(longer)
    assert set(out.loc[out["target_end_date"] == early, "value"]) == {0.0}


def _http_error(code: int):  # type: ignore[no-untyped-def]
    """An `urlopen` that always fails with HTTP `code`, counting calls."""
    import urllib.error

    calls: list[int] = []

    def fail(request, **_: object):  # type: ignore[no-untyped-def]
        calls.append(1)
        raise urllib.error.HTTPError(request.full_url, code, "no", {}, None)

    return fail, calls


@pytest.mark.usefixtures("releases")
def test_a_rate_limited_download_names_the_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fail, calls = _http_error(403)
    monkeypatch.setattr(foundation.urllib.request, "urlopen", fail)
    with pytest.raises(ConnectionError, match="GH_TOKEN") as err:
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert "has no" not in str(err.value)
    assert len(calls) == 1


@pytest.mark.usefixtures("releases")
def test_a_missing_file_is_named_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fail, calls = _http_error(404)
    monkeypatch.setattr(foundation.urllib.request, "urlopen", fail)
    with pytest.raises(FileNotFoundError, match="has no adapter_config"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert len(calls) == 1


@pytest.mark.usefixtures("releases")
def test_too_many_requests_is_retried_a_bounded_number_of_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fail, calls = _http_error(429)
    monkeypatch.setattr(foundation.urllib.request, "urlopen", fail)
    with pytest.raises(ConnectionError, match="GH_TOKEN"):
        foundation.finetuned_adapter(_checkpoint("abc"))
    assert len(calls) == len(foundation.RETRY_SECONDS) + 1


def test_a_slots_checkpoint_is_named_by_its_slots_spec(
    releases: Path, write_release, point_main
) -> None:
    # A checkpoint with per-series slots is named "slots-<hash>".
    write_release(releases, "abc", _ADAPTER, "abc")
    write_release(releases, "old", _ADAPTER, "old")
    point_main(releases, "slots-abc")
    assert foundation.resolve_checkpoint("latest") == _checkpoint("slots-abc")
    pinned = foundation.resolve_checkpoint("slots-abc")
    assert pinned == _checkpoint("slots-abc")
    adapter = foundation.finetuned_adapter(pinned)
    assert adapter.name == "checkpoint-finetuned"


REALDATA_MODELS = ("foundation_real",)


def test_latest_never_takes_a_realdata_release(
    releases: Path, write_release, point_main
) -> None:
    write_release(releases, "old", _ADAPTER, "old")
    write_release(releases, "realdata", _ADAPTER, "de")
    point_main(releases, "old")
    assert foundation.resolve_checkpoint("latest") == _checkpoint("old")


@pytest.mark.parametrize("name", REALDATA_MODELS)
def test_realdata_models_load_their_pinned_release(
    name: str,
    releases: Path,
    monkeypatch: pytest.MonkeyPatch,
    write_release,
) -> None:
    write_release(releases, "realdata", _ADAPTER, "de")
    monkeypatch.setattr(
        foundation, "realdata_spec", lambda: "checkpoint-realdata"
    )
    # Registered on a copy of the registry, as a pinned config would.
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    foundation.register_realdata_models()
    # The simulation checkpoint's override does not reach them.
    monkeypatch.setenv(foundation.FINETUNED_ENV, "other")
    model = get_model(name)
    ragged = get_model("foundation_zeroshot")
    assert model.checkpoint.hash == "de"
    assert model.checkpoint.tag == "checkpoint-realdata"
    assert model.checkpoint.sha256 == _checkpoint("de").sha256
    assert (model.source, model.layout) == (ragged.source, "ragged")
    assert "'de'" in repr(model)
    adapter = foundation.finetuned_adapter(model.checkpoint)
    assert adapter.name == "checkpoint-realdata"
    assert (adapter / "adapter_model.safetensors").read_bytes() == b"weights"


def test_the_simulation_checkpoints_keep_their_fit_keys() -> None:
    # Only the hash and the sums enter the repr, which keys stored fits.
    assert repr(_checkpoint("abc")).startswith("Checkpoint(hash='abc', ")
    assert _checkpoint("abc").tag == "checkpoint-abc"


def test_the_realdata_checkpoint_is_pinned_to_a_hash_or_pending() -> None:
    # Pending ("") until the real-data checkpoint is released.
    text = Path(foundation.FINETUNED_CONFIG).read_text()
    pin = tomllib.loads(text)["realdata"]
    assert pin == "" or (pin != "latest" and len(pin) == 12)


def test_a_pending_realdata_checkpoint_names_what_is_missing(
    tmp_path: Path,
) -> None:
    config = tmp_path / "finetune.toml"
    config.write_text('hash = "latest"\nrealdata = ""\n')
    with pytest.raises(ValueError, match="checkpoint-realdata"):
        foundation.realdata_spec(config)


def test_the_realdata_models_wait_for_their_pin() -> None:
    # While the pin is pending they are not registered, so neither the
    # BDBV fit store nor a backtest resolves their checkpoint.
    from bdbvhub.store.store import stored_models

    if foundation.realdata_pinned():
        pytest.skip("the real-data checkpoint is pinned")
    names = {s.name for s in list_models()}
    assert not {m for m in names if m.endswith("_real")}
    assert not [m for m in stored_models() if m.endswith("_real")]


def test_native_quantiles_pass_chronos_only_its_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The sampler converts its quantiles with torch.
    pytest.importorskip("torch")
    # A block carries `target_places` for the series bias; Chronos-3's
    # predict_quantiles rejects any key but target and the covariates.
    allowed = {"target", "past_covariates", "future_covariates"}
    seen = []

    class Tensor:
        def __init__(self, values: np.ndarray) -> None:
            self.values = values

        def float(self) -> Tensor:
            return self

        def cpu(self) -> Tensor:
            return self

        def numpy(self) -> np.ndarray:
            return self.values

    class Pipeline:
        quantiles = (0.1, 0.5, 0.9)

        def predict_quantiles(
            self, inputs, prediction_length, quantile_levels, **_kw
        ):
            seen.extend(inputs)
            n = len(quantile_levels)
            shape = (prediction_length, n)
            return [
                Tensor(np.zeros((g["target"].shape[0], *shape))) for g in inputs
            ], None

    monkeypatch.setattr(foundation, "_chronos", lambda *_: Pipeline())
    group = {"target": np.ones((2, 5)), "target_places": [0, 1]}
    out = foundation.native_sampler([0.5])([group], 3, 1, 0)
    assert len(seen) == 1
    assert set(seen[0]) <= allowed
    assert out[0].shape == (1, 2, 3)


def _segment(root: Path, settings: dict) -> Path:
    """A training segment's folder: its settings and its adapter."""
    import json

    (root / "finetuned-ckpt").mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps(settings))
    for name, data in _ADAPTER.items():
        (root / "finetuned-ckpt" / name).write_bytes(data)
    return root


@pytest.mark.usefixtures("releases")
def test_a_local_segment_is_its_release_s_checkpoint(tmp_path: Path) -> None:
    # A run scores its own segments before any release: the checkpoint is
    # the one its release would give, so it keys the same stored fits, and
    # its adapter is read in place, with no release in the store.
    segment = _segment(tmp_path / "n100", {"hash": "abc"})
    checkpoint = foundation.local_checkpoint(segment)
    assert checkpoint == _checkpoint("abc")
    assert repr(checkpoint) == repr(_checkpoint("abc"))
    adapter = foundation.finetuned_adapter(checkpoint)
    assert adapter == segment / "finetuned-ckpt"
    assert not (tmp_path / "cache").exists()


def test_a_local_segment_with_the_series_bias_is_a_slots_checkpoint(
    tmp_path: Path,
) -> None:
    segment = _segment(tmp_path / "n100", {"hash": "abc", "series_bias": True})
    assert foundation.local_checkpoint(segment).hash == "slots-abc"
    assert foundation.checkpoint_spec({"hash": "abc"}) == "abc"


@pytest.mark.usefixtures("releases")
def test_a_changed_local_adapter_fails(tmp_path: Path) -> None:
    segment = _segment(tmp_path / "n100", {"hash": "abc"})
    checkpoint = foundation.local_checkpoint(segment)
    (segment / "finetuned-ckpt" / "adapter_model.safetensors").write_bytes(
        b"other weights"
    )
    with pytest.raises(ValueError, match=r"adapter_model\.safetensors"):
        foundation.finetuned_adapter(checkpoint)


def test_the_finetuned_models_take_a_segment_folder_from_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def offline() -> dict:
        raise AssertionError("read the main run's release")

    segment = _segment(tmp_path / "n100", {"hash": "abc"})
    monkeypatch.setattr(foundation, "_latest_settings", offline)
    monkeypatch.setenv(foundation.FINETUNED_ENV, str(segment))
    model = get_model("foundation")
    assert model.checkpoint == _checkpoint("abc")
    assert foundation.finetuned_adapter(model.checkpoint) == (
        segment / "finetuned-ckpt"
    )


def test_the_hub_model_loads_the_latest_released_checkpoint() -> None:
    """`foundation` loads the newest released checkpoint by config, not a
    hand pin that goes stale."""
    import tomllib

    root = Path(__file__).resolve().parents[3]
    conf = tomllib.loads(
        (
            root / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
        ).read_text()
    )
    assert (conf["source"], conf["hash"]) == ("github", "latest")


def _own_last(seen: list):
    # Each series' draws are its own last context value, so which block a
    # place is forecast in must not change its forecast.
    def sample(groups, horizon, n, _seed):
        out = []
        for g in groups:
            seen.append(g)
            target = np.atleast_2d(g["target"])
            last = target[:, -1][None, :, None]
            out.append(np.broadcast_to(last, (n, target.shape[0], horizon)))
        return out

    return sample


@pytest.mark.parametrize(
    "name", ["foundation_zeroshot", "foundation_zeroshot_complete"]
)
def test_a_release_is_the_active_and_province_blocks_with_no_limit(
    name: str, task: ForecastTask
) -> None:
    # The registered model, as the forecasts run it: no block limit, so
    # the joint block holds the country, every province and every active
    # zone, and each province's block all its zones.
    places = {NATIONAL, *task.locations, *_zones(task)}
    registered = get_model(name)
    assert registered.block_limit is None
    store: list = []
    model = dataclasses.replace(registered, sample=_recording(store))
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(foundation.BLOCK_LIMIT_ENV, raising=False)
        assert model.resolved_block_limit() is None
        model.forecast(task)
        groups, _ = store[0]
        assert {NATIONAL, *task.locations} <= set(groups[0]["places"])
        assert {p for g in groups for p in g["places"]} == places
        # With no active-zone rule (Germany): one block of every place.
        store.clear()
        one = dataclasses.replace(model, active_zone_cases=None)
        one.forecast(task)
        groups, _ = store[0]
        assert len(groups) == 1
        assert set(groups[0]["places"]) == places
        # A numeric limit cuts the one block into training's views.
        per = 1 + one.lag_count(task) * (name == "foundation_zeroshot")
        store.clear()
        over = dataclasses.replace(one, block_limit=per * (len(places) - 1))
        over.forecast(task)
        groups, _ = store[0]
        assert len(groups) > 1
        assert all(len(g["places"]) < len(places) for g in groups)
        assert {p for g in groups for p in g["places"]} == places


def _cut(model: FoundationModel, task: ForecastTask, places: int):
    """`model` with a block limit of `places` places of `task`."""
    per = 1 + model.lag_count(task) * (model.layout == "ragged")
    return dataclasses.replace(model, block_limit=places * per)


def test_views_over_the_limit_forecast_every_place_once(
    task: ForecastTask,
) -> None:
    model = get_model("foundation_zeroshot")
    whole_seen: list = []
    split_seen: list = []
    whole = dataclasses.replace(
        model, sample=_own_last(whole_seen), active_zone_cases=None
    )
    # Room for the country and its provinces, not their zones.
    split = dataclasses.replace(
        _cut(model, task, 1 + len(task.locations)),
        sample=_own_last(split_seen),
    )
    a = whole.forecast_both(task)
    b = split.forecast_both(task)
    # The top is the country and provinces; each province's zones come
    # from its own views.
    assert len(whole_seen) == 1
    provinces = {province_of(z) for z in _zones(task)}
    assert len(split_seen) >= 1 + len(provinces)
    for x, y in zip(a, b, strict=True):
        cols = list(x.columns[:-1])
        pd.testing.assert_frame_equal(
            x.sort_values(cols).reset_index(drop=True),
            y.sort_values(cols).reset_index(drop=True),
        )


def test_block_sizes_report_each_view_s_places_and_series(
    task: ForecastTask,
) -> None:
    model = get_model("foundation_zeroshot")
    model = _cut(model, task, 1 + len(task.locations))
    sizes = model.block_sizes(task)
    lags = model.lag_count(task)
    assert list(sizes.columns) == [
        "view",
        "part",
        "places",
        "forecasts",
        "target_rows",
        "lag_series",
        "series",
    ]
    joint = sizes.loc[sizes["part"] == "joint"]
    # The country and provinces in the joint view(s), every zone once.
    assert joint["forecasts"].sum() == 1 + len(task.locations)
    first = joint.iloc[0]
    assert first["target_rows"] == first["places"]
    assert first["lag_series"] == lags * first["places"]
    assert first["series"] == first["target_rows"] + first["lag_series"]
    assert sizes["forecasts"].sum() == 1 + len(task.locations) + len(
        _zones(task)
    )
    assert (sizes["series"] <= model.block_limit).all()
    whole = dataclasses.replace(
        model, block_limit=None, active_zone_cases=None
    ).block_sizes(task)
    assert len(whole) == 1


def test_a_sampler_s_parts_are_put_back_together_by_view(
    task: ForecastTask, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A sampler that returns one draw array per view, as a stand-in for
    # Chronos-3 does, gives every place its view's draws: the joint view's
    # places alone are not the whole block.
    def per_view(groups, horizon, n, _seed, **_):  # type: ignore[no-untyped-def]
        return [
            np.ones((n, np.atleast_2d(g["target"]).shape[0], horizon))
            for g in groups
        ]

    monkeypatch.setattr(foundation, "chronos_sampler", per_view)
    weekly = _model("foundation_zeroshot", "weekly")
    model = dataclasses.replace(
        _cut(weekly, task, 1 + len(task.locations)), coupling=False
    )
    weekly, _ = model.forecast_both(task)
    assert set(weekly["location"]) >= {"CD", *_zones(task)}


def _real_segment(tmp_path: Path) -> Path:
    """A real-data run's final segment folder, as `train_real` saves it."""
    segment = tmp_path / "realdata" / "train" / "n1000"
    (segment / "finetuned-ckpt").mkdir(parents=True)
    for name, data in _ADAPTER.items():
        (segment / "finetuned-ckpt" / name).write_bytes(data)
    (segment / "settings.json").write_text(
        '{"hash": "de", "series_bias": true, "data": "real"}'
    )
    return segment


def test_a_run_pins_the_realdata_checkpoint_to_its_own_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The paper's workflow pins the real-data run's final segment, as it
    # pins the simulation checkpoint (`FINETUNED_ENV`), whatever the TOML.
    segment = _real_segment(tmp_path)
    monkeypatch.setenv(foundation.REALDATA_ENV, str(segment))
    checkpoint = foundation.realdata_checkpoint()
    assert checkpoint.hash == "de"
    assert checkpoint.tag == "checkpoint-de"
    assert checkpoint.sha256 == _checkpoint("de").sha256
    assert checkpoint.path == str(segment / "finetuned-ckpt")
    assert foundation.realdata_available()


def test_a_run_pins_the_realdata_checkpoint_to_a_hash(
    releases: Path, monkeypatch: pytest.MonkeyPatch, write_release
) -> None:
    write_release(releases, "realdata", _ADAPTER, "de")
    monkeypatch.setenv(foundation.REALDATA_ENV, "checkpoint-realdata")
    checkpoint = foundation.realdata_checkpoint()
    assert checkpoint.hash == "de"
    assert checkpoint.tag == "checkpoint-realdata"


def test_without_a_pin_the_realdata_checkpoint_is_the_toml_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(foundation.REALDATA_ENV, raising=False)
    monkeypatch.setattr(foundation, "realdata_spec", lambda: "abc123")
    fake = functools.cache(lambda spec, realdata=False: (spec, realdata))
    monkeypatch.setattr(foundation, "resolve_checkpoint", fake)
    assert foundation.realdata_checkpoint() == ("abc123", True)
    assert foundation.realdata_available() == foundation.realdata_pinned()


def test_the_model_trained_on_from_the_fine_tuned_one_loads_its_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nowcastfoundation import realdata_finetuned as rf

    segment = _real_segment(tmp_path)
    monkeypatch.setattr(base, "_REGISTRY", dict(base._REGISTRY))
    # No pin but its own setting, neither the other arm's nor the TOML's.
    monkeypatch.setenv(foundation.REALDATA_ENV, "other")
    monkeypatch.delenv(rf.FINETUNED_REAL_ENV, raising=False)
    with pytest.raises(LookupError, match=rf.FINETUNED_REAL_ENV):
        rf.finetuned_real_checkpoint()
    monkeypatch.setenv(rf.FINETUNED_REAL_ENV, str(segment))
    rf.register_finetuned_real()
    model = get_model("foundation_finetuned_real")
    assert model.checkpoint.hash == "de"
    assert model.checkpoint.path == str(segment / "finetuned-ckpt")
    assert model.layout == "ragged"
    (spec,) = [
        s for s in list_models() if s.name == "foundation_finetuned_real"
    ]
    assert spec.fitted
    assert spec.paper_only


def test_the_model_trained_on_from_the_fine_tuned_one_loads_a_release(
    releases: Path, monkeypatch: pytest.MonkeyPatch, write_release
) -> None:
    from nowcastfoundation import realdata_finetuned as rf

    write_release(releases, "realdata-finetuned", _ADAPTER, "de")
    monkeypatch.setenv(rf.FINETUNED_REAL_ENV, "checkpoint-realdata-finetuned")
    checkpoint = rf.finetuned_real_checkpoint()
    assert checkpoint.hash == "de"
    assert checkpoint.tag == "checkpoint-realdata-finetuned"


HEAD_TOTAL = 100.0


@pytest.fixture
def head(monkeypatch: pytest.MonkeyPatch) -> list:
    """The model with every window's total at `HEAD_TOTAL`, recorded."""
    from nowcastfoundation.backends import chronos3 as b3

    seen: list = []

    def totals(_pipeline, groups, horizon, windows, levels):
        seen.append((groups, horizon, np.asarray(windows)))
        return [
            np.full(
                (
                    np.atleast_2d(g["target"]).shape[0],
                    len(windows),
                    len(levels),
                ),
                HEAD_TOTAL,
            )
            for g in groups
        ]

    monkeypatch.setattr(b3, "window_quantiles", totals)
    monkeypatch.setattr(foundation, "_chronos", lambda *_: _FakePipeline())
    return seen


def _zeroshot(source: str = "daily") -> FoundationModel:
    return dataclasses.replace(
        _model("foundation_zeroshot", source),
        sample=_constant(0.0),
    )


def test_the_weeks_are_the_head_s_totals(
    task: ForecastTask, head: list
) -> None:
    out = _zeroshot().forecast(task)
    assert head, "the head gave no totals"
    groups, horizon, windows = head[-1]
    # Count rows only: one target row a place.
    for g in groups:
        assert len(g["target"]) == len(g["places"])
    assert windows.shape[1] == horizon
    _weeks_are_head_totals(task, out)


def _weeks_are_head_totals(task: ForecastTask, out: pd.DataFrame) -> None:
    """Each week past the cut-off is the head's total alone."""
    ahead = pd.to_datetime(out["target_end_date"]) > pd.Timestamp(task.cutoff)
    assert ahead.any()
    np.testing.assert_allclose(out.loc[ahead, "value"], HEAD_TOTAL)
    weeks = sorted(set(out["target_end_date"]))
    assert len(weeks) > 1


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_the_week_quantiles_are_the_head_s(
    task: ForecastTask, head: list
) -> None:
    out = _zeroshot().quantiles(task, [0.1, 0.5, 0.9])
    assert head
    _weeks_are_head_totals(task, out)
