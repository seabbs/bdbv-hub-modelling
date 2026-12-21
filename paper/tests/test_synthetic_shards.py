"""The synthetic runner in shards, gathered, matches one whole run."""

from __future__ import annotations

import gzip
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_synthetic_runner import _counts

from paperdata.synthetic import gather, outputs

RUNNER = Path(__file__).parents[1] / "scripts" / "run_synthetic.py"
GATHER = Path(__file__).parents[1] / "scripts" / "gather_synthetic.py"
PRIME = Path(__file__).parents[1] / "scripts" / "prime_synthetic.py"

OUTBREAKS = {9: (1, 2, 3), 10: (1, 2)}
"""Five outbreaks over two seeds' batches, `<seed>-<index>-<draw>`."""


def _sims(folder: Path) -> Path:
    """Write the simulator's counts and settings of `OUTBREAKS`."""
    folder.mkdir(parents=True)
    base = _counts(("P01", "P02"), weeks=24)
    for seed, indexes in OUTBREAKS.items():
        frames = []
        for k, index in enumerate(indexes):
            one = base.copy()
            one["outbreak"] = f"{seed}-{index:04d}-1"
            # Each outbreak its own counts, rising and falling week to
            # week, so a mixed-up order shows and the walks find a spread.
            rng = np.random.default_rng(seed * 10 + k)
            week = (
                pd.to_datetime(one["reference_date"])
                - pd.Timestamp("2026-01-05")
            ).dt.days // 7
            walk = np.exp(np.cumsum(rng.normal(0, 0.4, week.max() + 1)))
            one["count"] = np.round(
                one["count"] * (k + 2) * walk[week.to_numpy()]
            ).astype(int)
            frames.append(one)
        pd.concat(frames).to_csv(folder / f"counts-{seed}.csv.gz", index=False)
        pd.DataFrame(
            {
                "outbreak": [f"{seed}-{i:04d}" for i in indexes],
                "n_places": [2] * len(indexes),
            }
        ).to_csv(folder / f"settings-{seed}.csv", index=False)
    return folder


def _run(
    monkeypatch, sims: Path, out: Path | None, *extra: str, script=RUNNER
) -> None:
    """Run the runner on the sims with a cheap model.

    The prime pass (`script` `PRIME`) takes its arguments, no `out`.
    """
    argv = [
        str(script),
        str(sims),
        *([str(out)] if out is not None else []),
        "--seeds",
        *map(str, OUTBREAKS),
        "--models",
        "randomwalknowcast",
        "--origins",
        "2",
        "--samples",
        "10",
        "--aggregations",
        "weekly",
        "weekly_counts",
        "daily",
        "--aggregation-outbreaks",
        "2",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")


def _text(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return f.read()


@pytest.mark.parametrize("shards", [3, 6])
def test_sharded_runs_gather_to_the_whole_run(tmp_path, monkeypatch, shards):
    # Each outbreak is forecast on its own, so a shard's outbreaks give
    # the rows the whole run gives them; the gather restores the whole
    # run's order. Six shards of five outbreaks leave one shard empty.
    sims = _sims(tmp_path / "sims")
    whole = tmp_path / "whole" / "table.csv.gz"
    _run(monkeypatch, sims, whole)
    parts = []
    for k in range(shards):
        part = tmp_path / "shards" / f"{k}.csv.gz"
        flags = ("--shard", str(k), "--shards", str(shards))
        _run(monkeypatch, sims, part, *flags)
        parts.append(part)
    gathered = tmp_path / "gathered" / "table.csv.gz"
    gather(parts, gathered)
    table = pd.read_csv(gathered)
    # The further aggregation is on the whole run's spread outbreaks.
    # Sample rows and the daily quantile rows are in different shards.
    assert set(table["target"]) == {"weekly", "weekly_counts", "daily"}
    for mine, theirs in zip(outputs(gathered), outputs(whole), strict=True):
        assert _text(mine) == _text(theirs), mine.name


@pytest.mark.parametrize(("shard", "shards"), [(0, 1), (1, 2)])
def test_a_shard_over_workers_writes_what_one_process_does(
    tmp_path, monkeypatch, shard, shards
):
    # A shard's outbreaks split over worker processes (`--workers`), each
    # a shard of its own, then gathered, are the shard as one process
    # forecasts it; four workers of a two-outbreak shard leave two empty.
    sims = _sims(tmp_path / "sims")
    flags = ("--shard", str(shard), "--shards", str(shards))
    alone = tmp_path / "alone" / "table.csv.gz"
    _run(monkeypatch, sims, alone, *flags)
    pooled = tmp_path / "pooled" / "table.csv.gz"
    _run(monkeypatch, sims, pooled, *flags, "--workers", "4")
    for mine, theirs in zip(outputs(pooled), outputs(alone), strict=True):
        assert _text(mine) == _text(theirs), mine.name
    # The workers' own files are gone.
    assert sorted(p.name for p in pooled.parent.iterdir()) == sorted(
        p.name for p in alone.parent.iterdir()
    )


def test_workers_on_a_gpu_ask_one_model_server(tmp_path, monkeypatch):
    # On a GPU the shard's workers hold no model: each starts with the
    # address of one model server (`nowcastfoundation.backends.served`),
    # which holds it and stops once they are gathered.
    import contextlib
    import subprocess

    from nowcastfoundation.backends import served

    events: list = []

    @contextlib.contextmanager
    def serve(_loader=None):
        events.append("serve")
        monkeypatch.setenv(served.SERVER_ENV, "the-server")
        try:
            yield
        finally:
            monkeypatch.delenv(served.SERVER_ENV)
            events.append("stop")

    real = subprocess.Popen

    def popen(argv, env, **kwargs):
        events.append(env.get(served.SERVER_ENV))
        # The cheap model asks no server, and runs on the CPU here.
        env = {**env, "DEVICE": "cpu"}
        env.pop(served.SERVER_ENV, None)
        return real(argv, env=env, **kwargs)

    monkeypatch.setattr(served, "serve", serve)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setenv("DEVICE", "cuda")
    sims = _sims(tmp_path / "sims")
    out = tmp_path / "pooled" / "table.csv.gz"
    _run(monkeypatch, sims, out, "--workers", "2")
    assert events == ["serve", "the-server", "the-server", "stop"]
    assert out.exists()
    # On the CPU each worker holds its own.
    events.clear()
    monkeypatch.setenv("DEVICE", "cpu")
    _run(monkeypatch, sims, tmp_path / "cpu.csv.gz", "--workers", "2")
    assert events == [None, None]


def test_a_failed_worker_fails_the_shard(tmp_path, monkeypatch):
    sims = _sims(tmp_path / "sims")
    with pytest.raises(SystemExit) as err:
        _run(
            monkeypatch,
            sims,
            tmp_path / "x.csv.gz",
            "--workers",
            "2",
            "--models",
            "no_such_model",
        )
    assert err.value.code
    assert not (tmp_path / "x.csv.gz").exists()


def test_a_shard_must_be_one_of_the_shards(tmp_path, monkeypatch):
    sims = _sims(tmp_path / "sims")
    with pytest.raises(SystemExit):
        _run(
            monkeypatch,
            sims,
            tmp_path / "x.csv.gz",
            "--shard",
            "3",
            "--shards",
            "3",
        )


def test_the_gather_script_joins_the_shards(tmp_path, monkeypatch):
    sims = _sims(tmp_path / "sims")
    whole = tmp_path / "whole" / "table.csv.gz"
    _run(monkeypatch, sims, whole)
    parts = []
    for k in range(2):
        part = tmp_path / "shards" / f"{k}.csv.gz"
        _run(monkeypatch, sims, part, "--shard", str(k), "--shards", "2")
        parts.append(part)
    gathered = tmp_path / "gathered.csv.gz"
    monkeypatch.setattr(
        sys, "argv", [str(GATHER), str(gathered), *map(str, parts)]
    )
    runpy.run_path(str(GATHER), run_name="__main__")
    assert _text(gathered) == _text(whole)


BASELINENOWCAST = ("--models", "foundation_zeroshot_baselinenowcast")
"""A model forecasting on baselinenowcast's nowcast, at the default
aggregation alone."""


def test_the_prime_pass_fits_every_nowcast_the_forecasts_read(
    tmp_path, monkeypatch
):
    # The prime pass (prime_synthetic.py, the runner's arguments) fits
    # the baselinenowcast models' nowcasts into the cache, on CPUs, in
    # shards, and forecasts nothing: Chronos-3 never runs and no table is
    # written. The forecast run, in a size's zero-shot GPU job, then finds
    # every nowcast it reads in the cache, by its key, a task the model
    # cannot take among them (kept as unavailable).
    from nowcastfoundation import forecaster as fc
    from nowcastutils.base import ModelUnavailableError

    cache = tmp_path / "cache"
    monkeypatch.setenv(fc.BASELINENOWCAST_CACHE_ENV, str(cache))
    sims = _sims(tmp_path / "sims")
    real = fc.FoundationModel._forecast_both

    def no_chronos(*_args, **_kwargs):
        raise AssertionError("the prime pass forecast")

    monkeypatch.setattr(fc.FoundationModel, "_forecast_both", no_chronos)
    for k in range(2):
        fc.clear_nowcasts()
        flags = ("--shard", str(k), "--shards", "2")
        _run(monkeypatch, sims, None, *BASELINENOWCAST, *flags, script=PRIME)
    assert {p.name for p in tmp_path.iterdir()} == {"cache", "sims"}
    primed = {p.stem for p in cache.glob("*.npz")}
    unavailable = {p.stem for p in cache.glob("*.unavailable")}
    assert primed
    assert unavailable
    monkeypatch.setattr(fc.FoundationModel, "_forecast_both", real)
    read: list[str] = []

    def lookup(tri, places, task, stream, prime=False):
        assert not prime
        read.append(fc.nowcast_key(tri, places, task, stream))
        raise ModelUnavailableError("stopped before Chronos-3")

    monkeypatch.setattr(fc, "cached_nowcast", lookup)
    fc.clear_nowcasts()
    _run(monkeypatch, sims, tmp_path / "whole.csv.gz", *BASELINENOWCAST)
    assert read
    assert set(read) == primed | unavailable
