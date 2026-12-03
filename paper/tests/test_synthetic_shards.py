"""The synthetic runner in shards, gathered, matches one whole run."""

from __future__ import annotations

import gzip
import runpy
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_synthetic_runner import _counts

from paperdata.synthetic import gather, outputs

RUNNER = Path(__file__).parents[1] / "scripts" / "run_synthetic.py"
GATHER = Path(__file__).parents[1] / "scripts" / "gather_synthetic.py"

OUTBREAKS = {9: (1, 2, 3), 10: (1, 2)}
"""Five outbreaks over two seeds' batches, `<seed>-<index>-<draw>`."""


def _sims(folder: Path) -> Path:
    """Write the simulator's counts and settings of `OUTBREAKS`."""
    folder.mkdir(parents=True)
    base = _counts(("P01",), weeks=24)
    for seed, indexes in OUTBREAKS.items():
        frames = []
        for k, index in enumerate(indexes):
            one = base.copy()
            one["outbreak"] = f"{seed}-{index:04d}-1"
            # Each outbreak its own counts, so a mixed-up order shows.
            one["count"] = one["count"] * (k + seed)
            frames.append(one)
        pd.concat(frames).to_csv(folder / f"counts-{seed}.csv.gz", index=False)
        pd.DataFrame(
            {
                "outbreak": [f"{seed}-{i:04d}" for i in indexes],
                "n_places": [1] * len(indexes),
            }
        ).to_csv(folder / f"settings-{seed}.csv", index=False)
    return folder


def _run(monkeypatch, sims: Path, out: Path, *extra: str) -> None:
    """Run the runner on the sims with a cheap model."""
    argv = [
        str(RUNNER),
        str(sims),
        str(out),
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
        "--aggregation-outbreaks",
        "2",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(RUNNER), run_name="__main__")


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
    assert set(table["target"]) == {"weekly", "weekly_counts"}
    for mine, theirs in zip(outputs(gathered), outputs(whole), strict=True):
        assert _text(mine) == _text(theirs), mine.name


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
