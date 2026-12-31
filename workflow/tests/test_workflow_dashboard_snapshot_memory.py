"""A snapshot build holds one forecast file and one location at a time.

Each forecast file's digest is kept on disk across builds
(`nowcasts.Digests`), so a fresh process reads only new or changed
files, and each location's nowcasts are spilled to a file as they are
made (`nowcasts.Spill`), so the build holds no dataset whole. The
snapshot it writes is the one a build held in memory writes.
"""

import csv
import dataclasses
import gc
import gzip
import re
import sys
import tracemalloc
from datetime import date, timedelta
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))

import dashboard
from flowlib.dashboard import nowcasts, runs, sims
from test_workflow_dashboard_memory import _dense
from test_workflow_dashboard_sims import LAYERS, root  # noqa: F401


def _reference(tmp_path, locations=60, dates=40):
    """Write a reference folder's files beside the dense machine's."""
    folder = tmp_path / "scores" / "germany" / "reference"
    folder.mkdir(parents=True, exist_ok=True)
    locs = ["DE"] + [f"DE-{i:02d}" for i in range(locations - 1)]
    first = date(2022, 1, 1)
    for d in range(dates):
        origin = first + timedelta(days=d)
        with gzip.open(folder / f"{origin}.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "model",
                    "target",
                    "location",
                    "target_end_date",
                    "quantile",
                    "value",
                    "truth",
                    "truth_vintage",
                ]
            )
            for loc in locs:
                for back in range(-3, 7):
                    day = origin - timedelta(days=back)
                    for target in ("7day", "daily"):
                        for i, q in enumerate(nowcasts.SEVEN):
                            w.writerow(
                                [
                                    "randomwalknowcast",
                                    target,
                                    loc,
                                    day,
                                    q,
                                    5 + i + back,
                                    10 if back >= 0 else "",
                                    "2022-03-01",
                                ]
                            )


def _machine(tmp_path, locations=60, dates=40, cache=True):
    """Return the dense machine with references, its digests on disk."""
    ctx = _dense(tmp_path, locations=locations, dates=dates, steps=10)
    _reference(tmp_path, locations=locations, dates=dates)
    folder = tmp_path / "digests" if cache else None
    return dataclasses.replace(ctx, nowcast_cache=folder)


def _fresh(ctx):
    """Return the context as a new process builds it: nothing kept."""
    return dataclasses.replace(ctx, logs={}, stores={})


CLOCK = re.compile(r"<span class=mut>\d\d:\d\d:\d\d</span>")
"""The top bar's build time, the one part of a page that differs."""


def _snapshot(ctx, root, tmp_path, name):  # noqa: F811
    out = tmp_path / name
    index = sims.Index(root, tmp_path / f"sims-{name}", LAYERS)
    dashboard.write_snapshot(ctx, index, out)
    return {
        str(p.relative_to(out)): CLOCK.sub("", p.read_text())
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }


def test_a_spilled_build_writes_the_snapshot_one_in_memory_writes(
    root,  # noqa: F811
    tmp_path,
):
    ctx = _machine(tmp_path, locations=4, dates=3)
    spilled = _snapshot(_fresh(ctx), root, tmp_path, "spilled")
    held = _snapshot(
        dataclasses.replace(_fresh(ctx), nowcast_cache=None),
        root,
        tmp_path,
        "held",
    )
    places = [k for k in held if re.fullmatch(r"data/germany/[^/]+", k)]
    assert len(places) == 4
    assert spilled == held
    # From the digests kept on disk, in a new process: the same again.
    assert _snapshot(_fresh(ctx), root, tmp_path, "again") == held


def test_a_spilled_build_serves_each_location_as_one_in_memory(tmp_path):
    ctx = _machine(tmp_path, locations=4, dates=3)
    spilled = _fresh(ctx).nowcasts("germany")
    held = dataclasses.replace(_fresh(ctx), nowcast_cache=None).nowcasts(
        "germany"
    )
    assert spilled["locs"] == held["locs"]
    for loc in held["locs"]:
        for models in (None, ["rw"], ["aaaaaa"]):
            assert nowcasts.location(spilled, loc, models) == (
                nowcasts.location(held, loc, models)
            )
    assert nowcasts.location(spilled, "XX") == {}


def _held_bytes(build):
    """Return the bytes a build still holds once it has returned."""
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        built = build()
        gc.collect()
        return tracemalloc.get_traced_memory()[0] - before, built
    finally:
        tracemalloc.stop()


def test_a_spilled_build_holds_no_location_s_nowcasts(tmp_path):
    ctx = _machine(tmp_path, locations=30, dates=20)
    held, built = _held_bytes(
        lambda: dataclasses.replace(_fresh(ctx), nowcast_cache=None).nowcasts(
            "germany"
        )
    )
    assert "series" in built
    del built
    spilled, built = _held_bytes(lambda: _fresh(ctx).nowcasts("germany"))
    assert "series" not in built
    assert len(built["locs"]) == 30
    assert spilled < held / 4


def _counting(monkeypatch):
    read = []
    real = nowcasts.read_rows

    def counted(rows, folder, which):
        read.append(folder)
        return real(rows, folder, which)

    monkeypatch.setattr(nowcasts, "read_rows", counted)
    return read


def test_a_new_process_reads_only_new_or_changed_files(tmp_path, monkeypatch):
    ctx = _machine(tmp_path, locations=3, dates=3)
    _fresh(ctx).nowcasts("germany")
    read = _counting(monkeypatch)
    _fresh(ctx).nowcasts("germany")
    assert read == []
    path = tmp_path / "scores" / "germany" / "reference" / "2022-01-02.csv.gz"
    with gzip.open(path, "rt") as f:
        text = f.read()
    with gzip.open(path, "wt") as f:
        f.write(text.replace("randomwalknowcast,7day,DE,", "x,7day,DE,"))
    built = _fresh(ctx).nowcasts("germany")
    assert read == ["reference"]
    held = dataclasses.replace(_fresh(ctx), nowcast_cache=None).nowcasts(
        "germany"
    )
    assert nowcasts.location(built, "DE") == nowcasts.location(held, "DE")


def test_a_digest_is_not_reused_for_other_references(tmp_path, monkeypatch):
    ctx = _machine(tmp_path, locations=2, dates=2)
    _fresh(ctx).nowcasts("germany")
    read = _counting(monkeypatch)
    other = runs.load_references(
        [{"key": "rw2", "label": "rw", "colour": "#000", "model": "^random"}],
        [],
    )
    built = dataclasses.replace(_fresh(ctx), references=other).nowcasts(
        "germany"
    )
    assert "reference" in read
    assert "rw2" in built["sets"]


def test_the_digests_of_files_gone_are_dropped(tmp_path):
    ctx = _machine(tmp_path, locations=2, dates=3)
    _fresh(ctx).nowcasts("germany")
    files = sorted((tmp_path / "scores" / "germany").rglob("*.csv.gz"))
    kept = sorted((tmp_path / "digests").rglob("*.pkl"))
    assert len(kept) == len(files)
    gone = list((tmp_path / "scores" / "germany" / "reference").glob("*.gz"))
    for p in gone:
        p.unlink()
    nowcasts.Digests.STALE_AFTER, stale = 0.0, nowcasts.Digests.STALE_AFTER
    try:
        _fresh(ctx).nowcasts("germany")
    finally:
        nowcasts.Digests.STALE_AFTER = stale
    left = sorted((tmp_path / "digests").rglob("*.pkl"))
    assert len(left) == len(files) - len(gone) > 0
