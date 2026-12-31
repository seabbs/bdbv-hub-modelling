"""The dashboard's memory, rebuilds and snapshot stay bounded.

A served dashboard rebuilds every few minutes for days: its caches hold
each file once, however often it changes, a rebuild with unchanged
inputs reads no forecast file again, a request never waits on a rebuild,
and a snapshot keeps each location's nowcasts out of its page.
"""

import csv
import dataclasses
import gc
import gzip
import json
import os
import pickle
import sys
import threading
import time
import tracemalloc
import urllib.request
from datetime import date, timedelta
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))

import dashboard
from flowlib.dashboard import (
    bias,
    level_loss_lora,
    nowcasts,
    page,
    partial,
    runs,
    sims,
    training,
)
from test_workflow_dashboard_page import LINE, _machine
from test_workflow_dashboard_sims import LAYERS, root  # noqa: F401


def _touch_later(path, data):
    """Write `data` to `path` with a newer time than it had."""
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_bytes(data)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def _shard_bytes(i):
    entries = {0: {"n": 1, "loss": np.ones(3), "nowcast": np.ones(3)}}
    return pickle.dumps({"shard": i, "shards": 2, "entries": entries})


def _safetensors_bytes():
    head = json.dumps({"__metadata__": {}}).encode()
    return len(head).to_bytes(8, "little") + head


def test_a_rewritten_shard_is_cached_once(tmp_path):
    path = tmp_path / "0.pkl"
    for i in range(5):
        _touch_later(path, _shard_bytes(i))
        assert partial._shard(path)["shard"] == i
    assert sum(k[0] == str(path) for k in _keys(partial._PICKLES)) == 1


def test_a_rewritten_adapter_s_bias_is_cached_once(tmp_path):
    path = tmp_path / "adapter_model.safetensors"
    for _ in range(5):
        _touch_later(path, _safetensors_bytes())
        bias.read_bias(path)
    assert sum(k[0] == str(path) for k in _keys(bias._SEEN)) == 1


def test_a_rewritten_adapter_s_modules_are_cached_once(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text('{"lora_alpha": 2, "r": 1}')
    for _ in range(5):
        _touch_later(ckpt / "adapter_model.safetensors", _safetensors_bytes())
        level_loss_lora.modules(ckpt)
    assert sum(k[0] == str(ckpt) for k in _keys(level_loss_lora._SEEN)) == 1


def test_two_rewritten_files_compared_are_cached_once(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for i in range(5):
        _touch_later(a, b"x%d" % i)
        _touch_later(b, b"x%d" % i)
        assert partial._same(a, b)
    assert sum(k[:2] == (str(a), str(b)) for k in _keys(partial._SAME)) == 1


def _keys(cache):
    """Return a cache's keys, each a tuple."""
    return [k if isinstance(k, tuple) else (k,) for k in cache]


def _fresh(ctx):
    """Return a context as a refresh builds it: no logs or nowcasts kept."""
    return lambda: dataclasses.replace(ctx, logs={}, stores={})


def test_rebuilds_with_unchanged_inputs_read_no_forecast_file_again(
    tmp_path, monkeypatch
):
    ctx = _machine(tmp_path)
    ctx.once = False
    pages = dashboard.Pages(ctx, _fresh(ctx))
    pages.refresh()
    read = []
    real = nowcasts.read_rows
    monkeypatch.setattr(
        nowcasts,
        "read_rows",
        lambda *a, **k: read.append(1) or real(*a, **k),
    )
    for _ in range(3):
        pages.refresh()
    assert read == []


def test_a_new_log_line_is_read_without_reading_the_log_again(tmp_path):
    ctx = _machine(tmp_path)
    ctx.once = False
    pages = dashboard.Pages(ctx, _fresh(ctx))
    pages.refresh()
    run = pages.ctx.runs[0]
    log = pages.ctx._runlog(run)._each()[0]
    read = log.offset
    path = tmp_path / "run" / "train" / "n250.log"
    with path.open("a") as f:
        f.write(LINE.format(m=59, s=999, l=0.1, h=0.4) + "\n")
    pages.refresh()
    # The same log, read on from where it was.
    assert pages.ctx._runlog(run)._each()[0] is log
    assert log.offset == path.stat().st_size > read


def test_memory_stays_bounded_over_repeated_rebuilds(tmp_path):
    ctx = _machine(tmp_path)
    ctx.once = False
    pages = dashboard.Pages(ctx, _fresh(ctx))
    tracemalloc.start()
    try:
        # Traced from the first build: the page kept is in the baseline.
        for _ in range(3):
            pages.refresh()
        gc.collect()
        start = tracemalloc.get_traced_memory()[0]
        for _ in range(20):
            pages.refresh()
        gc.collect()
        grown = tracemalloc.get_traced_memory()[0] - start
    finally:
        tracemalloc.stop()
    assert grown < 256 * 1024


def test_a_build_is_gzipped_and_hashed_once_not_per_request():
    built = dashboard.Built.of("x" * 5000, {"a": "<p>a</p>"}, {})
    assert gzip.decompress(built.zipped) == built.html
    assert built.hashes == {"a": dashboard._digest("<p>a</p>")}


def _get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def test_a_request_during_a_rebuild_gets_the_previous_page(
    tmp_path, monkeypatch
):
    ctx = _machine(tmp_path)
    ctx.once = False
    pages = dashboard.Pages(ctx)
    pages.refresh()
    before = pages.html
    started, release = threading.Event(), threading.Event()
    real = page.render

    def slow(c):
        started.set()
        release.wait(30)
        return real(c)

    monkeypatch.setattr(page, "render", slow)
    builder = threading.Thread(target=pages.refresh, daemon=True)
    builder.start()
    assert started.wait(10)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), dashboard.handler(ctx, pages))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        t = time.monotonic()
        assert _get(url + "/", 5).encode() == before
        sections = json.loads(_get(url + "/sections.json", 5))
        assert time.monotonic() - t < 5
        assert set(sections) == set(pages.parts)
    finally:
        release.set()
        builder.join(30)
        srv.shutdown()


def _dense(tmp_path, locations=60, dates=40, steps=20000):
    """Return a fixture machine with many locations, dates and steps."""
    ctx = _machine(tmp_path)
    folder = tmp_path / "scores" / "germany" / "slots-aaaaaa"
    locs = ["DE"] + [f"DE-{i:02d}" for i in range(locations - 1)]
    first = date(2022, 1, 1)
    for d in range(dates):
        origin = first + timedelta(days=d)
        with gzip.open(folder / f"{origin}.csv.gz", "wt") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "model",
                    "location",
                    "target_end_date",
                    "quantile",
                    "value",
                    "truth",
                    "truth_vintage",
                ]
            )
            for loc in locs:
                for back in range(7):
                    day = origin - timedelta(days=back)
                    for i, q in enumerate(nowcasts.SEVEN):
                        w.writerow(
                            [
                                "foundation",
                                loc,
                                day,
                                q,
                                8 + i,
                                10,
                                "2022-03-01",
                            ]
                        )
    (tmp_path / "run" / "train" / "n250.log").write_text(
        "\n".join(
            LINE.format(m=i % 60, s=i, l=0.5, h=0.45) for i in range(steps)
        )
        + "\n"
    )
    return ctx


SNAPSHOT_PAGE_BUDGET = 1024 * 1024
"""Bytes a snapshot's page may take for the dense fixture machine."""


def test_a_snapshot_s_page_keeps_within_its_budget(root, tmp_path):  # noqa: F811
    ctx = _dense(tmp_path)
    out = tmp_path / "snapshot"
    dashboard.write_snapshot(ctx, sims.Index(root, tmp_path / "c", LAYERS), out)
    assert (out / "index.html").stat().st_size < SNAPSHOT_PAGE_BUDGET


def test_a_snapshot_writes_each_location_s_nowcasts_beside_its_page(
    root,  # noqa: F811
    tmp_path,
):
    ctx = _dense(tmp_path, locations=3, dates=2, steps=10)
    out = tmp_path / "snapshot"
    dashboard.write_snapshot(ctx, sims.Index(root, tmp_path / "c", LAYERS), out)
    built = ctx.nowcasts("germany")
    for loc in built["locs"]:
        whole = json.loads(page._json(nowcasts.location(built, loc)))
        at = out / "data" / "germany" / loc
        got = json.loads(at.with_name(f"{loc}.json").read_text())
        assert got["truth"] == whole["truth"]
        for model in built["sets"]:
            own = json.loads((at / f"{model}.json").read_text())
            assert own["series"] == {model: whole["series"][model]}
    gdata = (out / "index.html").read_text().split("id=gdata>", 1)[1]
    assert '"preload":{}' in gdata.split("</script>", 1)[0]


def test_a_page_written_once_still_carries_its_nowcasts(tmp_path):
    ctx = _dense(tmp_path, locations=3, dates=2, steps=10)
    out = tmp_path / "page.html"
    dashboard.write_once(ctx, out)
    gdata = out.read_text().split("id=gdata>", 1)[1].split("</script>", 1)[0]
    assert json.loads(gdata)["datasets"][0]["preload"]


def test_a_dense_training_loss_is_thinned_for_the_page():
    rows = [{"step": s, "loss": 0.5} for s in range(50_000)]
    run = runs.make_run("r", None)
    got = training.loss_run(run, rows, [], float, None, "#000")
    assert len(got["train"]) <= training.MAX_TRAIN_POINTS
    assert got["train"][0][0] == 0
    assert got["train"][-1][0] == 49_999


def test_a_sparse_training_loss_is_kept_whole():
    rows = [{"step": s, "loss": 0.5} for s in range(100)]
    run = runs.make_run("r", None)
    got = training.loss_run(run, rows, [], float, None, "#000")
    assert [p[0] for p in got["train"]] == list(range(100))


def test_an_unchanged_simulations_index_is_not_rebuilt(
    root,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    index = sims.Index(root, tmp_path / "cache", LAYERS)
    index.refresh()
    built = []
    real = sims.Index.build
    monkeypatch.setattr(
        sims.Index,
        "build",
        lambda self, *a, **k: built.append(1) or real(self, *a, **k),
    )
    index.refresh()
    assert built == []
