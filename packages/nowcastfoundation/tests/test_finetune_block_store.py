"""Runs that cut the same blocks share one compressed copy of them."""

import json
import weakref

import numpy as np
import pytest

from nowcastfoundation.finetune import blockstore
from nowcastfoundation.finetune import stream as fs


def _blocks(tag):
    return [
        {
            "context": np.zeros((50, 40), dtype=np.float32),
            "n_targets": 1,
            "prediction_length": 1,
            "levels": ("national",),
            "tag": tag,
        }
    ]


def _cutter(cuts, tag):
    def go():
        cuts.append(tag)
        return _blocks(tag)

    return go


def test_runs_with_one_store_cut_the_validation_blocks_once(tmp_path):
    store, a, b = tmp_path / "blocks", tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    key = {"outbreaks": ["x", "y"], "seed": 1}
    cuts = []
    first = fs.validation_blocks(a, key, _cutter(cuts, "a"), store)
    second = fs.validation_blocks(b, key, _cutter(cuts, "b"), store)
    assert cuts == ["a"]
    assert first[0]["tag"] == second[0]["tag"] == "a"
    # Each run's own file, as its evaluators read it, links to the store.
    for run in (a, b):
        path = run / fs.VALIDATION_SET
        assert path.is_symlink()
        assert not path.readlink().is_absolute()
        assert fs.load_blocks(path)[0]["tag"] == "a"
        assert json.loads((run / fs.VALIDATION_SET_KEY).read_text()) == key
    # Other settings cut afresh.
    fs.validation_blocks(b, {**key, "seed": 2}, _cutter(cuts, "c"), store)
    assert cuts == ["a", "c"]
    assert fs.load_blocks(b / fs.VALIDATION_SET)[0]["tag"] == "c"
    assert fs.load_blocks(a / fs.VALIDATION_SET)[0]["tag"] == "a"


def test_a_restart_with_the_store_rewrites_nothing(tmp_path):
    store, run = tmp_path / "blocks", tmp_path / "run"
    run.mkdir()
    key = {"outbreaks": ["x"], "seed": 1}
    fs.validation_blocks(run, key, _cutter([], "a"), store)
    files = [run / fs.VALIDATION_SET, run / fs.VALIDATION_SET_KEY]
    before = [p.lstat().st_mtime_ns for p in files]
    fs.validation_blocks(run, key, _cutter([], "b"), store)
    assert [p.lstat().st_mtime_ns for p in files] == before


def test_runs_with_one_store_share_every_chunk(tmp_path):
    store, a, b = tmp_path / "blocks", tmp_path / "a", tmp_path / "b"
    pairs = [("33400-0001-1", _blocks("a")[0])]
    keys = [{"outbreaks": [name], "seed": 1} for name in ("p", "q", "r")]
    for key in keys:
        assert not fs.chunk_stored(store, key)
        fs.save_chunk(a, key, pairs, ["skipped"], store)
    # Every chunk stays, not only the last two, for the next run.
    for key in keys:
        assert fs.chunk_stored(store, key)
        got = fs.load_chunk(b, key, store)
        assert got is not None
        assert got[0][0][0] == "33400-0001-1"
        np.testing.assert_array_equal(
            got[0][0][1]["context"], pairs[0][1]["context"]
        )
        assert got[1] == ["skipped"]
    assert fs.load_chunk(b, {"outbreaks": ["s"], "seed": 1}, store) is None
    assert not list(a.glob("chunk-blocks-*"))


def test_stored_blocks_are_compressed_and_load_as_saved(tmp_path):
    store = tmp_path / "blocks"
    key = {"outbreaks": ["x"], "seed": 1}
    fs.save_chunk(tmp_path, key, [("x-1", _blocks("a")[0])], [], store)
    (saved,) = store.glob("chunk-*.pkl.gz")
    assert saved.read_bytes()[:2] == b"\x1f\x8b"
    raw = fs.save_blocks(_blocks("a"), tmp_path / "plain.pkl")
    assert raw is None
    assert saved.stat().st_size < (tmp_path / "plain.pkl").stat().st_size


def test_blocks_written_as_they_are_made_load_as_a_list(tmp_path):
    # More than a pickle's batch of list items (1,000), a few alive at once.
    alive, most = 0, 0

    def freed():
        nonlocal alive
        alive -= 1

    def made(n):
        nonlocal alive, most
        for i in range(n):
            (block,) = _blocks(i)
            weakref.finalize(block["context"], freed)
            alive += 1
            most = max(most, alive)
            yield block

    path = tmp_path / "blocks.pkl"
    blockstore.dump_list(made(2500), path)
    assert most <= 3
    got = fs.load_blocks(path)
    assert type(got) is list
    assert [b["tag"] for b in got] == list(range(2500))
    assert all(b["context"].shape == (50, 40) for b in got)
    # Compressed, and the same bytes whatever its name and time.
    assert path.read_bytes()[:2] == blockstore.GZIP_MAGIC
    other = tmp_path / "other.pkl"
    blockstore.dump_list(made(2500), other)
    assert other.read_bytes() == path.read_bytes()


def test_blocks_that_fail_part_way_leave_no_file(tmp_path):
    def made():
        yield from _blocks("a")
        raise RuntimeError("cut failed")

    path = tmp_path / "blocks.pkl"
    with pytest.raises(RuntimeError, match="cut failed"):
        blockstore.dump_list(made(), path)
    assert not path.exists()
    blockstore.dump_list(iter([]), path)
    assert fs.load_blocks(path) == []
