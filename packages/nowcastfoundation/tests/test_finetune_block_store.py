"""Runs that cut the same blocks share one compressed copy of them."""

import json

import numpy as np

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


def test_runs_with_one_store_cut_the_held_out_blocks_once(tmp_path):
    store, a, b = tmp_path / "blocks", tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    key = {"outbreaks": ["x", "y"], "seed": 1}
    cuts = []
    first = fs.held_out_blocks(a, key, _cutter(cuts, "a"), store)
    second = fs.held_out_blocks(b, key, _cutter(cuts, "b"), store)
    assert cuts == ["a"]
    assert first[0]["tag"] == second[0]["tag"] == "a"
    # Each run's own file, as its evaluators read it, links to the store.
    for run in (a, b):
        path = run / fs.HELD_OUT_BLOCKS
        assert path.is_symlink()
        assert not path.readlink().is_absolute()
        assert fs.load_blocks(path)[0]["tag"] == "a"
        assert json.loads((run / fs.HELD_OUT_KEY).read_text()) == key
    # Other settings cut afresh.
    fs.held_out_blocks(b, {**key, "seed": 2}, _cutter(cuts, "c"), store)
    assert cuts == ["a", "c"]
    assert fs.load_blocks(b / fs.HELD_OUT_BLOCKS)[0]["tag"] == "c"
    assert fs.load_blocks(a / fs.HELD_OUT_BLOCKS)[0]["tag"] == "a"


def test_a_restart_with_the_store_rewrites_nothing(tmp_path):
    store, run = tmp_path / "blocks", tmp_path / "run"
    run.mkdir()
    key = {"outbreaks": ["x"], "seed": 1}
    fs.held_out_blocks(run, key, _cutter([], "a"), store)
    files = [run / fs.HELD_OUT_BLOCKS, run / fs.HELD_OUT_KEY]
    before = [p.lstat().st_mtime_ns for p in files]
    fs.held_out_blocks(run, key, _cutter([], "b"), store)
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
    assert fs.load_chunk(tmp_path, key, store)[0][0][1]["tag"] == "a"


def test_plain_pickled_blocks_still_load(tmp_path):
    # Runs cut before the store keep plain held-out files.
    plain = tmp_path / "held-out-blocks.pkl"
    fs.save_blocks(_blocks("a"), plain)
    assert plain.read_bytes()[:2] != b"\x1f\x8b"
    assert fs.load_blocks(plain)[0]["tag"] == "a"


def test_a_broken_stored_key_or_file_cuts_again(tmp_path):
    store = tmp_path / "blocks"
    key = {"outbreaks": ["x"], "seed": 1}
    fs.save_chunk(tmp_path, key, [("x-1", _blocks("a")[0])], [], store)
    (saved,) = store.glob("chunk-*.json")
    saved.write_text("{")
    assert not fs.chunk_stored(store, key)
    assert fs.load_chunk(tmp_path, key, store) is None
    fs.save_chunk(tmp_path, key, [("x-1", _blocks("a")[0])], [], store)
    (blocks,) = store.glob("chunk-*.pkl.gz")
    blocks.write_bytes(blocks.read_bytes()[:20])
    assert fs.load_chunk(tmp_path, key, store) is None
