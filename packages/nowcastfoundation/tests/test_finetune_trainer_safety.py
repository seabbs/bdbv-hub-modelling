"""The trainer's segment end, chunk claims and skipped steps."""

import gzip
import json
import os
import subprocess
from concurrent.futures import Future

from nowcastfoundation.finetune import blockstore
from nowcastfoundation.finetune import stream as fs

KEY = {"outbreaks": ["x", "y"], "seed": 1}


def _dead_pid() -> int:
    """Return the pid of a process that has exited."""
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def test_one_run_claims_a_chunk_and_another_cannot(tmp_path):
    assert blockstore.claim(tmp_path, "chunk", KEY)
    lock = blockstore.lock_path(tmp_path, "chunk", KEY)
    # Another live process holds it.
    lock.write_text(f"{os.uname().nodename} {os.getppid()}")
    assert not blockstore.claim(tmp_path, "chunk", KEY)


def test_a_claim_of_a_dead_run_is_taken_over(tmp_path):
    lock = blockstore.lock_path(tmp_path, "chunk", KEY)
    tmp_path.mkdir(exist_ok=True)
    lock.write_text(f"{os.uname().nodename} {_dead_pid()}")
    assert blockstore.claim(tmp_path, "chunk", KEY)
    assert lock.read_text() == f"{os.uname().nodename} {os.getpid()}"


def test_putting_a_chunk_ends_its_claim(tmp_path):
    assert blockstore.claim(tmp_path, "chunk", KEY)
    blockstore.put(tmp_path, "chunk", KEY, ([], []))
    assert not blockstore.lock_path(tmp_path, "chunk", KEY).exists()


def test_a_corrupt_stored_chunk_reads_as_missing(tmp_path):
    path = blockstore.put(tmp_path, "chunk", KEY, ([1], []))
    path.write_bytes(gzip.compress(b"not a pickle")[:-6])
    assert blockstore.get(tmp_path, "chunk", KEY) is None


def test_temporary_files_of_dead_runs_are_swept(tmp_path):
    dead = tmp_path / f"chunk-a.pkl.gz.{_dead_pid()}.tmp"
    live = tmp_path / f"chunk-b.pkl.gz.{os.getpid()}.tmp"
    dead.write_bytes(b"x")
    live.write_bytes(b"x")
    blockstore.sweep(tmp_path)
    assert not dead.exists()
    assert live.exists()


def test_each_simulation_is_cut_as_its_own_task(tmp_path, monkeypatch):
    calls = []

    def part(_sim_dir, ids, _seed, _k):
        calls.append(ids)
        return [(i, {"id": i}) for i in ids], []

    monkeypatch.setattr(fs, "_cut_part", part)
    ids = [f"33301-{i:04d}" for i in range(7)]
    futures = fs.submit_cut(None, tmp_path, ids, 1, 48)
    assert calls == [[i] for i in ids]
    pairs, _ = fs._join(futures)
    assert [p[0] for p in pairs] == ids


def test_settings_are_written_whole(tmp_path):
    path = tmp_path / "settings.json"
    fs.write_whole(path, json.dumps({"a": 1}))
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_a_finished_ahead_cut_is_saved_at_the_segment_end():
    done: Future = Future()
    done.set_result(([("a", {"x": 1})], ["e"]))
    saved = []
    left = fs.save_ahead(
        {("a",): [done]}, set(), lambda ids, *_: saved.append(ids)
    )
    assert saved == [("a",)]
    assert left == {("a",)}


def test_skipped_steps_are_counted_with_their_blocks():
    history = [{"step": 10, "loss": 0.1}]
    assert fs.record_skipped(history, 11, 50.3, ["s1:leaf"]) == 1
    assert fs.record_skipped(history, 12, 82.0, ["s2:national"]) == 2
    assert history[-1] == {
        "step": 12,
        "skipped": 82.0,
        "skipped_blocks": ["s2:national"],
    }
    assert fs.skipped_steps(history) == 2


def test_the_settings_hash_the_outbreaks_and_true_rules():
    text = fs.Path(fs.__file__).read_text()
    assert "linear to zero over {args.outbreaks} outbreaks" in text
    assert "finest level" not in text
    assert "2 sources" not in text
