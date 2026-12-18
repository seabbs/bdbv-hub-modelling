"""Manifest rows of a round's simulated batches."""

import gzip
import hashlib
import re

import pytest
from flowlib import manifest


def _batch(tmp_path, seed=30421):
    sims = tmp_path / "sims"
    (sims / "logs").mkdir(parents=True)
    with gzip.open(sims / f"counts-{seed}.csv.gz", "wt") as f:
        f.write("x\n1\n")
    (sims / f"settings-{seed}.csv").write_text("outbreak\n30421-0001\n")
    (sims / "logs" / f"{seed}.log").write_text(
        "noise\npeak_rss_kb 123\nwall_s 4.5\npeak_rss_kb 456\nwall_s 7.25\n"
    )
    return sims


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_header_matches_the_driver():
    assert manifest.HEADER == (
        "round,seed,kind,grid,grid_commit,draws,batch,counts_sha256,"
        "settings_sha256,failures_sha256,peak_rss_kb,wall_s,host,finished"
    )


def test_a_row_records_hashes_memory_and_time(tmp_path):
    sims = _batch(tmp_path)
    row = manifest.row(
        sims,
        round_=4,
        seed=30421,
        kind="train",
        grid="r4",
        commit="abc",
        draws=10,
        batch=25,
        host="h",
        finished="2026-11-16T17:00:00Z",
    )
    fields = row.split(",")
    assert fields[:7] == ["4", "30421", "train", "r4", "abc", "10", "25"]
    assert fields[7] == _sha(sims / "counts-30421.csv.gz")
    assert fields[8] == _sha(sims / "settings-30421.csv")
    # No failures file: an empty field, as the driver writes.
    assert fields[9] == ""
    # The last attempt's memory and time.
    assert fields[10:12] == ["456", "7.25"]
    assert fields[12:] == ["h", "2026-11-16T17:00:00Z"]


def test_an_existing_row_is_kept(tmp_path):
    old = tmp_path / "manifest.csv"
    old.write_text(
        manifest.HEADER + "\n4,30421,train,r4,old,10,25,a,b,,1,2,x,t\n"
    )
    assert manifest.existing(old, 4, 30421) == (
        "4,30421,train,r4,old,10,25,a,b,,1,2,x,t"
    )
    assert manifest.existing(old, 4, 30422) is None
    assert manifest.existing(tmp_path / "none.csv", 4, 30421) is None


def test_rows_are_joined_in_seed_order_under_the_header(tmp_path):
    a = tmp_path / "30422.csv"
    b = tmp_path / "30421.csv"
    a.write_text("4,30422,train\n")
    b.write_text("4,30421,train\n")
    out = tmp_path / "manifest.csv"
    manifest.join([a, b], out)
    assert out.read_text() == (
        manifest.HEADER + "\n4,30421,train\n4,30422,train\n"
    )


def _row(sims):
    return manifest.row(
        sims,
        round_=4,
        seed=30421,
        kind="train",
        grid="r4",
        commit="abc",
        draws=10,
        batch=25,
        host="h",
        finished="t",
    )


def test_a_batch_without_counts_or_settings_has_no_row(tmp_path):
    for name in ("counts-30421.csv.gz", "settings-30421.csv"):
        sims = _batch(tmp_path / name)
        (sims / name).unlink()
        with pytest.raises(FileNotFoundError, match=re.escape(name)):
            _row(sims)


def test_a_batch_without_its_log_has_no_row(tmp_path):
    sims = _batch(tmp_path)
    (sims / "logs" / "30421.log").unlink()
    with pytest.raises(FileNotFoundError, match=re.escape("30421.log")):
        _row(sims)


def test_a_manifest_lists_the_batches_it_holds(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text(
        manifest.HEADER + "\n"
        "10,31002,block,r5,c,1,21,a,b,,1,2.0,host,t\n"
        "10,31000,block,r5,c,1,21,a,b,,1,2.0,host,t\n"
    )
    assert manifest.seeds(path) == {31000, 31002}
    assert manifest.seeds(tmp_path / "none.csv") == set()


FIELDS = {"grid": "g1", "draws": 1, "batch": 20, "host": "h"}


def test_a_record_keeps_the_manifest_s_row(tmp_path):
    sims = _batch(tmp_path)
    old = tmp_path / "manifest.csv"
    old.write_text(f"{manifest.HEADER}\n9,30421,kept\n")
    out = tmp_path / "record.csv"
    manifest.record(out, old, sims, round_=9, seed=30421, mine=False, **FIELDS)
    assert out.read_text() == "9,30421,kept\n"


def test_a_record_of_a_batch_made_here_is_a_new_row(tmp_path):
    sims = _batch(tmp_path)
    out = tmp_path / "record.csv"
    manifest.record(
        out,
        tmp_path / "none.csv",
        sims,
        round_=9,
        seed=30421,
        mine=True,
        **FIELDS,
    )
    fields = out.read_text().strip().split(",")
    assert fields[:4] == ["9", "30421", "block", "g1"]
    assert re.fullmatch(r"[0-9a-f]{40}", fields[4])
    assert fields[-2] == "h"


def test_a_batch_from_elsewhere_needs_its_row(tmp_path):
    sims = _batch(tmp_path)
    with pytest.raises(ValueError, match="without its manifest row"):
        manifest.record(
            tmp_path / "r.csv",
            tmp_path / "none.csv",
            sims,
            round_=9,
            seed=30421,
            mine=False,
            **FIELDS,
        )


def test_ready_writes_the_seeds_then_the_time(tmp_path):
    manifest.mark_ready([3, 1], tmp_path / "seeds.txt", tmp_path / "READY")
    assert (tmp_path / "seeds.txt").read_text() == "3\n1\n"
    assert re.fullmatch(
        r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\n", (tmp_path / "READY").read_text()
    )


def _no_git(*_args, **_kwargs):
    raise FileNotFoundError("[Errno 2] No such file or directory: 'git'")


def test_a_record_on_a_node_without_git_takes_the_passed_commit(
    tmp_path, monkeypatch
):
    # The controller as a Slurm job runs the record rule on a node with no
    # git; the submit passed the commit it read (flowlib.codestate).
    from flowlib import codestate

    monkeypatch.setenv(codestate.COMMIT, "f" * 40)
    monkeypatch.setenv(codestate.CHECKOUT, str(codestate.ROOT.resolve()))
    monkeypatch.setattr(manifest.subprocess, "run", _no_git)
    sims = _batch(tmp_path)
    out = tmp_path / "record.csv"
    manifest.record(
        out, tmp_path / "none.csv", sims, round_=9, seed=30421, mine=True,
        **FIELDS,
    )  # fmt: skip
    assert out.read_text().split(",")[4] == "f" * 40


def test_a_commit_passed_for_another_checkout_is_not_taken(monkeypatch):
    from flowlib import codestate

    monkeypatch.setenv(codestate.COMMIT, "f" * 40)
    monkeypatch.setenv(codestate.CHECKOUT, "/elsewhere")
    assert re.fullmatch(r"[0-9a-f]{40}", manifest.commit())
    assert manifest.commit() != "f" * 40
