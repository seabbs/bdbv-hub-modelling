"""Finished simulation rounds move to a new ROOT and are not made again."""

import gzip
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from test_workflow_dryrun import dry

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "workflow" / "scripts" / "copy_sims.py"
OLD = 1_000_000
"""The time of the first files of a finished round."""


@pytest.fixture
def sims():
    spec = importlib.util.spec_from_file_location("copy_sims", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _put(path, text, stage):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode()
    path.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    os.utime(path, (OLD + 10 * stage, OLD + 10 * stage))


def _round(root, r, batches=40, recorded=True):
    """A round of `batches` whole batches, with its QC and markers."""
    d = root / "rounds" / f"r{r}"
    first = 30000 + 100 * r
    for s in range(first, first + batches):
        _put(d / f"sims/latent-{s}.csv.gz", f"outbreak,x\n{s}-0001,1\n", 0)
        _put(d / f"sims/counts-{s}.csv.gz", f"outbreak,x\n{s}-0001-1,1\n", 0)
        _put(d / f"sims/settings-{s}.csv", f"outbreak,x\n{s}-0001,1\n", 0)
        _put(d / f"sims/logs/{s}.log", "wall_s 1\n", 0)
        if recorded:
            _put(d / f"records/record-{s}.csv", f"{r},{s},block\n", 1)
    if recorded:
        for k, name in enumerate(
            ("manifest.csv", "qc/summary.txt", "seeds.txt", "READY")
        ):
            _put(d / name, "x\n", 2 + min(k, 2))
    return d


@pytest.fixture
def roots(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    return old, new


def _files(root):
    """Every file under `root`, its content and time."""
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize("recorded", [True, False])
def test_no_simulation_is_planned_after_a_copy(sims, roots, recorded):
    # With or without its manifest and QC, which a training run never makes.
    old, new = roots
    _round(old, 4, recorded=recorded)
    before = dry(new, "simulate", config={"rounds": [4]})
    assert before["simulate_batch"] == 40
    assert sims.main([str(old), str(new)]) == 0
    jobs = dry(new, "simulate", config={"rounds": [4]})
    assert not [j for j in jobs if j.startswith("simulate_")]
    assert ("batch_record" in jobs) is not recorded
    assert ("round_ready" in jobs) is not recorded


def test_the_old_root_is_only_read_and_a_second_copy_changes_nothing(
    sims, roots
):
    old, new = roots
    _round(old, 4)
    had = _files(old)
    assert sims.main([str(old), str(new)]) == 0
    got = _files(new)
    assert got == had
    assert sims.main([str(old), str(new)]) == 0
    assert _files(new) == got
    assert _files(old) == had


def test_batches_are_linked_and_what_is_rewritten_is_copied(sims, roots):
    old, new = roots
    _round(old, 4)
    sims.main([str(old), str(new)])

    def shared(name):
        a, b = (r / "rounds/r4" / name for r in roots)
        return a.samefile(b)

    for name in ("counts-30400.csv.gz", "settings-30400.csv"):
        assert shared(f"sims/{name}")
    assert shared("sims/latent-30400.csv.gz")
    for name in ("sims/logs/30400.log", "manifest.csv", "READY"):
        assert not shared(name)


def test_across_filesystems_batches_are_copied_with_their_times(
    sims, roots, monkeypatch
):
    old, new = roots
    _round(old, 4)

    def refuse(*_a, **_k):
        raise OSError(18, "Invalid cross-device link")

    monkeypatch.setattr(sims.os, "link", refuse)
    assert sims.main([str(old), str(new)]) == 0
    assert _files(new / "rounds") == _files(old / "rounds")
    name = "rounds/r4/sims/counts-30400.csv.gz"
    assert not (old / name).samefile(new / name)
    # And a copy made that way is not made again.
    got = _files(new)
    assert sims.main([str(old), str(new)]) == 0
    assert _files(new) == got


def test_the_test_round_is_never_copied(sims, roots, capsys):
    old, new = roots
    _round(old, 4)
    _round(old, 74)
    assert sims.main([str(old), str(new)]) == 0
    assert (new / "rounds/r4/READY").exists()
    assert not (new / "rounds/r74").exists()
    shutil.rmtree(new / "rounds")
    assert sims.main([str(old), str(new), "--rounds", "4 74"]) == 1
    assert "held out" in capsys.readouterr().err
    assert not (new / "rounds").exists()


def test_a_test_round_under_another_name_is_not_copied(sims, roots):
    old, new = roots
    _round(old, 74)
    (old / "rounds/r74").rename(old / "rounds/r75")
    assert sims.main([str(old), str(new)]) == 1
    assert not list(new.rglob("*-374*"))


def test_nothing_is_copied_where_the_config_names_no_test_round(
    sims, roots, monkeypatch, tmp_path
):
    old, new = roots
    _round(old, 4)
    config = tmp_path / "config.yaml"
    config.write_text("simulate:\n  seed_base: 30000\n  batches: 40\n")
    monkeypatch.setattr(sims, "CONFIG", config)
    with pytest.raises(SystemExit, match="test_round"):
        sims.main([str(old), str(new)])
    assert not (new / "rounds").exists()


@pytest.mark.parametrize("fault", ["missing", "cut"])
def test_a_round_not_finished_in_the_old_root_is_left(
    sims, roots, capsys, fault
):
    old, new = roots
    _round(old, 4)
    _round(old, 5)
    counts = old / "rounds/r5/sims/counts-30507.csv.gz"
    if fault == "missing":
        counts.unlink()
    else:
        counts.write_bytes(counts.read_bytes()[:-9])
    assert sims.main([str(old), str(new)]) == 0
    assert "30507" in capsys.readouterr().err
    assert not (new / "rounds/r5").exists()
    assert (new / "rounds/r4/READY").exists()
    # Asked for by name, it is an error.
    assert sims.main([str(old), str(new), "--rounds", "5"]) == 1
    assert sims.main([str(old), str(new), "--rounds", "6"]) == 1


def test_a_copy_stopped_part_way_is_not_taken_as_finished(
    sims, roots, monkeypatch
):
    old, new = roots
    _round(old, 4)
    place, placed = sims.place, []

    def stop(src, dst, link):
        if len(placed) == 31:
            raise KeyboardInterrupt
        placed.append(dst)
        place(src, dst, link)

    with monkeypatch.context() as m:
        m.setattr(sims, "place", stop)
        with pytest.raises(KeyboardInterrupt):
            sims.main([str(old), str(new)])
    assert not (new / "rounds/r4/READY").exists()
    # The batch it stopped in has no settings, so it is simulated.
    whole = len(list((new / "rounds/r4/sims").glob("settings-*")))
    assert 0 < whole < 40
    jobs = dry(new, "simulate", config={"rounds": [4]})
    assert jobs["simulate_batch"] == 40 - whole
    # The next copy finishes it.
    assert sims.main([str(old), str(new)]) == 0
    assert _files(new / "rounds") == _files(old / "rounds")


def test_a_batch_the_new_root_made_is_kept(sims, roots):
    # Its own batch stays, so the old round's manifest is not this one's.
    old, new = roots
    _round(old, 4)
    own = new / "rounds/r4/sims"
    _put(own / "latent-30400.csv.gz", "outbreak,x\n30400-0002,1\n", 9)
    _put(own / "counts-30400.csv.gz", "outbreak,x\n30400-0002-1,1\n", 9)
    _put(own / "settings-30400.csv", "outbreak,x\n30400-0002,1\n", 9)
    had = _files(own)
    assert sims.main([str(old), str(new)]) == 0
    got = _files(own)
    assert {k: got[k] for k in had} == had
    assert len(list(own.glob("settings-*"))) == 40
    for name in ("READY", "manifest.csv", "records"):
        assert not (new / "rounds/r4" / name).exists()


def test_the_two_roots_differ_and_the_old_one_exists(sims, roots):
    old, new = roots
    _round(old, 4)
    assert sims.main([str(old), str(old)]) == 1
    assert sims.main([str(old), f"{old}/../old"]) == 1
    assert sims.main([str(new / "none"), str(new)]) == 1


def test_the_copy_runs_where_the_run_lives(sims, monkeypatch):
    calls = []
    monkeypatch.setattr(
        sims.subprocess,
        "run",
        lambda cmd, **_k: (
            calls.append(cmd) or subprocess.CompletedProcess(cmd, 0)
        ),
    )
    monkeypatch.setattr(
        sims.localconfig, "read", lambda: {"CLUSTER": "box:repo"}
    )
    args = ["/a b/old", "/new", "--rounds", "70 71", "--where-run-lives"]
    assert sims.main(args) == 0
    [cmd] = calls
    assert cmd[:2] == ["ssh", "box"]
    assert "workflow/scripts/copy_sims.py" in cmd[2]
    assert "--where-run-lives" not in cmd[2]
    # The held-out round is refused before any ssh.
    assert sims.main([*args[:3], "74", "--where-run-lives"]) == 1
    assert len(calls) == 1


@pytest.mark.skipif(not shutil.which("task"), reason="needs task")
def test_the_task_takes_both_roots():
    def plan(*args):
        return subprocess.run(
            ["task", "--dry", "workflow:copy-sims", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    got = plan("FROM=/old", "ROOT=/new")
    assert got.returncode == 0, got.stderr
    shown = got.stdout + got.stderr
    assert 'copy_sims.py "/old" "/new" --rounds ""' in shown
    local = plan("FROM=/old", "ROOT=/new", "LOCAL=1")
    assert "CLUSTER= python3" in local.stdout + local.stderr
    assert plan("ROOT=/new").returncode != 0
    assert plan("FROM=/old").returncode != 0
