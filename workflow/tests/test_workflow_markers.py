"""Incomplete markers on files that exist, checked before each tick."""

import base64
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))

import coordinate
import tick
from flowlib import markers

ROOT = Path(__file__).parents[2]


def _mark(folder: Path, path: str) -> None:
    b64 = base64.urlsafe_b64encode(path.encode()).decode()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / b64).write_text('{"external_jobid": null}')


def _batch(sims: Path, seed: int, sims_in: int = 2, whole: bool = True):
    sims.mkdir(parents=True, exist_ok=True)
    ids = [f"{seed}-{i:04d}" for i in range(1, sims_in + 1)]
    (sims / f"settings-{seed}.csv").write_text(
        "outbreak,gt_family\n" + "".join(f"{i},gamma\n" for i in ids)
    )
    rows = "outbreak,count\n" + "".join(f"{i}-1,3\n" for i in ids)
    data = gzip.compress(rows.encode())
    if not whole:
        data = data[: len(data) // 2]
    (sims / f"counts-{seed}.csv.gz").write_bytes(data)
    latent = gzip.compress(b"day,outbreak\n" + f"0,{ids[0]}\n".encode())
    (sims / f"latent-{seed}.csv.gz").write_bytes(latent)
    return [
        sims / f"{k}-{seed}.csv{z}"
        for k, z in (("counts", ".gz"), ("settings", ""), ("latent", ".gz"))
    ]


def _checkpoint(train: Path, n: int, state: bool = True):
    where = train / f"n{n}"
    (where / "finetuned-ckpt").mkdir(parents=True)
    (where / "settings.json").write_text(json.dumps({"hash": "abc"}))
    (where / "finetuned-ckpt" / "adapter_model.safetensors").write_text("w")
    if state:
        (where / "state").mkdir()
        (where / "state" / "state.json").write_text(json.dumps({"done": n}))
    return [
        where / "settings.json",
        where / "finetuned-ckpt" / "adapter_model.safetensors",
    ]


def test_markers_on_missing_files_are_left_to_snakemake(tmp_path):
    inc = tmp_path / "incomplete"
    _mark(inc, str(tmp_path / "gone.csv"))
    assert markers.stale(inc, tmp_path) == []


def test_a_whole_batch_and_a_saved_checkpoint_are_cleaned(tmp_path):
    files = _batch(tmp_path / "rounds" / "r33" / "sims", 33317)
    files += _checkpoint(tmp_path / "runs" / "main" / "train", 200)
    clean, bad = markers.triage([str(f) for f in files])
    assert sorted(clean) == sorted(str(f) for f in files)
    assert bad == []


def test_a_truncated_batch_is_not_cleaned(tmp_path):
    files = _batch(tmp_path / "sims", 33318, whole=False)
    clean, bad = markers.triage([str(files[1])])
    assert clean == []
    assert len(bad) == 1
    assert "33318" in bad[0]


def test_a_batch_whose_counts_name_a_sim_not_in_its_settings_is_bad(
    tmp_path,
):
    files = _batch(tmp_path / "sims", 33319)
    files[1].write_text("outbreak,gt_family\n33319-0001,gamma\n")
    clean, bad = markers.triage([str(files[0])])
    assert clean == []
    assert "33319" in bad[0]


def test_a_checkpoint_without_its_state_is_not_cleaned(tmp_path):
    files = _checkpoint(tmp_path / "train", 400, state=False)
    clean, bad = markers.triage([str(files[0])])
    assert clean == []
    assert "n400" in bad[0]


def test_a_file_of_any_other_rule_is_not_cleaned(tmp_path):
    other = tmp_path / "scores" / "a.csv"
    other.parent.mkdir()
    other.write_text("x")
    clean, bad = markers.triage([str(other)])
    assert clean == []
    assert str(other) in bad[0]


@pytest.fixture
def ticked(tmp_path, monkeypatch):
    calls = []
    cleaned = []
    mailbox = tmp_path / "mailbox"
    monkeypatch.setattr(tick, "ROOT", tmp_path)
    monkeypatch.setattr(
        tick, "watch", lambda _cmd, step, _cfg: calls.append(step) or 0
    )
    monkeypatch.setattr(
        tick, "cleanup", lambda _cfg, files: cleaned.extend(files) or 0
    )
    monkeypatch.setattr(
        tick.localconfig,
        "read",
        lambda: {
            "SCHEDULE_TARGETS": "simulate finetune",
            "MIN_FREE_GB": "0",
            "MIN_DISK_GB": "0",
            "ROOT": str(tmp_path),
            "NOTIFY": "1",
            "MAILBOX": str(mailbox),
        },
    )
    return calls, cleaned, mailbox, tmp_path / ".snakemake" / "incomplete"


def test_a_tick_cleans_whole_files_then_runs(ticked, tmp_path):
    calls, cleaned, mailbox, inc = ticked
    files = _batch(tmp_path / "rounds" / "r33" / "sims", 33317)
    for f in files:
        _mark(inc, str(f))
    assert tick.main() == 0
    assert sorted(cleaned) == sorted(str(f) for f in files)
    assert calls == ["simulate finetune"]
    assert not mailbox.exists()


def test_a_tick_with_a_bad_marked_file_stops_and_notifies(ticked, tmp_path):
    calls, cleaned, mailbox, inc = ticked
    files = _checkpoint(tmp_path / "runs" / "main" / "train", 800, False)
    _mark(inc, str(files[0]))
    assert tick.main() == tick.HALT
    assert calls == []
    assert cleaned == []
    assert "n800" in mailbox.read_text()


def test_a_dry_run_changes_no_marker(ticked, tmp_path, monkeypatch):
    _, cleaned, _, inc = ticked
    files = _batch(tmp_path / "rounds" / "r33" / "sims", 33317)
    _mark(inc, str(files[0]))
    ran = []
    monkeypatch.setattr(
        tick.subprocess,
        "run",
        lambda *a, **_k: (
            ran.append(a) or type("P", (), {"returncode": 0, "stdout": ""})
        ),
    )
    assert tick.main(["--dry-run"]) == 0
    assert cleaned == []
    assert len(list(inc.iterdir())) == 1


def test_the_cleanup_asks_snakemake_for_just_those_files():
    cmd = tick.cleanup_command({"ROOT": "/r"}, ["/r/a.csv", "/r/b.csv"])
    i = cmd.index("--cleanup-metadata")
    assert cmd[i + 1 :] == ["/r/a.csv", "/r/b.csv"]
    assert "snakemake" in cmd


def test_the_coordinator_stops_on_a_tick_that_needs_a_hand(tmp_path):
    stop = tmp_path / "coordinator.stop"
    calls = []

    def halted():
        calls.append(1)
        return tick.HALT

    rc = coordinate.run(
        halted,
        stop,
        pause=5,
        backoff=60,
        sleep=lambda _: None,
        halt=(tick.HALT,),
    )
    assert rc == tick.HALT
    assert calls == [1]


@pytest.fixture
def switching(monkeypatch, tmp_path):
    import update_run

    said = []
    monkeypatch.setattr(update_run, "ROOT", tmp_path)
    monkeypatch.setattr(update_run, "pids", lambda *_a, **_k: [])
    monkeypatch.setattr(update_run, "coordinators", lambda: [])
    monkeypatch.setattr(update_run.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        update_run, "say", lambda text, _notes=None: said.append(text)
    )
    (tmp_path / "output").mkdir()
    return update_run, said


def test_update_run_gives_up_once_nothing_could_record_a_checkpoint(
    switching, tmp_path, monkeypatch
):
    update_run, said = switching
    checks = []

    def unrecorded(_inc, _root):
        checks.append(1)
        return [f"{tmp_path}/runs/main/train/n800/settings.json"]

    monkeypatch.setattr(update_run.updaterun, "unrecorded", unrecorded)
    args = type("A", (), {"interrupt_side_jobs": False})()
    rc = update_run.switch({"ROOT": str(tmp_path)}, "c" * 40, args, "")
    assert rc == 1
    # Checked, then once more after Snakemake and the coordinator stopped.
    assert len(checks) == 2
    assert "n800" in said[-1]
    assert "no Snakemake or coordinator" in said[-1]
