"""Starting a run's training afresh (`FRESH`, workflow/scripts/hpc.py)."""

import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))

import hpc

NOW = datetime(2026, 12, 19, 14, 5, 9, tzinfo=UTC)

PROGRESS = (
    "state/state.json",
    "state.old/state.json",
    "consumed.txt",
    "history.json",
    "stream-status.json",
    "memory.csv",
    "views.csv",
    "evals/step-0000200/request.json",
    "timings/n100.json",
    "benchmarks/train_run/tiny.tsv",
    "trainer/part-0.json",
)


def _run(root, name):
    """Lay out a run part way through training, with checkpoint n100."""
    train = root / "runs" / name / "train"
    for rel in PROGRESS:
        (train / rel).parent.mkdir(parents=True, exist_ok=True)
        (train / rel).write_text(rel)
    ckpt = train / "n100"
    (ckpt / "state").mkdir(parents=True)
    (ckpt / "state" / "state.json").write_text('{"done": 100}')
    (ckpt / "settings.json").write_text("{}")
    (train / "batches.json").write_text("{}")
    return train


def _files(folder):
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_fresh_names_runs_by_comma_or_space():
    assert hpc.fresh_runs("a,b c") == ["a", "b", "c"]
    assert hpc.fresh_runs("") == []


def test_fresh_moves_a_run_s_progress_and_checkpoints_aside(
    tmp_path,
):
    train = _run(tmp_path, "tiny")
    other = _run(tmp_path, "mini")
    before = _files(other)
    hpc.start_afresh(tmp_path, ["tiny"], NOW)
    aside = train / "state-old-20261219T140509Z"
    for rel in PROGRESS:
        assert not (train / rel).exists()
        assert (aside / rel).read_text() == rel
    assert not (train / "n100").exists()
    assert (aside / "n100" / "state" / "state.json").exists()
    assert (aside / "n100" / "settings.json").exists()
    # What is not the training's own stays.
    assert (train / "batches.json").exists()
    # A run not named is untouched.
    assert _files(other) == before


def test_fresh_never_overwrites_an_earlier_move(tmp_path):
    train = _run(tmp_path, "tiny")
    hpc.start_afresh(tmp_path, ["tiny"], NOW)
    (train / "state").mkdir()
    (train / "state" / "state.json").write_text("again")
    hpc.start_afresh(tmp_path, ["tiny"], NOW)
    asides = sorted(p.name for p in train.glob("state-old-*"))
    assert asides == [
        "state-old-20261219T140509Z",
        "state-old-20261219T140509Z-2",
    ]
    assert (train / asides[1] / "state" / "state.json").read_text() == "again"


def test_fresh_says_which_checkpoints_it_moved(tmp_path):
    _run(tmp_path, "tiny")
    said = hpc.start_afresh(tmp_path, ["tiny"], NOW)
    assert "n100" in said


def test_fresh_of_a_run_without_a_folder_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="nope"):
        hpc.start_afresh(tmp_path, ["nope"], NOW)


def test_the_laptop_passes_fresh_to_the_submit_alone(monkeypatch):
    sent = []
    monkeypatch.setattr(hpc.localconfig, "read", lambda: {"CLUSTER": "h:p"})
    monkeypatch.setattr(hpc, "pushed_commit", lambda _ref: ("abc", "url"))
    monkeypatch.setattr(hpc, "live_there", lambda *_: [])
    monkeypatch.setattr(
        hpc.subprocess,
        "run",
        lambda cmd, **_: sent.append(cmd) or type("R", (), {"returncode": 0}),
    )
    assert hpc.main(["train", "--fresh", "tiny,mini"]) == 0
    command = shlex.split(sent[-1][2])[2]
    assert "FRESH=tiny,mini " in command
    assert command.endswith("hpc.py login-submit 'finetune paper-development'")


def test_a_local_run_moves_the_state_once_before_its_task(
    monkeypatch, tmp_path
):
    _run(tmp_path, "tiny-finetuned")
    sent = []
    cfg = {"ROOT": str(tmp_path)}
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)

    def run(cmd, **_):
        # The state is aside before the task plans.
        assert not (tmp_path / "runs/tiny-finetuned/train/state").exists()
        sent.append(cmd)
        return type("R", (), {"returncode": 0})

    monkeypatch.setattr(hpc.subprocess, "run", run)
    assert (
        hpc.main(
            [
                "train",
                "--run",
                "tiny-finetuned",
                "--fresh",
                "tiny-finetuned",
            ]
        )
        == 0
    )
    assert sent == [["task", "workflow:finetune", "RUNS=tiny-finetuned"]]


def _login(monkeypatch, tmp_path, jobs=()):
    """Stub the login node's checks; return the commands and env sent."""
    sent = []
    cfg = {"ROOT": str(tmp_path), "COMPUTE": "slurm"}
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc.doctor, "checks", lambda: [])
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("ok", 0))
    monkeypatch.setattr(hpc.doctor, "grid_file", lambda: "g")
    monkeypatch.setattr(hpc, "clean_markers", lambda _cfg: None)
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    monkeypatch.setattr(hpc, "_workflow_jobs", lambda: list(jobs))
    monkeypatch.setattr(hpc, "unknown_jobs", lambda: [])
    monkeypatch.setattr(hpc, "other_runs", lambda: [])
    monkeypatch.setattr(hpc, "own_controllers", lambda: [])
    state = type("S", (), {"commit": "abc", "env": lambda _self: {}})()
    monkeypatch.setattr(hpc.codestate, "of", lambda *_: state)

    def run(cmd, **kw):
        sent.append((cmd, kw.get("env") or {}))
        return type("R", (), {"returncode": 0})

    monkeypatch.setattr(hpc.subprocess, "run", run)
    return sent


def test_the_submit_moves_the_state_and_the_controller_never_sees_fresh(
    monkeypatch, tmp_path
):
    train = _run(tmp_path, "tiny")
    sent = _login(monkeypatch, tmp_path)
    monkeypatch.setenv("FRESH", "tiny")
    assert hpc.login_submit("finetune") == 0
    assert not (train / "state").exists()
    assert len(list(train.glob("state-old-*"))) == 1
    sbatch, env = sent[-1]
    assert sbatch[0] == "sbatch"
    assert "FRESH" not in env
    assert "FRESH" not in " ".join(sbatch)


def test_the_controller_s_passes_never_move_the_state(monkeypatch, tmp_path):
    train = _run(tmp_path, "tiny")
    monkeypatch.setenv("FRESH", "tiny")
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    passes = iter([0, 0])

    def run(cmd, **_):
        out = "" if "-n" in cmd else None
        return type("R", (), {"returncode": next(passes, 0), "stdout": out})

    hpc.controller("finetune", run)
    assert (train / "state" / "state.json").exists()
    assert not list(train.glob("state-old-*"))


def test_fresh_refuses_while_the_run_s_trainer_is_queued(monkeypatch, tmp_path):
    train = _run(tmp_path, "tiny")
    _login(
        monkeypatch,
        tmp_path,
        [("101", "rule_train_segment_wildcards_tiny_200")],
    )
    monkeypatch.setenv("FRESH", "tiny")
    assert hpc.login_submit("finetune") == 1
    assert (train / "state" / "state.json").exists()


def test_fresh_leaves_a_run_whose_trainer_is_another_s(monkeypatch, tmp_path):
    train = _run(tmp_path, "tiny")
    _login(
        monkeypatch,
        tmp_path,
        [("101", "rule_train_segment_wildcards_tiny-big_200")],
    )
    monkeypatch.setenv("FRESH", "tiny")
    assert hpc.login_submit("finetune") == 0
    assert not (train / "state").exists()


def test_protected_checkpoints_marked_by_a_stopped_run_move_and_submit(
    monkeypatch, tmp_path
):
    # A stopped controller leaves its marks on the checkpoints the
    # trainer then saved, read-only (`protected`). FRESH moves them aside
    # before the marks are cleaned up, so the submit goes through.
    import base64
    import stat

    sent = []
    cfg = {"ROOT": str(tmp_path), "COMPUTE": "slurm"}
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc.doctor, "checks", lambda: [])
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("ok", 0))
    monkeypatch.setattr(hpc.doctor, "grid_file", lambda: "g")
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    monkeypatch.setattr(hpc, "_workflow_jobs", lambda: [])
    monkeypatch.setattr(hpc, "unknown_jobs", lambda: [])
    monkeypatch.setattr(hpc, "other_runs", lambda: [])
    monkeypatch.setattr(hpc, "own_controllers", lambda: [])
    state = type("S", (), {"commit": "abc", "env": lambda _self: {}})()
    monkeypatch.setattr(hpc.codestate, "of", lambda *_: state)

    def run(cmd, **_):
        # The metadata cleanup would fail: none of these were recorded.
        sent.append(cmd)
        code = 1 if "--cleanup-metadata" in cmd else 0
        return type("R", (), {"returncode": code})

    monkeypatch.setattr(hpc.subprocess, "run", run)
    incomplete = tmp_path / ".snakemake" / "incomplete"
    files = []
    for name, ns in (("mini", (100, 200)), ("tiny", (100,))):
        _run(tmp_path, name)
        train = tmp_path / "runs" / name / "train"
        for n in ns:
            ckpt = train / f"n{n}"
            (ckpt / "finetuned-ckpt").mkdir(parents=True, exist_ok=True)
            for f in (
                ckpt / "finetuned-ckpt" / "adapter_model.safetensors",
                ckpt / "settings.json",
            ):
                f.write_text('{"hash": "h"}')
                f.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                rel = str(f.relative_to(tmp_path))
                name64 = base64.urlsafe_b64encode(rel.encode()).decode()
                incomplete.mkdir(parents=True, exist_ok=True)
                (incomplete / name64).write_text("")
                files.append(f)
    assert len(files) == 6
    monkeypatch.setenv("FRESH", "mini,tiny")
    assert hpc.login_submit("finetune") == 0
    assert not any(f.exists() for f in files)
    assert not any("--cleanup-metadata" in c for c in sent)
    assert sent[-1][0] == "sbatch"
    for name in ("mini", "tiny"):
        (aside,) = (tmp_path / "runs" / name / "train").glob("state-old-*")
        moved = aside / "n100" / "settings.json"
        assert moved.exists()
        # Write permission is back, so the old run can be removed.
        assert moved.stat().st_mode & stat.S_IWUSR
