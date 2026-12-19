"""Updating a live run to newer code: comparing dry runs, and refusals."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest
from flowlib import localconfig, segments, updaterun

ROOT = Path(__file__).parents[2]
FIXTURES = Path(__file__).parent / "fixtures" / "update_run"


def plan(name: str, root: Path) -> list[updaterun.Job]:
    text = (FIXTURES / name).read_text().replace("{ROOT}", str(root))
    return updaterun.parse(text)


@pytest.fixture
def root(tmp_path):
    """A run folder with n3200 saved and n4800 at 4,000 outbreaks."""
    train = tmp_path / "runs" / "main" / "train"
    (train / "n3200" / "finetuned-ckpt").mkdir(parents=True)
    (train / "n3200" / "settings.json").write_text("{}")
    (train / "n3200" / "finetuned-ckpt" / "adapter_model.safetensors").touch()
    (train / "state").mkdir()
    (train / "state" / "state.json").write_text(json.dumps({"done": 4000}))
    return tmp_path


def kept(*_):
    return "kept"


def test_parse_reads_each_job_s_rule_outputs_and_reason(tmp_path):
    jobs = plan("current.txt", tmp_path)
    assert [j.rule for j in jobs] == [
        "train_segment",
        "train_segment",
        "score_run_germany_shard",
        "finetune",
    ]
    first = jobs[0]
    assert first.outputs[0] == f"{tmp_path}/runs/main/train/n4800/settings.json"
    assert first.reason.startswith("Missing output files")
    assert jobs[-1].outputs == ()


def test_parse_reads_the_segment_s_resume_options(tmp_path):
    jobs = plan("current.txt", tmp_path)
    train = f"{tmp_path}/runs/main/train"
    assert updaterun.resume_args(jobs[0]) == (
        train,
        f"{train}/n3200/state",
        3200,
        None,
    )
    assert updaterun.resume_args(jobs[2]) is None


def test_the_same_plan_with_a_reference_rerun_is_accepted(root):
    candidate = plan("candidate-ok.txt", root)
    assert updaterun.refusals(candidate, kept) == []


def test_a_finished_checkpoint_that_would_retrain_is_refused(root):
    candidate = plan("candidate-rerun.txt", root)
    why = updaterun.refusals(candidate, kept)
    assert len(why) == 1
    assert "n3200/settings.json" in why[0]
    assert "Updated input files" in why[0]


def test_an_in_progress_segment_that_would_restart_is_refused(root):
    candidate = plan("candidate-ok.txt", root)

    def copied(*_):
        return "copied"

    why = updaterun.refusals(candidate, copied)
    # n4800 is part way (4,000 > 3,200); n6400 has not started.
    assert len(why) == 1
    assert "n4800" in why[0]
    assert "copied" in why[0]


def test_a_segment_not_yet_started_may_copy_its_state(root):
    (root / "runs" / "main" / "train" / "state" / "state.json").write_text(
        json.dumps({"done": 3200})
    )
    candidate = plan("candidate-ok.txt", root)

    def copied(*_):
        return "copied"

    assert updaterun.refusals(candidate, copied) == []


def test_an_outward_job_is_refused(root):
    text = (
        (FIXTURES / "candidate-ok.txt")
        .read_text()
        .replace(
            "localrule ft_check_forecast_shard:",
            "localrule publish_checkpoint:",
        )
    )
    candidate = updaterun.parse(text.replace("{ROOT}", str(root)))
    why = updaterun.refusals(candidate, kept)
    assert any("publish_checkpoint" in w for w in why)


def test_the_report_lists_what_only_one_plan_runs(root):
    current = plan("current.txt", root)
    candidate = plan("candidate-ok.txt", root)
    text = updaterun.report(current, candidate)
    assert "ft_check_forecast_shard" in text
    assert "walk-0.done" in text
    assert "only in the candidate: 1" in text
    assert "only in the current: 0" in text


def _mark(folder: Path, path: str, max_len: int = 255) -> None:
    b64 = base64.urlsafe_b64encode(path.encode()).decode()
    parts = [b64[i : i + max_len - 1] for i in range(0, len(b64), max_len - 1)]
    parts = ["@" + p for p in parts[:-1]] + [parts[-1]]
    target = folder.joinpath(*parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('{"external_jobid": null}')


def test_markers_decode_to_paths_including_long_ones(tmp_path):
    long = "/x" * 200 + "/settings.json"
    _mark(tmp_path, "/r/train/n4800/settings.json")
    _mark(tmp_path, long)
    assert updaterun.marked(tmp_path) == {"/r/train/n4800/settings.json", long}


def test_a_saved_checkpoint_snakemake_has_not_recorded_is_unrecorded(root):
    marks = root / "incomplete"
    saved = f"{root}/runs/main/train/n3200/settings.json"
    missing = f"{root}/runs/main/train/n4800/settings.json"
    _mark(marks, saved)
    _mark(marks, missing)
    # The marker of an output not yet written is a running or killed job's,
    # not a saved checkpoint's.
    assert updaterun.unrecorded(marks, root) == [saved]


def test_trainer_code_changes_name_changed_files_and_functions():
    code = {
        "packages/a/stream.py": "x",
        "packages/a/grid.yaml": "y",
        "foundation.hub_triangle": "z",
        "foundation.layout_block": "w",
    }
    paths = {
        "packages/a/stream.py": "packages/a/stream.py",
        "packages/a/grid.yaml": "packages/a/grid.yaml",
        "foundation": "packages/a/forecaster.py",
    }
    head = "def hub_triangle():\n    return 1\n\n"
    old = head + "def layout_block():\n    return 2\n"
    new = head + "def layout_block():\n    return 3\n"
    changed = {"packages/a/stream.py", "packages/a/forecaster.py"}
    got = updaterun.code_changes(code, paths, changed, lambda _path: (old, new))
    assert got == ["foundation.layout_block", "packages/a/stream.py"]


def test_a_trainer_key_checkpoint_reports_the_changed_trainer():
    # A checkpoint keyed by the trainer's code key, one string.
    sides = {
        "head": ("k1", {"stream.train": "a", "file:grid.yaml": "f"}),
        "candidate": ("k2", {"stream.train": "b", "file:grid.yaml": "f"}),
    }
    got = updaterun.code_changes("k1", {}, set(), None, sides.__getitem__)
    assert got == ["stream.train"]
    # The same key at the candidate: nothing changes.
    same = {"head": ("k1", {}), "candidate": ("k1", {})}
    assert updaterun.code_changes("k1", {}, set(), None, same.__getitem__) == []
    # A key the head already differs from still says the trainer changes.
    moved = {"head": ("k2", {"x": "a"}), "candidate": ("k3", {"x": "a"})}
    got = updaterun.code_changes("k1", {}, set(), None, moved.__getitem__)
    assert got == ["trainer"]


def test_resume_kind_says_what_resume_state_would_do(tmp_path):
    run = tmp_path / "state"
    prev = tmp_path / "n3200" / "state"
    prev.mkdir(parents=True)
    (prev / "state.json").write_text(json.dumps({"done": 3200}))
    assert segments.resume_kind(run, prev, 3200) == "copied"
    assert not run.exists()
    run.mkdir()
    (run / "state.json").write_text(json.dumps({"done": 4000}))
    assert segments.resume_kind(run, prev, 3200) == "kept"
    assert segments.resume_kind(run, None, None) == "base"


def test_prepare_segment_check_changes_nothing(tmp_path):
    train = tmp_path / "train"
    prev = train / "n3200" / "state"
    prev.mkdir(parents=True)
    (prev / "state.json").write_text(json.dumps({"done": 3200}))
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "workflow" / "scripts" / "prepare_segment.py"),
            str(train),
            "--prev",
            str(prev),
            "--prev-n",
            "3200",
            "--check",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "state: copied"
    assert not (train / "state").exists()


def test_the_update_settings_are_known():
    known = dict(localconfig.DEFAULTS)
    assert known["UPDATE_BASE"] == "origin/main"
    for key in ("UPDATE_COMMITS", "UPDATE_START", "UPDATE_NOTES"):
        assert key in known


def test_the_taskfile_runs_the_update():
    text = (ROOT / "workflow" / "Taskfile.yml").read_text()
    assert "workflow/scripts/update_run.py" in text


def test_the_safe_point_needs_no_trainer_and_every_checkpoint_recorded():
    assert updaterun.safe_point(trainers=[], unrecorded=[])
    assert not updaterun.safe_point(trainers=[123], unrecorded=[])
    assert not updaterun.safe_point(trainers=[], unrecorded=["/r/n4800/s"])


def test_the_run_has_stopped_once_safe_with_nothing_left_running():
    assert updaterun.stopped(True, coordinators=[], snakemakes=[])
    assert not updaterun.stopped(False, coordinators=[], snakemakes=[])
    assert not updaterun.stopped(True, coordinators=[1], snakemakes=[])
    assert not updaterun.stopped(True, coordinators=[], snakemakes=[2])


@pytest.fixture
def script(monkeypatch, root, tmp_path):
    """The update script with git and the dry runs replaced by fixtures."""
    sys.path.insert(0, str(ROOT / "workflow" / "scripts"))
    import update_run

    monkeypatch.setattr(update_run, "ROOT", tmp_path / "wt")
    monkeypatch.setattr(update_run, "git", lambda *_, **__: "")
    monkeypatch.setattr(
        update_run, "candidate", lambda *_: (tmp_path, "c" * 40)
    )
    monkeypatch.setattr(update_run, "code_refusals", lambda *_: [])
    monkeypatch.setattr(update_run, "package_changes", lambda *_: [])
    monkeypatch.setattr(update_run, "kind_at", lambda _where: kept)

    def use(candidate_fixture):
        def dry_run(where, _log):
            name = "current.txt" if where != tmp_path else candidate_fixture
            text = (FIXTURES / name).read_text().replace("{ROOT}", str(root))
            return 0, text

        monkeypatch.setattr(update_run, "dry_run", dry_run)
        return update_run

    return use


def test_check_passes_a_candidate_with_only_a_reference_rerun(script, root):
    update_run = script("candidate-ok.txt")
    assert update_run.check({"ROOT": str(root)}, "") is not None


def test_check_refuses_a_candidate_that_retrains_a_checkpoint(
    script, root, capsys
):
    update_run = script("candidate-rerun.txt")
    assert update_run.check({"ROOT": str(root)}, "") is None
    assert (
        "REFUSED: finished training job planned again"
        in capsys.readouterr().out
    )


def _state(where: Path, done: int) -> Path:
    where.mkdir(parents=True, exist_ok=True)
    (where / "state.json").write_text(json.dumps({"done": done}))
    return where


def _prepare(train: Path, *args: str) -> str:
    out = subprocess.run(
        [
            sys.executable,
            str(ROOT / "workflow" / "scripts" / "prepare_segment.py"),
            str(train),
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def test_resume_kind_reads_the_state_a_save_left_in_old(tmp_path):
    prev = _state(tmp_path / "n3200" / "state", 3200)
    _state(tmp_path / "state.old", 4000)
    assert segments.resume_kind(tmp_path / "state", prev, 3200) == "kept"
    assert updaterun._done(tmp_path / "state") == 4000


def test_a_segment_whose_state_is_at_its_prefix_without_it_retrains(
    tmp_path,
):
    train = tmp_path / "train"
    prev = _state(train / "n3200" / "state", 3200)
    _state(train / "state", 4800)
    _state(train / "state.old", 4700)
    args = ("--prev", str(prev), "--prev-n", "3200", "--n", "4800")
    assert _prepare(train, *args, "--check") == "state: retrain"
    assert updaterun._done(train / "state") == 4800
    assert _prepare(train, *args) == "state: retrain"
    assert updaterun._done(train / "state") == 3200
    assert not (train / "state.old").exists()
    # The unsaved state is kept aside, never deleted.
    assert updaterun._done(train / "state.n4800-unsaved") == 4800
    # The trainer then resumes from it as from any copied state.
    assert _prepare(train, *args) == "state: kept"


def test_the_first_segment_without_its_prefix_retrains_from_the_base(
    tmp_path,
):
    train = tmp_path / "train"
    _state(train / "state", 100)
    assert _prepare(train, "--n", "100") == "state: retrain"
    assert not (train / "state").exists()
    assert updaterun._done(train / "state.n100-unsaved") == 100
    assert _prepare(train, "--n", "100") == "state: base"


def test_a_state_at_its_saved_prefix_is_kept(tmp_path):
    train = tmp_path / "train"
    prev = _state(train / "n3200" / "state", 3200)
    _state(train / "state", 4800)
    (train / "n4800").mkdir()
    (train / "n4800" / "settings.json").write_text("{}")
    args = ("--prev", str(prev), "--prev-n", "3200", "--n", "4800")
    assert _prepare(train, *args) == "state: kept"
    assert updaterun._done(train / "state") == 4800


def test_a_second_unsaved_state_does_not_replace_the_first(tmp_path):
    train = tmp_path / "train"
    _state(train / "state", 100)
    _prepare(train, "--n", "100")
    _state(train / "state", 100)
    _prepare(train, "--n", "100")
    aside = sorted(p.name for p in train.glob("state.n100-unsaved*"))
    assert aside == ["state.n100-unsaved", "state.n100-unsaved-2"]


def test_resume_args_read_the_segment_s_own_prefix():
    shell = (
        "uv run python workflow/scripts/prepare_segment.py /r/train "
        "--prev /r/train/n3200/state --prev-n 3200 --n 4800 2>&1 | tee"
    )
    job = updaterun.Job("train_segment", ("/r/train/n4800/settings.json",))
    job = updaterun.Job(job.rule, job.outputs, shell=shell)
    assert updaterun.resume_args(job) == (
        "/r/train",
        "/r/train/n3200/state",
        3200,
        4800,
    )
    first = updaterun.Job(
        "train_segment",
        shell="uv run python workflow/scripts/prepare_segment.py /r/train "
        "  --n 100 2>&1",
    )
    assert updaterun.resume_args(first) == ("/r/train", None, None, 100)


def test_a_segment_that_must_retrain_is_not_refused(tmp_path):
    train = tmp_path / "train"
    _state(train / "state", 4800)
    shell = (
        f"prepare_segment.py {train} --prev {train}/n3200/state "
        "--prev-n 3200 --n 4800"
    )
    job = updaterun.Job("train_segment", (f"{train}/n4800/s",), shell=shell)
    asked = []

    def kind(*args):
        asked.append(args)
        return "retrain"

    assert updaterun.restarts([job], kind) == []
    assert asked == [(f"{train}/state", f"{train}/n3200/state", 3200, 4800)]


def test_the_candidate_s_check_is_given_the_segment_s_prefix(tmp_path):
    sys.path.insert(0, str(ROOT / "workflow" / "scripts"))
    import update_run

    train = tmp_path / "train"
    prev = _state(train / "n3200" / "state", 3200)
    _state(train / "state", 4800)
    kind = update_run.kind_at(ROOT)
    assert kind(f"{train}/state", str(prev), 3200, 4800) == "retrain"
    assert kind(f"{train}/state", str(prev), 3200) == "kept"


def test_the_segment_rule_tells_prepare_segment_its_prefix():
    text = (ROOT / "workflow" / "rules" / "finetune.smk").read_text()
    shell = "prepare_segment.py {params.train} \\\n            @PREV@ --n @N@"
    assert shell in text
    block = text.split("rule train_segment:", 1)[1].split("\nrule ", 1)[0]
    assert '"{wildcards.n}",\n            "{params.prev_args}",' in block
