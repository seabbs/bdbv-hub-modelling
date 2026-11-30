"""The workflow stages each checkpoint locally and uploads nothing.

`publish_checkpoint.py` stages a verified checkpoint under the local root
as `chronos-slots-<hash>`, `chronos-ft-<hash>` or `realdata-ft-<hash>`,
and names the main run's in its local `chronos-main` record. Only
`release_endpoint.py` (`task workflow:release-*`) uploads: a run's reported
checkpoint to its one release, and the main record.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _load(name):
    pytest.importorskip("pandas")
    path = ROOT / "workflow" / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def publish_checkpoint():
    return _load("publish_checkpoint")


@pytest.fixture
def release_endpoint():
    return _load("release_endpoint")


@pytest.fixture
def no_gh(monkeypatch):
    """Fail on any command: staging runs none."""

    def run(command, **_):
        if command[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(command, 0, "c0ffee\n", "")
        pytest.fail(f"ran {command}")

    monkeypatch.setattr(subprocess, "run", run)


def _segment(where, settings, extra="outbreaks.txt"):
    (where / "finetuned-ckpt").mkdir(parents=True, exist_ok=True)
    (where / "finetuned-ckpt" / "adapter_config.json").write_text("{}")
    (where / "finetuned-ckpt" / "adapter_model.safetensors").write_text("w")
    (where / "settings.json").write_text(json.dumps(settings))
    (where / extra).write_text("1\n")
    return where


@pytest.mark.usefixtures("no_gh")
@pytest.mark.parametrize(
    ("bias", "tag"),
    [(True, "chronos-slots-abc"), (False, "chronos-ft-abc")],
)
def test_the_tag_follows_the_series_bias(
    publish_checkpoint, monkeypatch, tmp_path, bias, tag
):
    settings = {"hash": "abc"}
    if bias:
        settings["series_bias"] = {"learning_rate": 1e-3}
    _segment(tmp_path, settings)
    out = tmp_path / "published.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(out)])
    publish_checkpoint.main()
    record = json.loads(out.read_text())
    assert record["tag"] == tag
    assert (Path(record["local"]) / "settings.json").is_file()


@pytest.mark.usefixtures("no_gh")
def test_a_real_data_checkpoint_is_staged_as_realdata_ft(
    publish_checkpoint, monkeypatch, tmp_path
):
    # The real-only run's checkpoints are `foundation_real`'s, which the
    # fine-tuned models' latest lookup never takes.
    settings = {"hash": "abc", "data": "real", "series_bias": {}}
    _segment(tmp_path, settings, "blocks.txt")
    out = tmp_path / "published.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(out)])
    publish_checkpoint.main()
    record = json.loads(out.read_text())
    assert record["tag"] == "realdata-ft-abc"
    assert record["hash"] == "abc"


@pytest.mark.usefixtures("no_gh")
def test_the_main_run_s_checkpoint_is_promoted_locally(
    publish_checkpoint, monkeypatch, tmp_path
):
    _segment(tmp_path, {"hash": "abc"})
    out = tmp_path / "main-release.json"
    monkeypatch.setattr(
        sys, "argv", ["x", "--main", "finetuned", str(tmp_path), str(out)]
    )
    publish_checkpoint.main()
    record = json.loads(out.read_text())
    assert record["tag"] == "checkpoint-finetuned"
    assert record["spec"] == "abc"


def _selected(run, n):
    """Record run `run`'s reported checkpoint as n<n>."""
    (run / "train").mkdir(parents=True, exist_ok=True)
    (run / "train" / "selected.json").write_text(
        json.dumps({"n": n, "checkpoint": f"n{n}", "held_out_loss": 0.1})
    )


def test_release_checkpoint_needs_the_run_s_staged_reported_checkpoint(
    release_endpoint, tmp_path
):
    run = tmp_path / "runs" / "x"
    # Before the run's selection (rule select_checkpoint): no release,
    # even with its last checkpoint staged.
    last = _segment(run / "train" / "n200", {"hash": "b"})
    (last / "published.json").write_text("{}")
    with pytest.raises(SystemExit, match="select_checkpoint"):
        release_endpoint.reported_checkpoint(run)
    # The reported checkpoint, its lowest held-out loss, not the last.
    _selected(run, 100)
    with pytest.raises(SystemExit, match="task workflow:publish"):
        release_endpoint.reported_checkpoint(run)
    seg = _segment(run / "train" / "n100", {"hash": "a"})
    (seg / "published.json").write_text("{}")
    assert release_endpoint.reported_checkpoint(run) == seg


def test_release_checkpoint_passes_force_and_dry_run(
    release_endpoint, monkeypatch, tmp_path
):
    seg = _segment(tmp_path / "runs" / "finetuned" / "train" / "n200", {})
    (seg / "published.json").write_text("{}")
    _selected(tmp_path / "runs" / "finetuned", 200)
    calls = []

    def release_run(where, run_name, **kw):
        calls.append((where, run_name, kw["force"], kw["dry_run"]))
        return f"checkpoint-{run_name}"

    monkeypatch.setattr(release_endpoint.fs, "release_run", release_run)
    monkeypatch.setattr(
        release_endpoint,
        "_runs",
        lambda: {"finetuned": tmp_path / "runs" / "finetuned"},
    )
    assert release_endpoint.main(["checkpoint", "finetuned"]) == 0
    assert (
        release_endpoint.main(
            ["checkpoint", "finetuned", "--force", "--dry-run"]
        )
        == 0
    )
    assert calls == [
        (seg, "finetuned", False, False),
        (seg, "finetuned", True, True),
    ]


def test_release_refusing_to_overwrite_exits_non_zero(
    release_endpoint, monkeypatch, tmp_path
):
    from nowcastutils import endpoints

    seg = _segment(tmp_path / "runs" / "finetuned" / "train" / "n200", {})
    (seg / "published.json").write_text("{}")
    _selected(tmp_path / "runs" / "finetuned", 200)

    def release_run(*_, **__):
        raise endpoints.ReleaseExistsError("exists")

    monkeypatch.setattr(release_endpoint.fs, "release_run", release_run)
    monkeypatch.setattr(
        release_endpoint,
        "_runs",
        lambda: {"finetuned": tmp_path / "runs" / "finetuned"},
    )
    assert release_endpoint.main(["checkpoint", "finetuned"]) == 1


def _batch(rounds, round_, seed):
    sims = rounds / f"r{round_}" / "sims"
    sims.mkdir(parents=True, exist_ok=True)
    (sims / f"counts-{seed}.csv.gz").write_text("c")
    (sims / f"settings-{seed}.csv").write_text("s")
    records = rounds / f"r{round_}" / "records"
    records.mkdir(parents=True, exist_ok=True)
    (records / f"record-{seed}.csv").write_text("r")


def test_release_sims_takes_every_batch_of_a_complete_round(
    release_endpoint, tmp_path
):
    _batch(tmp_path, 34, 33400)
    _batch(tmp_path, 34, 33401)
    files = release_endpoint.sims_files(tmp_path, 34, [33400, 33401])
    assert sorted(f.name for f in files) == [
        "counts-33400.csv.gz",
        "counts-33401.csv.gz",
        "record-33400.csv",
        "record-33401.csv",
        "settings-33400.csv",
        "settings-33401.csv",
    ]
    with pytest.raises(SystemExit, match="r35"):
        release_endpoint.sims_files(tmp_path, 35, [33500])


def test_release_sims_refuses_an_incomplete_round(release_endpoint, tmp_path):
    # A batch still simulating (no record) or never begun: nothing is
    # released, and the message names each.
    _batch(tmp_path, 34, 33400)
    (tmp_path / "r34" / "sims" / "counts-33401.csv.gz").write_text("c")
    with pytest.raises(SystemExit, match="33401, 33402"):
        release_endpoint.sims_files(tmp_path, 34, [33400, 33401, 33402])


def test_release_sims_never_releases_a_retired_round(
    release_endpoint, monkeypatch, tmp_path
):
    calls = []
    monkeypatch.setattr(
        release_endpoint.endpoints,
        "release",
        lambda *a, **k: calls.append((a, k)),
    )
    monkeypatch.setattr(
        release_endpoint, "_rounds_dir", lambda: tmp_path, raising=False
    )
    with pytest.raises(ValueError, match="earlier grid"):
        release_endpoint.main(["sims", "20"])
    assert calls == []


def test_a_named_checkpoint_goes_to_the_run_s_development_release(
    release_endpoint, monkeypatch, tmp_path
):
    # `--checkpoint DIR` (task workflow:release-checkpoint CK=DIR): a
    # staged copy, released to checkpoint-<run>-dev, never the run's
    # own release, and with no selection needed.
    seg = _segment(tmp_path / "stage" / "n4800", {})
    calls = []

    def release_run(where, run_name, **kw):
        calls.append((where, run_name, kw))
        return f"checkpoint-{run_name}-dev"

    monkeypatch.setattr(release_endpoint.fs, "release_run", release_run)
    monkeypatch.setattr(
        release_endpoint,
        "_runs",
        lambda: {"finetuned": tmp_path / "runs" / "finetuned"},
    )
    args = ["checkpoint", "finetuned", "--checkpoint", str(seg)]
    with pytest.raises(SystemExit, match="not staged"):
        release_endpoint.main(args)
    (seg / "published.json").write_text("{}")
    assert release_endpoint.main([*args, "--dry-run"]) == 0
    assert calls == [
        (seg, "finetuned", {"force": False, "dry_run": True, "dev": True})
    ]
