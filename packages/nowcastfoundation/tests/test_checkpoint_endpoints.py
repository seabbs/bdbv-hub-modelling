"""Checkpoints are staged locally and released one per run on purpose.

Publishing a checkpoint writes its sums and names its folder under the
local root (`nowcastutils.endpoints`), uploading nothing. A run's final
checkpoint is released to the run's own release, `checkpoint-<run>`,
replaced only when forced. Readers take a staged checkpoint first and
fall back to its release, as the source mode says. No test reaches
GitHub: releases are folders under a file URL, and `gh` is a stand-in.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation.finetune import realdata as fr
from nowcastfoundation.finetune import stream as fs
from nowcastutils import endpoints, pointers

ADAPTER = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}
SETTINGS = {"hash": "main4800", "series_bias": {"lr": 1}, "n_outbreaks": 4800}
BRANCHES = ("main", "next")


def _no_gh(*args: object, **_: object) -> None:
    raise AssertionError(f"ran {args}")


def _segment(tmp_path: Path, settings: dict, extra: str = "outbreaks.txt"):
    where = tmp_path / "n4800"
    (where / "finetuned-ckpt").mkdir(parents=True)
    for name, data in ADAPTER.items():
        (where / "finetuned-ckpt" / name).write_bytes(data)
    (where / "settings.json").write_text(json.dumps(settings))
    (where / extra).write_text("1\n")
    return where


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "releases"
    root.mkdir()
    monkeypatch.setattr(fc, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(fc, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.delenv(fc.FINETUNED_ENV, raising=False)
    monkeypatch.delenv(fc.REALDATA_ENV, raising=False)
    fc.resolve_checkpoint.cache_clear()
    yield root
    fc.resolve_checkpoint.cache_clear()


def _run_release(releases: Path) -> None:
    """Release checkpoint main4800 as run finetuned's release."""
    import hashlib

    where = releases / "checkpoint-finetuned"
    where.mkdir()
    files = {**ADAPTER, "settings.json": json.dumps(SETTINGS).encode()}
    for name, data in files.items():
        (where / name).write_bytes(data)
    (where / fc.SUMS_FILE).write_text(
        "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n"
            for name, data in files.items()
        )
    )


# Staging --------------------------------------------------------------


def test_staging_a_checkpoint_uploads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_gh)
    where = _segment(tmp_path, SETTINGS)
    tag = fs.stage(where, "slots-main4800")
    assert tag == "chronos-slots-main4800"
    staged = endpoints.local_dir(tag)
    assert (staged / "settings.json").is_file()
    assert (staged / "finetuned-ckpt" / "adapter_model.safetensors").is_file()
    sums = (where / fc.SUMS_FILE).read_text()
    assert "adapter_model.safetensors" in sums
    assert "outbreaks.txt" in sums


def test_staging_a_real_data_checkpoint_uploads_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(subprocess, "run", _no_gh)
    settings = {"hash": "abc", "data": "real", "steps": 1000}
    where = _segment(tmp_path, settings, fr.BLOCKS_FILE)
    tag = fr.stage(where)
    assert tag == "realdata-ft-abc"
    assert (endpoints.local_dir(tag) / fr.BLOCKS_FILE).is_file()
    assert fr.BLOCKS_FILE in (where / fc.SUMS_FILE).read_text()


# Releasing a run's final checkpoint -----------------------------------


def test_a_run_s_checkpoint_is_released_to_the_run_s_release(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({})
    where = _segment(tmp_path, SETTINGS)
    (where / "held-out.json").write_text("{}")
    tag = fs.release_run(where, "finetuned", run=gh)
    assert tag == "checkpoint-finetuned"
    assert set(gh.releases[tag]) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "settings.json",
        "outbreaks.txt",
        "held-out.json",
        fc.SUMS_FILE,
    }


def test_a_released_run_is_replaced_only_when_forced(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({"checkpoint-finetuned": {"settings.json": "old"}})
    where = _segment(tmp_path, SETTINGS)
    with pytest.raises(endpoints.ReleaseExistsError):
        fs.release_run(where, "finetuned", run=gh)
    assert gh.releases["checkpoint-finetuned"] == {"settings.json": "old"}
    fs.release_run(where, "finetuned", dry_run=True, force=True, run=gh)
    assert gh.releases["checkpoint-finetuned"] == {"settings.json": "old"}
    fs.release_run(where, "finetuned", force=True, run=gh)
    stored = json.loads(gh.releases["checkpoint-finetuned"]["settings.json"])
    assert stored["hash"] == "main4800"


def test_a_development_checkpoint_has_its_own_release(
    tmp_path: Path, fake_releases
) -> None:
    # A named checkpoint, not the run's reported one: its own release,
    # titled as a development checkpoint, so the run's is never touched.
    gh = fake_releases({"checkpoint-finetuned": {"settings.json": "old"}})
    where = _segment(tmp_path, SETTINGS)
    tag = fs.release_run(where, "finetuned", dev=True, run=gh)
    assert tag == "checkpoint-finetuned-dev"
    assert gh.releases["checkpoint-finetuned"] == {"settings.json": "old"}
    assert "adapter_model.safetensors" in gh.releases[tag]
    assert "development checkpoint n4800" in fs.release_title(
        where, "finetuned", dev=True
    )


def test_a_dry_run_release_writes_nothing(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({})
    where = _segment(tmp_path, SETTINGS)
    fs.release_run(where, "finetuned", dry_run=True, run=gh)
    assert not (where / fc.SUMS_FILE).exists()
    (where / fc.SUMS_FILE).write_text("kept\n")
    fs.release_run(where, "finetuned", dry_run=True, run=gh)
    assert (where / fc.SUMS_FILE).read_text() == "kept\n"
    assert gh.releases == {}


# The main run's pointer -----------------------------------------------


def test_promoting_the_main_run_writes_its_record_locally(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({})
    record = fs.promote_main(_segment(tmp_path, SETTINGS), "finetuned", run=gh)
    assert record["tag"] == "checkpoint-finetuned"
    assert record["spec"] == "slots-main4800"
    assert record["run"] == "finetuned"
    assert gh.releases == {}
    local = pointers.local_record("chronos")
    assert json.loads(local.read_text()) == record


def test_the_main_record_is_released_only_with_its_checkpoint(
    tmp_path: Path, fake_releases
) -> None:
    gh = fake_releases({})
    fs.promote_main(_segment(tmp_path, SETTINGS), "finetuned", run=gh)
    with pytest.raises(RuntimeError, match="checkpoint-finetuned"):
        fs.release_main(BRANCHES, run=gh)
    # The run's release holds another checkpoint: not promoted.
    gh.releases["checkpoint-finetuned"] = {
        fc.SUMS_FILE: "",
        "settings.json": json.dumps({"hash": "older"}),
    }
    with pytest.raises(RuntimeError, match="older"):
        fs.release_main(BRANCHES, run=gh)
    assert fc.MAIN_TAG not in gh.releases
    gh.releases["checkpoint-finetuned"]["settings.json"] = json.dumps(SETTINGS)
    fs.release_main(BRANCHES, run=gh)
    assert fc.MAIN_TAG in gh.releases


# Readers --------------------------------------------------------------


@pytest.mark.usefixtures("releases")
def test_a_staged_checkpoint_is_read_before_its_release(
    tmp_path: Path,
) -> None:
    where = _segment(tmp_path, SETTINGS)
    fs.stage(where, "slots-main4800")
    got = fc.resolve_checkpoint("slots-main4800")
    assert got.path is not None
    assert Path(got.path).parent.resolve() == where.resolve()
    assert fc.finetuned_adapter(got).is_dir()


def test_release_only_reads_the_release(
    tmp_path: Path,
    releases: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fs.stage(_segment(tmp_path, SETTINGS), "slots-main4800")
    _run_release(releases)
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    got = fc.resolve_checkpoint("checkpoint-finetuned")
    assert got.path is None
    assert got.tag == "checkpoint-finetuned"


def test_local_only_never_reads_the_release(
    releases: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run_release(releases)
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local")
    with pytest.raises(FileNotFoundError, match="local"):
        fc.resolve_checkpoint("checkpoint-finetuned")


def test_a_checkpoint_not_staged_falls_back_to_its_run_release(
    releases: Path,
) -> None:
    _run_release(releases)
    got = fc.resolve_checkpoint("checkpoint-finetuned")
    assert got.path is None
    assert got.hash == "slots-main4800"
    assert got.tag == "checkpoint-finetuned"


@pytest.mark.usefixtures("releases")
def test_latest_reads_the_local_main_record_first(
    tmp_path: Path, fake_releases
) -> None:
    where = _segment(tmp_path, SETTINGS)
    fs.stage(where, "slots-main4800")
    fs.promote_main(where, "finetuned", run=fake_releases({}))
    assert fc.latest_spec() == "slots-main4800"
    got = fc.resolve_checkpoint("latest")
    assert got.hash == "slots-main4800"
    assert got.path is not None


def test_latest_loads_the_run_s_release_its_record_names(
    releases: Path, write_release, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The released layout: one release per run, named by `chronos-main`.
    write_release(releases, "finetuned", ADAPTER, "main4800", "checkpoint")
    folder = releases / fc.MAIN_TAG
    folder.mkdir()
    record = {
        "run": "finetuned",
        "spec": "slots-main4800",
        "tag": "checkpoint-finetuned",
    }
    (folder / fc.MAIN_FILE).write_text(json.dumps(record))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    got = fc.resolve_checkpoint("latest")
    assert got.hash == "slots-main4800"
    assert got.tag == "checkpoint-finetuned"
    assert (fc.finetuned_adapter(got) / "adapter_model.safetensors").is_file()


def test_a_run_s_release_resolves_by_its_tag(
    releases: Path, write_release
) -> None:
    # A pin may name a run's release, as `realdata = "checkpoint-realdata"`.
    settings_hash = "abc"
    write_release(releases, "realdata", ADAPTER, settings_hash, "checkpoint")
    got = fc.resolve_checkpoint("checkpoint-realdata", fc.REALDATA_PREFIX)
    assert got.hash == "abc"
    assert got.tag == "checkpoint-realdata"


def test_a_pinned_spec_finds_the_run_s_release_the_main_record_names(
    releases: Path, write_release, monkeypatch: pytest.MonkeyPatch
) -> None:
    # CI resolves `latest` once and pins its spec (BDBV_CHRONOS_FT): a
    # checkpoint released only to its run's release still resolves.
    write_release(releases, "finetuned", ADAPTER, "main4800", "checkpoint")
    folder = releases / fc.MAIN_TAG
    folder.mkdir()
    record = {
        "run": "finetuned",
        "spec": "slots-main4800",
        "tag": "checkpoint-finetuned",
    }
    (folder / fc.MAIN_FILE).write_text(json.dumps(record))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    got = fc.resolve_checkpoint("slots-main4800")
    assert got.tag == "checkpoint-finetuned"
    assert (fc.finetuned_adapter(got) / "adapter_model.safetensors").is_file()


def test_a_cached_run_release_is_its_checkpoint_s(
    releases: Path,
    write_release,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `checkpoint-<run>` is replaced in place: a cached copy whose settings
    # name another checkpoint is downloaded again, even when the adapter
    # files are the same.
    monkeypatch.setattr(fc, "FINETUNED_CACHE", str(tmp_path / "cache"))
    write_release(releases, "finetuned", ADAPTER, "main4800", "checkpoint")
    got = fc.resolve_checkpoint("checkpoint-finetuned", fc.REALDATA_PREFIX)
    cached = tmp_path / "cache" / "checkpoint-finetuned"
    cached.mkdir(parents=True)
    for name, data in ADAPTER.items():
        (cached / name).write_bytes(data)
    (cached / "settings.json").write_text(json.dumps({"hash": "older"}))
    out = fc.finetuned_adapter(got)
    assert json.loads((out / "settings.json").read_text())["hash"] == "main4800"


def test_a_malformed_main_record_is_named_not_hidden(
    releases: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A record whose tag is neither its run's nor its spec's release says
    # so, rather than the pinned spec's release lacking its sums.
    folder = releases / fc.MAIN_TAG
    folder.mkdir()
    record = {"run": "finetuned", "spec": "slots-main4800", "tag": "other"}
    (folder / fc.MAIN_FILE).write_text(json.dumps(record))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    with pytest.raises(ValueError, match="other"):
        fc.resolve_checkpoint("slots-main4800")


def test_a_run_s_release_is_never_read_in_local_mode(
    releases: Path, write_release, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_release(releases, "realdata", ADAPTER, "abc", "checkpoint")
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local")
    with pytest.raises(FileNotFoundError, match="local only"):
        fc.resolve_checkpoint("checkpoint-realdata", fc.REALDATA_PREFIX)
