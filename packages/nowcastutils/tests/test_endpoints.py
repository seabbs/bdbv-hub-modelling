"""Endpoint outputs are written locally and released only on purpose.

A workflow step stages its endpoint's files under the local root.
Readers take the local copy first and fall back to the release, as the
source mode says. A release command refuses to replace an asset unless
forced, says what it would replace, and a dry run writes nothing. No test
reaches GitHub: `gh` is a stand-in (`FakeReleases`, the root conftest).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml

from nowcastutils import endpoints

REPO = "owner/repo"


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(endpoints.SOURCE_ENV, raising=False)
    monkeypatch.delenv(endpoints.ROOT_ENV, raising=False)


def _file(tmp_path: Path, name: str, text: str = "x") -> Path:
    path = tmp_path / "made" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# Settings -------------------------------------------------------------


def test_the_source_defaults_to_local_then_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert endpoints.source() == "local-then-release"
    assert endpoints.source("release") == "release"


def test_the_environment_overrides_the_configured_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local")
    assert endpoints.source("release") == "local"


def test_an_unknown_source_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="local-then-release"):
        endpoints.source("anywhere")
    monkeypatch.setenv(endpoints.SOURCE_ENV, "nowhere")
    with pytest.raises(ValueError, match="nowhere"):
        endpoints.source()


def test_the_local_root_takes_the_environment_then_the_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert endpoints.local_root() == Path(endpoints.DEFAULT_ROOT)
    assert endpoints.local_root(tmp_path / "a") == tmp_path / "a"
    monkeypatch.setenv(endpoints.ROOT_ENV, str(tmp_path / "b"))
    assert endpoints.local_root(tmp_path / "a") == tmp_path / "b"


def test_the_workflow_config_applies_outside_snakemake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A command run from the repository, or a folder in it, takes
    # workflow/config.yaml's `endpoints`, as the workflow's jobs do; the
    # environment and a caller's own value still win.
    monkeypatch.setattr(endpoints, "CONFIG", Path("workflow") / "config.yaml")
    (tmp_path / "workflow").mkdir()
    (tmp_path / "workflow" / "config.yaml").write_text(
        "endpoints:\n  source: local\n  local_root: elsewhere/ends\n"
    )
    (tmp_path / "paper").mkdir()
    monkeypatch.chdir(tmp_path / "paper")
    assert endpoints.local_root() == tmp_path / "elsewhere" / "ends"
    assert endpoints.local_dir("x") == tmp_path / "elsewhere" / "ends" / "x"
    assert endpoints.source() == "local"
    assert endpoints.local_root(tmp_path / "a") == tmp_path / "a"
    assert endpoints.source("release") == "release"
    monkeypatch.setenv(endpoints.ROOT_ENV, str(tmp_path / "b"))
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local-then-release")
    assert endpoints.local_root() == tmp_path / "b"
    assert endpoints.source() == "local-then-release"


def test_tests_never_read_the_repository_s_config() -> None:
    # The root conftest points `CONFIG` at a missing file, so editing
    # workflow/config.yaml changes no test but the one below.
    assert not endpoints.CONFIG.exists()
    assert endpoints.source() == endpoints.DEFAULT_SOURCE
    assert endpoints.local_root() == Path(endpoints.DEFAULT_ROOT)


def test_the_repository_s_config_is_read_from_inside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).parents[3]
    monkeypatch.setattr(endpoints, "CONFIG", Path("workflow") / "config.yaml")
    monkeypatch.chdir(root / "packages")
    config = yaml.safe_load((root / "workflow" / "config.yaml").read_text())
    ends = config["endpoints"]
    assert endpoints.source() == ends["source"]
    assert endpoints.local_root() == root / ends["local_root"]


# Staging and reading --------------------------------------------------


def test_staging_writes_the_files_under_the_tag_and_nothing_else(
    tmp_path: Path,
) -> None:
    made = _file(tmp_path, "data.csv", "1")
    where = endpoints.stage("thing", [made], root=tmp_path / "local")
    assert where == tmp_path / "local" / "thing"
    assert (where / "data.csv").read_text() == "1"
    # Staged again, the file is replaced in place.
    made.write_text("2")
    endpoints.stage("thing", [made], root=tmp_path / "local")
    assert (where / "data.csv").read_text() == "2"


def test_a_reader_prefers_the_local_copy(tmp_path: Path) -> None:
    root = tmp_path / "local"
    endpoints.stage("thing", [_file(tmp_path, "data.csv")], root=root)
    fetched: list[str] = []

    def fetch(tag: str, asset: str, _dest: Path) -> Path:
        fetched.append(tag)
        return _file(tmp_path, asset)

    found = endpoints.resolve("thing", "data.csv", fetch, root=root)
    assert found == root / "thing" / "data.csv"
    assert fetched == []


def test_a_reader_falls_back_to_the_release(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fetch(tag: str, asset: str, _dest: Path) -> Path:
        fetched.append(tag)
        return _file(tmp_path, asset)

    found = endpoints.resolve(
        "thing", "data.csv", fetch, root=tmp_path / "none"
    )
    assert fetched == ["thing"]
    assert found.name == "data.csv"


def test_release_only_never_reads_the_local_copy(tmp_path: Path) -> None:
    root = tmp_path / "local"
    endpoints.stage("thing", [_file(tmp_path, "data.csv")], root=root)
    fetched: list[str] = []

    def fetch(tag: str, asset: str, _dest: Path) -> Path:
        fetched.append(tag)
        return _file(tmp_path / "r", asset)

    endpoints.resolve("thing", "data.csv", fetch, mode="release", root=root)
    assert fetched == ["thing"]


def test_local_only_never_reads_the_release(tmp_path: Path) -> None:
    def fetch(_tag: str, _asset: str, _dest: Path) -> Path:
        raise AssertionError("fetched")

    with pytest.raises(FileNotFoundError, match="thing"):
        endpoints.resolve(
            "thing", "data.csv", fetch, mode="local", root=tmp_path
        )


def test_each_reader_decides_local_or_release_in_one_place() -> None:
    # The local copy where there is one, unless release only; the release
    # otherwise, unless local only, which fails with the reader's error.
    assert endpoints.reads_local(True)
    assert not endpoints.reads_local(False)
    assert not endpoints.reads_local(True, mode="release")
    assert endpoints.reads_local(True, mode="local")
    with pytest.raises(FileNotFoundError, match="no copy, and the output"):
        endpoints.reads_local(False, "no copy", mode="local")
    with pytest.raises(LookupError, match=endpoints.SOURCE_ENV):
        endpoints.reads_local(False, "none", mode="local", error=LookupError)


def test_gh_release_runs_against_the_repository() -> None:
    seen = []

    def run(command, **kw):  # type: ignore[no-untyped-def]
        seen.append((command, kw))
        return subprocess.CompletedProcess(command, 0, "", "")

    endpoints.gh_release(run, REPO, "view", "thing")
    assert seen == [
        (
            ["gh", "release", "view", "thing", "-R", REPO],
            {"capture_output": True, "text": True},
        )
    ]


# Releasing ------------------------------------------------------------


def test_a_new_release_is_created_with_its_files(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({})
    files = [_file(tmp_path, "a.csv", "1"), _file(tmp_path, "b.csv", "2")]
    endpoints.release("thing", files, repo=REPO, title="Thing", run=gh)
    assert gh.releases["thing"] == {"a.csv": "1", "b.csv": "2"}
    create = next(c for c in gh.calls if c[2] == "create")
    assert "--latest=false" in create


def test_a_failed_release_view_is_not_a_missing_release(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    # Only "release not found" means missing; any other failure (no
    # token, no network) stops before anything is created.
    gh = fake_releases({})

    def run(command, **kw):  # type: ignore[no-untyped-def]
        if command[2] == "view":
            return subprocess.CompletedProcess(command, 1, "", "HTTP 401")
        return gh(command, **kw)

    with pytest.raises(RuntimeError, match="401"):
        endpoints.release(
            "thing", [_file(tmp_path, "a.csv")], repo=REPO, run=run
        )
    assert [c for c in gh.calls if c[:3] == ["gh", "release", "create"]] == []


def test_new_assets_join_a_release_without_force(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "1"}})
    endpoints.release(
        "thing", [_file(tmp_path, "b.csv", "2")], repo=REPO, run=gh
    )
    assert gh.releases["thing"] == {"a.csv": "1", "b.csv": "2"}
    upload = next(c for c in gh.calls if c[2] == "upload")
    assert "--clobber" not in upload


def test_an_existing_asset_is_never_replaced_without_force(
    fake_releases, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "old"}})
    with pytest.raises(endpoints.ReleaseExistsError, match=r"a\.csv"):
        endpoints.release(
            "thing", [_file(tmp_path, "a.csv", "new")], repo=REPO, run=gh
        )
    assert gh.releases["thing"] == {"a.csv": "old"}
    assert not [c for c in gh.calls if c[2] in ("upload", "create", "edit")]
    assert "FORCE" in capsys.readouterr().err


def test_force_replaces_an_asset_and_says_so(
    fake_releases, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "old"}})
    endpoints.release(
        "thing",
        [_file(tmp_path, "a.csv", "new")],
        repo=REPO,
        force=True,
        run=gh,
    )
    assert gh.releases["thing"] == {"a.csv": "new"}
    upload = next(c for c in gh.calls if c[2] == "upload")
    assert "--clobber" in upload
    assert "replace thing/a.csv" in capsys.readouterr().out


def test_a_dry_run_changes_nothing(
    fake_releases, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:  # type: ignore[no-untyped-def]
    for releases in ({}, {"thing": {"a.csv": "old"}}):
        gh = fake_releases(dict(releases))
        endpoints.release(
            "thing",
            [_file(tmp_path, "a.csv", "new")],
            repo=REPO,
            force=True,
            dry_run=True,
            run=gh,
        )
        assert gh.releases == releases
        assert {c[2] for c in gh.calls} <= {"view"}
    assert "dry run" in capsys.readouterr().out


def test_a_dry_run_without_force_previews_a_replacement(
    fake_releases, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:  # type: ignore[no-untyped-def]
    # A preview is not a request to replace: it says what would be
    # replaced and that FORCE=1 is needed, and succeeds.
    gh = fake_releases({"thing": {"a.csv": "old"}})
    plan = endpoints.release(
        "thing",
        [_file(tmp_path, "a.csv", "new")],
        repo=REPO,
        dry_run=True,
        run=gh,
    )
    assert plan == ["replace thing/a.csv"]
    assert gh.releases["thing"] == {"a.csv": "old"}
    out = capsys.readouterr()
    assert "dry run: would replace thing/a.csv" in out.out
    assert "FORCE=1" in out.err


def test_the_command_line_releases_a_staged_folder(
    fake_releases, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "old"}})
    root = tmp_path / "local"
    endpoints.stage("thing", [_file(tmp_path, "a.csv", "new")], root=root)
    monkeypatch.setattr(endpoints.subprocess, "run", gh)
    argv = ["release", "thing", "--repo", REPO, "--root", str(root)]
    assert endpoints.main(argv) == 1
    assert gh.releases["thing"] == {"a.csv": "old"}
    assert endpoints.main([*argv, "--dry-run", "--force"]) == 0
    assert gh.releases["thing"] == {"a.csv": "old"}
    assert endpoints.main([*argv, "--force"]) == 0
    assert gh.releases["thing"] == {"a.csv": "new"}


def test_an_exact_release_drops_assets_not_released_again(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    # A run's release holds its reported checkpoint only: a forced
    # re-release leaves no file of the checkpoint before.
    gh = fake_releases({"thing": {"a.csv": "old", "held-out.json": "x"}})
    new = [_file(tmp_path, "a.csv", "new")]
    endpoints.release(
        "thing", new, repo=REPO, force=True, exact=True, dry_run=True, run=gh
    )
    assert set(gh.releases["thing"]) == {"a.csv", "held-out.json"}
    with pytest.raises(endpoints.ReleaseExistsError):
        endpoints.release("thing", new, repo=REPO, exact=True, run=gh)
    endpoints.release("thing", new, repo=REPO, force=True, exact=True, run=gh)
    assert gh.releases["thing"] == {"a.csv": "new"}


def test_the_command_line_fails_cleanly_with_nothing_staged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No files and no staged folder (or an empty one): a one-line error
    # and exit code 2, not a traceback.
    root = tmp_path / "local"
    argv = ["release", "thing", "--repo", REPO, "--root", str(root)]
    assert endpoints.main(argv) == 2
    (root / "thing").mkdir(parents=True)
    assert endpoints.main(argv) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 2
    assert all("thing" in line for line in err)


def test_notes_are_edited_only_when_given(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "1"}})
    endpoints.release(
        "thing", [_file(tmp_path, "b.csv", "2")], repo=REPO, run=gh
    )
    assert not [c for c in gh.calls if c[2] == "edit"]
    endpoints.release(
        "thing", [_file(tmp_path, "c.csv")], repo=REPO, notes="", run=gh
    )
    edit = next(c for c in gh.calls if c[2] == "edit")
    assert edit[edit.index("--notes") + 1] == ""


def test_a_given_title_replaces_an_existing_release_s(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    # A development release names its checkpoint in the title, which
    # changes each time it is replaced.
    gh = fake_releases({"thing": {"a.csv": "1"}})
    endpoints.release(
        "thing",
        [_file(tmp_path, "b.csv")],
        repo=REPO,
        title="n6400",
        notes="n",
        run=gh,
    )
    edit = next(c for c in gh.calls if c[2] == "edit")
    assert edit[edit.index("--title") + 1] == "n6400"
    gh.calls.clear()
    endpoints.release("thing", [_file(tmp_path, "c.csv")], repo=REPO, run=gh)
    assert not [c for c in gh.calls if c[2] == "edit"]


def test_a_failed_notes_edit_fails_the_release(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    gh = fake_releases({"thing": {"a.csv": "1"}})

    def run(command, **kw):  # type: ignore[no-untyped-def]
        if command[2] == "edit":
            return subprocess.CompletedProcess(command, 1, "", "HTTP 403")
        return gh(command, **kw)

    with pytest.raises(RuntimeError, match="403"):
        endpoints.release(
            "thing", [_file(tmp_path, "b.csv")], repo=REPO, notes="n", run=run
        )


def test_gh_assets_and_gh_download_map_a_missing_release(
    fake_releases, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    # "Not found" is a missing release or asset, in one place; any other
    # failure is an error.
    gh = fake_releases({"thing": {"a.csv": "1"}})
    assert endpoints.gh_assets(gh, REPO, "thing") == {"a.csv"}
    with pytest.raises(FileNotFoundError):
        endpoints.gh_assets(gh, REPO, "other")
    with pytest.raises(FileNotFoundError):
        endpoints.gh_download(gh, REPO, "thing", "b.csv", tmp_path)
    with pytest.raises(FileNotFoundError):
        endpoints.gh_download(gh, REPO, "other", "a.csv", tmp_path)
    got = endpoints.gh_download(gh, REPO, "thing", "a.csv", tmp_path)
    assert got == tmp_path / "a.csv"
    assert gh.calls[-1][-5:-2] == ["-O", str(got), "--clobber"]

    def broken(command, **_kw):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(command, 1, "", "HTTP 401")

    with pytest.raises(RuntimeError, match="401"):
        endpoints.gh_assets(broken, REPO, "thing")
    with pytest.raises(RuntimeError, match="401"):
        endpoints.gh_download(broken, REPO, "thing", "a.csv", tmp_path)
