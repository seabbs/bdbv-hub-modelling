"""Each key endpoint's stable release names its current version.

`<endpoint>-main` holds `main.json`, which names the version's own
release. Promoting writes the record under the local root only; releasing
it is a command of its own, from a commit on a configured branch, for a
version that is released, and replaces an older record only when forced.
Readers take the local record first, then the release, and never guess a
newest release. No test reaches GitHub: `gh` and `git` are a stand-in
(`FakeReleases`, the root conftest).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nowcastutils import endpoints, pointers

REPO = "owner/repo"


@pytest.fixture(autouse=True)
def local_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    root = tmp_path / "endpoints"
    monkeypatch.setenv(endpoints.ROOT_ENV, str(root))
    monkeypatch.delenv(endpoints.SOURCE_ENV, raising=False)
    return root


def _promote(gh, target="thing-abc", **kw):  # type: ignore[no-untyped-def]
    args = {
        "hash": "abc123",
        "produced_by": "rule make_thing",
        "title": "Thing, main",
        "run": gh,
    }
    return pointers.promote("thing", target, **{**args, **kw})


def _release(gh, **kw):  # type: ignore[no-untyped-def]
    args = {"branches": ("main", "next"), "repo": REPO, "run": gh}
    return pointers.release("thing", **{**args, **kw})


def test_the_pointer_tag_is_the_endpoint_s_main() -> None:
    assert pointers.tag("chronos") == "chronos-main"
    assert pointers.tag("paper-germany") == "paper-germany-main"


def test_promoting_writes_the_record_locally_and_uploads_nothing(
    fake_releases, local_root: Path
) -> None:
    gh = fake_releases({"thing-abc": {"data.tar.gz": ""}})
    record = _promote(gh, extra={"run": "finetuned"})
    assert record["endpoint"] == "thing"
    assert record["tag"] == "thing-abc"
    assert record["hash"] == "abc123"
    assert record["commit"] == gh.head
    assert record["produced_by"] == "rule make_thing"
    assert record["run"] == "finetuned"
    assert record["promoted_at"]
    local = local_root / "thing-main" / pointers.ASSET
    assert json.loads(local.read_text()) == record
    assert "thing-main" not in gh.releases
    assert all(c[0] == "git" for c in gh.calls)
    assert pointers.read("thing", REPO, run=gh)["tag"] == "thing-abc"


def test_releasing_uploads_the_local_record(fake_releases) -> None:
    gh = fake_releases({"thing-abc": {"data.tar.gz": ""}})
    record = _promote(gh)
    _release(gh, needs="data.tar.gz")
    stored = json.loads(gh.releases["thing-main"][pointers.ASSET])
    assert stored == record
    create = next(c for c in gh.calls if c[2] == "create")
    assert "--latest=false" in create
    # A later version replaces the record only when forced.
    gh.releases["thing-def"] = {"data.tar.gz": ""}
    _promote(gh, "thing-def")
    with pytest.raises(endpoints.ReleaseExistsError):
        _release(gh)
    assert pointers.read("thing", REPO, run=gh, mode="release")["tag"] == (
        "thing-abc"
    )
    _release(gh, force=True)
    upload = [c for c in gh.calls if c[2] == "upload"]
    assert "--clobber" in upload[-1]
    assert pointers.read("thing", REPO, run=gh, mode="release")["tag"] == (
        "thing-def"
    )


def test_a_dry_run_releases_nothing(fake_releases) -> None:
    gh = fake_releases({"thing-abc": {}})
    _promote(gh)
    _release(gh, dry_run=True)
    assert "thing-main" not in gh.releases


def test_an_unreleased_version_is_never_released(fake_releases) -> None:
    gh = fake_releases({})
    _promote(gh)
    with pytest.raises(RuntimeError, match="thing-abc"):
        _release(gh)
    # Released without the asset its readers need.
    gh = fake_releases({"thing-abc": {}})
    with pytest.raises(RuntimeError, match=r"data\.tar\.gz"):
        _release(gh, needs="data.tar.gz")
    assert "thing-main" not in gh.releases


def test_a_record_is_released_only_when_its_version_holds_its_hash(
    fake_releases,
) -> None:  # type: ignore[no-untyped-def]
    # The release `thing-abc` was replaced since the record was written:
    # its settings name another hash, so the record would point at a
    # version the release no longer holds.
    gh = fake_releases({"thing-abc": {"settings.json": '{"hash": "other"}'}})
    _promote(gh)
    for dry_run in (True, False):
        with pytest.raises(RuntimeError, match="other"):
            _release(gh, verify="settings.json", dry_run=dry_run)
    assert "thing-main" not in gh.releases
    # Without the asset to compare, nothing is released either.
    gh.releases["thing-abc"] = {}
    with pytest.raises(RuntimeError, match=r"settings\.json"):
        _release(gh, verify="settings.json")
    gh.releases["thing-abc"] = {"settings.json": '{"hash": "abc123"}'}
    _release(gh, verify="settings.json")
    assert "thing-main" in gh.releases


def test_nothing_promoted_is_never_released(fake_releases) -> None:
    gh = fake_releases({"thing-abc": {}})
    with pytest.raises(LookupError, match="promote"):
        _release(gh)


def test_only_a_commit_on_a_configured_branch_is_released(
    fake_releases,
) -> None:
    gh = fake_releases({"thing-abc": {}}, branches=("feature",))
    _promote(gh)
    with pytest.raises(RuntimeError, match="main, next"):
        _release(gh)
    assert "thing-main" not in gh.releases
    with pytest.raises(RuntimeError, match="no branch"):
        _release(gh, branches=())
    gh = fake_releases({"thing-abc": {}}, branches=("next",))
    _release(gh)
    assert "thing-main" in gh.releases


def test_a_missing_pointer_fails_rather_than_guess(fake_releases) -> None:
    # A newer version's release is never taken without the pointer.
    gh = fake_releases({"thing-abc": {}, "thing-def": {}})
    with pytest.raises(LookupError, match="thing-main"):
        pointers.read("thing", REPO, run=gh)
    gh.releases["thing-main"] = {}
    with pytest.raises(LookupError, match=pointers.ASSET):
        pointers.read("thing", REPO, run=gh)


def test_local_only_never_reads_the_release(fake_releases) -> None:
    record = json.dumps({"tag": "thing-abc"})
    gh = fake_releases({"thing-main": {pointers.ASSET: record}})
    with pytest.raises(LookupError, match="local"):
        pointers.read("thing", REPO, run=gh, mode="local")
    assert pointers.read("thing", REPO, run=gh)["tag"] == "thing-abc"


def test_a_record_that_names_no_release_fails(fake_releases) -> None:
    gh = fake_releases({"thing-main": {pointers.ASSET: json.dumps({})}})
    with pytest.raises(ValueError, match="names no release"):
        pointers.read("thing", REPO, run=gh)
