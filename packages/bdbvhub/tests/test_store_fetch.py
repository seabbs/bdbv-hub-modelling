"""A fit store made locally is read before the store artifact.

`bdbvhub.store.fetch` copies the store under the local root
(`<root>/fit-store`, `nowcastutils.endpoints`) into the checkout, as the
output source says, and fetches the artifact otherwise.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bdbvhub.store import fetch
from nowcastutils import endpoints


def _local_store() -> Path:
    store = endpoints.local_dir(fetch.LOCAL)
    (store / "m" / "2026-01-01").mkdir(parents=True)
    (store / "m" / "2026-01-01" / "k.json.gz").write_text("fit")
    return store


def test_a_local_store_is_read_first(tmp_path: Path) -> None:
    _local_store()
    where = tmp_path / "checkout"
    (where / "old").mkdir(parents=True)

    def remote(*_: object) -> int:
        raise AssertionError("fetched the artifact")

    assert fetch.fetch(where, remote=remote) == 0
    assert (where / "m" / "2026-01-01" / "k.json.gz").read_text() == "fit"
    assert not (where / "old").exists()


def test_with_no_local_store_the_artifact_is_fetched(tmp_path: Path) -> None:
    asked = []
    assert (
        fetch.fetch(tmp_path, ("site",), remote=lambda *a: asked.append(a) or 0)
        == 0
    )
    assert asked == [(tmp_path, ("site",))]


def test_release_only_fetches_the_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _local_store()
    monkeypatch.setenv(endpoints.SOURCE_ENV, "release")
    asked = []
    fetch.fetch(tmp_path, remote=lambda *a: asked.append(a) or 0)
    assert asked


def test_local_only_never_fetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(endpoints.SOURCE_ENV, "local")

    def remote(*_: object) -> int:
        raise AssertionError("fetched the artifact")

    assert fetch.fetch(tmp_path, remote=remote) == 1


def test_the_local_store_in_place_is_kept() -> None:
    store = _local_store()
    assert fetch.fetch(store, remote=lambda *_: 1) == 0
    assert (store / "m" / "2026-01-01" / "k.json.gz").read_text() == "fit"


@pytest.mark.parametrize("nested", ["inside", "around"])
def test_a_folder_inside_or_around_the_local_store_is_refused(
    nested: str,
) -> None:
    # Replacing it would delete the local store, or copy it into itself.
    store = _local_store()
    where = store / "m" if nested == "inside" else store.parent
    assert fetch.fetch(where, remote=lambda *_: 1) == 1
    assert (store / "m" / "2026-01-01" / "k.json.gz").read_text() == "fit"
