"""Checkpoints are staged under one name and released only by run.

A checkpoint is staged locally as `checkpoint-<spec>` (`staged_name`)
and released only as its run's `checkpoint-<run>` or a hub round's
`foundation-hub-submission-<date>`. A reader never derives a release
from a settings hash: the only release it takes that is not named in
the spec is the main run's, when it holds the checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nowcastfoundation import forecaster as fc

ADAPTER = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "releases"
    root.mkdir()
    monkeypatch.setattr(fc, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(fc, "RETRY_SECONDS", (0, 0, 0))
    fc.resolve_checkpoint.cache_clear()
    yield root
    fc.resolve_checkpoint.cache_clear()


def test_a_checkpoint_is_staged_under_its_spec() -> None:
    assert fc.staged_name("abc") == "checkpoint-abc"
    assert fc.staged_name("slots-abc") == "checkpoint-slots-abc"


@pytest.mark.parametrize(("spec", "realdata"), [("abc", False), ("abc", True)])
def test_a_settings_hash_never_reads_a_release_of_its_staged_name(
    releases: Path, write_release, spec: str, realdata: bool
) -> None:
    write_release(releases, "abc", ADAPTER, "abc")
    with pytest.raises(FileNotFoundError, match="checkpoint-<run>"):
        fc.resolve_checkpoint(spec, realdata)


def test_a_settings_hash_reads_the_main_run_s_release(
    releases: Path, write_release
) -> None:
    write_release(releases, "finetuned", ADAPTER, "abc", series_bias=True)
    got = fc.resolve_checkpoint("slots-abc")
    assert got.tag == "checkpoint-finetuned"
    assert got.hash == "slots-abc"


def test_a_checkpoint_s_repr_is_its_hash_and_sums() -> None:
    # The repr keys stored fits: where the checkpoint is read from is
    # left out of it.
    sums = (("adapter_config.json", "a"), ("adapter_model.safetensors", "b"))
    plain = fc.Checkpoint("abc", sums)
    for where in (
        fc.Checkpoint("abc", sums, path="/x"),
        fc.Checkpoint("abc", sums, hub=("org/x", "v1")),
        fc.Checkpoint("abc", sums, release="checkpoint-finetuned"),
    ):
        assert repr(where) == repr(plain)
        assert where == plain
    assert repr(plain) == f"Checkpoint(hash='abc', sha256={sums!r})"
    assert plain.tag == "checkpoint-abc"
