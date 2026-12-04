"""Checkpoints are read under the current release names only.

A checkpoint is staged locally under its own name and released only as
its run's `checkpoint-<run>` or a hub round's
`foundation-hub-submission-<date>`. A reader never derives a release
from a settings hash (`chronos-ft-<hash>`, `chronos-slots-<hash>`,
`realdata-ft-<hash>`): the only release it takes that is not named in
the spec is the one the `chronos-main` record names.
"""

from __future__ import annotations

import json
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


@pytest.mark.parametrize(
    "tag", ["chronos-ft-abc", "chronos-slots-abc", "realdata-ft-abc"]
)
def test_a_record_naming_an_old_release_is_refused(tag: str) -> None:
    with pytest.raises(ValueError, match=tag):
        fc.recorded_checkpoint(tag)


@pytest.mark.parametrize(
    ("spec", "prefix", "old"),
    [
        ("abc", "chronos-ft", "chronos-ft"),
        ("slots-abc", "chronos-ft", "chronos-slots"),
        ("abc", "realdata-ft", "realdata-ft"),
    ],
)
def test_a_settings_hash_never_reads_its_old_release(
    releases: Path, write_release, spec: str, prefix: str, old: str
) -> None:
    write_release(releases, "abc", ADAPTER, "abc", old)
    with pytest.raises(FileNotFoundError, match="checkpoint-<run>"):
        fc.resolve_checkpoint(spec, prefix)


def test_a_settings_hash_reads_the_run_release_the_main_record_names(
    releases: Path, write_release
) -> None:
    write_release(releases, "finetuned", ADAPTER, "abc", "checkpoint")
    main = releases / fc.MAIN_TAG
    main.mkdir()
    (main / fc.MAIN_FILE).write_text(
        json.dumps(
            {"run": "finetuned", "spec": "slots-abc",
             "tag": "checkpoint-finetuned"}
        )
    )  # fmt: skip
    got = fc.resolve_checkpoint("slots-abc")
    assert got.tag == "checkpoint-finetuned"
