"""A fine-tuned adapter loads only if it was trained on Chronos-3.

Its `adapter_config.json` names the model it was trained on
(`base_model_name_or_path`). One of another model, such as Chronos-2,
is refused before any weight loads, naming where it was read from.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation.backends import chronos3 as b3


def _adapter(base: str | None) -> dict[str, bytes]:
    config = {} if base is None else {"base_model_name_or_path": base}
    return {
        "adapter_config.json": json.dumps(config).encode(),
        "adapter_model.safetensors": b"weights",
    }


def _checkpoint(files: dict[str, bytes]) -> fc.Checkpoint:
    return fc.Checkpoint(
        "abc",
        tuple(
            (name, hashlib.sha256(data).hexdigest())
            for name, data in files.items()
        ),
    )


@pytest.fixture
def releases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty fake release store and an empty adapter cache."""
    root = tmp_path / "releases"
    root.mkdir()
    monkeypatch.setattr(fc, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(fc, "FINETUNED_CACHE", str(tmp_path / "cache"))
    return root


@pytest.mark.parametrize("size", b3.SIZES)
def test_a_chronos3_adapter_loads(
    releases: Path, write_release, size: str
) -> None:
    files = _adapter(b3.MODELS[size])
    write_release(releases, "abc", files, "abc")
    adapter = fc.finetuned_adapter(_checkpoint(files))
    assert (adapter / "adapter_model.safetensors").is_file()


def test_a_chronos2_adapter_is_refused(releases: Path, write_release) -> None:
    files = _adapter("amazon/chronos-2")
    write_release(releases, "abc", files, "abc")
    with pytest.raises(
        ValueError,
        match=r"checkpoint-abc.*amazon/chronos-2.*not a Chronos-3 adapter",
    ):
        fc.finetuned_adapter(_checkpoint(files))


def test_a_cached_chronos2_adapter_is_refused_again(
    releases: Path, write_release
) -> None:
    files = _adapter("amazon/chronos-2")
    write_release(releases, "abc", files, "abc")
    for _ in range(2):
        with pytest.raises(ValueError, match="not a Chronos-3 adapter"):
            fc.finetuned_adapter(_checkpoint(files))


def test_an_adapter_naming_no_base_model_is_refused(
    releases: Path, write_release
) -> None:
    files = _adapter(None)
    write_release(releases, "abc", files, "abc")
    with pytest.raises(ValueError, match="names no base model"):
        fc.finetuned_adapter(_checkpoint(files))


def test_a_local_chronos2_adapter_is_refused(tmp_path: Path) -> None:
    files = _adapter("amazon/chronos-2")
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    checkpoint = fc.Checkpoint(
        "abc", _checkpoint(files).sha256, path=str(tmp_path)
    )
    with pytest.raises(
        ValueError, match=f"{re.escape(str(tmp_path))}.*amazon/chronos-2"
    ):
        fc.finetuned_adapter(checkpoint)
