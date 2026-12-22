"""Publishing a fine-tuned checkpoint to the Hugging Face Hub, offline.

The Hub is never reached: uploads go to a fake `huggingface_hub.HfApi`.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation import hubpublish as hp
from nowcastfoundation.modelcard import CARD_FILE, NOT_EVALUATED

SETTINGS = {
    "hash": "abc123",
    "series_bias": {"pairs": "same place"},
    "lora": {"r": 8, "alpha": 16},
    "n_outbreaks": 100,
}

CHRONOS3_CONFIG = json.dumps(
    {"base_model_name_or_path": "amazon/chronos-3-base"}
).encode()
"""A Chronos-3 adapter's adapter_config.json."""


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    """A verified checkpoint folder with its validation losses."""
    folder = tmp_path / "train" / "n100"
    adapter = folder / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_bytes(CHRONOS3_CONFIG)
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (folder / "settings.json").write_text(json.dumps(SETTINGS))
    (folder / "held-out.json").write_text(
        json.dumps({"held_out_loss": 0.3, "held_out_loss_start": 0.7})
    )
    return folder


def test_the_folder_reads_back_as_the_checkpoint(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = hp.build_folder(checkpoint, tmp_path / "hf")
    names = {p.name for p in folder.iterdir()}
    assert names == {
        *fc.ADAPTER_FILES,
        "settings.json",
        fc.SUMS_FILE,
        CARD_FILE,
    }
    # The Hub reader takes it as the checkpoint the folder came from.
    monkeypatch.setattr(
        fc, "_hub_file", lambda _repo, _rev, name: folder / name
    )
    fc.hub_checkpoint.cache_clear()
    got = fc.hub_checkpoint("org/m", "slots-abc123")
    assert got == fc.local_checkpoint(checkpoint)
    assert fc.finetuned_adapter(got) == folder


def test_the_card_reports_what_the_checkpoint_has(
    checkpoint: Path, tmp_path: Path
) -> None:
    scores = pd.DataFrame(
        {
            "study": ["BDBV"],
            "target": ["weekly"],
            "model": ["fine-tuned"],
            "reference": ["randomwalknowcast"],
            "metric": ["CRPS"],
            "relative": [0.9],
        }
    )
    card = (
        hp.build_folder(checkpoint, tmp_path / "hf", scores) / CARD_FILE
    ).read_text()
    assert "0.30" in card
    assert "| BDBV | weekly | fine-tuned |" in card
    # No 7-day check was run for this checkpoint.
    assert card.count(NOT_EVALUATED) == 1


def test_a_dry_run_writes_the_folder_only(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_upload(*_: object) -> str:
        raise AssertionError("a dry run uploaded")

    monkeypatch.setattr(hp, "upload", no_upload)
    out = tmp_path / "huggingface.json"
    assert hp.main([str(checkpoint), str(out), "--dry-run"]) == 0
    record = json.loads(out.read_text())
    assert record == {
        "folder": str(checkpoint / "huggingface"),
        "tag": "slots-abc123",
        "repo": "seabbs/chronos-3-base-nowcast",
        "dry_run": True,
    }


@pytest.mark.parametrize("size", ["tiny", "mini", "base"])
def test_the_repository_is_the_checkpoint_s_size_s(size: str) -> None:
    want = f"seabbs/chronos-3-{size}-nowcast"
    assert hp.repository({"size": size}) == want
    # The base model it records is what the adapter is of.
    assert hp.repository({"chronos_model": f"amazon/chronos-3-{size}"}) == want


@pytest.mark.parametrize(
    "settings", [{"size": "small"}, {"chronos_model": "amazon/other"}]
)
def test_a_size_with_no_repository_has_none(settings: dict[str, str]) -> None:
    assert hp.repository(settings) == ""


def test_an_upload_of_a_size_with_no_repository_is_refused(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(hp.HF_TOKEN_ENV, "hf_secret")
    monkeypatch.setattr(hp, "upload", lambda *_: pytest.fail("uploaded"))
    (checkpoint / "settings.json").write_text(
        json.dumps({**SETTINGS, "size": "small"})
    )
    with pytest.raises(SystemExit):
        hp.main([str(checkpoint), str(tmp_path / "o.json")])


@pytest.mark.parametrize("dry", [[], ["--dry-run"]])
def test_a_real_data_checkpoint_is_refused(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dry: list[str],
) -> None:
    monkeypatch.setenv(hp.HF_TOKEN_ENV, "hf_secret")
    monkeypatch.setattr(hp, "upload", lambda *_: pytest.fail("uploaded"))
    (checkpoint / "settings.json").write_text(
        json.dumps({**SETTINGS, "data": "real"})
    )
    with pytest.raises(ValueError, match="real data"):
        hp.main([str(checkpoint), str(tmp_path / "o.json"), *dry])
    assert not (checkpoint / "huggingface").exists()


class _Api:
    """A fake `HfApi` recording its calls."""

    calls: ClassVar[list[tuple[str, tuple, dict]]] = []
    tags: ClassVar[list[str]] = []

    def __init__(self, token: str) -> None:
        self.calls.append(("init", (), {"token": token}))

    def create_repo(self, *args: object, **kwargs: object) -> None:
        self.calls.append(("create_repo", args, kwargs))

    def list_repo_refs(
        self, *args: object, **kwargs: object
    ) -> types.SimpleNamespace:
        self.calls.append(("list_repo_refs", args, kwargs))
        return types.SimpleNamespace(
            tags=[types.SimpleNamespace(name=t) for t in self.tags]
        )

    def upload_folder(self, **kwargs: object) -> types.SimpleNamespace:
        self.calls.append(("upload_folder", (), kwargs))
        return types.SimpleNamespace(oid="c0ffee")

    def create_tag(self, *args: object, **kwargs: object) -> None:
        self.calls.append(("create_tag", args, kwargs))


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> type[_Api]:
    _Api.calls = []
    _Api.tags = []
    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = _Api  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    return _Api


def test_an_upload_is_a_tagged_revision(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    api: type[_Api],
) -> None:
    monkeypatch.setenv(hp.HF_TOKEN_ENV, "hf_secret")
    out = tmp_path / "huggingface.json"
    assert hp.main([str(checkpoint), str(out)]) == 0
    record = json.loads(out.read_text())
    assert record["revision"] == "c0ffee"
    assert record["repo"] == "seabbs/chronos-3-base-nowcast"
    calls = {name: (args, kwargs) for name, args, kwargs in api.calls}
    assert (
        calls["upload_folder"][1]["repo_id"] == "seabbs/chronos-3-base-nowcast"
    )
    assert calls["create_tag"][1]["tag"] == "slots-abc123"
    assert calls["create_tag"][1]["revision"] == "c0ffee"
    # The token is used, never written out.
    assert calls["init"][1]["token"] == "hf_secret"
    assert "hf_secret" not in out.read_text()
    assert "hf_secret" not in capsys.readouterr().out


def test_an_upload_needs_a_token(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api: type[_Api],
) -> None:
    monkeypatch.delenv(hp.HF_TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit):
        hp.main([str(checkpoint), str(tmp_path / "o.json")])
    assert not api.calls


def test_a_published_revision_never_moves(
    checkpoint: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api: type[_Api],
) -> None:
    # The checkpoint's tag is on the Hub already: nothing is committed,
    # so the repository's head stays where it was.
    monkeypatch.setenv(hp.HF_TOKEN_ENV, "hf_secret")
    api.tags = ["slots-abc123"]
    with pytest.raises(ValueError, match="slots-abc123"):
        hp.main([str(checkpoint), str(tmp_path / "o.json")])
    names = [name for name, _, _ in api.calls]
    assert "upload_folder" not in names
    assert "create_tag" not in names


def test_the_card_reads_the_7_day_check_the_workflow_writes(
    checkpoint: Path, tmp_path: Path
) -> None:
    # rules/evaluate.smk's `seven-day.json` holds the check under
    # `seven_day`, beside the device and time it took
    # (workflow/scripts/evaluate_offloaded.py).
    check = {
        "ratio": 1.0008,
        "inside90": 0.8958,
        "rough": 0.061,
        "rough_truth": 0.101,
        "rough_ratio": 0.605,
        "n": 24575,
    }
    (checkpoint / hp.SEVEN_DAY_FILE).write_text(
        json.dumps({"seven_day": check, "device": "cpu", "seconds": 519.6})
    )
    card = (
        hp.build_folder(checkpoint, tmp_path / "hf") / CARD_FILE
    ).read_text()
    assert "90% of the daily sums" in card
    assert "24,575 steps" in card or "24575 steps" in card
    section = card.split("### 7-day check", 1)[1].split("###", 1)[0]
    assert NOT_EVALUATED not in section


def test_the_card_links_the_checkpoints_doi_it_is_given(
    checkpoint: Path, tmp_path: Path
) -> None:
    out = tmp_path / "huggingface.json"
    argv = [str(checkpoint), str(out), "--dry-run"]
    assert hp.main([*argv, "--checkpoints-doi", "10.5281/zenodo.99"]) == 0
    card = (checkpoint / "huggingface" / "README.md").read_text()
    assert "https://doi.org/10.5281/zenodo.99" in card


def test_the_card_links_the_dataset_it_is_given(
    checkpoint: Path, tmp_path: Path
) -> None:
    out = tmp_path / "huggingface.json"
    argv = [str(checkpoint), str(out), "--dry-run"]
    assert hp.main([*argv, "--dataset", "org/sims"]) == 0
    card = (checkpoint / "huggingface" / "README.md").read_text()
    assert "https://huggingface.co/datasets/org/sims" in card
