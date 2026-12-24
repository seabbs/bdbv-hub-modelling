"""Publishing a fine-tuned checkpoint to the Hugging Face Hub, offline.

The Hub is never reached: uploads go to a fake `huggingface_hub.HfApi`.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, ClassVar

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
        *hp.ENDPOINT_FILES,
    }
    # The Hub reader takes it as the checkpoint the folder came from.
    monkeypatch.setattr(
        fc, "_hub_file", lambda _repo, _rev, name: folder / name
    )
    fc.hub_checkpoint.cache_clear()
    got = fc.hub_checkpoint("org/m", "slots-abc123")
    assert got == fc.local_checkpoint(checkpoint)
    assert fc.finetuned_adapter(got) == folder


@pytest.mark.parametrize(
    ("task", "want"),
    [({"task_type": None}, {}), ({"task_type": "X"}, {"task_type": "X"})],
)
def test_an_empty_task_type_is_not_published(
    checkpoint: Path, tmp_path: Path, task: dict[str, Any], want: dict[str, Any]
) -> None:
    # The Hub warns of a null one on the model's page.
    saved = checkpoint / "finetuned-ckpt/adapter_config.json"
    saved.write_text(json.dumps({"r": 8, **task}))
    before = saved.read_bytes()
    folder = hp.build_folder(checkpoint, tmp_path / "hf")
    published = (folder / saved.name).read_bytes()
    assert json.loads(published) == {"r": 8, **want}
    sums = (folder / fc.SUMS_FILE).read_text()
    assert f"{hashlib.sha256(published).hexdigest()}  {saved.name}" in sums
    assert saved.read_bytes() == before


def _scores(settings_hash: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hash": [settings_hash],
            "study": ["BDBV"],
            "description": ["Weekly cases."],
            "level": ["National"],
            "origins": [6],
            "part": ["nowcast"],
            "reference": ["randomwalknowcast"],
            "scale": ["count"],
            "relative": [0.9],
        }
    )


def test_the_card_reports_what_the_checkpoint_has(
    checkpoint: Path, tmp_path: Path
) -> None:
    scores = _scores(SETTINGS["hash"])
    card = (
        hp.build_folder(checkpoint, tmp_path / "hf", scores) / CARD_FILE
    ).read_text()
    assert "0.30" in card
    assert "**Real data (BDBV):**" in card
    # No 7-day check was run for this checkpoint.
    assert card.count(NOT_EVALUATED) == 1


def test_the_card_never_shows_another_checkpoint_s_scores(
    checkpoint: Path, tmp_path: Path
) -> None:
    scores = _scores("another")
    card = (
        hp.build_folder(checkpoint, tmp_path / "hf", scores) / CARD_FILE
    ).read_text()
    assert "BDBV" not in card.split("## Results")[1].split("## ")[0]
    assert "**Real data:** not scored yet." in card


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
    files: ClassVar[dict[str, str]] = {}
    """`sha256sums.txt` by revision."""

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

    def hf_hub_download(self, _repo: str, name: str, **kwargs: object) -> str:
        assert name == "sha256sums.txt"
        path = Path(tempfile.mkdtemp()) / name
        path.write_text(self.files[str(kwargs["revision"])])
        return str(path)

    def create_commit(self, repo: str, **kwargs: object) -> object:
        self.calls.append(("create_commit", (repo,), kwargs))
        return types.SimpleNamespace(oid="ca4d")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> type[_Api]:
    _Api.calls = []
    _Api.tags = []
    _Api.files = {}
    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = _Api  # type: ignore[attr-defined]
    fake.get_token = lambda: None  # type: ignore[attr-defined]
    fake.CommitOperationAdd = (  # type: ignore[attr-defined]
        lambda path_in_repo, path_or_fileobj: (path_in_repo, path_or_fileobj)
    )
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
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(hp.HF_TOKEN_ENV, raising=False)
    with pytest.raises(SystemExit):
        hp.main([str(checkpoint), str(tmp_path / "o.json")])
    assert not api.calls
    # Both sources are named.
    err = capsys.readouterr().err
    assert "HF_TOKEN" in err
    assert "hf auth login" in err


@pytest.mark.parametrize("env", ["", "hf_env"])
def test_the_token_is_the_environment_s_else_the_login_s(
    monkeypatch: pytest.MonkeyPatch, api: type[_Api], env: str
) -> None:
    del api
    monkeypatch.setenv(hp.HF_TOKEN_ENV, env)
    monkeypatch.setattr(
        sys.modules["huggingface_hub"], "get_token", lambda: "hf_login"
    )
    assert hp.hub_token() == (env or "hf_login")


SUMS = "aa  adapter_model.safetensors\n"


def _card(tmp_path: Path) -> Path:
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "README.md").write_text("new card")
    (folder / "other.txt").write_text("not uploaded")
    return folder


def test_a_card_is_refreshed_without_moving_the_tag(
    tmp_path: Path, api: type[_Api]
) -> None:
    api.tags = ["slots-abc"]
    api.files = {"main": SUMS, "slots-abc": SUMS}
    got = hp.refresh_card(_card(tmp_path), "me/tiny", "slots-abc", "hf_s")
    assert got == "ca4d"
    calls = {name: (args, kwargs) for name, args, kwargs in api.calls}
    assert calls["create_commit"][1]["operations"] == [
        ("README.md", b"new card")
    ]
    assert not {"create_tag", "upload_folder", "create_repo"} & set(calls)


def test_a_refreshed_card_leaves_the_sums(
    tmp_path: Path, api: type[_Api]
) -> None:
    # Sums that cover the card would no longer hold, so its line goes.
    api.tags = ["grid-1"]
    old = f"bb  README.md\n{SUMS}"
    api.files = {"main": old, "grid-1": old}
    hp.refresh_card(
        _card(tmp_path), "me/sims", "grid-1", "hf_s", repo_type="dataset"
    )
    (kwargs,) = [k for name, _, k in api.calls if name == "create_commit"]
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["operations"] == [
        ("README.md", b"new card"),
        ("sha256sums.txt", SUMS.encode()),
    ]


@pytest.mark.parametrize(
    ("tags", "head", "message"),
    [([], SUMS, "has no revision"), (["slots-abc"], "cc  x\n", "newer")],
)
def test_a_card_of_another_version_is_not_refreshed(
    tmp_path: Path, api: type[_Api], tags: list[str], head: str, message: str
) -> None:
    api.tags = tags
    api.files = {"main": head, "slots-abc": SUMS}
    with pytest.raises(ValueError, match=message):
        hp.refresh_card(_card(tmp_path), "me/tiny", "slots-abc", "hf_s")
    assert "create_commit" not in [name for name, _, _ in api.calls]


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
