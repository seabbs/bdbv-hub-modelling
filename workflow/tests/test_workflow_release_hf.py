"""`task workflow:release-hf` builds a run's Hugging Face repository.

The repository is built from the run's staged reported checkpoint: its
adapter (the series biases are in its weights), settings,
`sha256sums.txt` and model card. Nothing reaches the Hub: the upload is
stubbed, and a dry run never calls it.
"""

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]

SETTINGS = {
    "hash": "abc123",
    "size": "base",
    "chronos_revision": "r1",
    "series_bias": {"pairs": "same place"},
    "lora": {"r": 8, "alpha": 16},
    "learning_rate": 1e-4,
    "batch_size": 32,
    "steps": 6400,
    "n_outbreaks": 100,
}

FILES = (
    "handler.py",
    "requirements.txt",
    "README.md",
    "adapter_config.json",
    "adapter_model.safetensors",
    "settings.json",
    "sha256sums.txt",
)
"""The Hub repository's files."""

NEEDS_TASK = pytest.mark.skipif(not shutil.which("task"), reason="needs task")


def _endpoint():
    pytest.importorskip("pandas")
    path = ROOT / "workflow" / "scripts" / "release_endpoint.py"
    spec = importlib.util.spec_from_file_location("release_endpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def staged(tmp_path: Path) -> Path:
    """A run's staged reported checkpoint, `n<N>/` with published.json."""
    where = tmp_path / "runs" / "finetuned" / "train" / "n6400"
    adapter = where / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "amazon/chronos-3-base"})
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (where / "settings.json").write_text(json.dumps(SETTINGS))
    (where / "published.json").write_text("{}")
    return where


def _no_upload(*_: object) -> str:
    raise AssertionError("a dry run uploaded")


def test_a_dry_run_builds_the_repository(staged, monkeypatch):
    ep = _endpoint()
    monkeypatch.setattr(ep.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(ep.hubpublish, "hub_token", lambda: "")
    record = ep.release_hf(staged, dry_run=True)
    folder = staged / "huggingface"
    assert record == {
        "folder": str(folder),
        "tag": "slots-abc123",
        "hash": "abc123",
        "repo": "seabbs/chronos-3-base-nowcast",
        "dry_run": True,
    }
    assert sorted(p.name for p in folder.iterdir()) == sorted(FILES)
    sums = dict(
        reversed(line.split("  "))
        for line in (folder / "sha256sums.txt").read_text().splitlines()
    )
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        data = (staged / "finetuned-ckpt" / name).read_bytes()
        assert (folder / name).read_bytes() == data
        assert sums[name] == hashlib.sha256(data).hexdigest()
    assert json.loads((folder / "settings.json").read_text()) == SETTINGS
    card = (folder / "README.md").read_text()
    # The base model, the recipe, the hash, the data, the licence and the
    # citation.
    assert "base_model: amazon/chronos-3-base" in card
    assert "LoRA adapter: rank 8, alpha 16" in card
    assert "learning rate 0.0001, batch size 32 and 6,400 steps" in card
    assert "series" in card
    assert "abc123" in card
    assert "100 simulated outbreaks" in card
    assert "license: apache-2.0" in card
    assert "## Licence" in card
    assert "## Citation" in card
    assert "@software{" in card


def test_an_upload_needs_a_repository_of_its_size(staged, monkeypatch):
    ep = _endpoint()
    (staged / "settings.json").write_text(
        json.dumps({**SETTINGS, "size": "large"})
    )
    monkeypatch.setattr(ep.hubpublish, "upload", _no_upload)
    monkeypatch.setenv(ep.hubpublish.HF_TOKEN_ENV, "hf_secret")
    with pytest.raises(SystemExit, match=r"\[huggingface\.large\] repo"):
        ep.release_hf(staged, dry_run=False)


def test_an_upload_needs_a_token(staged, monkeypatch):
    ep = _endpoint()
    monkeypatch.setattr(ep.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(ep.hubpublish, "hub_token", lambda: "")
    with pytest.raises(SystemExit, match=ep.hubpublish.HF_TOKEN_ENV):
        ep.release_hf(staged, dry_run=False)
    # Nothing is built before the token is checked.
    assert not (staged / "huggingface").exists()


@pytest.mark.parametrize("size", ["tiny", "mini", "base"])
def test_an_upload_is_a_tagged_revision_of_its_size_s_repository(
    staged, monkeypatch, size
):
    ep = _endpoint()
    repo = f"seabbs/chronos-3-{size}-nowcast"
    (staged / "settings.json").write_text(
        json.dumps({**SETTINGS, "size": size})
    )
    seen = []

    def upload(folder, repo, tag, token):
        seen.append((Path(folder), repo, tag, token))
        return "c0ffee"

    monkeypatch.setattr(ep.hubpublish, "upload", upload)
    monkeypatch.setenv(ep.hubpublish.HF_TOKEN_ENV, "hf_secret")
    record = ep.release_hf(staged, dry_run=False)
    assert seen == [(staged / "huggingface", repo, "slots-abc123", "hf_secret")]
    assert record["revision"] == "c0ffee"
    assert record["repo"] == repo
    # The token is never written out.
    assert "hf_secret" not in json.dumps(record)
    assert not any(
        "hf_secret" in p.read_text(errors="ignore")
        for p in (staged / "huggingface").iterdir()
    )


def test_the_card_alone_is_refreshed(staged, monkeypatch):
    ep = _endpoint()
    seen = []
    monkeypatch.setattr(ep.hubpublish, "upload", _no_upload)
    monkeypatch.setattr(
        ep.hubpublish, "refresh_card", lambda *a: seen.append(a) or "ca4d"
    )
    monkeypatch.setenv(ep.hubpublish.HF_TOKEN_ENV, "hf_secret")
    record = ep.release_hf(staged, dry_run=False, card_only=True)
    folder = staged / "huggingface"
    repo = "seabbs/chronos-3-base-nowcast"
    assert seen == [(folder, repo, "slots-abc123", "hf_secret")]
    assert record["card_revision"] == "ca4d"


def test_a_real_data_checkpoint_is_refused(staged, monkeypatch):
    # The card describes a checkpoint trained on simulations.
    ep = _endpoint()
    monkeypatch.setattr(ep.hubpublish, "upload", _no_upload)
    (staged / "settings.json").write_text(
        json.dumps({**SETTINGS, "data": "real"})
    )
    with pytest.raises(SystemExit, match="real data"):
        ep.release_hf(staged, dry_run=True)


@NEEDS_TASK
@pytest.mark.parametrize(
    ("given", "has", "lacks"),
    [
        ([], ["release_endpoint.py hf finetuned"], ["--dry-run"]),
        (["DRY_RUN=1"], ["release_endpoint.py hf finetuned", "--dry-run"], []),
        (["DRY_RUN=true"], ["release_endpoint.py hf finetuned"], ["--dry-run"]),
    ],
)
def test_the_task_dry_runs_only_with_1(given, has, lacks):
    out = subprocess.run(
        ["task", "--dry", "workflow:release-hf", "RUN=finetuned", *given],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    text = out.stdout + out.stderr
    assert [h for h in has if h not in text] == []
    assert [x for x in lacks if x in text] == []


@NEEDS_TASK
def test_the_task_needs_a_run():
    out = subprocess.run(
        ["task", "--dry", "workflow:release-hf"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
