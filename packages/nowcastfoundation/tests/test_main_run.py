"""The fine-tuned models load the main fine-tuning run's release.

`"latest"` is the release `checkpoint-<run>` of the main run, `run` in
packages/nowcastfoundation/config/finetune.toml, the paper's `live_run`.
An ablation run's release is never taken. No test reaches GitHub: the
releases are folders under a file URL.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest
import yaml

from nowcastfoundation import forecaster as fc

ROOT = Path(__file__).resolve().parents[3]
ADAPTER = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"w"}


@pytest.fixture
def releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_release
) -> Path:
    """The main run's release and a newer ablation's."""
    root = tmp_path / "releases"
    write_release(root, "finetuned", ADAPTER, "main", series_bias=True)
    write_release(root, "nobiases", ADAPTER, "ablate")
    monkeypatch.setattr(fc, "FINETUNED_URL", root.as_uri())
    monkeypatch.setattr(fc, "RETRY_SECONDS", (0, 0, 0))
    monkeypatch.delenv(fc.FINETUNED_ENV, raising=False)
    fc.resolve_checkpoint.cache_clear()
    yield root
    fc.resolve_checkpoint.cache_clear()


def _config(tmp_path: Path, run: str = "finetuned") -> Path:
    conf = tmp_path / "finetune.toml"
    conf.write_text(f'source = "github"\nhash = "latest"\nrun = "{run}"\n')
    return conf


def test_the_main_run_is_named_once_and_is_the_paper_s_live_run() -> None:
    conf = ROOT / fc.FINETUNED_CONFIG
    paper = yaml.safe_load((ROOT / "paper/workflow/config.yaml").read_text())
    assert fc.main_run(conf) == paper["live_run"]
    assert tomllib.loads(conf.read_text())["hash"] == "latest"


def test_the_configs_are_the_repository_s_from_any_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The paper's tests and runs start in paper/, not the repository
    # root: each config is the repository's, read as from the root.
    config = ROOT / "packages/nowcastfoundation/config"
    monkeypatch.chdir(ROOT)
    rule = fc.active_zone_rule()
    monkeypatch.chdir(tmp_path)
    assert config / "finetune.toml" == fc.FINETUNED_CONFIG
    assert config / "compared.toml" == fc.COMPARED_CONFIG
    assert fc.active_zone_rule() == rule
    assert fc.main_run() == fc.main_run(config / "finetune.toml")


def test_the_settings_besides_the_main_run_are_as_they_were() -> None:
    # Every setting but `run` and `[huggingface]`, which the real-data
    # trainer never reads, is the one its code key was made with
    # (nowcastutils equivalences.toml).
    conf = tomllib.loads((ROOT / fc.FINETUNED_CONFIG).read_text())
    conf.pop("run")
    conf.pop("huggingface")
    text = json.dumps(conf, sort_keys=True).encode()
    assert hashlib.sha256(text).hexdigest()[:16] == "9fffca06493b61ac"


@pytest.mark.usefixtures("releases")
def test_latest_is_the_main_run_s_release(tmp_path: Path) -> None:
    conf = _config(tmp_path)
    assert fc.latest_release(conf) == "checkpoint-finetuned"
    assert fc.latest_spec() == "slots-main"
    assert fc.finetuned_label(conf) == "slots-main"
    got = fc.resolve_checkpoint("latest")
    assert got.hash == "slots-main"
    assert got.tag == "checkpoint-finetuned"


@pytest.mark.usefixtures("releases")
def test_a_pinned_spec_reads_the_main_run_s_release() -> None:
    got = fc.resolve_checkpoint("slots-main")
    assert got.tag == "checkpoint-finetuned"
    # Another run's checkpoint is read only from its own release.
    fc.resolve_checkpoint.cache_clear()
    with pytest.raises(FileNotFoundError, match="checkpoint-<run>"):
        fc.resolve_checkpoint("ablate")
    assert fc.resolve_checkpoint("checkpoint-nobiases").hash == "ablate"


def test_no_main_run_release_fails_rather_than_take_another_run(
    releases: Path,
) -> None:
    # Only an ablation's release: no fallback to it.
    for path in (releases / "checkpoint-finetuned").iterdir():
        path.unlink()
    (releases / "checkpoint-finetuned").rmdir()
    with pytest.raises(LookupError, match="checkpoint-finetuned"):
        fc.resolve_checkpoint("latest")
    with pytest.raises(LookupError, match="RUN=finetuned"):
        fc.latest_spec()


def test_a_config_with_no_main_run_fails(tmp_path: Path) -> None:
    conf = tmp_path / "finetune.toml"
    conf.write_text('hash = "latest"\n')
    with pytest.raises(ValueError, match="run"):
        fc.main_run(conf)


def test_a_real_data_checkpoint_never_resolves_latest() -> None:
    with pytest.raises(ValueError, match="latest"):
        fc.resolve_checkpoint("latest", realdata=True)
