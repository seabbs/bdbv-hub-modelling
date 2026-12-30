"""A release reads the runs of the variant the machine names (VARIANT).

A variant's runs are named `<variant>-<run>` (flowlib.variants), so
`task workflow:release-checkpoint VARIANT=<v> RUN=<v>-<run>` finds the
run's folder and releases it as `checkpoint-<v>-<run>`.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _endpoint():
    pytest.importorskip("pandas")
    path = ROOT / "workflow" / "scripts" / "release_endpoint.py"
    spec = importlib.util.spec_from_file_location("release_endpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_variant_s_runs_are_released_by_their_variant_names(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ROOT", str(tmp_path))
    monkeypatch.setenv("VARIANT", "smoke")
    got = _endpoint()._runs()
    assert "smoke-finetuned" in got
    assert "finetuned" not in got
    assert got["smoke-finetuned"] == tmp_path / "runs" / "smoke-finetuned"


def test_without_a_variant_the_runs_keep_the_config_s_names(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ROOT", str(tmp_path))
    monkeypatch.setenv("VARIANT", "")
    got = _endpoint()._runs()
    assert got["finetuned"] == tmp_path / "runs" / "finetuned"
