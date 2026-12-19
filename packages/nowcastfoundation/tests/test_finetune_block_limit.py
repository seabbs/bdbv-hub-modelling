"""The block limit follows the training GPU's memory (`block_limit: auto`)."""

import json

import pytest

from nowcastfoundation.finetune import chronos as ft

GB = 1_000_000_000


def test_auto_limit_grows_with_memory_alone():
    small = ft.auto_block_limit(int(8.36 * GB))
    large = ft.auto_block_limit(int(47.7 * GB))
    assert large > small
    # The smaller sizes fit more on the same card.
    mini = ft.auto_block_limit(int(8.36 * GB), size="mini")
    assert mini > small
    assert small % ft.LIMIT_STEP == 0
    assert large % ft.LIMIT_STEP == 0


def test_tiny_and_mini_hold_every_series_an_a40_fits():
    # Memory alone sets the limit: no cap below what a card fits.
    a40 = int(44.4 * 2**30)
    assert ft.auto_block_limit(a40, size="tiny") == 4_400
    assert ft.auto_block_limit(a40, size="mini") == 4_300
    assert ft.auto_block_limit(a40, size="base") == 2_150


def test_auto_limit_falls_with_tokens():
    total = int(24 * GB)
    assert ft.auto_block_limit(total, tokens=27) > (
        ft.auto_block_limit(total, tokens=60)
    )


def test_a_number_is_kept_and_auto_reads_the_gpu(monkeypatch):
    assert ft.resolve_block_limit(800, "cuda") == 800
    assert ft.resolve_block_limit(None, "cuda") is None
    total = int(8.36 * GB)
    monkeypatch.setattr(ft, "gpu_memory", lambda _: total)
    assert ft.resolve_block_limit("auto", "cuda") == ft.auto_block_limit(total)


def test_auto_without_a_gpu_is_the_workflow_s_no_gpu_limit(monkeypatch):
    monkeypatch.setattr(ft, "gpu_memory", lambda _: None)
    assert ft.resolve_block_limit("auto", "cpu", no_gpu=6_000) == 6_000
    want = int(ft.workflow_finetune("block_limit_no_gpu"))
    assert ft.resolve_block_limit("auto", "cpu") == want


def test_the_gpu_s_memory_is_read_without_torch(monkeypatch):
    import subprocess

    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="8192\n")

    monkeypatch.setattr(subprocess, "run", run)
    assert ft.gpu_memory("cuda:1") == 8192 * 2**20
    assert calls[0][:3] == ["nvidia-smi", "-i", "1"]
    assert ft.gpu_memory("cuda") == 8192 * 2**20
    assert calls[1][:3] == ["nvidia-smi", "-i", "0"]


def test_the_workflow_resolves_the_limit_from_memory():
    assert ft.workflow_finetune("block_limit") == "auto"
    assert int(ft.workflow_finetune("block_limit_no_gpu")) > 0
    with pytest.raises(KeyError):
        ft.workflow_finetune("block_limit_cap")


def test_the_command_line_takes_a_number_or_auto():
    assert ft.block_limit_arg("auto") == "auto"
    assert ft.block_limit_arg("900") == 900
    with pytest.raises(ValueError, match="invalid literal"):
        ft.block_limit_arg("big")


def test_a_checkpoint_records_its_limit_and_forecasts_with_none(
    tmp_path, monkeypatch
):
    import hashlib

    from nowcastfoundation import forecaster as fc

    monkeypatch.delenv(fc.BLOCK_LIMIT_ENV, raising=False)
    segment = tmp_path / "n100"
    adapter = segment / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    for name in fc.ADAPTER_FILES:
        (adapter / name).write_bytes(name.encode())
    (segment / "settings.json").write_text(
        json.dumps({"hash": "abc", "block_limit": 1_650})
    )
    checkpoint = fc.local_checkpoint(segment)
    assert checkpoint.sha256 == tuple(
        (n, hashlib.sha256(n.encode()).hexdigest()) for n in fc.ADAPTER_FILES
    )
    assert fc.checkpoint_block_limit(checkpoint) == 1_650
    # Training's limit does not apply to forecasts.
    model = fc.FoundationModel("ft", "daily", "ragged", checkpoint=checkpoint)
    assert model.series_limit() is None
    # An explicit limit still wins; a model without a checkpoint has none.
    given = fc.FoundationModel(
        "ft", "daily", "ragged", checkpoint=checkpoint, block_limit=500
    )
    assert given.series_limit() == 500
    assert fc.FoundationModel("zs", "daily", "ragged").series_limit() is None


def test_a_checkpoint_without_a_recorded_limit_has_none(tmp_path, monkeypatch):
    from nowcastfoundation import forecaster as fc

    monkeypatch.delenv(fc.BLOCK_LIMIT_ENV, raising=False)
    segment = tmp_path / "n100"
    adapter = segment / "finetuned-ckpt"
    adapter.mkdir(parents=True)
    for name in fc.ADAPTER_FILES:
        (adapter / name).write_bytes(b"x")
    (segment / "settings.json").write_text(json.dumps({"hash": "abc"}))
    model = fc.FoundationModel(
        "ft", "daily", "ragged", checkpoint=fc.local_checkpoint(segment)
    )
    assert model.series_limit() is None


def test_a_drawn_block_can_reach_the_largest_simulated_systems():
    # A system of about 200 places and totals at about 45 rows each, as
    # the grid's largest, fits a drawn block's size before it is cut
    # into views over the block limit.
    assert ft.MAX_SERIES >= 200 * 45
