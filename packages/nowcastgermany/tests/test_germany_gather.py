"""A German unit's gather, after its shards, never touches the device.

It runs as a CPU job where the shards forecast on CUDA, so it must not
ask the device for its precision: the shards recorded it.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)


def test_the_gather_asks_no_device_for_its_precision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import torch

    from nowcastgermany import checkpoint
    from nowcastgermany import evaluation as de

    def no_driver(*_args, **_kw):
        raise RuntimeError("Found no NVIDIA driver on your system.")

    # A CPU node with the shards' cuda setting and no CUDA driver.
    monkeypatch.setattr(torch.cuda, "get_device_capability", no_driver)
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv("PRECISION", "auto")
    monkeypatch.setenv(checkpoint.SHARD_ENV, checkpoint.CHECK)
    monkeypatch.setattr(checkpoint, "_pin", lambda *_: None)
    monkeypatch.setattr(checkpoint, "german_tasks_dir", lambda *_: tmp_path)
    monkeypatch.setattr(checkpoint, "_write", lambda *_: None)
    monkeypatch.setattr("nowcastgermany.data.hub_triangle", lambda _: None)
    monkeypatch.setattr(de, "truth_context", lambda *_: pd.DataFrame())
    # No shard has run, so the gather fails on that, not on the device.
    with pytest.raises(RuntimeError, match="not done by its shards"):
        checkpoint.main(["germany", str(tmp_path), checkpoint.REFERENCE])
