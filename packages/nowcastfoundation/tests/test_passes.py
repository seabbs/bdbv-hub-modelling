"""Forecast passes packed to the pass rows."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from nowcastfoundation import memory
from nowcastfoundation.backends import runtime

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)


def _group(rows: int, width: int = 64) -> dict:
    return {"target": np.ones((rows, width))}


def test_groups_pack_to_the_pass_rows_and_a_large_one_runs_alone():
    groups = [_group(10), _group(10), _group(10), _group(300)]
    assert runtime._passes(groups, rows=20) == [[0, 1], [2], [3]]


def test_groups_of_other_schemas_never_share_a_pass():
    groups = [_group(2), {"target": np.ones((3, 64))}, _group(2)]
    assert runtime._passes(groups, rows=100) == [[0, 2], [1]]


def test_the_pass_rows_are_upstream_s_unless_set(monkeypatch):
    monkeypatch.delenv("CHRONOS_BATCH", raising=False)
    assert runtime.chronos_batch() == runtime.PASS_ROWS == 128
    monkeypatch.setenv("CHRONOS_BATCH", "64")
    assert runtime.chronos_batch() == 64


def test_a_group_s_tokens_are_its_patches_and_register():
    assert runtime.group_tokens(_group(10), 16) == 64 // 16 + 1 + 1


def test_a_mask_too_large_for_the_card_is_an_error(monkeypatch):
    monkeypatch.setattr(runtime, "device_memory", lambda: (2**30, 8 * 2**30))
    monkeypatch.setattr(runtime, "inference_precision", lambda _d: "fp16")
    small = [_group(100)]
    runtime.check_mask(small, 16, "cuda")
    need = memory.mask_bytes(20_000, runtime.group_tokens(small[0], 16))
    assert need > 2**30
    with pytest.raises(MemoryError, match="20000 rows"):
        runtime.check_mask([_group(20_000)], 16, "cuda")
    # Off CUDA nothing is checked.
    runtime.check_mask([_group(20_000)], 16, "cpu")


class _Pipeline:
    quantiles = (0.1, 0.5, 0.9)

    def __init__(self, most: int) -> None:
        self.most = most
        self.passes: list[int] = []

    def predict_quantiles(
        self, inputs, prediction_length, quantile_levels, **_
    ):
        import torch

        if len(inputs) > self.most:
            raise torch.OutOfMemoryError("too big")
        self.passes.append(len(inputs))
        q = np.zeros((1, prediction_length, len(quantile_levels)))
        return [torch.tensor(q) for _ in inputs], None


def test_a_pass_out_of_memory_is_split(monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("CHRONOS_BATCH", "1000")
    pipe = _Pipeline(most=1)
    got = runtime._predict(
        pipe, [_group(1) for _ in range(4)], 3, np.asarray(pipe.quantiles)
    )
    assert len(got) == 4
    assert all(g is not None for g in got)
    assert pipe.passes == [1, 1, 1, 1]
