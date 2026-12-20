"""Forecast passes packed to the pass rows."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from nowcastfoundation import memory
from nowcastfoundation.backends import runtime
from nowcastutils import workers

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


def test_a_group_over_the_pass_rows_never_shares_a_pass(monkeypatch):
    # Whatever CHRONOS_BATCH says, a block over `PASS_ROWS` rows is a
    # pass of its own: its group mask and activations are a whole pass's.
    big = runtime.PASS_ROWS + 1
    groups = [_group(big), _group(big), _group(10), _group(10)]
    assert runtime._passes(groups, rows=10**6) == [[0], [1], [2, 3]]
    monkeypatch.setenv("CHRONOS_BATCH", str(10**6))
    seen: list[int] = []

    class _Counting(_Pipeline):
        def predict_quantiles(self, inputs, **kw):
            seen.append(len(inputs))
            return super().predict_quantiles(inputs, **kw)

    monkeypatch.setenv("DEVICE", "cpu")
    pipe = _Counting(most=10)
    runtime._predict(pipe, groups, 3, np.asarray(pipe.quantiles))
    assert seen == [1, 1, 2]


def test_each_pass_logs_its_groups_rows_tokens_and_dtype(monkeypatch, caplog):
    import logging

    import torch

    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.delenv("CHRONOS_BATCH", raising=False)
    pipe = _Pipeline(most=10)
    # A model of bf16 weights with no series bias.
    pipe.model = SimpleNamespace(dtype=torch.bfloat16)
    monkeypatch.setattr(runtime.series_bias, "needs_rows", lambda _m: False)
    big = runtime.PASS_ROWS + 1
    groups = [_group(2), _group(2), _group(big)]
    with caplog.at_level(logging.DEBUG, logger=runtime.__name__):
        runtime._predict(pipe, groups, 16, np.asarray(pipe.quantiles))
    lines = [r for r in caplog.records if r.name == runtime.__name__]
    assert [r.getMessage() for r in lines] == [
        "pass 1 of 2: 2 groups, 4 rows, 6 tokens, torch.bfloat16",
        f"pass 2 of 2: 1 groups, {big} rows, 6 tokens, torch.bfloat16",
    ]
    # A pass over the pass rows is logged at info, the rest at debug.
    assert [r.levelno for r in lines] == [logging.DEBUG, logging.INFO]


def _record_frees(monkeypatch) -> list[bool]:
    """Stand in a CUDA cache whose frees record if an error is in hand."""
    import sys

    import torch

    frees: list[bool] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: frees.append(sys.exc_info()[0] is None),
    )
    monkeypatch.setattr(runtime, "device_memory", lambda: None)
    return frees


def test_a_pass_out_of_memory_frees_the_cache_once_the_error_is_gone(
    monkeypatch,
):
    # Inside the `except` the error's traceback still holds the failed
    # pass's tensors, so the cache is freed after it, before the halves.
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("CHRONOS_BATCH", "1000")
    frees = _record_frees(monkeypatch)
    pipe = _Pipeline(most=1)
    runtime._predict(
        pipe, [_group(1) for _ in range(2)], 3, np.asarray(pipe.quantiles)
    )
    assert frees
    assert all(frees)
    assert pipe.passes == [1, 1]


def test_the_cuda_cache_is_freed_after_each_call(monkeypatch):
    # Each task's and model's passes leave the next an empty cache.
    monkeypatch.setenv("DEVICE", "cpu")
    frees = _record_frees(monkeypatch)
    pipe = _Pipeline(most=10)
    runtime._predict(pipe, [_group(1)], 3, np.asarray(pipe.quantiles))
    assert frees == [True]


class _Share:
    """A pool's card share that records each pass's bytes and budget."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.holds: list[tuple[int, int]] = []

    def hold(self, need: int, budget: int):
        import contextlib

        self.holds.append((need, budget))
        return contextlib.nullcontext()


def _on_card(monkeypatch, share, total: int = 44 * 2**30) -> list[bool]:
    """Forecast as a pool's worker on a CUDA card of `total` bytes."""
    monkeypatch.setenv("CHRONOS_BATCH", "1000")
    monkeypatch.setattr(runtime, "torch_device", lambda *_: "cuda")
    monkeypatch.setattr(runtime, "inference_precision", lambda *_: "bf16")
    monkeypatch.setattr(runtime, "device_memory", lambda: (total, total))
    monkeypatch.setattr(workers, "card_share", lambda: share)
    monkeypatch.setattr(runtime, "card_reserved", lambda: 2**28)
    peaks = iter([2**28 + 3 * 2**30] * 100)
    monkeypatch.setattr(runtime, "card_peak", lambda: next(peaks))
    monkeypatch.setattr(runtime, "reset_card_peak", lambda: None)
    frees: list[bool] = []
    monkeypatch.setattr(runtime, "free_cuda_cache", lambda: frees.append(True))
    runtime._SEEN.clear()
    return frees


def test_a_worker_s_passes_share_the_card_with_the_pool_s(monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    groups = [_group(200), _group(200), _group(200)]
    pipe = _Pipeline(most=1000)
    alone = runtime._predict(pipe, groups, 16, np.asarray(pipe.quantiles))
    share = _Share(workers=8)
    frees = _on_card(monkeypatch, share)
    pipe.size, pipe.options = "tiny", SimpleNamespace(context_upsampling=True)
    got = runtime._predict(pipe, groups, 16, np.asarray(pipe.quantiles))
    # The same quantiles as one process alone gives.
    for a, b in zip(alone, got, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))
    budget = memory.pass_budget(44 * 2**30, 2**28, 8)
    tokens = runtime.group_tokens(groups[0], 16)
    need = memory.pass_need(200, tokens, "tiny", True, "bf16")
    # Its first pass holds the whole budget, as its peak is not yet
    # seen; the rest their estimate, scaled to the peak it took.
    seen = (3 * 2**30) / need
    assert share.holds == [(budget, budget)] + [(int(need * seen), budget)] * 2
    # Each pass gives its memory back before the next worker's takes it.
    assert len(frees) >= len(groups)


def test_a_shared_pass_out_of_memory_runs_again_alone(monkeypatch):
    share = _Share(workers=8)
    _on_card(monkeypatch, share)
    calls: list[int] = []

    class _Crowded(_Pipeline):
        def predict_quantiles(self, inputs, **kw):
            import torch

            calls.append(len(inputs))
            if len(calls) == 1:
                raise torch.OutOfMemoryError("the others' passes")
            return super().predict_quantiles(inputs, **kw)

    pipe = _Crowded(most=1000)
    runtime._SEEN[runtime.pass_kind(pipe, 200)] = 1.0
    got = runtime._predict(pipe, [_group(200)], 16, np.asarray(pipe.quantiles))
    assert got[0] is not None
    budget = memory.pass_budget(44 * 2**30, 2**28, 8)
    assert share.holds[-1] == (budget, budget)
    assert calls == [1, 1]


def test_a_small_pass_s_overshoot_leaves_large_passes_sharing(monkeypatch):
    # Job 8216338: the card never held more than one German block's pass
    # (at most 14 GB of 44), so the eight workers' passes ran one at a
    # time. A small pass takes far more than its estimate (the allocator's
    # blocks), and scaling every pass by that ran each large pass alone.
    share = _Share(workers=8)
    total = 44 * 2**30
    _on_card(monkeypatch, share, total)
    held = 2**28
    small, large = _group(20), _group(4998)
    tokens = runtime.group_tokens(large, 16)
    est_small = memory.pass_need(20, tokens, "tiny", True, "bf16")
    est_large = memory.pass_need(4998, tokens, "tiny", True, "bf16")
    # The small pass took ten times its estimate; the large 1.3 times.
    peaks = iter([held + 10 * est_small] + [held + int(1.3 * est_large)] * 10)
    monkeypatch.setattr(runtime, "card_peak", lambda: next(peaks))
    pipe = _Pipeline(most=10_000)
    pipe.size, pipe.options = "tiny", SimpleNamespace(context_upsampling=True)
    levels = np.asarray(pipe.quantiles)
    runtime._predict(pipe, [small], 16, levels)
    runtime._predict(pipe, [large], 16, levels)
    runtime._predict(pipe, [large], 16, levels)
    budget = memory.pass_budget(total, held, 8)
    need = share.holds[-1][0]
    # Two of the large passes fit the budget at once, as they do the card.
    assert 2 * need <= budget
    assert need >= int(1.3 * est_large)
