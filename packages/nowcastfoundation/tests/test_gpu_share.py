"""A trainer and a forecasting job sharing one card (workflow gpushare)."""

from __future__ import annotations

import importlib.util
import types

import pytest

from nowcastfoundation import memory
from nowcastfoundation.finetune import stream

GIB = 2**30


def test_a_trainer_kept_to_less_plans_in_less():
    assert stream.trainer_card(8 * GIB, "6144") == 6144 * 2**20
    # Never more than the card.
    assert stream.trainer_card(8 * GIB, "99999") == 8 * GIB


def test_a_trainer_not_kept_to_less_plans_in_the_whole_card():
    # Without TRAINER_GPU_MB the trainer's memory rule is as it was: the
    # same budget, the same steps recomputed, the same checkpoints.
    for given in (None, ""):
        assert stream.trainer_card(8 * GIB, given) == 8 * GIB
    rule = stream.MemoryRule(stream.trainer_card(8 * GIB, None), GIB)
    assert rule.budget == stream.MemoryRule(8 * GIB, GIB).budget
    kept = stream.MemoryRule(stream.trainer_card(8 * GIB, "6144"), GIB)
    assert kept.budget < rule.budget


class _FakeCuda:
    """`torch.cuda`'s memory queries on a card of 8 GiB."""

    def __init__(self) -> None:
        self.fraction: float | None = None

    def mem_get_info(self, device=None):  # noqa: ARG002
        return 5 * GIB, 8 * GIB

    def memory_reserved(self, device=None):  # noqa: ARG002
        return GIB

    def memory_allocated(self, device=None):  # noqa: ARG002
        return GIB // 2

    def set_per_process_memory_fraction(self, f, device=None):  # noqa: ARG002
        self.fraction = f


@pytest.fixture
def fake_cuda(monkeypatch: pytest.MonkeyPatch) -> _FakeCuda:
    cuda = _FakeCuda()
    torch = types.SimpleNamespace(cuda=cuda)
    monkeypatch.setitem(__import__("sys").modules, "torch", torch)
    return cuda


def test_a_forecast_without_a_share_sees_the_card_as_before(
    monkeypatch: pytest.MonkeyPatch, fake_cuda: _FakeCuda
) -> None:
    # Free plus what torch caches unused, over the whole card, as the
    # forecasts' passes and chunks were sized: every forecast as it was.
    monkeypatch.delenv(memory.SHARE_ENV, raising=False)
    assert memory.cuda_room(None) == (5 * GIB + GIB // 2, 8 * GIB)
    assert fake_cuda.fraction is None


def test_a_forecast_with_a_share_is_held_to_it(
    monkeypatch: pytest.MonkeyPatch, fake_cuda: _FakeCuda
) -> None:
    monkeypatch.setenv(memory.SHARE_ENV, "2048")
    share = 2048 * 2**20 - memory.CONTEXT_BYTES
    assert memory.cuda_room(None) == (share - GIB // 2, share)
    assert fake_cuda.fraction == pytest.approx(share / (8 * GIB))


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)
def test_the_pass_budget_and_chunks_read_the_shared_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The forecast passes (`pass_budget`) and the group attention's
    # chunks size themselves from `memory.cuda_room`.
    import torch

    from nowcastfoundation import group_attention
    from nowcastfoundation.backends import chronos2

    seen = []

    def room(device):
        seen.append(device)
        return 2 * GIB, 4 * GIB

    monkeypatch.setattr(memory, "cuda_room", room)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert chronos2.device_memory() == (2 * GIB, 4 * GIB)
    settings = group_attention.Settings()
    group_attention.chunk_elements("cuda", settings)
    group_attention.series_chunk("cuda", settings, 10, 27)
    assert len(seen) == 3
