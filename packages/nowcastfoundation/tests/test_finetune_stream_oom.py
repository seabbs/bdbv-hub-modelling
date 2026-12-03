"""A block that runs out of GPU memory alone waits only while another
process holds the memory it needs, and otherwise stops the run."""

import subprocess

import pytest

from nowcastfoundation.finetune import stream as fs

OOM = (
    "CUDA out of memory. Tried to allocate 1.12 GiB. GPU 0 has a total "
    "capacity of 7.60 GiB of which 213.94 MiB is free."
)


def too_large(_part, _share):
    raise RuntimeError(OOM)


def test_a_block_alone_on_the_gpu_stops_at_once():
    waited: list[int] = []
    with pytest.raises(RuntimeError, match="no other process"):
        fs.accumulate(
            [9], too_large, lambda: None, wait=waited.append, others=lambda: 0
        )
    assert waited == []


def test_a_block_stops_when_others_hold_less_than_it_asked_for():
    # A display's few hundred MB could not free a 1.12 GiB allocation.
    waited: list[int] = []
    with pytest.raises(RuntimeError, match="no other process"):
        fs.accumulate(
            [9],
            too_large,
            lambda: None,
            wait=waited.append,
            others=lambda: 300 * 2**20,
        )
    assert waited == []


def test_a_block_waits_while_others_and_free_memory_could_fit_it():
    waited: list[int] = []
    with pytest.raises(RuntimeError, match="too large for memory"):
        fs.accumulate(
            [9],
            too_large,
            lambda: None,
            wait=waited.append,
            others=lambda: 2**29,
            free=lambda: 9 * 2**27,
        )
    assert waited == list(range(1, fs.OOM_WAITS + 1))


def test_a_block_waits_while_another_process_holds_enough():
    calls: list[int] = []
    waited: list[int] = []

    def backward(_part, _share):
        calls.append(1)
        if len(calls) <= 3:
            raise RuntimeError(OOM)
        return 0.5

    value = fs.accumulate(
        [9], backward, lambda: None, wait=waited.append, others=lambda: 2**31
    )
    assert value == 0.5
    assert waited == [1, 2]


def test_a_block_waits_when_the_other_processes_are_unknown():
    waited: list[int] = []
    with pytest.raises(RuntimeError, match="too large for memory"):
        fs.accumulate(
            [9],
            too_large,
            lambda: None,
            wait=waited.append,
            others=lambda: None,
        )
    assert waited == list(range(1, fs.OOM_WAITS + 1))


@pytest.mark.parametrize(
    ("message", "want"),
    [
        (OOM, int(1.12 * 2**30)),
        ("Tried to allocate 20.00 MiB", 20 * 2**20),
        ("Tried to allocate 512 bytes", 512),
        ("MPS backend out of memory", 0),
    ],
)
def test_the_failed_allocation_is_read_from_the_error(message, want):
    assert fs.requested_bytes(RuntimeError(message)) == want


def smi(monkeypatch, stdout: str | None, pid: int = 100) -> None:
    def run(*_args, **_kwargs):
        if stdout is None:
            raise FileNotFoundError("nvidia-smi")
        return subprocess.CompletedProcess([], 0, stdout=stdout)

    monkeypatch.setattr(fs.subprocess, "run", run)
    monkeypatch.setattr(fs.os, "getpid", lambda: pid)


def test_others_on_the_gpu_leave_out_the_trainer(monkeypatch):
    smi(monkeypatch, "GPU-a, 100, 644\nGPU-a, 200, 1000\nGPU-a, 300, 24\n")
    assert fs.others_on_gpu() == 1024 * 2**20


def test_others_on_another_gpu_are_left_out(monkeypatch):
    smi(monkeypatch, "GPU-a, 100, 644\nGPU-b, 200, 4000\n")
    assert fs.others_on_gpu() == 0


def test_the_trainer_alone_on_the_gpu_has_no_others(monkeypatch):
    smi(monkeypatch, "GPU-a, 100, 644\n")
    assert fs.others_on_gpu() == 0


def test_others_are_unknown_without_nvidia_smi(monkeypatch):
    smi(monkeypatch, None)
    assert fs.others_on_gpu() is None


def test_others_are_unknown_when_the_trainer_is_not_listed(monkeypatch):
    # In a container nvidia-smi may list no process of its own.
    smi(monkeypatch, "")
    assert fs.others_on_gpu() is None


def test_free_memory_is_read_after_the_step_s_memory_is_freed():
    # Before `zero` the failed step still holds its memory.
    zeroed: list[int] = []
    waited: list[int] = []
    calls: list[int] = []

    def backward(_part, _share):
        calls.append(1)
        if len(calls) <= 3:
            raise RuntimeError(OOM)
        return 0.5

    value = fs.accumulate(
        [9],
        backward,
        lambda: zeroed.append(1),
        wait=waited.append,
        others=lambda: 2**29,
        free=lambda: 2**31 if zeroed else 0,
    )
    assert value == 0.5
    assert waited == [1, 2]


def test_free_memory_is_zero_off_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fs.free_on_gpu() == 0


def test_free_memory_is_read_from_the_device(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (123, 456))
    assert fs.free_on_gpu() == 123


def test_the_real_data_trainer_chunks_group_attention():
    import inspect

    from nowcastfoundation.finetune import realdata

    source = inspect.getsource(realdata.main)
    assert "fs.attach_attention(" in source
    assert "settings=fs.attention_settings(args)" in source
