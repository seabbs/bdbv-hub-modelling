"""The torch device comes from config, never detected."""

import pytest

from nowcastfoundation.backends import runtime


def test_the_device_is_configured_never_picked(monkeypatch):
    # The workflow config (`forecast.device`, the trainer's DEVICE) or a
    # caller names the device; the backend never detects one.
    monkeypatch.delenv("DEVICE", raising=False)
    with pytest.raises(ValueError, match="DEVICE"):
        runtime.torch_device()
    with pytest.raises(ValueError, match="auto"):
        runtime.torch_device("auto")
    monkeypatch.setenv("DEVICE", "cpu")
    assert runtime.torch_device() == "cpu"
    assert runtime.torch_device("cuda:1") == "cuda:1"


def test_a_cuda_device_without_its_driver_stops_before_training():
    # The trainer names the missing driver library at once, not
    # after loading its blocks; a probe stands in for torch.cuda.
    with pytest.raises(RuntimeError, match=r"libcuda\.so\.1"):
        runtime.check_cuda("cuda", lambda: False)
    with pytest.raises(RuntimeError, match="LD_LIBRARY_PATH"):
        runtime.check_cuda("cuda:1", lambda: False)
    runtime.check_cuda("cuda", lambda: True)
    for device in ("cpu", "mps"):
        runtime.check_cuda(device, lambda: False)
