"""The torch device comes from config, never detected."""

import pytest

from nowcastfoundation.backends import chronos2


def test_the_device_is_configured_never_picked(monkeypatch):
    # The workflow config (`forecast.device`, the trainer's DEVICE) or a
    # caller names the device; the backend never detects one.
    monkeypatch.delenv("DEVICE", raising=False)
    with pytest.raises(ValueError, match="DEVICE"):
        chronos2.torch_device()
    with pytest.raises(ValueError, match="auto"):
        chronos2.torch_device("auto")
    monkeypatch.setenv("DEVICE", "cpu")
    assert chronos2.torch_device() == "cpu"
    assert chronos2.torch_device("cuda:1") == "cuda:1"


def test_a_cuda_device_without_its_driver_stops_before_training():
    # The trainer names the missing driver library at once (#1084), not
    # after loading its blocks; a probe stands in for torch.cuda.
    with pytest.raises(RuntimeError, match=r"libcuda\.so\.1"):
        chronos2.check_cuda("cuda", lambda: False)
    with pytest.raises(RuntimeError, match="LD_LIBRARY_PATH"):
        chronos2.check_cuda("cuda:1", lambda: False)
    chronos2.check_cuda("cuda", lambda: True)
    for device in ("cpu", "mps"):
        chronos2.check_cuda(device, lambda: False)
