"""Inference precision: fp32, fp16, bf16 or auto, by device."""

from __future__ import annotations

import importlib.util

import pytest

from nowcastfoundation.backends import runtime

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="needs torch"
)


@pytest.mark.parametrize(
    ("device", "capability", "want"),
    [
        ("cuda", (7, 5), "fp16"),  # fp16 tensor cores, no bf16
        ("cuda", (8, 6), "bf16"),  # compute capability 8 and above
        ("cuda:1", (9, 0), "bf16"),
        ("mps", None, "bf16"),
        ("cpu", None, "fp32"),
    ],
)
def test_auto_takes_each_device_s_half_precision(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    capability: tuple[int, int] | None,
    want: str,
) -> None:
    import torch

    if capability is not None:
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *_: capability
        )
    assert runtime.inference_precision(device, "auto") == want


def test_precision_comes_from_the_environment_auto_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every forecast takes the device's half precision unless told:
    # fp32 on the CPU, fp16 on an RTX 2070.
    import torch

    monkeypatch.delenv("PRECISION", raising=False)
    assert runtime.inference_precision("cpu") == "fp32"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    assert runtime.inference_precision("cuda") == "fp16"
    monkeypatch.setenv("PRECISION", "bf16")
    assert runtime.inference_precision("cpu") == "bf16"
    monkeypatch.setenv("PRECISION", "fp8")
    with pytest.raises(ValueError, match="fp8"):
        runtime.inference_precision("cpu")


def test_the_provenance_names_the_device_precision_and_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    monkeypatch.delenv("PRECISION", raising=False)
    got = runtime.device_provenance("cpu")
    assert got == {
        "device": "cpu",
        "precision": "fp32",
        "machine": platform.machine(),
        "gpu": "",
    }
