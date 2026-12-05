"""Inference precision: fp32, fp16, bf16 or auto, by device."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from nowcastfoundation import forecaster as foundation
from nowcastfoundation.backends import chronos2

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
    assert chronos2.inference_precision(device, "auto") == want


def test_precision_comes_from_the_environment_auto_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every forecast takes the device's half precision unless told:
    # fp32 on the CPU, fp16 on an RTX 2070.
    import torch

    monkeypatch.delenv("PRECISION", raising=False)
    assert chronos2.inference_precision("cpu") == "fp32"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (7, 5))
    assert chronos2.inference_precision("cuda") == "fp16"
    monkeypatch.setenv("PRECISION", "bf16")
    assert chronos2.inference_precision("cpu") == "bf16"
    monkeypatch.setenv("PRECISION", "fp8")
    with pytest.raises(ValueError, match="fp8"):
        chronos2.inference_precision("cpu")


class _Pipeline:
    """Records whether each pass ran under autocast, and its dtype."""

    quantiles = (0.1, 0.5, 0.9)

    def __init__(self) -> None:
        self.seen: list = []

    def predict_quantiles(
        self, inputs, prediction_length, quantile_levels, **_kw
    ):
        import torch

        on = torch.is_autocast_enabled("cpu")
        self.seen.append(torch.get_autocast_dtype("cpu") if on else None)
        q = np.zeros((1, prediction_length, len(quantile_levels)))
        return [torch.tensor(q, dtype=torch.float32) for _ in inputs], None


def _group() -> dict:
    return {"target": np.ones((1, 5))}


@pytest.mark.parametrize(
    ("precision", "want"), [("fp32", None), ("bf16", "bfloat16")]
)
def test_predict_runs_under_the_precision(
    monkeypatch: pytest.MonkeyPatch, precision: str, want: str | None
) -> None:
    import torch

    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PRECISION", precision)
    pipe = _Pipeline()
    foundation._predict(pipe, [_group()], 3, np.asarray(pipe.quantiles))
    assert pipe.seen == [None if want is None else getattr(torch, want)]


@pytest.mark.parametrize(
    ("device", "precision", "want"),
    [
        ("cpu", None, ""),
        ("cpu", "bf16", "cpu-bf16"),
        ("mps", None, "mps-bf16"),
        ("cuda", None, "cuda-fp16"),
    ],
)
def test_a_score_cache_key_names_every_device_but_the_cpu_at_fp32(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    precision: str | None,
    want: str,
) -> None:
    # The CPU at fp32 adds nothing, so every key made before devices were
    # keyed stays; any other device or precision is its own.
    import torch

    monkeypatch.delenv("PRECISION", raising=False)
    if precision:
        monkeypatch.setenv("PRECISION", precision)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (7, 5))
    assert chronos2.device_key(device) == want


def test_the_provenance_names_the_device_precision_and_machine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import platform

    monkeypatch.delenv("PRECISION", raising=False)
    got = chronos2.device_provenance("cpu")
    assert got == {
        "device": "cpu",
        "precision": "fp32",
        "machine": platform.machine(),
        "gpu": "",
    }
