"""One setting, CHRONOS_SIZE, sets the size the forecasts run at.

CI runs the fit store at `tiny`, as it cannot run `base`; the HPC
forecasts at `base`, the default.
"""

import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation.backends import chronos3 as backend3


def test_the_size_is_base_unless_set(monkeypatch):
    monkeypatch.delenv(backend3.SIZE_ENV, raising=False)
    assert backend3.size_setting() == "base"
    monkeypatch.setenv(backend3.SIZE_ENV, "tiny")
    assert backend3.size_setting() == "tiny"


def test_an_unknown_size_is_an_error(monkeypatch):
    monkeypatch.setenv(backend3.SIZE_ENV, "huge")
    with pytest.raises(ValueError, match=backend3.SIZE_ENV):
        backend3.size_setting()


def test_zero_shot_weights_are_the_set_size(monkeypatch):
    monkeypatch.setenv(backend3.SIZE_ENV, "tiny")
    assert backend3.weights_of().size == "tiny"


def test_the_size_is_in_the_model_and_so_its_fit_keys(monkeypatch):
    monkeypatch.delenv(backend3.SIZE_ENV, raising=False)
    base = fc._zeroshot("foundation_zeroshot")
    monkeypatch.setenv(backend3.SIZE_ENV, "tiny")
    tiny = fc._zeroshot("foundation_zeroshot")
    assert (base.size, tiny.size) == ("base", "tiny")
    assert repr(base) != repr(tiny)


def test_latest_loads_the_set_size_s_run(monkeypatch, tmp_path):
    conf = tmp_path / "finetune.toml"
    conf.write_text('run = "finetuned"\n')
    monkeypatch.delenv(backend3.SIZE_ENV, raising=False)
    assert fc.main_run(conf) == "finetuned"
    monkeypatch.setenv(backend3.SIZE_ENV, "tiny")
    assert fc.main_run(conf) == "tiny-finetuned"


def test_a_cuda_forecast_loads_in_the_device_s_precision(monkeypatch):
    # Upstream loads the checkpoint's fp16 on CUDA; the forecast runs in
    # the precision the device's provenance records.
    torch = pytest.importorskip("torch")

    from nowcastfoundation.backends import runtime

    monkeypatch.setattr(runtime, "inference_precision", lambda _d: "bf16")
    assert backend3.load_dtype("cuda:0") is torch.bfloat16
    monkeypatch.setattr(runtime, "inference_precision", lambda _d: "fp16")
    assert backend3.load_dtype("cuda") is torch.float16
    assert backend3.load_dtype("cpu") is None
