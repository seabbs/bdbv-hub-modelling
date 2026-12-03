"""One GPU memory model sizes forecasts, training steps and blocks."""

import pytest

from nowcastfoundation import memory

GIB = 2**30
CARD_8GB = 8 * GIB
CARD_48GB = 48 * 10**9


def test_the_model_reproduces_the_measured_peaks():
    # RTX 2070, fp16, 27 tokens: forecasts and recomputed training steps.
    forecast = {990: 1.207, 1980: 1.861, 3960: 3.023, 5985: 4.448}
    for series, peak in forecast.items():
        got = memory.FORECAST.need(series, 27) / GIB
        # The chunks' share of spare memory comes on top of `need`.
        assert got <= peak + 0.05
        assert got >= 0.6 * peak
    train = {495: 1.206, 990: 2.682, 1980: 4.642, 2475: 5.795}
    for series, peak in train.items():
        got = memory.TRAIN_RECOMPUTED.need(series, 27) / GIB
        assert got == pytest.approx(peak, abs=0.25)


def test_an_8gb_card_trains_and_forecasts_what_it_did():
    # 2,475 series trained and 2,970 ran out of memory at 27 tokens.
    assert 2_475 <= memory.training_capacity(CARD_8GB, 27) < 2_970
    # Fewer at the longer horizons the limit allows for.
    assert memory.training_capacity(CARD_8GB) < memory.training_capacity(
        CARD_8GB, 27
    )
    # A step with nothing recomputed ran out of memory from about 300.
    assert 200 <= memory.held_capacity(CARD_8GB, 27) < 495
    # Forecast passes: 6,000 series fitted and 7,000 did not, with about
    # 7 GB free.
    free = 7 * GIB
    series = memory.forecast_budget(free, CARD_8GB) // 27
    assert 5_000 <= series < 6_975


def test_a_48gb_card_takes_six_times_as_much():
    small = memory.training_capacity(CARD_8GB)
    large = memory.training_capacity(CARD_48GB)
    assert 5 * small < large < 8 * small
    held = memory.held_capacity(CARD_48GB)
    assert 1_500 < held < 2_500
    # The whole Ebola block in one forecast pass, with the card free.
    assert memory.forecast_budget(CARD_48GB, CARD_48GB) // 27 > 24_570


def test_fp32_halves_what_fits():
    half = memory.training_capacity(CARD_48GB, 27)
    full = memory.training_capacity(CARD_48GB, 27, precision="fp32")
    assert full == pytest.approx(half / 2, rel=0.02)


def test_nothing_fits_a_card_too_small():
    assert memory.training_capacity(GIB // 2) == 0
    assert memory.forecast_budget(0, CARD_8GB) == 1


def test_checkpoint_above_auto_is_what_a_step_holds(monkeypatch):
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs

    assert fs.checkpoint_above_arg("auto") == "auto"
    assert fs.checkpoint_above_arg("500") == 500
    assert fs.resolve_checkpoint_above(500, "cuda", "fp16") == 500
    monkeypatch.setattr(ft, "gpu_memory", lambda _d: CARD_8GB)
    got = fs.resolve_checkpoint_above("auto", "cuda", "fp16")
    assert got == memory.held_capacity(CARD_8GB)
    assert fs.resolve_checkpoint_above("auto", "cuda", "fp32") < got
    monkeypatch.setattr(ft, "gpu_memory", lambda _d: CARD_48GB)
    assert fs.resolve_checkpoint_above("auto", "cuda:1", "bf16") > 4 * got
    # Off CUDA no card sizes it.
    assert fs.resolve_checkpoint_above("auto", "cpu", "fp32") == (
        fs.OFF_GPU_CHECKPOINT_ABOVE
    )


def test_the_block_limit_takes_the_same_fit():
    from nowcastfoundation.finetune import chronos as ft

    fits = memory.training_capacity(CARD_48GB)
    assert ft.auto_block_limit(CARD_48GB, cap=100_000) == fits // 50 * 50
