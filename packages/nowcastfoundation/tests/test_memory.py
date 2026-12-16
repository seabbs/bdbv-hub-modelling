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


def test_a_job_without_a_share_sizes_itself_to_the_card():
    assert memory.within_share(5 * GIB, CARD_8GB, GIB, None) == (
        5 * GIB,
        CARD_8GB,
    )


def test_a_job_sharing_a_card_sizes_itself_to_its_share():
    share = 2 * GIB
    # Its share is its total, and what of it it has not allocated is free.
    assert memory.within_share(5 * GIB, CARD_8GB, GIB // 2, share) == (
        share - GIB // 2,
        share,
    )
    # Never more than the card has free.
    assert memory.within_share(GIB, CARD_8GB, 0, share) == (GIB, share)


def test_the_share_comes_from_the_environment_less_the_context(monkeypatch):
    monkeypatch.delenv(memory.SHARE_ENV, raising=False)
    assert memory.share_bytes() is None
    monkeypatch.setenv(memory.SHARE_ENV, "2048")
    assert memory.share_bytes() == 2048 * 2**20 - memory.CONTEXT_BYTES


def test_a_scorer_s_need_holds_a_pass_and_its_chunks():
    need = memory.scorer_bytes(1000, 27)
    pass_bytes = memory.FORECAST.need(1000, 27)
    assert need > memory.CONTEXT_BYTES + memory.WEIGHTS_BYTES + pass_bytes
    # A pass of its series fits in what its share leaves past the weights.
    room = need - memory.CONTEXT_BYTES - memory.WEIGHTS_BYTES
    assert memory.forecast_budget(room, room, 0) >= 1000 * 27 - 1
    assert memory.scorer_bytes(1000, 27, "fp32") > need


A40 = 48 * 2**30


def test_chronos2_s_sizing_is_the_default():
    assert memory.training_capacity(A40) == memory.training_capacity(
        A40, backend="chronos2"
    )
    assert memory.held_capacity(A40) == memory.held_capacity(
        A40, backend="chronos2"
    )
    assert memory.forecast_budget(A40, A40) == memory.forecast_budget(
        A40, A40, backend="chronos2"
    )


def test_a_larger_chronos3_fits_fewer_series():
    sizes = ("chronos3-tiny", "chronos3-mini", "chronos3-base")
    fits = [memory.training_capacity(A40, backend=b) for b in sizes]
    assert fits == sorted(fits, reverse=True)
    chronos2 = memory.training_capacity(A40)
    # Base's layers are 24 of width 1,024 against Chronos-2's 12 of 768.
    assert fits[-1] == pytest.approx(chronos2 / (8 / 3), rel=0.05)


def test_a_chronos3_forecast_counts_its_upsampled_tokens():
    small = memory.forecast_budget(A40, A40, backend="chronos3-small")
    chronos2 = memory.forecast_budget(A40, A40)
    # Chronos-3 small is Chronos-2's width and depth, at four times the
    # tokens of a short history.
    assert small == pytest.approx(chronos2 / 4, rel=0.05)


def test_the_block_limit_follows_the_backend():
    from nowcastfoundation.finetune import chronos as ft

    base = ft.auto_block_limit(A40, 6000, backend="chronos3-base")
    assert base < ft.auto_block_limit(A40, 6000)
