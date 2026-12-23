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


def test_the_masks_grow_with_the_square_of_the_rows():
    one = memory.mask_bytes(100, 27)
    assert one == memory.MASKS_ALIVE * 27 * 100 * 100 * 2
    assert memory.mask_bytes(200, 27) == 4 * one
    assert memory.mask_bytes(100, 27, "fp32") == 2 * one


def test_each_size_fits_fewer_series_than_the_one_below():
    sizes = ("tiny", "mini", "small", "base")
    fits = [memory.training_capacity(CARD_48GB, size=s) for s in sizes]
    assert fits == sorted(fits, reverse=True)
    held = [memory.held_capacity(CARD_48GB, size=s) for s in sizes]
    assert held == sorted(held, reverse=True)
    assert all(h < f for h, f in zip(held, fits, strict=True))


def test_a_48gb_card_fits_more_than_an_8gb_one():
    for size in ("tiny", "mini", "base"):
        small = memory.training_capacity(CARD_8GB, size=size)
        assert memory.training_capacity(CARD_48GB, size=size) > 2 * small


def test_the_small_sizes_train_on_an_8gb_card():
    assert memory.training_capacity(CARD_8GB, size="mini") > 1_000
    assert memory.training_capacity(CARD_8GB, size="tiny") > 1_500


def test_fp32_fits_fewer():
    half = memory.training_capacity(CARD_48GB, 27)
    full = memory.training_capacity(CARD_48GB, 27, precision="fp32")
    assert half / 2.2 < full < half


def test_nothing_fits_a_card_too_small():
    assert memory.training_capacity(GIB // 2) == 0
    assert memory.held_capacity(GIB // 2) == 0


def test_a_pass_counts_its_masks_and_upsampled_tokens():
    plain = memory.pass_cost(1000, 27)
    cost = memory.scaled(memory.FORECAST, "base")
    assert plain == cost.per_token * 1000 * 27 + memory.mask_bytes(1000, 27)
    assert memory.pass_cost(1000, 27, upsampling=True) > 3 * plain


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
    assert ft.auto_block_limit(CARD_48GB) == fits // 50 * 50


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


def test_a_scorer_s_need_holds_its_weights_and_a_pass():
    need = memory.scorer_bytes(1000, 27)
    pass_bytes = memory.pass_cost(1000, 27)
    assert need > memory.CONTEXT_BYTES + memory.WEIGHTS["base"] + pass_bytes
    assert memory.scorer_bytes(1000, 27, "fp32") > need
    assert memory.scorer_bytes(1000, 27, size="tiny") < need


def test_each_size_s_heads_are_its_hugging_face_config_s():
    # amazon/chronos-3-<size> config.json `num_heads`.
    assert memory.HEADS == {
        "tiny": 8,
        "mini": 8,
        "small": 12,
        "base": 16,
        "large": 24,
    }


def test_a_training_step_s_group_attention_holds_a_copy_per_head():
    # Charlotte's block on an 80 GB A100: 5,658 series over 32 tokens on
    # base failed a 32.8 GB request, 1,024 bytes a pair of series, a
    # copy of the mask for each of base's 16 heads at 2 bytes.
    rows, tokens = 5_658, 32
    one = memory.mask_bytes(rows, tokens, heads=memory.HEADS["base"])
    without = memory.mask_bytes(rows, tokens)
    per_copy = (one - without) / memory.HEAD_COPIES
    assert per_copy == pytest.approx(32.8e9, rel=0.01)


def test_the_block_charlotte_s_a100_could_not_hold_is_over_its_limit():
    # Its 5,658 series no longer fit base's training capacity there, at
    # its 32 tokens or the sizing's own.
    for tokens in (32, memory.TRAIN_TOKENS):
        assert memory.training_capacity(80 * 10**9, tokens) < 5_658


def test_the_heads_never_raise_a_size_s_held_capacity():
    # Where the series' own cost binds first (base) they change nothing.
    lower = []
    for size in memory.HEADS:
        held = memory.held_capacity(CARD_48GB, size=size)
        alone = memory.held_capacity(CARD_48GB, size=size, heads=0)
        assert held <= alone
        lower.append(held < alone)
    assert any(lower)


A40 = 47_697_690_624
"""An A40's memory as CUDA reports it."""


def _step_need(rows, tokens, size, precision="bf16"):
    """A recomputed training step's bytes above the weights, by the model."""
    cost = memory.scaled(memory.TRAIN_RECOMPUTED, size).at(precision)
    return cost.need(rows, tokens) + memory.mask_bytes(
        rows, tokens, precision, memory.HEADS[size]
    )


def test_tiny_s_block_that_an_a40_could_not_hold_is_over_its_limit():
    # tiny's block 1499 (7,137 series over 21 tokens, recomputed, bf16)
    # held 34.6 GB of an A40 (13.08 GB free) and asked 17.15 GB more,
    # each time it ran alone.
    rows, tokens = 7_137, 21
    held = A40 - 13_077_643_264
    assert _step_need(rows, tokens, "tiny") >= held + 17_152_606_208
    for at in (tokens, memory.TRAIN_TOKENS):
        got = memory.training_capacity(A40, at, "bf16", size="tiny")
        assert got < rows


@pytest.mark.parametrize(
    ("size", "rows", "tokens", "peak"),
    [
        # Each run's highest peaks on an A40 (train/memory.csv, bf16,
        # recomputed), the weights included.
        ("tiny", 7_137, 15, 30.84e9),
        ("tiny", 7_128, 13, 27.39e9),
        ("tiny", 5_904, 17, 24.27e9),
        ("tiny", 6_358, 9, 16.82e9),
        ("mini", 4_653, 10, 10.80e9),
        ("mini", 3_538, 16, 9.88e9),
        ("mini", 3_008, 6, 3.50e9),
    ],
)
def test_the_model_is_above_the_measured_training_peaks(
    size, rows, tokens, peak
):
    assert _step_need(rows, tokens, size) + memory.WEIGHTS[size] >= peak


def test_the_german_block_s_upsampled_mask_is_the_one_that_ran_out():
    # Job 8216318, reference-tiny: one German block of 4,998 rows over
    # 19 tokens, upsampled, asked 3.54 GiB for one group mask in bf16.
    one = memory.mask_bytes(4998, 19 * memory.UPSAMPLING, "bf16")
    one //= memory.MASKS_ALIVE
    assert one / GIB == pytest.approx(3.54, abs=0.01)
    need = memory.pass_need(4998, 19, "tiny", True, "bf16")
    assert need > memory.MASKS_ALIVE * one


def test_a_pool_s_passes_on_one_card_fit_it():
    # Eight workers on an A40 (44.42 GiB), each holding its context and
    # weights: the passes share what is left within the margin.
    card, held, n = int(44.42 * GIB), 100 * 2**20, 8
    budget = memory.pass_budget(card, held, n)
    assert budget == int(
        card * (1 - memory.MARGIN) - n * (memory.CONTEXT_BYTES + held)
    )
    need = memory.pass_need(4998, 20, "tiny", True, "bf16")
    at_once = max(1, budget // need)
    assert at_once * need + n * (memory.CONTEXT_BYTES + held) <= card
    # Each worker sizing its pass to the whole card, as before, did not.
    assert n * need > card
    # A card too small for the workers' weights leaves the passes nothing.
    assert memory.pass_budget(GIB, held, n) == 0


def test_a_small_block_s_heads_attend_together_and_a_large_one_s_apart():
    base = memory.HEADS["base"]
    assert memory.heads_at_once(512, 27, base) == base
    assert memory.heads_at_once(5_658, 32, base) == 1
    some = memory.heads_at_once(800, 27, base)
    assert 1 < some < base
    assert some * 27 * 800 * 800 <= memory.HEAD_ELEMENTS


def test_a_large_step_s_pairs_cost_one_group_of_heads():
    base = memory.HEADS["base"]
    # One head at a time: the copies of a single slice.
    one = memory.group_bytes(5_658, 32, "bf16", "base")
    assert one == memory.GROUP_COPIES * 32 * 5_658**2 * 2
    # Well under the copies of every head that the block limit allows for.
    assert one * 7 < memory.mask_bytes(5_658, 32, "bf16", base)
    # Never over the group's budget where more than one head fits.
    some = memory.group_bytes(800, 27, "bf16", "base")
    assert some <= memory.GROUP_COPIES * memory.HEAD_ELEMENTS * 2


def test_a_small_step_s_layers_each_hold_their_weights():
    base, layers = memory.HEADS["base"], memory.LAYERS["base"]
    got = memory.group_bytes(100, 27, "bf16", "base")
    copies = memory.GROUP_COPIES + layers
    assert got == copies * base * 27 * 100**2 * 2
