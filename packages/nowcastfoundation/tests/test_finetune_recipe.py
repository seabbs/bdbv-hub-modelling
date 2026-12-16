"""The realised recipe: what `auto` resolves to on a device, kept on resume."""

import math

import pytest

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import stream as fs

GB = 2**30


def test_a_state_resumes_only_with_the_recipe_it_was_saved_with():
    recipe = {"batch_size": 1024, "learning_rate": 2e-5, "block_limit": 6000}
    fs.check_recipe({"recipe": recipe}, dict(recipe), "state")
    fs.check_recipe(None, recipe, "state")
    fs.check_recipe({"step": 3}, recipe, "state")
    with pytest.raises(ValueError, match="batch_size 1024, not 256"):
        fs.check_recipe({"recipe": recipe}, recipe | {"batch_size": 256}, "s")


def test_a_number_batch_is_kept_and_auto_follows_the_memory():
    assert ft.resolve_batch_size(512, "cpu") == 512
    assert ft.batch_size_arg("auto") == "auto"
    assert ft.batch_size_arg("300") == 300
    small = ft.auto_batch_size(8 * GB)
    large = ft.auto_batch_size(48 * GB)
    assert small == ft.REFERENCE_BATCH
    assert large > small
    assert large % ft.BATCH_STEP == 0
    assert ft.auto_batch_size(None) == ft.REFERENCE_BATCH


def test_the_rates_scale_with_the_square_root_of_the_batch():
    assert ft.scaled_rate(1e-5, ft.REFERENCE_BATCH) == 1e-5
    assert ft.scaled_rate(1e-5, 4 * ft.REFERENCE_BATCH) == pytest.approx(2e-5)
    assert ft.scaled_rate(1e-3, 2 * ft.REFERENCE_BATCH) == pytest.approx(
        1e-3 * math.sqrt(2)
    )


def test_the_rates_stay_at_their_base_with_the_scaling_off():
    assert ft.scaled_rate(1e-5, 4 * ft.REFERENCE_BATCH, "none") == 1e-5
    assert ft.scaled_rate(
        1e-5, 4 * ft.REFERENCE_BATCH, "sqrt"
    ) == pytest.approx(2e-5)
    with pytest.raises(ValueError, match="rate scaling"):
        ft.scaled_rate(1e-5, 512, "linear")


def test_the_rate_scaling_enters_the_settings_only_when_off():
    assert fs.rate_settings("sqrt") == {}
    assert fs.rate_settings("none") == {"rate_scaling": "none"}


@pytest.mark.parametrize(
    ("card", "total"),
    [
        ("RTX 2070", 8_361_017_344),
        ("A100 40 GB", 42_298_834_944),
        ("A40", 47_697_362_944),
        ("A100 80 GB", 85_095_874_560),
        ("B200", 191_000_000_000),
    ],
)
def test_auto_is_on_the_grid_and_capped_on_every_card(card, total):
    batch = ft.auto_batch_size(total)
    assert batch % ft.BATCH_STEP == 0, card
    assert ft.REFERENCE_BATCH <= batch <= ft.MAX_BATCH, card


def test_auto_grows_with_the_card_up_to_the_cap():
    cards = [8_361_017_344, 42_298_834_944, 47_697_362_944, 85_095_874_560]
    batches = [ft.auto_batch_size(t) for t in cards]
    assert batches == sorted(batches)
    assert batches[1] > batches[0]
    assert batches[3] > batches[2]
    assert ft.auto_batch_size(191_000_000_000) == ft.MAX_BATCH


def test_the_cli_rate_scaling_is_sqrt_unless_given():
    argv = [
        "sims",
        "out",
        "--train-seeds",
        "1",
        "2",
        "--validation-seeds",
        "3",
        "4",
    ]
    assert fs.build_parser().parse_args(argv).rate_scaling == "sqrt"
    args = fs.build_parser().parse_args([*argv, "--rate-scaling", "none"])
    assert args.rate_scaling == "none"
