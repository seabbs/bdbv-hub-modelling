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
