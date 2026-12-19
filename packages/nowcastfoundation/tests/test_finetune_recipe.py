"""The realised recipe, kept on resume."""

import pytest

from nowcastfoundation.finetune import stream as fs


def test_a_state_resumes_only_with_the_recipe_it_was_saved_with():
    recipe = {"batch_size": 1024, "learning_rate": 2e-5, "block_limit": 6000}
    fs.check_recipe({"recipe": recipe}, dict(recipe), "state")
    fs.check_recipe(None, recipe, "state")
    fs.check_recipe({"step": 3}, recipe, "state")
    with pytest.raises(ValueError, match="batch_size 1024, not 256"):
        fs.check_recipe({"recipe": recipe}, recipe | {"batch_size": 256}, "s")


def test_the_refusal_names_how_to_start_afresh():
    recipe = {"block_limit": 7150}
    with pytest.raises(ValueError, match="FRESH=<run>"):
        fs.check_recipe({"recipe": recipe}, {"block_limit": 4500}, "s")
