"""The realised recipe, kept on resume."""

import pytest

from nowcastfoundation.finetune import stream as fs


def test_a_state_resumes_only_with_the_recipe_it_was_saved_with():
    recipe = {"batch_size": 1024, "learning_rate": 2e-5, "block_limit": 6000}
    fs.check_recipe({"recipe": recipe}, dict(recipe), "state")
    fs.check_recipe(None, recipe, "state")
    with pytest.raises(ValueError, match="batch_size not recorded"):
        fs.check_recipe({"step": 3}, recipe, "state")
    with pytest.raises(ValueError, match="batch_size 1024, not 256"):
        fs.check_recipe({"recipe": recipe}, recipe | {"batch_size": 256}, "s")


def test_the_refusal_names_how_to_start_afresh():
    recipe = {"block_limit": 7150}
    with pytest.raises(ValueError, match="FRESH=<run>"):
        fs.check_recipe({"recipe": recipe}, {"block_limit": 4500}, "s")


@pytest.mark.parametrize("entry", ["lora", "release_layer"])
def test_a_state_saved_before_an_entry_was_kept_is_refused(entry):
    old = {"batch_size": 256}
    with pytest.raises(ValueError, match=f"{entry} not recorded"):
        fs.check_recipe({"recipe": old}, old | {entry: {"a": 1}}, "state")


def test_a_run_does_not_resume_with_other_late_starts():
    start = {"share": 0.15, "age_share": {"dist": "uniform", "upper": 1}}
    saved = fs.release_recipe({"start": start})
    fs.check_recipe({"recipe": saved}, dict(saved), "state")
    other = fs.release_recipe({"start": start | {"share": 0.3}})
    with pytest.raises(ValueError, match="release_layer"):
        fs.check_recipe({"recipe": saved}, other, "state")
    with pytest.raises(ValueError, match="release_layer"):
        fs.check_recipe({"recipe": saved}, fs.release_recipe(None), "state")
