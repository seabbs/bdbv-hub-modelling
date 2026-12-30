"""The model each run fine-tunes: its size and settings."""

import pytest
from flowlib import runs

LOCAL = {"ROOT": "/data", "SIMS_FROM": ""}


def _found(local=LOCAL):
    cfg = runs.load_config()
    return cfg, runs.resolve(cfg, local)


def test_the_size_runs_take_the_main_recipe_at_another_size():
    cfg, found = _found()
    main = found["finetuned"]
    assert main.ft["size"] == "base"
    for size in ("tiny", "mini"):
        run = found[f"{size}-finetuned"]
        assert run.ft["size"] == size
        same = ("learning_rate", "bias_lr", "series_bias", "layout")
        for key in (*same, "prefixes", "outbreaks", "cuts", "batch_size"):
            assert run.ft[key] == main.ft[key], (size, key)
    assert runs.trained(cfg, found)[:4] == [
        "tiny-finetuned",
        "mini-finetuned",
        "nobiases",
        "finetuned",
    ]


def test_the_runs_train_on_the_plain_sources():
    # No aggregate rows: the aggregation head gives the totals.
    _, found = _found()
    for run in found.values():
        if not run.real:
            assert run.ft["sources"] == ["daily", "weekly", "3day"], run.name


def test_the_ablation_trains_without_the_biases():
    _, found = _found()
    run = found["nobiases"]
    assert not run.ft["series_bias"]
    assert "--series-bias" not in runs.trainer_options(run)
    assert "--series-bias" in runs.trainer_options(found["finetuned"])


def test_the_real_data_run_passes_its_size_to_its_trainer():
    _, found = _found({**LOCAL, "MODEL_SIZE": "mini"})
    assert "--size mini" in runs.real_trainer_options(found["realdata"])


def test_the_model_option_names_the_size_and_its_settings():
    assert runs.model_option({"size": "base"}) == "--size base"
    got = runs.model_option(
        {"size": "mini", "context_upsampling": True, "head_loss": True}
    )
    assert got == "--size mini --context-upsampling --head-loss"


def test_every_run_passes_its_size_to_the_trainer():
    _, found = _found()
    assert "--size base" in runs.trainer_options(found["finetuned"])
    assert "--size tiny" in runs.trainer_options(found["tiny-finetuned"])
    for run in found.values():
        opts = runs.trainer_options(run)
        assert "--context-upsampling" not in opts
        assert "--head-loss" not in opts


def test_model_size_in_the_local_config_sets_every_run_s_size():
    _, found = _found({**LOCAL, "MODEL_SIZE": "mini"})
    assert {run.ft["size"] for run in found.values()} == {"mini"}
    assert "--size mini" in runs.trainer_options(found["finetuned"])
    assert "--size base" not in runs.trainer_options(found["finetuned"])


def test_an_unknown_model_size_is_refused():
    with pytest.raises(ValueError, match="MODEL_SIZE=huge"):
        _found({**LOCAL, "MODEL_SIZE": "huge"})


def test_the_sizes_are_the_model_s():
    chronos3 = pytest.importorskip("nowcastfoundation.backends.chronos3")
    assert tuple(chronos3.SIZES) == runs.SIZES


def test_model_size_is_a_local_setting():
    from flowlib import localconfig

    assert "MODEL_SIZE" in localconfig.OPTIONAL


def test_the_worst_block_check_is_on_unless_a_run_turns_it_off():
    # On by default: the trainer runs it without an option.
    _, found = _found()
    run = found["finetuned"]
    assert run.ft["worst_block_check"] is True
    assert "worst-block-check" not in runs.trainer_options(run)
    run.ft["worst_block_check"] = False
    assert "--no-worst-block-check" in runs.trainer_options(run)


def test_the_real_data_run_takes_the_worst_block_switch():
    _, found = _found()
    run = found["realdata"]
    assert "worst-block-check" not in runs.real_trainer_options(run)
    run.ft["worst_block_check"] = False
    assert "--no-worst-block-check" in runs.real_trainer_options(run)
