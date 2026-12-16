"""The Chronos-3 runs: the main run's recipe on another backend."""

from flowlib import runs

SIZES = ("base", "mini", "tiny")


def _found():
    cfg = runs.load_config()
    return cfg, runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})


def test_each_chronos3_size_has_a_run_with_the_main_recipe():
    cfg, found = _found()
    main = found["finetuned"]
    assert main.ft["backend"] == "chronos2"
    for size in SIZES:
        run = found[f"chronos3{size}"]
        assert run.ft["backend"] == f"chronos3-{size}"
        same = ("learning_rate", "bias_lr", "series_bias", "layout")
        # No aggregate rows: the aggregation head gives the totals.
        assert run.ft["sources"] == ["daily", "weekly", "3day"], size
        assert run.ft["bias_pairs"] == ["delays", "up", "down"], size
        for key in (*same, "prefixes", "outbreaks", "cuts", "batch_size"):
            assert run.ft[key] == main.ft[key], (size, key)
    assert "chronos3base" in runs.trained(cfg, found)


def test_a_run_passes_its_backend_to_the_trainer_unless_chronos2():
    _, found = _found()
    assert "--backend" not in runs.trainer_options(found["finetuned"])
    opts = runs.trainer_options(found["chronos3base"])
    assert "--backend chronos3-base" in opts


def test_chronos3_runs_score_their_validation_loss_in_the_trainer():
    # The offloaded evaluator scores Chronos-2 adapters only.
    _, found = _found()
    for size in SIZES:
        assert found[f"chronos3{size}"].ft["eval"] == "local"


def test_chronos3_base_scales_by_place_only_as_an_option():
    cfg, found = _found()
    run = found["chronos3base-placescale"]
    assert run.ft["backend"] == "chronos3-base"
    assert run.ft["scale"] == "place"
    assert "chronos3base-placescale" not in runs.trained(cfg, found)
    opts = runs.trainer_options(run)
    assert "--backend chronos3-base" in opts
    assert "--scale place" in opts


def test_a_run_may_forecast_through_upsampling():
    _, found = _found()
    run = found["chronos3base"]
    assert not run.ft.get("context_upsampling", False)
    assert "--context-upsampling" not in runs.trainer_options(run)
    up = runs.Run(run.name, {**run.ft, "context_upsampling": True}, run.dir)
    assert "--context-upsampling" in runs.trainer_options(up)


def test_chronos3_base_trains_without_the_bias_only_as_an_option():
    cfg, found = _found()
    run = found["chronos3base-nobiases"]
    assert run.ft["backend"] == "chronos3-base"
    assert not run.ft["series_bias"]
    assert run.ft["sources"] == found["chronos3base"].ft["sources"]
    assert "chronos3base-nobiases" not in runs.trained(cfg, found)
    assert "--series-bias" not in runs.trainer_options(run)


def test_the_head_trains_only_when_a_run_asks():
    _, found = _found()
    run = found["chronos3base"]
    assert not run.ft.get("head_loss", False)
    assert "--head-loss" not in runs.trainer_options(run)
    head = runs.Run(run.name, {**run.ft, "head_loss": True}, run.dir)
    assert "--head-loss" in runs.trainer_options(head)
