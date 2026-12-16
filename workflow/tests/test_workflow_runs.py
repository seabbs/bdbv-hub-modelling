"""Runs are config entries: the same rules, each run in its own folder."""

import re

import pytest
from flowlib import compute, localconfig, runs
from test_workflow_dryrun import FT, _jobs_of, dry, dry_run

pytest.importorskip("snakemake")

TWO = {
    **FT,
    "runs": {"a": {}, "b": {"prefixes": [250], "outbreaks": 250}},
    "train_runs": ["a", "b"],
}


LAYER = "packages/nowcastfoundation/config/finetune/release-layer.yaml"


def test_the_committed_runs_are_the_fine_tuned_model_and_its_ablations():
    cfg = runs.load_config()
    assert list(cfg["runs"]) == [
        "finetuned",
        "nobiases",
        "withinplace",
        "parentchild",
        "nodelays",
        "realdata",
        "placescale",
    ]
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    # The real-data run trains through a target of its own, and the
    # place scale run only when asked for (RUNS=placescale).
    assert runs.trained(cfg, found) == [
        "finetuned",
        "nobiases",
        "withinplace",
        "parentchild",
        "nodelays",
    ]


def test_the_place_scale_run_is_the_recipe_scaled_by_place():
    cfg = runs.load_config()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    a, b = found["finetuned"].ft, found["placescale"].ft
    assert (a["scale"], b["scale"]) == ("row", "place")
    assert {k: v for k, v in a.items() if k != "scale"} == {
        k: v for k, v in b.items() if k != "scale"
    }
    # Its trainer command is the recipe's with `--scale place` alone, so
    # its settings hash differs only by the place scale's entries.
    got = runs.trainer_options(found["placescale"])
    want = runs.trainer_options(found["finetuned"])
    assert "--scale" not in want
    assert "--scale place" in got
    assert got.replace(" --scale place", "") == want


def test_the_place_scale_run_trains_when_asked_for_alone(tmp_path):
    # RUNS=placescale trains it from scratch with `--scale place`, and no
    # other run, with every run's settings as committed.
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nRUNS=placescale\n"
    )
    finetune = {k: v for k, v in FT.items() if k != "train_runs"}
    out = dry_run(
        tmp_path, "finetune", config=finetune, quiet=False, extra=["-p"]
    )
    assert out.returncode == 0, out.stderr + out.stdout
    segments = _jobs_of(out, "train_segment")
    assert [re.search(r"run=(\w+)", j["wildcards"])[1] for j in segments] == [
        "placescale",
        "placescale",
    ]
    for job in segments:
        assert "--scale place" in job["shell"]
        assert "--init-adapter" not in job["shell"]
    assert f"{tmp_path}/runs/finetuned/train" not in out.stdout


def test_every_run_trains_with_the_release_layer():
    # The release layer is part of the recipe: the default names its
    # file, so every run, the ablations included, trains with it.
    cfg = runs.load_config()
    assert cfg["finetune"]["release_layer"] == LAYER
    assert (runs.CONFIG.parents[1] / LAYER).is_file()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    for run in found.values():
        assert run.ft["release_layer"] == LAYER
        assert f"--release-layer {LAYER}" in runs.trainer_options(run)


def test_the_no_biases_run_is_the_recipe_without_the_attention_biases():
    cfg = runs.load_config()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    a, b = found["finetuned"].ft, found["nobiases"].ft
    assert a["series_bias"]
    assert not b["series_bias"]
    assert {k: v for k, v in a.items() if k != "series_bias"} == {
        k: v for k, v in b.items() if k != "series_bias"
    }
    assert "--series-bias" not in runs.trainer_options(found["nobiases"])


@pytest.mark.parametrize(
    ("name", "pairs"),
    [("withinplace", "delays agg_of"), ("parentchild", "up down")],
)
def test_the_bias_subset_runs_are_the_recipe_with_some_biases(name, pairs):
    cfg = runs.load_config()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    a, b = found["finetuned"].ft, found[name].ft
    assert b["series_bias"]
    assert {k: v for k, v in a.items() if k != "bias_pairs"} == {
        k: v for k, v in b.items() if k != "bias_pairs"
    }
    got = runs.trainer_options(found[name])
    assert f"--series-bias --bias-lr {b['bias_lr']} --bias-pairs {pairs}" in got
    assert "--bias-pairs" not in runs.trainer_options(found["finetuned"])


def test_runs_scale_by_row_unless_one_asks_for_place():
    cfg = runs.load_config()
    assert cfg["finetune"]["scale"] == "row"
    cfg["runs"] = {**cfg["runs"], "placescale": {"scale": "place"}}
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    for name in ("finetuned", "nobiases", "nodelays"):
        assert "--scale" not in runs.trainer_options(found[name])
    assert "--scale place" in runs.trainer_options(found["placescale"])


def test_bias_pairs_without_the_bias_are_refused():
    cfg = runs.load_config()
    cfg["runs"] = {"x": {"series_bias": False, "bias_pairs": ["same"]}}
    with pytest.raises(ValueError, match="bias_pairs"):
        runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})


def test_a_run_takes_the_finetune_defaults_and_its_overrides():
    cfg = runs.load_config()
    cfg["runs"] = {"x": {"prefixes": [100, 200], "outbreaks": 200}}
    got = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    x = got["x"]
    assert x.ft["prefixes"] == [100, 200]
    assert x.ft["learning_rate"] == cfg["finetune"]["learning_rate"]
    assert x.ft["rounds"] == cfg["grid_rounds"]["rounds"]
    assert x.dir == "/data/runs/x"
    assert x.train == "/data/runs/x/train"
    assert x.prev == {100: None, 200: 100}


def test_the_machine_chooses_where_batches_come_from():
    cfg = runs.load_config()
    got = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": "release"})
    assert got["finetuned"].ft["sims_from"] == "release"
    assert got["finetuned"].elsewhere


def test_the_local_config_names_no_run_folder(tmp_path):
    path = tmp_path / "local.env"
    path.write_text("ROOT=/data\n")
    assert "RUN" not in localconfig.read(path)


def test_each_run_trains_in_its_own_folder(tmp_path):
    jobs = dry(tmp_path, "finetune", config=TWO)
    assert jobs["train_segment"] == 3
    out = dry_run(tmp_path, "finetune", config=TWO, quiet=False)
    assert out.returncode == 0, out.stderr
    for run, n in (("a", 250), ("a", 500), ("b", 250)):
        assert f"{tmp_path}/runs/{run}/train/n{n}/settings.json" in out.stdout
    # The rounds are shared: each batch is simulated once for both runs.
    assert jobs["simulate_batch"] == 66


def test_train_runs_picks_the_runs_finetune_trains(tmp_path):
    jobs = dry(tmp_path, "finetune", config={**TWO, "train_runs": ["b"]})
    assert jobs["train_segment"] == 1


def test_a_local_run_folder_is_refused_with_the_fix():
    cfg = runs.load_config()
    with pytest.raises(ValueError, match="runs/<name>"):
        runs.resolve(cfg, {"ROOT": "/data", "RUN": "/data/old"})


def _run(**ft):
    base = {
        "prefixes": [100, 200],
        "series_bias": False,
        "bias_lr": 0.001,
        "layout": "ragged",
        "real_training": None,
    }
    return runs.Run("r", base | ft, "/x/r")


def test_an_option_is_left_out_when_unset():
    assert runs.option("--a", None) == ""
    assert runs.option("--a", 0) == "--a 0"


def test_a_segment_resumes_from_the_previous_prefix_s_state():
    assert runs.resume_options(_run(), 100) == ""
    got = runs.resume_options(_run(), 200)
    assert got == "--prev /x/r/train/n100/state --prev-n 100"


def test_trainer_options_name_only_the_settings_given():
    assert runs.trainer_options(_run()) == ""
    assert runs.trainer_options(_run(precision="fp16")) == "--precision fp16"
    got = runs.trainer_options(
        _run(series_bias=True, loss_horizon_days=7, quiet_min_cases=None)
    )
    assert got == "--loss-horizon-days 7 --series-bias --bias-lr 0.001"


def test_the_release_layer_is_passed_only_when_a_run_names_one():
    # Late release starts and weekly releases drawn at fine-tune time;
    # a run set to null trains without them.
    assert "--release-layer" not in runs.trainer_options(_run())
    got = runs.trainer_options(_run(release_layer=LAYER))
    assert got == f"--release-layer {LAYER}"


def test_the_no_lags_run_is_the_recipe_on_complete_counts():
    cfg = runs.load_config()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    a, b = found["finetuned"].ft, found["nodelays"].ft
    assert (a["layout"], b["layout"]) == ("ragged", "complete")
    assert {k: v for k, v in a.items() if k != "layout"} == {
        k: v for k, v in b.items() if k != "layout"
    }
    assert "--layout complete" in runs.trainer_options(found["nodelays"])
    assert "--layout" not in runs.trainer_options(found["finetuned"])


def test_a_run_trains_without_waiting_on_any_other(tmp_path):
    # Every run trains on its own: one outside `train_runs`, asked for
    # (by the paper's block combinations, say), plans no other run's
    # segments, and two runs' segments depend on nothing of each other.
    target = f"{tmp_path}/runs/b/train/n250/settings.json"
    jobs = dry(tmp_path, target, config={**TWO, "train_runs": ["a"]})
    assert jobs["train_segment"] == 1
    # Both runs at once: each run's first segment waits on no trainer.
    config = {**TWO, "train_runs": ["a"]}
    out = dry_run(tmp_path, "finetune", target, config=config, extra=["--dag"])
    assert out.returncode == 0, out.stderr
    jobs = dict(re.findall(r'^\s*(\d+)\[label = "([^"]+)"', out.stdout, re.M))
    edges = re.findall(r"^\s*(\d+) -> (\d+)$", out.stdout, re.M)
    trainers = {j for j, label in jobs.items() if label.startswith("train_")}
    assert len(trainers) == 3
    after = {j: set() for j in jobs}
    for a, b in edges:
        after[b].add(a)

    def upstream(j, seen):
        for k in after[j] - seen:
            seen.add(k)
            upstream(k, seen)
        return seen

    firsts = [j for j in trainers if not upstream(j, set()) & trainers]
    assert len(firsts) == 2


def test_the_runs_trainers_queue_in_the_config_s_order(tmp_path):
    # With fewer GPUs than runs, the trained runs go first, in order,
    # then the others; every trainer stays above every other job.
    out = dry_run(
        tmp_path,
        "finetune",
        f"{tmp_path}/runs/b/train/n250/settings.json",
        config={**TWO, "train_runs": ["a"]},
        quiet=False,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    got = {}
    for job in _jobs_of(out, "train_segment"):
        run = re.search(r"run=(\w+)", job["wildcards"])[1]
        got.setdefault(run, set()).add(job["priority"])
    assert min(got["a"]) > max(got["b"])
    assert min(got["b"]) >= compute.TRAIN_PRIORITY
    assert max(got["a"]) < compute.TRAIN_PRIORITY + 1


REAL = {**FT, "runs": {"a": {}, "mixed": {"real_training": "germany"}}}


def test_a_run_with_real_training_mixes_in_the_german_blocks():
    # No committed run mixes real data into the simulations; the option
    # stays for a run that names it.
    cfg = runs.load_config()
    cfg["runs"] = REAL["runs"]
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    a, b = found["a"].ft, found["mixed"].ft
    assert (a["real_training"], b["real_training"]) == (None, "germany")
    assert {k: v for k, v in a.items() if k != "real_training"} == {
        k: v for k, v in b.items() if k != "real_training"
    }
    blocks = "/data/runs/mixed/real-training.pkl"
    assert f"--real-training {blocks}" in runs.trainer_options(found["mixed"])
    assert "--real-training" not in runs.trainer_options(found["a"])


def test_a_real_training_run_cuts_its_german_blocks_before_training(tmp_path):
    target = f"{tmp_path}/runs/mixed/real-training.pkl"
    out = dry_run(tmp_path, target, config=REAL, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    assert "nowcastgermany.finetune_blocks" in out.stdout
    # The window comes from the German config, as the rule reads it.
    assert "--first-date 2021-11-22 --truth-delay 40" in out.stdout
    assert "germany_triangle" in out.stdout


def test_every_run_trains_at_the_config_s_precision():
    cfg = runs.load_config()
    found = runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
    want = cfg["finetune"]["precision"]
    assert want in ("fp32", "fp16", "bf16", "auto")
    for run in found.values():
        got = runs.trainer_options(run)
        if run.ft["precision"] == "fp32":
            # The trainer's own default: existing runs' commands unchanged.
            assert "--precision" not in got
        else:
            assert f"--precision {run.ft['precision']}" in got


def test_only_mixed_precision_is_passed_to_the_trainer():
    assert "--precision" not in runs.trainer_options(_run(precision="fp32"))
    assert "--precision auto" in runs.trainer_options(_run(precision="auto"))


def test_the_paper_config_merges_into_the_workflow_s_as_snakemake_does(
    tmp_path,
):
    # Nested keys merge, as two `configfile:` loads do, rather than the
    # paper's section replacing the workflow's.
    paper = tmp_path / "paper.yaml"
    paper.write_text("endpoints:\n  source: release\nlive_run: x\n")
    base = {"endpoints": {"source": "local", "local_root": "out"}, "a": 1}
    got = runs.with_paper_config(base, paper)
    assert got["endpoints"] == {"source": "release", "local_root": "out"}
    assert got["live_run"] == "x"
    assert got["a"] == 1
    assert base["endpoints"]["source"] == "local"
