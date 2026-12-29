"""The real-data run: real data alone, the recipe, one target."""

import re

import pytest
import yaml
from flowlib import runs
from test_workflow_dryrun import ROOT, _jobs_of, dry, dry_run

pytest.importorskip("snakemake")


def _found():
    cfg = runs.load_config()
    return cfg, runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})


def test_the_real_data_run_is_the_recipe_on_real_data():
    # The data are the only difference from the main run: its layout,
    # its attention biases and its learning rates.
    cfg, found = _found()
    a, real = found["finetuned"], found["realdata"]
    assert real.real
    assert not a.real
    assert real.ft["data"] == "real"
    for key in ("series_bias", "layout", "learning_rate", "bias_lr"):
        assert real.ft[key] == a.ft[key], key
    assert real.ft["series_bias"]
    assert real.ft["layout"] == "ragged"
    # Checkpoints at thousandths of the whole training: 1/8 to all.
    assert real.ft["prefixes"][-1] == 1000
    # They train last, after the other fine-tunes.
    assert runs.trained(cfg, found)[-2:] == ["realdata", "realdata-finetuned"]


def _alone(tmp_path, run="realdata"):
    """Dry-run `finetune_realdata` alone, as its task does (RUNS=realdata):
    it waits on no run before it in `train_runs`."""
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nRUNS={run}\n"
    )
    return dry_run(tmp_path, "finetune_realdata", quiet=False)


def test_the_real_data_run_trains_on_real_data_alone():
    # No simulations and no German blocks mixed into them.
    _, found = _found()
    assert found["realdata"].ft["real_training"] is None
    assert not any(r.ft["real_training"] for r in found.values())


def test_the_real_trainer_takes_the_run_s_recipe():
    _, found = _found()
    opts = runs.real_trainer_options(found["realdata"])
    assert "--series-bias" in opts
    assert "--bias-lr" in opts
    assert "--prefixes 125 250 500 1000" in opts
    # Passes to the series the main run trained on, read from its final
    # checkpoint (an input) at run time: no number in the config.
    assert "--target" not in opts
    assert "target_steps" not in found["realdata"].ft
    assert "--max-passes 20" in opts


def test_the_real_trainer_trains_at_the_config_s_precision():
    # As every simulation run (`trainer_options`): mixed precision only
    # is passed, fp32 being the trainer's default.
    cfg, found = _found()
    real = found["realdata"]
    assert real.ft["precision"] == cfg["finetune"]["precision"]
    opts = runs.real_trainer_options(real)
    if real.ft["precision"] == "fp32":
        assert "--precision" not in opts
    else:
        assert f"--precision {real.ft['precision']}" in opts


def _precision(opts: str) -> str:
    """Return a trainer command's `--precision`, fp32 when absent."""
    words = opts.split()
    if "--precision" not in words:
        return "fp32"
    return words[words.index("--precision") + 1]


def test_the_real_and_simulated_runs_train_at_one_precision():
    # The real-data run takes the simulated runs' precision default
    # (config `finetune.precision`, auto), and both trainers default to
    # fp32 when it is not passed.
    cfg, found = _found()
    assert cfg["finetune"]["precision"] == "auto"
    real = _precision(runs.real_trainer_options(found["realdata"]))
    for name, run in found.items():
        if not run.real:
            assert _precision(runs.trainer_options(run)) == real, name
    assert real == "auto"
    from nowcastfoundation.finetune import realdata, stream

    defaults = {
        p.build_parser().get_default("precision") for p in (realdata, stream)
    }
    assert defaults == {"fp32"}


def test_the_real_trainer_takes_the_configured_validation_split(
    tmp_path, monkeypatch
):
    # The validation dates come from finetune.toml `[realdata_germany]`,
    # not the trainer's defaults.
    toml = tmp_path / "finetune.toml"
    toml.write_text("[realdata_germany]\nvalidation_dates = 9\n")
    monkeypatch.setattr(runs, "FINETUNE_CONFIG", toml)
    _, found = _found()
    opts = runs.real_trainer_options(found["realdata"])
    assert "--validation-dates 9" in opts
    assert "--purge-days" not in opts
    assert "--held-out-dates" not in opts


def test_one_target_cuts_trains_selects_and_publishes(tmp_path):
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nRUNS=realdata\n"
    )
    jobs = dry(tmp_path, "finetune_realdata")
    prefixes = runs.load_config()["runs"]["realdata"]["prefixes"]
    assert jobs["realdata_blocks_germany"] == 1
    assert jobs["realdata_blocks_bdbv"] == 1
    assert jobs["realdata_blocks_sierra_leone"] == 1
    assert jobs["train_real"] == len(prefixes)
    # It trains on the German development half, so nothing scores it there.
    for rule in ("score_run_germany", "run_table", "german_report"):
        assert rule not in jobs
    # The reported checkpoint, its lowest validation loss, is chosen once
    # every checkpoint is saved; it is released once chosen.
    assert jobs["select_checkpoint"] == 1
    # No simulations of its own: any are the fine-tuned run's, whose
    # final checkpoint sets its steps
    # (test_the_real_run_trains_after_the_fine_tuned_run).


def test_the_trainer_resumes_each_checkpoint_from_the_one_before(tmp_path):
    out = _alone(tmp_path)
    assert out.returncode == 0, out.stderr + out.stdout
    shells = [j["shell"] for j in _jobs_of(out, "train_real")]
    assert all("finetune-real" in s for s in shells)
    assert all("--series-bias" in s for s in shells)
    assert any("--until 1000" in s and "n500/state" in s for s in shells)
    blocks = _jobs_of(out, "realdata_blocks_germany")[0]["shell"]
    assert "--realdata" in blocks
    # Every real dataset's blocks: German, BDBV and Sierra Leone.
    assert all("real/sierra-leone.pkl" in s for s in shells)
    cut = _jobs_of(out, "realdata_blocks_sierra_leone")[0]["shell"]
    assert "blocks data/sierra-leone-ebola/sierra_leone_ebola_data.csv" in cut
    _, found = _found()
    assert runs.real_blocks(found["realdata"], found).keys() == {
        "germany",
        "bdbv",
        "sierra_leone",
    }


def _final_settings(run):
    return f"{run.train}/n{max(run.ft['prefixes'])}/settings.json"


def test_the_real_run_takes_its_series_from_the_run_with_no_biases():
    # Its passes aim at the series the simulation runs trained on, read
    # from the final checkpoint of the fastest base one, which trains on
    # the fine-tuned run's simulations: whatever batch either trains at.
    _, found = _found()
    real = found["realdata"]
    assert real.ft["series_from"] == "nobiases"
    assert "steps_from" not in real.ft
    assert runs.series_source(real, found) == (
        _final_settings(found["nobiases"])
    )
    source, main = found["nobiases"].ft, found["finetuned"].ft
    differ = {k for k in {*source, *main} if source.get(k) != main.get(k)}
    assert differ <= {"series_bias", "note"}


@pytest.mark.parametrize("parallel", ["1", "2", "3"])
def test_the_real_run_waits_for_the_main_run_only_in_a_single_file(parallel):
    # Trained two or more at once, the real run's turn comes with no wait
    # on the fine-tuned run, the slowest.
    config = yaml.safe_load((ROOT / "workflow/config.yaml").read_text())
    order = config["train_runs"]
    before = order.index("realdata") - int(parallel)
    waits = [order[i] for i in range(before, -1, -int(parallel))]
    assert ("finetuned" in waits) == (parallel == "1")


def test_the_real_trainer_reads_the_final_checkpoint_it_is_given(tmp_path):
    _, found = _found()
    settings = str(tmp_path / "settings.json")
    opts = runs.real_trainer_options(found["realdata"], settings)
    assert f"--series-from {settings}" in opts
    assert "--series-from" not in runs.real_trainer_options(found["realdata"])


def test_the_real_run_trains_after_the_run_its_series_come_from(tmp_path):
    # Every real checkpoint takes that run's final checkpoint as an input,
    # so it trains after it, to its series.
    out = _alone(tmp_path)
    assert out.returncode == 0, out.stderr + out.stdout
    _, found = _found()
    final = _final_settings(found["nobiases"]).replace("/data", "")
    shells = [j["shell"] for j in _jobs_of(out, "train_real")]
    assert shells
    assert all(final in s for s in shells)
    segments = _jobs_of(out, "train_segment")
    assert segments
    assert all("run=nobiases" in j["wildcards"] for j in segments)


@pytest.mark.parametrize("size", ["tiny", "mini"])
def test_the_smaller_sizes_train_on_real_data_as_base_does(size):
    # Each size's pair is base's: its own blocks, cut for its size, and
    # its own simulation fine-tune as the start and the series.
    _, found = _found()
    main = f"{size}-finetuned"
    raw, tuned = found[f"{size}-realdata"], found[f"{size}-realdata-finetuned"]
    for run, base in ((raw, "realdata"), (tuned, "realdata-finetuned")):
        assert run.real
        assert run.size == size
        assert run.ft["series_from"] == main
        ft, there = run.ft, found[base].ft
        differ = {k for k in {*ft, *there} if ft.get(k) != there.get(k)}
        names = {"size", "note", "series_from", "start_from", "blocks_from"}
        assert differ <= names
    assert "start_from" not in raw.ft
    assert tuned.ft["start_from"] == main
    blocks = runs.real_blocks(raw, found)
    assert runs.real_blocks(tuned, found) == blocks
    assert blocks != runs.real_blocks(found["realdata"], found)


def test_the_second_arm_differs_from_the_first_in_its_start_alone():
    # The real-data run from the fine-tuned model: the same settings but
    # where it starts, whose blocks it reads and its note.
    _, found = _found()
    raw, tuned = found["realdata"], found["realdata-finetuned"]
    assert tuned.real
    keys = set(raw.ft) | set(tuned.ft)
    differ = {k for k in keys if raw.ft.get(k) != tuned.ft.get(k)}
    assert differ == {"start_from", "blocks_from", "note"}
    assert tuned.ft["start_from"] == "finetuned"
    # The same files, not a second cut.
    assert runs.real_blocks(tuned, found) == runs.real_blocks(raw, found)
    assert runs.series_source(tuned, found) == runs.series_source(raw, found)
    record = f"{found['finetuned'].train}/selected.json"
    opts = runs.real_trainer_options(tuned, start=record)
    start = f"--start-from {found['finetuned'].train}"
    assert opts.replace(f" {start}", "") == runs.real_trainer_options(raw)


def test_the_second_arm_waits_for_the_fine_tuned_run_s_selection(tmp_path):
    # Its start is the reported checkpoint, which the selection record
    # names once every checkpoint has its validation loss: no n<N> is
    # named anywhere.
    out = _alone(tmp_path, "realdata-finetuned")
    assert out.returncode == 0, out.stderr + out.stdout
    train = tmp_path / "runs" / "finetuned" / "train"
    jobs = _jobs_of(out, "train_real")
    assert {j["wildcards"].split(",")[0] for j in jobs} == {
        "run=realdata-finetuned"
    }
    for job in jobs:
        assert str(train / "selected.json") in job["shell"]
        assert f"--start-from {train} " in job["shell"]
        assert "runs/realdata/real/germany.pkl" in job["shell"]
    assert re.search(
        r"^(?:local)?checkpoint select_checkpoint:$"
        rf"(?:\n +.*)*?\n +output: {re.escape(str(train))}/selected.json",
        out.stdout,
        re.M,
    )
    # The first arm's blocks are cut for it; the first arm is not trained.
    cut = _jobs_of(out, "realdata_blocks_germany")
    assert [j["wildcards"] for j in cut] == ["run=realdata"]


def test_the_first_arm_does_not_wait_for_the_selection(tmp_path):
    out = _alone(tmp_path)
    assert out.returncode == 0, out.stderr + out.stdout
    jobs = _jobs_of(out, "train_real")
    assert jobs
    for job in jobs:
        assert "run=realdata," in job["wildcards"] + ","
        assert "selected.json" not in job["shell"]
        assert "--start-from" not in job["shell"]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"start_from": "nowhere"}, "starts from nowhere"),
        ({"blocks_from": "nowhere"}, "blocks of nowhere"),
        ({"blocks_from": "finetuned"}, "real data"),
        ({"start_from": "realdata-finetuned"}, "itself"),
        ({"lora_feed_forward": False}, "differ in lora_feed_forward"),
        ({"lora_rank": 32}, "differ in lora_rank"),
        ({"size": "mini"}, "size"),
        ({"block_limit": 100}, "block_limit"),
    ],
)
def test_a_start_or_blocks_that_do_not_fit_the_run_are_refused(change, match):
    cfg = runs.load_config()
    cfg["runs"]["realdata-finetuned"] |= change
    with pytest.raises(ValueError, match=match):
        runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})


def test_only_a_real_run_starts_from_another_run():
    cfg = runs.load_config()
    cfg["runs"]["nobiases"]["start_from"] = "finetuned"
    with pytest.raises(ValueError, match="real data"):
        runs.resolve(cfg, {"ROOT": "/data", "SIMS_FROM": ""})
