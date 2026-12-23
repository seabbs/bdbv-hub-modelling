"""The paper workflow's paths and arguments (paperpipe.flow)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from nowcastgermany.checkpoint import GERMANY_UNIT, REFERENCE

from paperpipe.config import check_finetuned
from paperpipe.flow import PaperFlow

# The config the workflow passes the paper: the project workflow's, with
# the paper's settings on top (workflow/Snakefile).
CONFIG = {
    **yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    ),
    **yaml.safe_load(
        (Path(__file__).parents[1] / "workflow" / "config.yaml").read_text()
    ),
}


def _flow(**changes: object) -> PaperFlow:
    config = copy.deepcopy(CONFIG)
    for key, value in changes.items():
        block, _, field = key.partition("__")
        if field:
            config[block][field] = value
        else:
            config[block] = value
    return PaperFlow(config, {}, "2026-08-01")


def _select(run: Path, n: int) -> None:
    """Write run `run`'s selection record naming checkpoint `n`."""
    train = run / "train"
    train.mkdir(parents=True, exist_ok=True)
    (train / "selected.json").write_text(
        json.dumps({"n": n, "checkpoint": f"n{n}", "held_out_loss": 0.1})
    )


def _w(mode: str, study: str) -> SimpleNamespace:
    return SimpleNamespace(mode=mode, study=study)


def test_load_checks_the_german_split(tmp_path: Path) -> None:
    germany = tmp_path / "germany.toml"
    germany.write_text('[nowcast]\nsplit_date = "2022-01-01"\n')
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    with pytest.raises(ValueError, match="splits at 2022-01-01"):
        PaperFlow.load(config, {}, tmp_path, lambda f: f)


def test_load_expands_the_simulations_and_sets_the_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    root = tmp_path / "root"
    # An older saved checkpoint is never what the paper loads: each run's
    # reported checkpoint is the one its selection record names.
    older = root / "runs" / "finetuned" / "train" / "n800"
    (older / "finetuned-ckpt").mkdir(parents=True)
    (older / "settings.json").write_text('{"hash": "abc123"}')
    _select(root / "runs" / "finetuned", 1600)
    _select(root / "runs" / "realdata", 500)
    _select(root / "runs" / "realdata-finetuned", 250)
    monkeypatch.delenv("BDBV_CHRONOS_FT", raising=False)
    flow = PaperFlow.load(
        config, {}, tmp_path, lambda f: f.replace("$ROOT", str(root))
    )
    sims = f"{root}/rounds/r74/sims"
    assert flow.synthetic["simulations"]["paper"] == sims
    # Steps passed the config read the same folders and checkpoint.
    assert config["synthetic"]["simulations"]["paper"] == sims
    # The `_ft` models load the final run's reported checkpoint, a rule
    # input: its release record, whatever else is saved.
    segment = root / "runs" / "finetuned" / "train" / "n1600"
    assert config["finetuned_record"] == f"{segment}/published.json"
    assert flow.finetuned_env() == f"BDBV_CHRONOS_FT={segment}"
    assert "BDBV_CHRONOS_FT" not in os.environ
    assert flow.realdata_after == "2026-08-01"
    # `foundation_real` loads the real-data run's reported checkpoint, a
    # rule input, as the `_ft` models load the final run's.
    segment = root / "runs" / "realdata" / "train" / "n500"
    assert config["realdata_record"] == f"{segment}/published.json"
    # So does `foundation_finetuned_real`, its own run's.
    tuned = root / "runs" / "realdata-finetuned" / "train" / "n250"
    assert flow.realdata_inputs() == [
        f"{segment}/published.json",
        f"{tuned}/published.json",
    ]
    assert flow.realdata_env() == (
        f"BDBV_CHRONOS_REAL={segment} BDBV_CHRONOS_FINETUNED_REAL={tuned}"
    )
    assert flow.germany_heldout_models() == ["foundation_finetuned_real"]
    assert "BDBV_CHRONOS_REAL" not in os.environ


def test_with_no_saved_checkpoint_the_fine_tuned_models_are_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    config["final_run"] = None
    monkeypatch.delenv("BDBV_CHRONOS_FT", raising=False)
    flow = PaperFlow.load(
        config, {}, tmp_path, lambda f: f.replace("$ROOT", str(tmp_path))
    )
    assert config["finetuned_record"] is None
    assert flow.finetuned_env() == ""
    # Without a real-data run, `foundation_real` is pending too.
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    config["realdata_run"] = None
    config["realdata_finetuned_run"] = None
    flow = PaperFlow.load(
        config, {}, tmp_path, lambda f: f.replace("$ROOT", str(tmp_path))
    )
    assert config["realdata_record"] is None
    assert flow.realdata_inputs() == []
    assert flow.realdata_env() == ""
    assert flow.germany_heldout_models() == []
    assert "BDBV_CHRONOS_FT" not in os.environ


def test_the_fine_tuned_models_wait_for_the_run_s_selection(
    tmp_path: Path,
) -> None:
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')

    def load() -> PaperFlow:
        config = copy.deepcopy(CONFIG)
        config["germany"]["config"] = str(germany)
        config["runs"] = {"finetuned": {"prefixes": [100, 3200]}, "other": {}}
        return PaperFlow.load(
            config, {}, tmp_path, lambda f: f.replace("$ROOT", str(tmp_path))
        )

    # Before its selection, never its last prefix: pending.
    assert load().finetuned_inputs() == []
    assert load().germany_units() == [f"{load().germany['units']}/{REFERENCE}"]
    _select(tmp_path / "runs" / "finetuned", 100)
    flow = load()
    # Only the final run's own record: no other run is an input.
    assert flow.finetuned_inputs() == [
        f"{tmp_path}/runs/finetuned/train/n100/published.json"
    ]
    assert flow.germany_units()[-1] == (
        f"{tmp_path}/runs/finetuned/scores/{GERMANY_UNIT}/n100"
    )
    assert flow.config["finetuned_selected"] == 100


def test_no_script_pins_the_checkpoint() -> None:
    paper = Path(__file__).parents[1]
    assert not (paper / "scripts" / "follow_checkpoint.py").exists()
    assert "finetuned" not in CONFIG
    assert "finetune_run" not in CONFIG
    assert "final_checkpoints" not in CONFIG
    assert CONFIG["final_run"] == "$ROOT/runs/finetuned"


def test_extra_args_name_only_what_the_entry_sets() -> None:
    entry = {"models": "fm_.*", "suffix": "_x", "backtest": True}
    assert PaperFlow.extra_args(entry) == (
        "--models 'fm_.*' --suffix _x --backtest"
    )
    assert PaperFlow.extra_args({}) == ""


def test_provisional_notes_are_joined_once() -> None:
    extra = [
        {"provisional": "Redo A."},
        {"provisional": "Redo A."},
        {"provisional": "Redo B."},
        {},
    ]
    flow = _flow(germany__extra=extra)
    assert flow.provisional("germany") == "Redo A. Redo B."
    assert flow.note_arg(_w("paper", "germany")) == "--note 'Redo A. Redo B.'"
    assert flow.note_arg(_w("paper", "synthetic")) == ""


def test_germany_reads_its_held_out_half_only_in_a_paper_run() -> None:
    flow = _flow()
    results = CONFIG["germany"]["results"]
    assert flow.germany_tables("development") == [
        f"{results}/paper-forecasts.csv.gz"
    ]
    assert flow.germany_tables("paper") == [
        f"{results}/paper-forecasts.csv.gz",
        f"{results}/held-out/paper-forecasts.csv.gz",
    ]
    assert _flow(germany__real=False).germany_tables("paper") == []


def test_germany_s_development_table_is_the_fine_tuning_units() -> None:
    # The reference unit and the final run's reported checkpoint's unit,
    # which the fine-tuning workflow scores (rules score_germany and
    # score_run_germany): no separate German backtest.
    flow = _flow(final_run="/r/runs/finetuned", finetuned_selected=1600)
    assert flow.germany_units() == [
        f"{CONFIG['germany']['units']}/reference",
        "/r/runs/finetuned/scores/germany-days/n1600",
    ]
    # Without a final run, the reference alone.
    assert _flow(final_run=None).germany_units() == [
        f"{CONFIG['germany']['units']}/reference"
    ]


def test_ebola_sources_name_every_input() -> None:
    args = _flow().sources(_w("paper", "ebola"))
    for option in (
        "--hub",
        "--ebola-data",
        "--ebola-config",
        "--ebola-backtest",
        "--ebola-draws",
        "--ebola-draws-models randomwalk randomwalknowcast "
        "foundation_zeroshot_complete foundation_zeroshot "
        "foundation_zeroshot_baselinenowcast",
        "--round-releases",
    ):
        assert option in args
    assert _flow(ebola__hub=None).sources(_w("paper", "ebola")) == ""


CHRONOS = (
    "foundation_zeroshot_complete",
    "foundation_zeroshot",
    "foundation",
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
    "foundation_real",
    "foundation_finetuned_real",
)
"""The Chronos-3 models the paper's own Ebola backtest runs."""


def test_ebola_runs_every_study_s_chronos_set() -> None:
    # Every Chronos-3 model runs in the paper's own release backtest, the
    # fine-tuned ragged model (`foundation`) from the final checkpoint, as
    # in the other studies, not from the fit store, and the real-data
    # model from the real-data run's final checkpoint.
    models = CONFIG["ebola"]["backtest_models"]
    assert set(models) >= {"randomwalk", "randomwalknowcast", *CHRONOS}


def test_the_ebola_fine_tuned_models_wait_for_the_final_checkpoint() -> None:
    pending = _flow().ebola_draws_models()
    for model in ("foundation", "foundation_baselinenowcast"):
        assert model not in pending
    assert "foundation_real" not in pending
    assert {"randomwalknowcast", "foundation_zeroshot"} <= set(pending)
    ready = _flow(finetuned_record="runs/finetuned/train/n1/published.json")
    for model in ("foundation", "foundation_baselinenowcast"):
        assert model in ready.ebola_draws_models()
    assert "foundation_real" not in ready.ebola_draws_models()
    real = _flow(realdata_record="runs/realdata/train/n1/published.json")
    assert "foundation_real" in real.ebola_draws_models()
    assert "foundation" not in real.ebola_draws_models()
    # Each real-data model waits on its own run.
    assert "foundation_finetuned_real" not in real.ebola_draws_models()
    record = "runs/realdata-finetuned/train/n1/published.json"
    tuned = _flow(realdata_finetuned_record=record).ebola_draws_models()
    assert "foundation_finetuned_real" in tuned
    assert "foundation_real" not in tuned


def test_the_paper_s_ebola_backtest_runs_the_stored_model_itself() -> None:
    # `bdbvhub backtest` leaves `foundation` to the fit store; the paper's
    # own command (`bdbvhub.cli.paper_backtest`) runs it.
    command = _flow().ebola_draws_command()
    assert command.endswith("paper/scripts/ebola_backtest.py")
    script = Path(__file__).parents[1] / "scripts" / "ebola_backtest.py"
    assert "paper_backtest" in script.read_text()


def test_the_site_backtest_runs_the_walks_only() -> None:
    # The site's own backtest file needs no Chronos-3 run: the paper's
    # draws replace every model it runs itself.
    assert _flow().ebola_site_models() == ["randomwalk", "randomwalknowcast"]


def test_truth_arguments_follow_the_config() -> None:
    flow = _flow()
    assert flow.delay_arg(_w("paper", "germany")) == "--delay 40"
    assert flow.delay_arg(_w("paper", "synthetic")) == ""
    assert flow.truth_rule_arg(_w("paper", "ebola")) == "--first-after"
    assert flow.truth_rule_arg(_w("paper", "germany")) == ""


def test_development_publishes_no_placeholders() -> None:
    flow = _flow()
    assert flow.held_out_placeholders(_w("development", "germany")) == ""
    assert flow.held_out_placeholders(_w("paper", "germany")) == ""


def test_outputs_have_the_ebola_tables_in_both_runs() -> None:
    flow = _flow()
    for mode in ("development", "paper"):
        out = flow.outputs(_w(mode, "germany"))
        assert any("/ebola-" in path for path in out)
    assert flow.ebola_real_finetune(_w("development", "germany"))


def test_every_run_scores_every_ebola_round_split_at_the_start() -> None:
    # Nothing is held out of the Ebola study: both modes keep every round
    # and split them at `ebola.prospective_from`.
    config = copy.deepcopy(CONFIG)
    config["ebola"] = {**config["ebola"], "prospective_from": "2026-12-05"}
    flow = PaperFlow(config, {}, "2026-08-01")
    for mode in ("development", "paper"):
        assert flow.limits(_w(mode, "ebola")) == "--split 2026-12-05"
        assert flow.study_split(mode, "ebola") == "--split 2026-12-05"


def test_an_unset_ebola_start_scores_one_part() -> None:
    config = copy.deepcopy(CONFIG)
    config["ebola"] = {**config["ebola"], "prospective_from": None}
    flow = PaperFlow(config, {}, "2026-08-01")
    for mode in ("development", "paper"):
        assert flow.study_split(mode, "ebola") == ""


def test_only_the_ebola_study_is_scored_by_fair_scores() -> None:
    # Fair sample scores compare our models with the hub's submitted
    # trajectories, so only the Ebola study has them.
    flow = _flow()
    assert "crps_scores" not in flow.study_files("synthetic")
    assert "crps_scores" not in flow.study_files("germany")
    assert flow.study_files("ebola")["crps_scores"].endswith(
        "scores-crps/ebola.csv.gz"
    )
    for mode in ("development", "paper"):
        out = flow.outputs(_w(mode, "germany"))
        fair = [p for p in out if "-joint" in p or "results-crps" in p]
        assert fair
        assert all("/ebola-" in p for p in fair)


def test_a_paper_run_s_synthetic_figures_read_the_validation_simulations():
    # The synthetic study has no date split: its validation simulations
    # are the development build's, which a paper run's figures also show.
    flow = _flow()
    files = flow.development_files("paper", "synthetic")
    r = flow.results
    assert files == {
        "development_forecasts": (
            f"{r}/development/forecasts/synthetic.csv.gz"
        ),
        "development_observations": (
            f"{r}/development/data/synthetic-observations.csv.gz"
        ),
        "development_truth": f"{r}/development/truth/synthetic.csv.gz",
        "development_scores": f"{r}/development/scores/synthetic.csv.gz",
    }
    assert flow.development_args(files) == " ".join(
        f"--{name.replace('_', '-')} {path}" for name, path in files.items()
    )
    assert flow.development_args({}) == ""
    # A development build has them already; the case studies split by
    # date within their own run.
    assert flow.development_files("development", "synthetic") == {}
    assert flow.development_files("paper", "germany") == {}
    assert flow.development_files("paper", "ebola") == {}
    rule = (Path(__file__).parents[1] / "workflow" / "Snakefile").read_text()
    rule = rule[rule.index('f"figures_{study}"') :]
    rule = rule[: rule.index("    rule:")]
    assert "FLOW.development_files(w.mode, study)" in rule
    assert "FLOW.development_args(" in rule
    assert "{params.development}" in rule


# The workflow's fine-tuning checkpoints, as the summary is told them.
PREFIXES = "--prefixes " + " ".join(map(str, CONFIG["finetune"]["prefixes"]))
# The trainer's validation set, as the summary is told it.
VALIDATION = f"--validation {CONFIG['finetune']['holdout']}"
# The outbreaks also forecast under each further data aggregation.
OUTBREAKS = (
    f"--aggregation-outbreaks {CONFIG['synthetic']['aggregation_outbreaks']}"
)


def test_summary_args_name_the_checkpoint_when_set() -> None:
    prefixes = f"{VALIDATION} {PREFIXES}"
    assert _flow().summary_args() == (
        f" --realdata-after 2026-08-01 {OUTBREAKS} {prefixes}"
    )
    assert _flow(finetuned_record="n9/published.json").summary_args() == (
        "--finetuned-record n9/published.json --realdata-after 2026-08-01 "
        f"{OUTBREAKS} {prefixes}"
    )


def test_the_summary_is_told_the_validation_set_size() -> None:
    assert VALIDATION == "--validation 80"
    assert VALIDATION in _flow(final_run=None).summary_args()


def test_the_summary_takes_the_final_runs_own_checkpoints() -> None:
    runs = {"finetuned": {"prefixes": [100, 3200]}}
    assert _flow(runs=runs).summary_args().endswith("--prefixes 100 3200")
    # With no final run, the workflow's fine-tuning settings.
    assert _flow(final_run=None, runs=runs).summary_args().endswith(PREFIXES)


def test_grid_config_has_both_runs_seeds() -> None:
    grid = _flow().grid_config()
    assert grid["heldout_seeds"][0] == CONFIG["heldout"]["synthetic_seeds"][0]
    assert (
        grid["development_seeds"] == (CONFIG["development"]["synthetic_seeds"])
    )


def test_evidence_files_are_named_by_their_commit() -> None:
    entry = {"ref": "0123456789abcdef", "path": "evidence/x.csv.gz"}
    flow = PaperFlow(CONFIG, {"scale_floor": entry}, "2026-08-01")
    path = flow.evidence_file("scale_floor")
    assert path.endswith("evidence/scale_floor-0123456789ab.csv.gz")
    names = {"scale_floor": "waiting note"}
    assert flow.evidence_args(names) == f"--scale-floor {path}"
    assert flow.evidence_args({}) == ""


def test_evidence_from_a_workflow_output_is_read_where_it_is_written(
    tmp_path: Path,
) -> None:
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    entry = {"file": "$SCORE_CACHE/tables/checkpoint-scores.csv"}
    flow = PaperFlow.load(
        config,
        {"checkpoint_scores": entry},
        tmp_path,
        lambda f: f.replace("$SCORE_CACHE", "/s"),
    )
    path = "/s/tables/checkpoint-scores.csv"
    assert flow.evidence_file("checkpoint_scores") == path
    names = {"checkpoint_scores": "scores"}
    assert flow.evidence_args(names) == f"--checkpoint-scores {path}"
    assert flow.pinned() == {}


def _round_of(path: str) -> int:
    """Return the round a rounds-folder path is in (`.../r<N>/...`)."""
    import re

    found = re.findall(r"/r(\d+)/", path)
    assert len(found) == 1, path
    return int(found[0])


def test_the_simulation_figures_read_only_the_training_rounds() -> None:
    # The examples, the main figure's example and the summaries are the
    # training rounds' alone: never the test or the validation round.
    flow = _flow()
    rounds = CONFIG["grid_rounds"]
    examples = flow.example_files()
    files = [
        *examples["counts"],
        *examples["settings"],
        *flow.realism_inputs()["rounds"],
        *flow.round_sims(),
    ]
    assert examples["counts"]
    for path in files:
        assert _round_of(path) in rounds["rounds"], path
        assert _round_of(path) not in (
            rounds["test_round"],
            rounds["validation_round"],
        )
    # The main figure's example is one of the examples' seeds.
    seed = CONFIG["synthetic"]["examples"]["main"].split("-")[0]
    assert any(f.endswith(f"counts-{seed}.csv.gz") for f in examples["counts"])


def test_the_realism_step_reads_each_training_batch_s_settings() -> None:
    # Each training round's settings files are the step's inputs, so a
    # missing one is the workflow's to make, not a failed glob.
    sim = CONFIG["simulate"]
    rounds = CONFIG["grid_rounds"]["rounds"]
    got = _flow().realism_inputs()["settings"]
    want = [
        f"{CONFIG['rounds_dir']}/r{r}/sims/settings-{s}.csv"
        for r in rounds
        for s in range(
            sim["seed_base"] + 100 * r,
            sim["seed_base"] + 100 * r + sim["batches"],
        )
    ]
    assert got == want
    assert {_round_of(f) for f in got} == set(rounds)


def test_the_examples_are_the_example_round_s_seeds() -> None:
    examples = CONFIG["synthetic"]["examples"]
    round_ = examples["round"]
    assert round_ in CONFIG["grid_rounds"]["rounds"]
    sim = CONFIG["simulate"]
    first = sim["seed_base"] + 100 * round_
    seeds = range(first, first + sim["batches"])
    picked = [examples["main"], *(p for p, _ in examples["picks"])]
    assert 9 <= len(examples["picks"]) <= 12
    for pick in picked:
        assert int(str(pick).split("-")[0]) in seeds, pick
    flow = _flow()
    folder = f"{CONFIG['rounds_dir']}/r{round_}/sims"
    assert all(f.startswith(folder) for f in flow.example_files()["counts"])


@pytest.mark.parametrize("which", ["test_round", "validation_round"])
def test_an_example_round_out_of_training_is_refused(which: str) -> None:
    examples = {
        **CONFIG["synthetic"]["examples"],
        "round": CONFIG["grid_rounds"][which],
    }
    with pytest.raises(ValueError, match="training round"):
        _flow(synthetic__examples=examples).example_files()


def test_an_example_from_another_round_is_refused() -> None:
    examples = copy.deepcopy(CONFIG["synthetic"]["examples"])
    examples["picks"] = [*examples["picks"], ["37400-0001", "Test round"]]
    with pytest.raises(ValueError, match="37400-0001"):
        _flow(synthetic__examples=examples).example_files()


def test_ebola_reads_our_unsubmitted_models_from_the_round_releases() -> None:
    flow = _flow()
    releases = flow.round_releases()
    assert releases.endswith("evidence/round-releases.csv.gz")
    assert releases in flow.source_files(_w("paper", "ebola"))
    sources = flow.sources(_w("paper", "ebola"))
    assert f"--round-releases {releases}" in sources
    assert "store" not in sources
    assert _flow(ebola__round_releases=None).round_releases() is None


def test_the_round_reader_keeps_the_ledger_of_what_each_round_sent() -> None:
    ledger = _flow().submission_ledger()
    assert ledger.endswith("evidence/submissions.csv")
    assert _flow(ebola__round_releases=None).submission_ledger() is None


def test_the_evidence_reads_the_workflow_runs_comparison() -> None:
    runs = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )["runs"]
    # The live run is the final run, by its workflow run name.
    assert CONFIG["live_run"] == Path(CONFIG["final_run"]).name
    assert CONFIG["evidence"]["checkpoint_scores"] == {
        "file": "$ROOT/runs/comparison.csv"
    }
    # The no-biases run writes the joint tally and cuts the same blocks
    # as the fine-tuned model's run, so its tally is that run's design.
    assert CONFIG["evidence"]["block_combinations"] == {
        "file": "$ROOT/runs/nobiases/train/block-combinations.csv"
    }
    assert CONFIG["comparisons"] == {"nobiases": "nobiases"}
    assert set(CONFIG["comparisons"].values()) <= set(runs)
    assert set(CONFIG["progress"]) <= set(runs)
    for name in CONFIG["comparisons"]:
        assert f"compare_{name}" not in CONFIG["evidence"]


def test_the_comparisons_are_passed_by_run_name() -> None:
    flow = _flow()
    assert flow.comparisons_arg() == "--comparison nobiases=nobiases"


def test_an_offline_config_leaves_the_workflow_inputs_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    config = copy.deepcopy(CONFIG)
    config["germany"]["config"] = str(germany)
    config["germany"]["real"] = False
    config["final_run"] = None
    config["rounds_dir"] = None
    monkeypatch.delenv("BDBV_CHRONOS_FT", raising=False)
    flow = PaperFlow.load(config, {}, tmp_path, lambda f: f)
    assert config["finetuned_record"] is None
    assert flow.finetuned_inputs() == []
    assert flow.workflow_evidence() == {}
    assert flow.example_files() == {"counts": [], "settings": []}


def test_the_evidence_reads_the_workflow_rules_outputs() -> None:
    flow = _flow()
    files = flow.workflow_evidence()
    rounds = CONFIG["rounds_dir"]
    assert files["sim_diseases"] == f"{rounds}/report/sim-diseases.csv"
    assert files["sim_summaries"].endswith("evidence/sim-summaries.csv")
    assert files["sim_realism"].endswith("evidence/sim-realism.csv")
    args = flow.options(files)
    assert f"--sim-diseases {files['sim_diseases']}" in args
    assert _flow(final_run=None).workflow_evidence().keys() == {
        "sim_diseases",
        "sim_summaries",
        "sim_realism",
    }


def test_the_ebola_analyses_are_each_run_s_own() -> None:
    flow = _flow()
    files = flow.ebola_evidence("paper")
    assert files["si_copula"].endswith("paper/evidence/si-copula.csv")
    assert files["copula_rho"].endswith(
        "paper/evidence/pairing/pairing-bdbv-rho.csv.gz"
    )
    assert files["coupling"].endswith("paper/evidence/coupling.csv")
    assert files["renewal_variants"].endswith(
        "paper/evidence/renewal-variants.csv"
    )
    # The renewal variants are scored as each round issued them, so they
    # are the paper run's only.
    dev = flow.ebola_evidence("development")
    assert dev == {
        k: v.replace("/paper/", "/development/")
        for k, v in files.items()
        if k != "renewal_variants"
    }
    assert "si_copula" not in flow.workflow_evidence()
    assert "copula_rho" not in flow.workflow_evidence()


def test_development_s_ebola_analyses_stop_before_the_prospective_rounds() -> (
    None
):
    # The prospective rounds stay the paper run's.
    flow = _flow()
    assert flow.ebola_before("development") == "2026-12-05"
    assert flow.ebola_flag("development") == "--before 2026-12-05"
    assert flow.ebola_flag("development", "--ebola-before") == (
        "--ebola-before 2026-12-05"
    )
    assert flow.ebola_before("paper") is None
    assert flow.ebola_flag("paper") == ""
    unset = _flow(ebola__prospective_from=None)
    assert unset.ebola_before("development") is None
    assert unset.ebola_flag("development") == ""


def test_a_development_run_has_no_ebola_analyses_without_the_hub_s_data() -> (
    None
):
    # On dummy data there is nothing to analyse; the SI says pending.
    assert _flow(ebola__hub=None).ebola_evidence("development") == {}


def test_ebola_is_pending_on_pages_until_its_backtest_is_stored() -> None:
    # Pages never runs the backtest, so the study is on dummy data.
    flow = _flow(host_outputs=False)
    assert flow.source_files(_w("development", "ebola")) == []
    assert flow.sources(_w("development", "ebola")) == ""
    assert flow.ebola_evidence("development") == {}


def test_the_stored_ebola_backtest_stands_in_on_pages() -> None:
    flow = _flow(
        host_outputs=False, stored={"ebola_forecasts": "s/ebola.csv.gz"}
    )
    files = flow.source_files(_w("development", "ebola"))
    assert "s/ebola.csv.gz" in files
    # Neither backtest rule's output is asked for.
    assert flow.ebola_draws not in files
    assert flow.ebola["backtest"] not in files
    args = flow.sources(_w("development", "ebola"))
    assert "--ebola-backtest s/ebola.csv.gz" in args
    assert "--ebola-draws" not in args
    # A workflow host makes its own.
    host = _flow(stored={"ebola_forecasts": "s/ebola.csv.gz"})
    assert host.ebola_draws in host.source_files(_w("development", "ebola"))


def test_the_pages_render_leaves_the_pairing_sensitivity_to_the_hosts() -> None:
    files = _flow(
        host_outputs=False, stored={"ebola_forecasts": "s/ebola.csv.gz"}
    ).ebola_evidence("development")
    assert "si_copula" not in files
    assert "copula_rho" not in files
    assert "coupling" in files


def test_the_simulations_and_their_ready_file_are_always_inputs(
    tmp_path: Path,
) -> None:
    # Missing simulations are made by the simulate rules, not skipped.
    sims = tmp_path / "r38" / "sims"
    flow = _flow(
        synthetic__simulations={"development": str(sims), "paper": str(sims)}
    )
    files = flow.synthetic_simulations("paper")
    assert f"{tmp_path}/r38/READY" in files
    assert any(f.startswith(f"{sims}/counts-") for f in files)
    assert flow.source_files(_w("paper", "synthetic")) == [
        flow.synthetic["forecasts"]["paper"]
    ]


def _save(run: Path, n: int) -> None:
    """Write run `run`'s checkpoint n<n>, as its trainer saves it."""
    where = run / "train" / f"n{n}"
    where.mkdir(parents=True, exist_ok=True)
    (where / "settings.json").write_text("{}")


def _first_prefix(run: str) -> int:
    entry = CONFIG["runs"].get(run) or {}
    return int((entry.get("prefixes") or CONFIG["finetune"]["prefixes"])[0])


def _final_prefix(run: str) -> int:
    entry = CONFIG["runs"].get(run) or {}
    return int((entry.get("prefixes") or CONFIG["finetune"]["prefixes"])[-1])


def test_each_paper_run_has_a_progress_figure_from_its_own_tables(
    tmp_path: Path,
) -> None:
    # The live run and each comparison's run, each reading only its own
    # reports.
    flow = _flow(runs_dir=str(tmp_path / "runs"))
    for run in flow.progress_runs():
        _save(tmp_path / "runs" / run, _first_prefix(run))
    runs = flow.progress_runs()
    assert runs == list(
        dict.fromkeys(
            [
                CONFIG["live_run"],
                *CONFIG["comparisons"].values(),
                *CONFIG["progress"],
            ]
        )
    )
    # The real-data run keeps its progress figure, with no comparison.
    assert "realdata" in runs
    for run in runs:
        files = flow.progress_files(run)
        # A real-data run has its losses alone: it trains on the German
        # development half and BDBV, and has no validation simulations.
        real = run.startswith("realdata")
        assert flow.is_real(run) == real
        scores = {"seven_day", "bdbv", "horizons", "validation"}
        assert set(files) == {"loss"} | (set() if real else scores)
        assert all(f"/runs/{run}/reports/" in f for f in files.values())
    outputs = flow.outputs(SimpleNamespace(mode="development", study=""))
    assert flow.progress_figure("development", runs[0]) in outputs


def test_a_run_s_validation_scores_wait_on_its_first_checkpoint(
    tmp_path: Path,
) -> None:
    # Zero-shot on a run's validation simulations is keyed by its first
    # checkpoint's settings: before it is saved there is nothing to
    # score, and asking for the table would train the run here.
    flow = _flow(runs_dir=str(tmp_path))
    run = CONFIG["live_run"]
    assert "validation" not in flow.progress_files(run)
    _save(tmp_path / run, _first_prefix(run))
    assert flow.progress_files(run)["validation"] == (
        f"{tmp_path}/{run}/reports/validation-scores.csv"
    )


def test_the_block_combinations_wait_on_their_run_s_final_checkpoint(
    tmp_path: Path,
) -> None:
    # The realised shares are of a run's whole training: read from its
    # final checkpoint once saved, pending before, never trained here.
    runs = tmp_path / "runs"
    table = f"{runs}/nobiases/train/block-combinations.csv"
    evidence = {
        "block_combinations": {"file": table},
        "checkpoint_scores": {"file": f"{runs}/comparison.csv"},
    }
    config = copy.deepcopy(CONFIG)
    config["runs_dir"] = str(runs)
    flow = PaperFlow(config, evidence, "2026-08-01")
    names = ["block_combinations", "checkpoint_scores"]
    assert flow.ready_evidence(names) == ["checkpoint_scores"]
    _save(runs / "nobiases", _final_prefix("nobiases") // 2)
    assert flow.ready_evidence(names) == ["checkpoint_scores"]
    _save(runs / "nobiases", _final_prefix("nobiases"))
    assert flow.ready_evidence(names) == names


def test_without_runs_a_progress_figure_reads_the_stored_tables(
    tmp_path: Path,
) -> None:
    # Pages has no runs folder: it reads the hosts' published tables
    # (`paperpipe.stored`), which have no BDBV check.
    stored = tmp_path / "progress"
    run = CONFIG["live_run"]
    (stored / run).mkdir(parents=True)
    (stored / run / "loss.csv").write_text("")
    (stored / run / "horizon-scores.csv").write_text("")
    flow = _flow(runs_dir=None, stored={"progress": str(stored)})
    assert flow.progress_files(run) == {
        "loss": f"{stored}/{run}/loss.csv",
        "horizons": f"{stored}/{run}/horizon-scores.csv",
    }
    assert _flow(runs_dir=None).progress_files(run) == {}


def test_only_a_paper_run_s_progress_figure_reads_the_bdbv_check() -> None:
    files = {"loss": "l.csv", "bdbv": "b.csv"}
    assert PaperFlow.progress_args("development", files) == "--loss l.csv"
    assert PaperFlow.progress_args("paper", files) == (
        "--loss l.csv --bdbv b.csv"
    )


def test_the_real_data_run_is_no_development_comparison() -> None:
    # It trains on the German development half, so a comparison there is
    # in-sample: it is quoted from its held-out scores alone
    # (real-finetune.md).
    from paperpipe.evidence import COMPARISONS

    for run in ("realdata", "realdata-finetuned"):
        assert run not in CONFIG["comparisons"]
        assert run not in COMPARISONS
        assert run in CONFIG["progress"]


def test_the_evidence_reads_each_compared_run_s_selection(
    tmp_path: Path,
) -> None:
    runs = tmp_path / "runs"
    _select(runs / "finetuned", 1600)
    _select(runs / "nobiases", 800)
    flow = _flow(runs_dir=str(runs), live_run="finetuned")
    assert (
        flow.selected_arg()
        == "--selected finetuned=1600 --selected nobiases=800"
    )
    assert flow.selection_files() == [
        f"{runs}/finetuned/train/selected.json",
        f"{runs}/nobiases/train/selected.json",
    ]


def test_the_summary_reads_the_runs_selections(tmp_path: Path) -> None:
    _select(tmp_path / "finetuned", 1600)
    flow = _flow(
        final_run=str(tmp_path / "finetuned"),
        realdata_run=None,
        realdata_finetuned_run=str(tmp_path / "realdata-finetuned"),
    )
    record = f"{tmp_path}/finetuned/train/selected.json"
    assert f"--finetuned-selection {record}" in flow.summary_args()
    assert "--realdata-selection" not in flow.summary_args()
    # Not selected yet, so not asked for.
    assert "--realdata-finetuned-selection" not in flow.summary_args()
    assert flow.summary_selections() == [record]
    _select(tmp_path / "realdata-finetuned", 250)
    tuned = f"{tmp_path}/realdata-finetuned/train/selected.json"
    assert f"--realdata-finetuned-selection {tuned}" in flow.summary_args()
    assert flow.summary_selections() == [record, tuned]


def test_a_progress_figure_reads_its_run_s_selection(tmp_path: Path) -> None:
    flow = _flow(runs_dir=str(tmp_path))
    assert "selection" not in flow.progress_files("finetuned")
    _select(tmp_path / "finetuned", 1600)
    assert flow.progress_files("finetuned")["selection"] == (
        f"{tmp_path}/finetuned/train/selected.json"
    )


def test_a_development_pin_loads_a_staged_checkpoint(tmp_path: Path) -> None:
    # `finetuned_pin` names a staged checkpoint folder (`n<N>` with its
    # `published.json`), which the `_ft` models load in place of the
    # run's selection, as a development render's local override.
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    pin = tmp_path / "stage" / "n4800"

    def load(**changes: object) -> PaperFlow:
        config = copy.deepcopy(CONFIG)
        config["germany"]["config"] = str(germany)
        config["finetuned_pin"] = "$STAGE/n4800"
        config.update(changes)
        return PaperFlow.load(
            config,
            {},
            tmp_path,
            lambda f: f.replace("$ROOT", str(tmp_path)).replace(
                "$STAGE", str(tmp_path / "stage")
            ),
        )

    # No selection: the pin, not pending.
    flow = load()
    assert flow.config["finetuned_selected"] == 4800
    assert flow.finetuned_inputs() == [f"{pin}/published.json"]
    assert flow.finetuned_env() == f"BDBV_CHRONOS_FT={pin}"
    assert flow.germany_units()[-1] == (
        f"{tmp_path}/runs/finetuned/scores/{GERMANY_UNIT}/n4800"
    )
    # Over a selection too.
    _select(tmp_path / "runs" / "finetuned", 100)
    assert load().config["finetuned_selected"] == 4800
    # Never in a paper render, nor a folder not named for its prefix.
    with pytest.raises(ValueError, match="development"):
        load(render="paper")
    with pytest.raises(ValueError, match="n<N>"):
        load(finetuned_pin=str(tmp_path / "stage" / "latest"))


def _save(run: Path, n: int, *, written: bool = True) -> None:
    """Save checkpoint `n` of run `run`; unwritten, with no settings yet."""
    segment = run / "train" / f"n{n}"
    (segment / "finetuned-ckpt").mkdir(parents=True)
    if written:
        (segment / "settings.json").write_text('{"hash": "abc"}')


def test_a_development_build_loads_the_newest_saved_checkpoint(
    tmp_path: Path,
) -> None:
    # Before the run's selection, a development build loads the run's
    # newest saved checkpoint (the highest prefix with its settings), not
    # one still being written; a paper build never does.
    germany = tmp_path / "germany.toml"
    split = CONFIG["heldout"]["germany_from"]
    germany.write_text(f'[nowcast]\nsplit_date = "{split}"\n')
    (tmp_path / "packages" / "nowcastfoundation" / "config").mkdir(parents=True)
    (
        tmp_path / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
    ).write_text('[realdata_bdbv]\nrelease = "2026-08-01"\n')
    run = tmp_path / "runs" / "finetuned"

    def load(**changes: object) -> PaperFlow:
        config = copy.deepcopy(CONFIG)
        config["germany"]["config"] = str(germany)
        config.update(changes)
        return PaperFlow.load(
            config, {}, tmp_path, lambda f: f.replace("$ROOT", str(tmp_path))
        )

    _save(run, 800)
    _save(run, 4800)
    _save(run, 6400, written=False)
    _save(run, 1600)
    segment = run / "train" / "n4800"
    flow = load()
    assert flow.config["finetuned_selected"] == 4800
    assert flow.finetuned_inputs() == [f"{segment}/settings.json"]
    assert flow.finetuned_env() == f"BDBV_CHRONOS_FT={segment}"
    assert flow.germany_units()[-1] == (f"{run}/scores/{GERMANY_UNIT}/n4800")
    check_finetuned(flow.config, "development")
    # A paper job refuses it, even beside a development render.
    with pytest.raises(ValueError, match="select_checkpoint"):
        check_finetuned(flow.config, "paper")
    # A paper build waits for the selection, and refuses to run without.
    paper = load(render="paper")
    assert paper.config["finetuned_record"] is None
    assert paper.finetuned_inputs() == []
    with pytest.raises(ValueError, match="select_checkpoint"):
        check_finetuned(paper.config, "paper")
    # The pin still overrides it.
    pin = tmp_path / "stage" / "n3200"
    assert load(finetuned_pin=str(pin)).config["finetuned_selected"] == 3200
    # Once selected, the selection, not the newest.
    _select(run, 1600)
    assert load().config["finetuned_selected"] == 1600
    assert load().finetuned_inputs() == [f"{run}/train/n1600/published.json"]


def test_a_run_publishes_the_simulation_figures() -> None:
    from paperpipe.evidence import SIM_LAYERS

    flow = _flow()
    outputs = flow.outputs(SimpleNamespace(mode="development"))
    run = f"{CONFIG['results']}/development/figures"
    assert f"{run}/main/sim-summary.png" in outputs
    assert f"{run}/si/sim-examples.png" in outputs
    assert set(SIM_LAYERS) == {
        "infections",
        "observation",
        "delays",
        "reporting",
        "strata",
    }


def test_ebola_reads_the_ledger_and_no_fine_tuned_start() -> None:
    # The ledger names our hub copies. The fine-tuned model's final
    # checkpoint is the release backtest's on every round, so no start
    # switches it to the issued forecasts.
    flow = _flow()
    ledger = flow.submission_ledger()
    assert ledger in flow.source_files(_w("paper", "ebola"))
    for mode in ("development", "paper"):
        sources = flow.sources(_w(mode, "ebola"))
        assert f"--submission-ledger {ledger}" in sources
        assert "--finetuned-from" not in sources


def _reading(tmp_path: Path, **changes: object) -> PaperFlow:
    """A flow on a machine that does not train: it reads the workflow's."""
    config = copy.deepcopy(CONFIG)
    config["runs_dir"] = str(tmp_path / "runs")
    config["final_run"] = str(tmp_path / "runs" / "finetuned")
    config["germany"]["units"] = str(tmp_path / "scores" / GERMANY_UNIT)
    config.update(changes)
    evidence = {
        name: {"file": str(tmp_path / "runs" / file)}
        for name, file in (
            ("checkpoint_scores", "comparison.csv"),
            ("compare_daily", "compare-daily.csv"),
        )
    }
    return PaperFlow(config, evidence, "2026-08-01", reads_only=True)


def _made(unit: Path, name: str, *, at: float | None = None) -> None:
    """Stamp German unit `name` in `unit` done, at time `at` if given."""
    unit.mkdir(parents=True, exist_ok=True)
    (unit / f"{name}.done").write_text("")
    if at is not None:
        os.utime(unit / f"{name}.done", (at, at))


def test_a_machine_that_does_not_train_reads_the_german_units_once_made(
    tmp_path: Path,
) -> None:
    # The fine-tuning workflow's machine scores them: here a unit not made
    # is pending, never scored, and with no reference unit (whose
    # randomwalknowcast is the German baseline) the German study is too.
    flow = _reading(tmp_path, finetuned_selected=100)
    units = tmp_path / "scores" / GERMANY_UNIT
    checkpoint = tmp_path / "runs" / "finetuned" / "scores" / GERMANY_UNIT
    assert flow.germany_units() == []
    assert flow.germany_tables("development") == []
    assert flow.sources(_w("development", "germany")) == ""
    # A done stamp older than its unit's code key is no made unit: its
    # rules would run again.
    key = tmp_path / "scores" / "keys" / f"{REFERENCE}-abc.key"
    key.parent.mkdir(parents=True)
    key.write_text("abc\n")
    keyed = PaperFlow(
        flow.config,
        flow.evidence,
        "2026-08-01",
        reads_only=True,
        unit_inputs=lambda name: [str(key)] if name == REFERENCE else [],
    )
    _made(units, REFERENCE, at=key.stat().st_mtime - 60)
    assert keyed.germany_units() == []
    assert flow.germany_units() == [f"{units}/{REFERENCE}"]
    _made(units, REFERENCE)
    assert keyed.germany_units() == [f"{units}/{REFERENCE}"]
    assert flow.germany_units() == [f"{units}/{REFERENCE}"]
    assert flow.germany_tables("development") != []
    _made(checkpoint, "n100")
    assert flow.germany_units() == [
        f"{units}/{REFERENCE}",
        f"{checkpoint}/n100",
    ]
    # A run's checkpoint's unit is keyed by `<run>-n<N>`.
    asked: list[str] = []
    PaperFlow(
        flow.config,
        {},
        "2026-08-01",
        reads_only=True,
        unit_inputs=lambda name: asked.append(name) or [],
    ).germany_units()
    assert asked == [REFERENCE, "finetuned-n100"]
    # A machine that trains makes what is missing.
    trains = PaperFlow(flow.config, {}, "2026-08-01")
    assert trains.germany_units() == flow.germany_units()
    (units / f"{REFERENCE}.done").unlink()
    assert trains.germany_units() == [
        f"{units}/{REFERENCE}",
        f"{checkpoint}/n100",
    ]
    assert trains.germany_tables("development") != []


def test_on_a_machine_that_does_not_train_a_run_s_tables_wait_on_its_units(
    tmp_path: Path,
) -> None:
    # A run's German tables (rules run_table, daily_table, horizon_table)
    # read its references and each saved checkpoint's unit: pending until
    # each is made, so the build scores none of them.
    flow = _reading(tmp_path)
    run = CONFIG["live_run"]
    units = tmp_path / "scores" / GERMANY_UNIT
    own = tmp_path / "runs" / run / "scores" / GERMANY_UNIT
    names = ["checkpoint_scores", "compare_daily"]
    assert "horizons" not in flow.progress_files(run)
    assert flow.ready_evidence(names) == []
    _made(units, REFERENCE)
    assert "horizons" in flow.progress_files(run)
    assert flow.ready_evidence(names) == names
    _save(tmp_path / "runs" / run, _first_prefix(run))
    assert "horizons" not in flow.progress_files(run)
    assert flow.ready_evidence(names) == []
    _made(own, f"n{_first_prefix(run)}")
    assert "horizons" in flow.progress_files(run)
    assert flow.ready_evidence(names) == names
    # A run at another size reads its references at that size.
    sized = _reading(tmp_path, live_run="tiny-finetuned", comparisons={})
    assert "horizons" not in sized.progress_files("tiny-finetuned")
    assert sized.ready_evidence(names) == []
    _made(units, f"{REFERENCE}-tiny")
    assert "horizons" in sized.progress_files("tiny-finetuned")
    assert sized.ready_evidence(names) == names


def test_on_a_machine_that_does_not_train_validation_scores_wait_until_made(
    tmp_path: Path,
) -> None:
    # The validation table reads zero-shot's and each saved checkpoint's
    # forecasts of the validation simulations, which take days: read
    # once the workflow's machine made them, else pending.
    flow = _reading(tmp_path)
    run = CONFIG["live_run"]
    n = _first_prefix(run)
    _save(tmp_path / "runs" / run, n)
    assert "validation" not in flow.progress_files(run)
    reports = tmp_path / "runs" / run / "reports"
    reports.mkdir(parents=True)
    (reports / "validation-scores.csv").write_text("")
    assert "validation" not in flow.progress_files(run)
    segment = tmp_path / "runs" / run / "train" / f"n{n}"
    (segment / "validation-synthetic.csv.gz").write_text("")
    assert flow.progress_files(run)["validation"] == (
        f"{reports}/validation-scores.csv"
    )


def _selected_runs(tmp_path: Path, *runs: str) -> dict[str, object]:
    """Return a config whose `runs` have a reported checkpoint, n100."""
    for run in runs:
        train = tmp_path / run / "train"
        (train / "n100").mkdir(parents=True)
        (train / "selected.json").write_text(json.dumps({"n": 100}))
    return {"runs_dir": str(tmp_path)}


def test_the_mantis_comparison_waits_for_each_sizes_checkpoint(
    tmp_path: Path,
) -> None:
    flow = _flow(**_selected_runs(tmp_path, "tiny-finetuned"))
    assert set(flow.mantis_checkpoints()) == {"tiny"}
    files = [Path(f).name for f in flow.mantis_forecasts("development")]
    assert "ebola-mantis2_complete.csv.gz" in files
    assert "germany-chronos2_triangle.csv.gz" in files
    assert "synthetic-finetuned_tiny_triangle.csv.gz" in files
    assert not [f for f in files if "finetuned_base" in f]
    args = flow.mantis_args("development", "ebola", "finetuned_tiny_triangle")
    assert f"--finetuned tiny={tmp_path}/tiny-finetuned/train/n100" in args


def test_only_a_paper_run_compares_with_mantis_on_test_data() -> None:
    flow = _flow()
    model = "mantis2_complete"
    assert "--held-out" not in flow.mantis_args("development", "germany", model)
    assert "--held-out" in flow.mantis_args("paper", "germany", model)
    before = CONFIG["ebola"]["prospective_from"]
    ebola = flow.mantis_args("development", "ebola", model)
    assert ebola == f"--before {before}"
    assert flow.mantis_args("paper", "ebola", model) == ""
    for mode, block in (("development", "development"), ("paper", "heldout")):
        seeds = " ".join(str(s) for s in CONFIG[block]["synthetic_seeds"])
        args = flow.mantis_args(mode, "synthetic", model)
        assert f"--seeds {seeds} " in args
        assert str(CONFIG["synthetic"]["simulations"][mode]) in args or (
            "$ROOT" in CONFIG["synthetic"]["simulations"][mode]
        )


def test_pages_makes_no_mantis_forecasts() -> None:
    assert _flow(host_outputs=False).mantis_forecasts("development") == []
