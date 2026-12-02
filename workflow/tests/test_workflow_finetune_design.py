"""The workflow's fine-tune settings: 32 cuts a simulation, 6,400
simulations for the ablations and 8,000 for the fine-tuned model."""

import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
CONFIG = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())

DESIGN = {
    "holdout": 80,
    "outbreaks": 6400,
    # The checkpoints, then the end.
    "prefixes": [100, 200, 400, 800, 1600, 3200, 4800, 6400],
    # The whole horizon, to four weeks ahead.
    "loss_horizon_days": None,
    "quiet_min_cases": 10,
    "draws": 1,
    "cuts": 32,
    "learning_rate": 1e-5,
    "bias_lr": 1e-3,
    "series_bias": True,
    "univariate_share": 0.2,
    "chunk": 100,
    "subset_seed": 1,
    # Held-out evaluation, which never changes the steps trained.
    "eval_every": 200,
    "by_source_every": 200,
}

MAIN = {
    "outbreaks": 8000,
    # Checkpoints double from 100 to 3,200, then every 1,600 to the end.
    "prefixes": [100, 200, 400, 800, 1600, 3200, 4800, 6400, 8000],
    "note": "8,000 simulations, 32 cuts",
}
"""The fine-tuned model's run (`runs.finetuned`): Sam's decision to train
the retrain on 8,000 simulations, with the schedule over all 8,000."""

ABLATIONS = ("nobiases", "sameplace", "parentchild", "nodelays")


def test_every_setting_trains_on_one_fixed_count():
    # A fixed number of simulations, not a time budget, ending a chunk.
    assert DESIGN["outbreaks"] == DESIGN["prefixes"][-1] == 6400
    # Checkpoints double from 100 to 3,200, then 4,800 and the end, each
    # ending a chunk.
    assert DESIGN["prefixes"][:-2] == [100 * 2**i for i in range(6)]
    assert all(p % DESIGN["chunk"] == 0 for p in DESIGN["prefixes"])
    assert "hours" not in CONFIG["finetune"]
    # The rate falls to zero over the simulations, not a step count.
    assert "lr_steps" not in CONFIG["finetune"]


@pytest.mark.parametrize("key", sorted(DESIGN))
def test_finetune_config_is_the_agreed_design(key):
    assert CONFIG["finetune"][key] == DESIGN[key]


@pytest.mark.parametrize("key", sorted(MAIN))
def test_the_main_run_trains_on_8000(key):
    assert CONFIG["runs"]["finetuned"][key] == MAIN[key]


def test_the_main_run_ends_on_its_budget_in_whole_chunks():
    assert MAIN["outbreaks"] == MAIN["prefixes"][-1]
    assert MAIN["prefixes"][:6] == [100 * 2**i for i in range(6)]
    assert all(p % DESIGN["chunk"] == 0 for p in MAIN["prefixes"])
    # Its first eight checkpoints are the ablations'.
    assert MAIN["prefixes"][: len(DESIGN["prefixes"])] == DESIGN["prefixes"]
    # The recipe is otherwise the ablations': the same peak rate.
    assert set(CONFIG["runs"]["finetuned"]) == set(MAIN)


@pytest.mark.parametrize("run", ABLATIONS)
def test_the_ablations_stay_at_6400(run):
    entry = CONFIG["runs"][run]
    for key in ("outbreaks", "prefixes", "note", "rounds", "seed_file"):
        assert key not in entry
    assert CONFIG["finetune"]["outbreaks"] == 6400


def test_the_validation_scores_use_the_validation_set():
    # The checkpoint curves' WIS and the trainer's loss are on the same
    # first simulations of the validation round.
    validation = CONFIG["score"]["validation"]["outbreaks"]
    assert validation == CONFIG["finetune"]["holdout"]


def test_the_trainer_s_default_validation_set_is_the_workflow_s():
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    holdout = fs.build_parser().get_default("holdout")
    assert holdout == CONFIG["finetune"]["holdout"]


def test_rounds_are_simulated_with_one_draw():
    assert CONFIG["simulate"]["draws"] == 1
    assert CONFIG["simulate"]["seed_base"] == 30000


def test_a_round_is_800_simulations():
    sim = CONFIG["simulate"]
    assert (sim["batches"], sim["batch"]) == (40, 20)
    assert "held_batches" not in sim
    # QC failures are redrawn in their batch, so a round is always 800 and
    # the grid's training rounds hold the main run's outbreaks exactly.
    # The runs' rounds are the grid's.
    assert CONFIG["finetune"]["rounds"] is None
    assert CONFIG["finetune"]["validation_round"] is None
    grid = CONFIG["grid_rounds"]
    assert len(grid["rounds"]) * 800 == MAIN["outbreaks"]
    assert grid["validation_round"] not in grid["rounds"]
    assert grid["test_round"] not in (
        *grid["rounds"],
        grid["validation_round"],
    )


def _trainer_args(tmp_path, finetune=None, machine="", run="finetuned"):
    """The trainer's arguments in the dry run of `run`'s segment n100."""
    pytest.importorskip("snakemake")
    snakemake = Path(sys.executable).parent / "snakemake"
    local = tmp_path / "local.env"
    local.write_text(f"ROOT={tmp_path}\nHOST_NAME=test-host\n{machine}")
    target = tmp_path / "runs" / run / "train" / "n100"
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump({"finetune": finetune or {}}))
    out = subprocess.run(
        [
            str(snakemake),
            str(target / "settings.json"),
            "-s",
            "workflow/Snakefile",
            "-n",
            "-p",
            "--cores",
            "1",
            "--workflow-profile",
            "workflow/profiles/ci",
            "--configfile",
            str(overlay),
        ],
        cwd=ROOT,
        env={
            "PATH": str(snakemake.parent) + ":/usr/bin:/bin",
            "HOME": str(tmp_path),
            "LOCAL_CONFIG": str(local),
        },
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    text = out.stdout.replace("\\\n", " ")
    # The run's own trainer: runs queue in `train_runs` order, so an
    # ablation's dry run also plans the runs before it.
    line = next(
        ln
        for ln in text.splitlines()
        if "finetune-stream" in ln and f"/runs/{run}/sims " in ln
    )
    words = shlex.split(line.split("finetune-stream", 1)[1])
    # Up to the output's redirect into the logs (`2>&1 | tee -a ...`).
    end = words.index("2>&1")
    return words[:end]


def test_the_trainer_gets_the_agreed_design(tmp_path):
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    args = fs.build_parser().parse_args(_trainer_args(tmp_path))
    assert args.until == 100
    # Main's default: held-out round 33, seeds 33300 to 33339
    # (grid_rounds), on the simulator's grid file.
    assert args.grid_file == Path(CONFIG["simulate"]["grid_file"])
    assert args.held_out_seeds == [33300, 33339]
    assert args.holdout == 80
    # The schedule runs over all 8,000 from the first segment.
    assert args.outbreaks == 8000
    assert args.prefixes == MAIN["prefixes"]
    assert args.note == MAIN["note"]
    assert not hasattr(args, "stop_from")
    assert args.loss_horizon_days is None
    assert args.quiet_min_cases == 10
    assert args.draws_per_simulation == 1
    assert args.blocks_per_simulation == DESIGN["cuts"]
    assert args.subset_seed == 1
    assert args.learning_rate == 1e-5
    assert args.series_bias
    assert args.bias_lr == 1e-3
    assert args.sources == CONFIG["grid_rounds"]["sources"]
    assert args.univariate_share == 0.2
    assert args.chunk == 100
    # The held-out evaluations' cadence comes from the config.
    assert args.eval_every == CONFIG["finetune"]["eval_every"]
    assert args.by_source_every == CONFIG["finetune"]["by_source_every"]
    # Evaluation runs off the trainer, on the evaluate rules' machine.
    assert args.eval == CONFIG["finetune"]["eval"] == "offload"


@pytest.mark.parametrize("run", ABLATIONS)
def test_an_ablation_s_trainer_gets_6400(tmp_path, run):
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    args = fs.build_parser().parse_args(_trainer_args(tmp_path, run=run))
    assert args.until == 100
    assert args.outbreaks == 6400
    assert args.prefixes == DESIGN["prefixes"]
    assert args.note == CONFIG["finetune"]["note"]
    assert args.learning_rate == 1e-5


def test_the_main_run_s_rate_at_6400_is_a_fifth_of_its_peak():
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    peak = CONFIG["finetune"]["learning_rate"]
    rate = fs.learning_rate(6400, peak, MAIN["outbreaks"])
    assert rate == pytest.approx(0.2 * peak)
    assert fs.learning_rate(MAIN["outbreaks"], peak, MAIN["outbreaks"]) == 0
    # The ablations anneal at 6,400.
    assert fs.learning_rate(6400, peak, DESIGN["outbreaks"]) == 0


def test_the_loss_horizon_comes_from_the_config(tmp_path):
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    args = fs.build_parser().parse_args(
        _trainer_args(tmp_path, {"loss_horizon_days": None})
    )
    assert args.loss_horizon_days is None
    args = fs.build_parser().parse_args(
        _trainer_args(tmp_path, {"loss_horizon_days": 7})
    )
    assert args.loss_horizon_days == 7


def test_quiet_cut_offs_come_from_the_config(tmp_path):
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    args = fs.build_parser().parse_args(
        _trainer_args(tmp_path, {"quiet_min_cases": 10})
    )
    assert args.quiet_min_cases == 10


def test_the_grid_s_sources_are_the_block_design():
    from nowcastfoundation.finetune import chronos as ft

    sources = CONFIG["grid_rounds"]["sources"]
    assert sources == list(ft.BLOCK_DESIGN["source_shares"])


def test_development_scores_no_bdbv_blocks(tmp_path):
    # The trainer scores no real validation blocks and the check no
    # BDBV loss: BDBV is scored by the BDBV check (`ft_check_page`).
    config = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )["finetune"]
    assert "real_validation" not in config
    assert "zero_shot_real" not in config
    args = _trainer_args(tmp_path)
    assert "--real-validation" not in args


def test_a_machine_sets_the_checkpoint_threshold(tmp_path):
    pytest.importorskip("pandas")
    from nowcastfoundation.finetune import stream as fs

    args = fs.build_parser().parse_args(_trainer_args(tmp_path))
    config = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
    assert args.checkpoint_above == config["finetune"]["checkpoint_above"]
    args = fs.build_parser().parse_args(
        _trainer_args(tmp_path, machine="CHECKPOINT_ABOVE=0\n")
    )
    assert args.checkpoint_above == 0


def test_the_training_rounds_hold_the_run_s_outbreaks_beside_the_test_round():
    # Ten rounds of 800 for the main run's 8,000 simulations, the first
    # eight the ablations' 6,400; the paper's test round is never trained
    # on.
    grid = CONFIG["grid_rounds"]
    assert len(grid["rounds"]) * 800 == MAIN["outbreaks"]
    assert len(grid["rounds"][:8]) * 800 == DESIGN["outbreaks"]
    assert grid["rounds"][:8] == [34, 35, 36, 37, 39, 40, 41, 42]
    assert grid["rounds"] == sorted(grid["rounds"])
    assert grid["test_round"] not in grid["rounds"]
    assert grid["validation_round"] not in grid["rounds"]
