"""The Snakemake DAG stays valid and the development target runs."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from nowcasteval.labels import FINETUNED

from paperpipe.config import last_release, run_studies

pytest.importorskip("snakemake")

PAPER = Path(__file__).parents[1]
# The paper is a module of the project workflow, run from the root.
SNAKEFILE = PAPER.parent / "workflow" / "Snakefile"
CONFIG = yaml.safe_load((PAPER / "workflow" / "config.yaml").read_text())
WORKFLOW = yaml.safe_load(
    (PAPER.parent / "workflow" / "config.yaml").read_text()
)
RULES = (
    "data",
    "publish_paper",
    "summary",
    "forecasts",
    "table",
    "truth",
    "scores",
    "figures",
    "score_tables",
)


def _offline(tmp: Path, **extra) -> Path:
    """A config that runs every study on dummy data, writing under `tmp`."""
    path = tmp / "offline.yaml"
    cfg = {
        "results": str(tmp / "results"),
        "build": str(tmp / "build"),
        "germany": {"real": False},
        "ebola": {"hub": None},
        # Dummy synthetic data: no simulations are made for the run.
        "synthetic": {
            **CONFIG["synthetic"],
            "forecasts": {"development": None, "paper": None},
        },
        # The workflow's runs and rounds are left out, as each is pending.
        "final_run": None,
        "rounds_dir": None,
        "runs_dir": None,
        "evidence": None,
        **extra,
    }
    path.write_text(yaml.safe_dump(cfg))
    return path


def _snakemake(*args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "snakemake", "-s", str(SNAKEFILE), *args]
    return subprocess.run(
        cmd, cwd=PAPER.parent, capture_output=True, text=True, check=False
    )


# The first prospective Ebola round (`ebola.prospective_from`).
EBOLA_START = "2026-12-05"


@pytest.mark.parametrize("target", ["development", "paper"])
def test_dry_run(target: str, tmp_path: Path) -> None:
    res = _snakemake(
        target,
        "-n",
        "--cores",
        "1",
        "--configfile",
        str(PAPER / "workflow" / "config.yaml"),
        str(_offline(tmp_path)),
    )
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    for rule in RULES:
        assert f"rule {rule}" in log


@pytest.fixture(scope="module")
def development(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("run")
    res = _snakemake(
        "development",
        "--cores",
        "2",
        "--configfile",
        str(PAPER / "workflow" / "config.yaml"),
        str(_offline(tmp, n_samples=20)),
    )
    assert res.returncode == 0, res.stderr
    return tmp / "results" / "development"


DEV_STUDIES = run_studies(CONFIG["studies"], "development")


def test_development_writes_main_and_si_outputs(development: Path) -> None:
    for study in DEV_STUDIES:
        assert (
            development / "figures" / "main" / f"{study}-results.png"
        ).is_file()
        assert (
            development / "tables" / "main" / f"{study}-scores.csv"
        ).is_file()
        assert list((development / "figures" / "si").glob(f"{study}-*.png"))
        assert list((development / "tables" / "si").glob(f"{study}-*.csv"))
    assert (development / "tables" / "main" / "synthetic-grid.csv").is_file()
    # The SI includes these whatever the run's studies.
    for name in ("coupling", "renewal-variants", "mantis-comparison"):
        assert (development / "tables" / "si" / f"{name}.md").is_file()
    # Fair scores are the Ebola study's only.
    assert not (development / "tables" / "main" / "synthetic-joint.md").exists()
    assert [p.name for p in development.glob("scores-crps/*")] == [
        "ebola.csv.gz"
    ]
    assert [
        p.name for p in development.glob("figures/si/*-results-crps.png")
    ] == ["ebola-si-results-crps.png"]
    design = development / "tables" / "si" / "grid.md"
    assert "Infections" in design.read_text()
    assert (development / "figures" / "si" / "sim-examples.png").is_file()


def test_development_never_reads_heldout_data(development: Path) -> None:
    split = pd.Timestamp(CONFIG["heldout"]["germany_from"])
    germany = pd.read_csv(
        development / "forecasts" / "germany.csv.gz",
        parse_dates=["origin_date"],
    )
    assert germany["origin_date"].max() < split
    obs = pd.read_csv(
        development / "data" / "germany-observations.csv.gz",
        parse_dates=["target_date", "as_of_date"],
    )
    assert obs["target_date"].max() < split
    delay = CONFIG["truth_delay"]["germany"]
    assert obs["as_of_date"].max() <= last_release(split, delay)
    synthetic = pd.read_csv(development / "forecasts" / "synthetic.csv.gz")
    held = tuple(f"s{s}-" for s in CONFIG["heldout"]["synthetic_seeds"])
    assert not synthetic["location"].str.startswith(held).any()
    # Every Ebola round so far is development data.
    assert DEV_STUDIES == ("synthetic", "germany", "ebola")


def test_development_scores_have_truth(development: Path) -> None:
    for study in DEV_STUDIES:
        scores = pd.read_csv(development / "scores" / f"{study}.csv.gz")
        assert len(scores) > 0
        assert scores["score"].notna().all()


def test_development_publishes_for_the_paper(development: Path) -> None:
    build = development.parents[1] / "build"
    assert (build / "figures" / "main" / "germany-results.png").is_file()
    assert (build / "tables" / "main" / "germany-scores.md").is_file()
    results = yaml.safe_load((build / "results.yml").read_text())["results"]
    assert results["mode"] == "development"
    assert results["germany"]["source"] == "dummy"
    assert results["germany"]["label"]
    # The Ebola rounds so far are development data.
    assert results["ebola"]["source"] == "dummy"
    held = build / "tables" / "main" / "ebola-scores.md"
    assert "Held out" not in held.read_text()


def test_dry_run_with_real_data_runs_the_benchmark(tmp_path: Path) -> None:
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {
                    "data": str(tmp_path / "germany"),
                    "results": str(tmp_path / "germany-results"),
                },
                "ebola": {"hub": str(tmp_path / "hub")},
            }
        )
    )
    base = str(PAPER / "workflow" / "config.yaml")
    dev = _snakemake("development", "-n", "--configfile", base, str(cfg))
    assert dev.returncode == 0, dev.stderr
    log = dev.stdout + dev.stderr
    for rule in ("germany_fetch", "germany_development", "ebola_hub"):
        assert f"rule {rule}" in log
    assert "rule germany_heldout" not in log
    paper = _snakemake("paper", "-n", "--configfile", base, str(cfg))
    for rule in ("germany_heldout", "ebola_hub"):
        assert f"rule {rule}" in paper.stdout + paper.stderr


def test_the_german_held_out_run_loads_the_real_data_checkpoint(
    tmp_path: Path,
) -> None:
    # `foundation_real` joins the German test period from the real-data
    # run's reported checkpoint (its selection), an input of the
    # rule, as the `_ft` models load the final run's.
    real = tmp_path / "runs" / "realdata"
    (real / "train").mkdir(parents=True)
    (real / "train" / "selected.json").write_text(
        '{"n": 500, "checkpoint": "n500", "held_out_loss": 0.1}'
    )
    # Staged outside the machine's runs, so the record is given.
    (real / "train" / "n500").mkdir()
    (real / "train" / "n500" / "published.json").write_text("{}")
    # The run from the fine-tuned model is not trained yet.
    tuned = tmp_path / "runs" / "realdata-finetuned"
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "realdata_run": str(real),
                "realdata_finetuned_run": str(tuned),
                # No other run's outputs are planned.
                "final_run": None,
                "rounds_dir": None,
                "runs_dir": None,
                "evidence": None,
                "synthetic": {
                    **CONFIG["synthetic"],
                    "forecasts": {"development": None, "paper": None},
                },
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {
                    "data": str(tmp_path / "germany"),
                    "results": str(tmp_path / "germany-results"),
                },
                "ebola": {"hub": str(tmp_path / "hub")},
            }
        )
    )
    base = str(PAPER / "workflow" / "config.yaml")
    res = _snakemake("paper", "-n", "-p", "--configfile", base, str(cfg))
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    held = [
        ln for ln in log.splitlines() if "backtest" in ln and "--held-out" in ln
    ]
    assert held
    assert all("BDBV_CHRONOS_REAL=" in ln for ln in held)
    assert "realdata/train/n500" in log
    # A paper run plans without the pending model.
    draws = [ln for ln in log.splitlines() if "ebola_backtest.py" in ln]
    assert draws
    for ln in [*held, *draws]:
        assert "foundation_finetuned_real" not in ln
        assert "BDBV_CHRONOS_FINETUNED_REAL" not in ln
    # Once its run has reported a checkpoint, it joins both rules.
    (tuned / "train" / "n250").mkdir(parents=True)
    (tuned / "train" / "selected.json").write_text(
        '{"n": 250, "checkpoint": "n250", "held_out_loss": 0.1}'
    )
    (tuned / "train" / "n250" / "published.json").write_text("{}")
    res = _snakemake("paper", "-n", "-p", "--configfile", base, str(cfg))
    assert res.returncode == 0, res.stderr
    lines = (res.stdout + res.stderr).splitlines()
    held = [ln for ln in lines if "backtest" in ln and "--held-out" in ln]
    assert held
    for ln in held:
        assert "--held-out-models foundation_finetuned_real" in ln
    draws = [ln for ln in lines if "ebola_backtest.py" in ln]
    assert draws
    for ln in [*held, *draws]:
        assert "foundation_finetuned_real" in ln
        assert f"BDBV_CHRONOS_FINETUNED_REAL={tuned}/train/n250" in ln


def _ebola_lines(res: subprocess.CompletedProcess) -> list[str]:
    return [
        line
        for line in (res.stdout + res.stderr).splitlines()
        if "paperpipe forecasts ebola" in line
        or "paperpipe figures ebola" in line
    ]


def test_every_run_scores_every_ebola_round_split_at_the_start(
    tmp_path: Path,
) -> None:
    # Nothing is held out of the Ebola study: both modes forecast every
    # round and split the scores at `ebola.prospective_from`.
    base = str(PAPER / "workflow" / "config.yaml")
    offline = str(_offline(tmp_path))
    for mode in ("development", "paper"):
        res = _snakemake(mode, "-n", "-p", "--configfile", base, offline)
        assert res.returncode == 0, res.stderr
        assert _ebola_lines(res)
        for line in _ebola_lines(res):
            assert "--before" not in line, line
            assert f"--split {EBOLA_START}" in line, line


def test_development_runs_the_ebola_analyses_on_the_retrospective_rounds(
    tmp_path: Path,
) -> None:
    # Each analysis stops at the first prospective round, which stays the
    # paper run's.
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {"real": False},
                "ebola": {**CONFIG["ebola"], "hub": str(tmp_path / "hub")},
            }
        )
    )
    base = str(PAPER / "workflow" / "config.yaml")
    res = _snakemake("development", "-n", "-p", "--configfile", base, str(cfg))
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    steps = ("pairing", "coupling")
    for rule in ("pairing_ebola", "coupling_ebola"):
        assert f"rule {rule}:" in log
    # The renewal variants are scored as each round issued them, a paper
    # run's only.
    assert "rule renewal_variants:" not in log
    assert "paperpipe renewal-variants" not in log
    lines = [
        ln
        for ln in log.splitlines()
        if any(f"paperpipe {step} " in ln for step in steps)
    ]
    assert len(lines) == len(steps)
    for line in lines:
        assert f"--before {EBOLA_START}" in line, line
        assert "/development/" in line, line
    (evidence,) = [ln for ln in log.splitlines() if "paperpipe evidence" in ln]
    assert f"--ebola-before {EBOLA_START}" in evidence
    assert "--si-copula" in evidence
    assert f"{tmp_path}/results/paper/" not in log


def test_benchmark_commands_run_from_the_repository_root(
    tmp_path: Path,
) -> None:
    # The commands name their config and data relative to the root
    # (packages/nowcastgermany/config/germany.toml); the workflow runs from
    # the root.
    cfg = tmp_path / "real.yaml"
    cfg.write_text(yaml.safe_dump({"results": str(tmp_path / "results")}))
    base = str(PAPER / "workflow" / "config.yaml")
    paper = _snakemake(
        "paper",
        "-n",
        "-p",
        "--forceall",
        "--configfile",
        base,
        str(cfg),
    )
    assert paper.returncode == 0, paper.stderr
    commands = [
        line.strip().removeprefix("Shell command:").strip()
        for line in (paper.stdout + paper.stderr).splitlines()
        if "nowcastgermany backtest" in line
    ]
    # The held-out half only: the development half is the units'.
    assert len(commands) == 1
    assert "--held-out" in commands[0]
    for line in commands:
        # After the redirect into the rule's log.
        line = re.sub(r"^exec >\S+ 2>&1; ", "", line)
        assert not line.startswith("cd ")
        assert "--config packages/nowcastgermany/config/germany.toml" in line
        assert "--data data/raw/germany" in line


def test_the_synthetic_runner_runs_on_its_round_s_simulations(
    tmp_path: Path,
) -> None:
    # The runner asks for its round's simulations and READY file through
    # the DAG (the simulate rules make missing ones in a real run).
    sims = tmp_path / "r38" / "sims"
    sims.mkdir(parents=True)
    seeds = CONFIG["development"]["synthetic_seeds"]
    for seed in seeds:
        (sims / f"counts-{seed}.csv.gz").write_text("")
        (sims / f"settings-{seed}.csv").write_text("")
    (sims.parent / "READY").write_text("")
    extra = {
        "synthetic": {
            **CONFIG["synthetic"],
            "simulations": {"development": str(sims), "paper": str(sims)},
            "forecasts": {
                "development": str(tmp_path / "out" / "synthetic-dev.csv.gz"),
                "paper": str(tmp_path / "out" / "synthetic.csv.gz"),
            },
        }
    }
    base = str(PAPER / "workflow" / "config.yaml")
    present = _snakemake(
        "development",
        "-n",
        "-p",
        "--configfile",
        base,
        str(_offline(tmp_path, **extra)),
    )
    assert present.returncode == 0, present.stderr
    log = present.stdout + present.stderr
    assert "rule synthetic_forecasts_development" in log
    assert "--seeds " + " ".join(str(s) for s in seeds) in log


def test_the_paper_runs_its_ebola_models_at_its_own_draws(
    tmp_path: Path,
) -> None:
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {"real": False},
                "ebola": {**CONFIG["ebola"], "hub": str(tmp_path / "hub")},
            }
        )
    )
    base = str(PAPER / "workflow" / "config.yaml")
    res = _snakemake("paper", "-n", "-p", "--configfile", base, str(cfg))
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    assert "rule ebola_backtest_draws" in log
    # The draws of the models the backtest runs itself, `[samples]
    # backtest`; the stored fits keep `[forecast] n_samples`.
    assert f"--samples {CONFIG['ebola']['n_samples']}" in log
    assert CONFIG["ebola"]["n_samples"] == 100
    # The zero-shot Chronos-3 models run there too, and a fine-tuned one
    # loads the final checkpoint, as in the other studies.
    draws = [ln for ln in log.splitlines() if "ebola_backtest.py" in ln]
    assert draws
    for line in draws:
        assert "foundation_zeroshot_baselinenowcast" in line
        assert "bdbvhub backtest" not in line
        for model in ("foundation", "foundation_baselinenowcast"):
            if model in line.split():
                assert "BDBV_CHRONOS_FT=" in line
        if "foundation_real" in line.split():
            assert "BDBV_CHRONOS_REAL=" in line
        # The device and threads prefix the backtest, not the mkdir.
        command = line.split(" && ")[-1]
        assert "DEVICE=" in command


def test_the_workflow_pins_and_records_the_fine_tuned_checkpoint(
    tmp_path: Path,
) -> None:
    base = str(PAPER / "workflow" / "config.yaml")
    sims = tmp_path / "sims"
    sims.mkdir()
    for seed in CONFIG["development"]["synthetic_seeds"]:
        (sims / f"counts-{seed}.csv.gz").write_text("")
        (sims / f"settings-{seed}.csv").write_text("")
    # The round's READY file, which the runner asks for with its sims.
    (sims.parent / "READY").write_text("")
    synthetic = {
        **CONFIG["synthetic"],
        "simulations": {"development": str(sims), "paper": str(sims)},
        "forecasts": {
            "development": str(tmp_path / "out" / "synthetic-dev.csv.gz"),
            "paper": str(tmp_path / "out" / "synthetic.csv.gz"),
        },
    }
    # With no final run the fine-tuned models are pending: not run, and no
    # checkpoint recorded.
    pending = _snakemake(
        "development",
        "-n",
        "-p",
        "--configfile",
        base,
        str(_offline(tmp_path, synthetic=synthetic)),
    )
    assert pending.returncode == 0, pending.stderr
    log = pending.stdout + pending.stderr
    assert "--finetuned-record" not in log
    assert "BDBV_CHRONOS_FT" not in log
    runner = [line for line in log.splitlines() if "run_synthetic.py" in line]
    assert runner
    assert not {w for line in runner for w in line.split()} & set(FINETUNED)
    # With one, they load its reported checkpoint (its selection),
    # whose release record is the runner's and the summary's input.
    run = tmp_path / "run"
    run.mkdir()
    n = WORKFLOW["finetune"]["prefixes"][-2]
    segment = run / "train" / f"n{n}"
    segment.mkdir(parents=True)
    (segment / "settings.json").write_text('{"hash": "abcdef123456"}')
    (segment / "published.json").write_text('{"hash": "abcdef123456"}')
    (run / "train" / "selected.json").write_text(
        f'{{"n": {n}, "checkpoint": "n{n}", "held_out_loss": 0.1}}'
    )
    pinned = _snakemake(
        "development",
        "-n",
        "-p",
        "--configfile",
        base,
        str(_offline(tmp_path, synthetic=synthetic, final_run=str(run))),
    )
    assert pinned.returncode == 0, pinned.stderr
    log = pinned.stdout + pinned.stderr
    runner = [line for line in log.splitlines() if "run_synthetic.py" in line]
    assert runner
    assert all(f"BDBV_CHRONOS_FT={segment}" in r for r in runner)
    assert f"--finetuned-record {segment}/published.json" in log


def test_rules_that_need_the_network_or_git_run_on_the_driver():
    # On a cluster a non-local rule runs on a node, which may have no
    # network, git or quarto.
    import re
    from pathlib import Path

    text = (Path(__file__).parents[1] / "workflow" / "Snakefile").read_text()
    blocks = re.split(r"\n(?=\s*rule\b)", text)
    for block in blocks:
        shell = block.split("shell:", 1)[-1]
        # `bdbvhub data` downloads the hub's releases.
        pattern = (
            r"git (clone|fetch)|gh release download|quarto"
            r"|\{params\.bdbv\} data"
        )
        if re.search(pattern, shell):
            assert "localrule: True" in block, block.split("\n", 1)[0]


def test_every_forecasting_rule_declares_its_threads():
    # A scheduler gives a job the cores its rule declares; a forecasting
    # rule sets FORECAST.threads in its environment, so it declares them.
    from pathlib import Path

    text = (Path(__file__).parents[1] / "workflow" / "Snakefile").read_text()
    assert text.count("gpu=FORECAST.gpu") == text.count(
        "threads: FORECAST.threads"
    )


def test_the_pages_render_computes_nothing_the_workflow_hosts_make(
    tmp_path: Path,
) -> None:
    # Pages renders with paper/workflow/pages.yaml: the figures, tables
    # and summary over the German benchmark's stored forecasts, never the
    # benchmark, a simulation, a training run or the pairing sensitivity.
    # The fetched data newer than the forecasts would rerun the benchmark
    # if a rule made them.
    (tmp_path / "germany-results").mkdir()
    forecasts = tmp_path / "germany-results" / "paper-forecasts.csv.gz"
    forecasts.write_text("")
    os.utime(forecasts, (1, 1))
    (tmp_path / "germany").mkdir()
    (tmp_path / "germany" / "COVID-19_hospitalizations.csv").write_text("")
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {
                    "data": str(tmp_path / "germany"),
                    "results": str(tmp_path / "germany-results"),
                },
            }
        )
    )
    base = str(PAPER / "workflow" / "config.yaml")
    pages = str(PAPER / "workflow" / "pages.yaml")
    res = _snakemake(
        "render",
        "-n",
        "--config",
        "render=development",
        "--configfile",
        base,
        str(cfg),
        pages,
    )
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    assert "rule publish_paper" in log
    for rule in (
        "germany_fetch",
        "germany_development",
        "simulate_batch",
        "fetch_batch",
        "train_segment",
        "evaluate_checkpoint",
        "synthetic_forecasts_development",
        "sim_realism",
    ):
        assert f"rule {rule}:" not in log


def test_the_pages_render_reads_stored_outputs_as_inputs(
    tmp_path: Path,
) -> None:
    # With the stored overlay the host outputs are plain inputs: no rule
    # makes them, and the synthetic study is real, not dummy.
    store = tmp_path / "stored"
    store.mkdir()
    overlay = {
        "synthetic": {
            "forecasts": {"development": str(store / "synthetic-dev.csv.gz")}
        },
    }
    for name in ("synthetic-dev.csv.gz",):
        (store / name).write_text("")
    (tmp_path / "germany-results").mkdir()
    (tmp_path / "germany-results" / "paper-forecasts.csv.gz").write_text("")
    (tmp_path / "germany").mkdir()
    (tmp_path / "germany" / "COVID-19_hospitalizations.csv").write_text("")
    cfg = tmp_path / "real.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "germany": {
                    "data": str(tmp_path / "germany"),
                    "results": str(tmp_path / "germany-results"),
                },
            }
        )
    )
    (tmp_path / "stored.yaml").write_text(yaml.safe_dump(overlay))
    base = str(PAPER / "workflow" / "config.yaml")
    pages = str(PAPER / "workflow" / "pages.yaml")
    res = _snakemake(
        "render",
        "-n",
        "--config",
        "render=development",
        "--configfile",
        base,
        str(cfg),
        pages,
        str(tmp_path / "stored.yaml"),
    )
    assert res.returncode == 0, res.stderr
    log = res.stdout + res.stderr
    for rule in (
        "simulate_batch",
        "synthetic_forecasts_development",
        "train_segment",
    ):
        assert f"rule {rule}:" not in log


def test_figures_wait_when_no_shown_model_has_forecasts(tmp_path: Path) -> None:
    # Until the shown models' forecasts are stored, their nowcast panels
    # say what they wait on rather than failing the run.
    nowcasts = {
        **CONFIG["nowcasts"],
        "models": {**CONFIG["nowcasts"]["models"], "germany": ["not_a_model"]},
    }
    res = _snakemake(
        "development",
        "--cores",
        "2",
        "--configfile",
        str(PAPER / "workflow" / "config.yaml"),
        str(_offline(tmp_path, n_samples=20, nowcasts=nowcasts)),
    )
    assert res.returncode == 0, res.stderr
    figures = tmp_path / "results" / "development" / "figures"
    assert (figures / "main" / "germany-nowcasts.png").is_file()


def test_the_german_development_table_reads_the_fine_tuning_units() -> None:
    # Our German development forecasts are the fine-tuning workflow's
    # units, never a German backtest of their own.
    text = (PAPER / "workflow" / "Snakefile").read_text()
    start = text.index("rule germany_development:")
    block = text[start : text.index("\n# ", start)]
    assert "FLOW.germany_units()" in block
    assert "{params.germany} units " in block
    assert " backtest " not in block


def _ablation_runs(tmp: Path) -> tuple[Path, dict[str, Path]]:
    """Runs whose reported checkpoints are saved, selected and scored on
    the German development half, as the workflow leaves them."""
    runs = tmp / "runs"
    segments = {}
    for run, n in (("finetuned", 8000), ("nobiases", 6400)):
        segment = runs / run / "train" / f"n{n}"
        (segment / "finetuned-ckpt").mkdir(parents=True)
        (segment / "finetuned-ckpt" / "adapter_model.safetensors").write_text(
            ""
        )
        settings = {"hash": f"{run}123456"}
        (segment / "settings.json").write_text(json.dumps(settings))
        (segment / "published.json").write_text("{}")
        (runs / run / "train" / "selected.json").write_text(
            f'{{"n": {n}, "checkpoint": "n{n}", "held_out_loss": 0.1}}'
        )
        unit = runs / run / "scores" / "germany-days"
        unit.mkdir(parents=True)
        (unit / f"n{n}.done").write_text("")
        # Its progress tables (workflow rules run_progress, horizon_table
        # and validation_scores).
        reports = runs / run / "reports"
        (reports / "progress").mkdir(parents=True)
        for table in ("loss", "seven-day", "bdbv"):
            (reports / "progress" / f"{table}.csv").write_text("")
        for table in ("horizon-scores", "validation-scores"):
            (reports / f"{table}.csv").write_text("")
        segments[run] = segment
    return runs, segments


ABLATION_LAYOUTS = {"nobiases": "foundation"}
TEST_RULES = ("synthetic_ablation", "germany_ablation", "ebola_ablation")
DEV_RULES = ("germany_ablation_development", "ebola_ablation_development")


def _ablation_config(tmp_path: Path) -> tuple[str, Path, dict[str, Path]]:
    runs, segments = _ablation_runs(tmp_path)
    sims = tmp_path / "r38" / "sims"
    sims.mkdir(parents=True)
    for mode in ("development", "heldout"):
        for seed in CONFIG[mode]["synthetic_seeds"]:
            (sims / f"counts-{seed}.csv.gz").write_text("")
            (sims / f"settings-{seed}.csv").write_text("")
    (sims.parent / "READY").write_text("")
    cfg = tmp_path / "ablations.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "results": str(tmp_path / "results"),
                "build": str(tmp_path / "build"),
                "final_run": str(runs / "finetuned"),
                "runs_dir": str(runs),
                "rounds_dir": None,
                "realdata_run": None,
                # The real-data run's progress figure is not this test's.
                "progress": [],
                "evidence": None,
                "germany": {
                    "data": str(tmp_path / "germany"),
                    "results": str(tmp_path / "germany-results"),
                },
                "ebola": {**CONFIG["ebola"], "hub": str(tmp_path / "hub")},
                "synthetic": {
                    **CONFIG["synthetic"],
                    "simulations": {
                        "development": str(sims),
                        "paper": str(sims),
                    },
                    "forecasts": {
                        "development": str(
                            tmp_path / "out" / "synthetic-dev.csv.gz"
                        ),
                        "paper": str(tmp_path / "out" / "synthetic.csv.gz"),
                    },
                },
            }
        )
    )
    return str(PAPER / "workflow" / "config.yaml"), cfg, segments


def _jobs(log: list[str], rule: str) -> int:
    return sum(f"rule {rule}:" in ln for ln in log)


def test_the_paper_scores_the_ablation_as_the_fine_tuned_model(
    tmp_path: Path,
) -> None:
    # The ablation run's reported checkpoint forecasts the held-out
    # simulations, the German test period and every Ebola round, as the
    # fine-tuned model does: the same runner, seeds, draws and caches,
    # with only its own model and checkpoint.
    base, cfg, segments = _ablation_config(tmp_path)
    paper = _snakemake("paper", "-n", "-p", "--configfile", base, str(cfg))
    assert paper.returncode == 0, paper.stderr
    log = (paper.stdout + paper.stderr).splitlines()
    for rule in TEST_RULES:
        assert _jobs(log, rule) == 1, rule
    # The German development half too, from the workflow's units.
    assert _jobs(log, "germany_ablation_development") == 1
    assert _jobs(log, "ebola_ablation_development") == 0
    heldout = " ".join(str(s) for s in CONFIG["heldout"]["synthetic_seeds"])
    for name, model in ABLATION_LAYOUTS.items():
        env = f"BDBV_CHRONOS_FT={segments[name]} "
        mine = [ln for ln in log if env in ln]
        runner = [ln for ln in mine if "run_synthetic.py" in ln]
        german = [ln for ln in mine if "backtest" in ln and "--held-out" in ln]
        ebola = [ln for ln in mine if "ebola_backtest.py" in ln]
        assert len(runner) == len(german) == len(ebola) == 1, name
        for line in (runner[0], ebola[0]):
            assert line.split("--models")[-1].split()[0] == model, (name, line)
        assert f"--models {model} " in german[0]
        assert "teams" not in german[0]
        # The held-out seeds and draws of the fine-tuned model's runs.
        assert f"--seeds {heldout}" in runner[0]
        assert f"--samples {CONFIG['ebola']['n_samples']}" in ebola[0]
        assert "BASELINENOWCAST_CACHE=" in ebola[0]
        # Every Ebola round: no cut.
        assert "--before" not in ebola[0]
        # Each study's paper table reads the ablation's forecasts.
        for study in ("synthetic", "germany", "ebola"):
            assert any(
                f"paperpipe data {study}" in ln
                and f"--ablation {name}:{model}=" in ln
                for ln in log
            ), (study, name)


def test_a_development_build_scores_the_ablation_on_development_data_only(
    tmp_path: Path,
) -> None:
    # A development build forecasts the ablation on the German
    # development half and the Ebola rounds before the first prospective
    # one, and plans no job on test data: not the synthetic test round,
    # the German test period or the prospective Ebola rounds.
    base, cfg, segments = _ablation_config(tmp_path)
    dev = _snakemake("development", "-n", "-p", "--configfile", base, str(cfg))
    assert dev.returncode == 0, dev.stderr
    log = (dev.stdout + dev.stderr).splitlines()
    for rule in TEST_RULES:
        assert _jobs(log, rule) == 0, rule
    for rule in DEV_RULES:
        assert _jobs(log, rule) == 1, rule
    assert "/paper/ablations/" not in dev.stdout + dev.stderr
    heldout = {str(s) for s in CONFIG["heldout"]["synthetic_seeds"]}
    for name, model in ABLATION_LAYOUTS.items():
        mine = [ln for ln in log if str(segments[name]) in ln]
        assert mine, name
        for line in mine:
            assert "--held-out" not in line
            assert "run_synthetic.py" not in line
            assert not heldout & set(line.split()), line
        ebola = [ln for ln in mine if "ebola_backtest.py" in ln]
        assert len(ebola) == 1, name
        assert f"--models {model} " in ebola[0]
        assert f"--before {CONFIG['ebola']['prospective_from']} " in ebola[0]
        # The German development half from the run's own unit.
        run = segments[name].parent.parent
        unit = f"{run}/scores/germany-days/{segments[name].name} "
        assert any(" units " in ln and unit in ln for ln in log), name
        for study in ("germany", "ebola"):
            assert any(
                f"paperpipe data {study}" in ln
                and f"--ablation {name}:{model}=" in ln
                for ln in log
            ), (study, name)
    assert not any(
        "paperpipe data synthetic" in ln and "--ablation" in ln for ln in log
    )


def test_a_development_build_waits_on_an_unselected_ablation(
    tmp_path: Path,
) -> None:
    # An ablation run still training has no selection: no build forecasts
    # any of its checkpoints.
    base, cfg, segments = _ablation_config(tmp_path)
    (segments["nobiases"].parent / "selected.json").unlink()
    dev = _snakemake("development", "-n", "-p", "--configfile", base, str(cfg))
    assert dev.returncode == 0, dev.stderr
    log = (dev.stdout + dev.stderr).splitlines()
    for rule in DEV_RULES:
        assert _jobs(log, rule) == 0, rule
    assert "--ablation nobiases:" not in dev.stdout + dev.stderr


def test_the_mantis_comparison_is_a_job_for_each_model_and_study(
    tmp_path: Path,
) -> None:
    base, cfg, _ = _ablation_config(tmp_path)
    models = CONFIG["mantis_comparison"]["models"]
    for mode in ("development", "paper"):
        out = _snakemake(mode, "-n", "-p", "--configfile", base, str(cfg))
        assert out.returncode == 0, out.stderr
        log = (out.stdout + out.stderr).splitlines()
        assert _jobs(log, "mantis_weights") == 1
        assert _jobs(log, "mantis_comparison") == 1
        # The fine-tuned base run is the only one of the sizes selected.
        n = 3 * (len(models) + 1)
        assert _jobs(log, "mantis_forecasts") == n
        mine = [ln for ln in log if "mantis_comparison.py forecast" in ln]
        held = [ln for ln in mine if "--held-out" in ln]
        assert len(held) == (len(models) + 1 if mode == "paper" else 0)
