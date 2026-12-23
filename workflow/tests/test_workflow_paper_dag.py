"""The paper is a target of the one workflow, and its jobs all resolve."""

import re

import pytest
import yaml
from test_workflow_dryrun import ROOT, dry_run

pytest.importorskip("snakemake")

PATH = re.compile(r"(?<![\w.:/])(/[\w.+-]+(?:/[\w.+@=-]+)+)")


def _dry_run(tmp_path, target):
    """A dry run of `target` printing each job's shell command."""
    return dry_run(tmp_path, target, quiet=False, extra=["-p"])


def _job_lines(out):
    """The dry run's input, output, log and shell lines."""
    return [
        line
        for line in out.splitlines()
        if re.match(r"^\s+(input|output|log):", line)
        or line.startswith("Shell command:")
    ]


@pytest.mark.parametrize("target", ["paper", "development"])
def test_the_paper_targets_resolve_in_the_one_workflow(tmp_path, target):
    out = _dry_run(tmp_path, target)
    assert out.returncode == 0, out.stderr + out.stdout
    for rule in (
        target,
        "publish_paper",
        "summary",
        "evidence",
        "run_progress",
        "horizon_table",
        "progress_finetuned",
    ):
        assert f"rule {rule}:" in out.stdout
    lines = _job_lines(out.stdout)
    assert lines
    for line in lines:
        # Every path is in the checkout or under the machine's ROOT.
        assert "../" not in line, line
        for path in PATH.findall(line):
            allowed = (str(ROOT), str(tmp_path), "/dev/null")
            assert path.startswith(allowed), (path, line)


# The rules that run a forecasting model or a backtest.
FORECASTS = (
    "ebola_backtest",
    "ebola_backtest_draws",
    "ebola_ablation",
    "ebola_ablation_development",
    "germany_ablation",
    "germany_development",
    "germany_heldout",
    "pairing_ebola",
    "synthetic_ablation",
    "synthetic_forecasts_development",
    "synthetic_forecasts_paper",
)


@pytest.mark.parametrize("stored", [False, True])
def test_the_pages_build_runs_no_model(tmp_path, stored):
    # Pages renders from stored outputs, with or without the Ebola set.
    config = yaml.safe_load((ROOT / "paper/workflow/pages.yaml").read_text())
    if stored:
        path = tmp_path / "ebola-forecasts.csv.gz"
        path.write_text("")
        config["stored"] = {"ebola_forecasts": str(path)}
    # The Site build makes these before the paper runs.
    germany = tmp_path / "germany"
    (germany / "results").mkdir(parents=True)
    (germany / "COVID-19_hospitalizations.csv").write_text("")
    (germany / "results" / "paper-forecasts.csv.gz").write_text("")
    config["germany"] = {
        "data": str(germany),
        "results": str(germany / "results"),
    }
    out = dry_run(tmp_path, "development", config=config, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    assert "rule publish_paper:" in out.stdout
    for rule in FORECASTS:
        assert f"rule {rule}:" not in out.stdout, rule
    assert ("rule coupling_ebola:" in out.stdout) == stored


@pytest.mark.parametrize("target", ["paper", "development"])
def test_the_paper_s_realism_reads_the_grid_s_rounds(tmp_path, target):
    out = _dry_run(tmp_path, target)
    assert out.returncode == 0, out.stderr + out.stdout
    for rule in ("sim_realism", "round_summaries", "germany_dev_stats"):
        assert f"rule {rule}:" in out.stdout
    # Its settings files are inputs: a missing one is planned, never
    # a failed glob at run time.
    block = out.stdout.split("rule sim_realism:", 1)[1]
    inputs = re.search(r"^\s+input: (.*)$", block, re.M)[1]
    assert re.search(r"/rounds/r70/sims/settings-\d+\.csv", inputs)


def test_the_paper_s_disease_table_is_a_workflow_output(tmp_path):
    out = _dry_run(tmp_path, "development")
    assert out.returncode == 0, out.stderr + out.stdout
    assert "rule sim_diseases:" in out.stdout
    assert "--sim-diseases" in out.stdout


def test_the_copula_scores_are_the_ebola_hub_s_in_a_paper_run(tmp_path):
    out = _dry_run(tmp_path, "paper")
    assert out.returncode == 0, out.stderr + out.stdout
    assert "rule pairing_ebola:" in out.stdout
    assert "rule coupling_ebola:" in out.stdout
    assert "rule renewal_variants:" in out.stdout
    assert "--renewal-variants" in out.stdout
    # The variants are scored on the rounds as submitted, by the ledger
    # the round reader keeps.
    ledger = r"--ledger \S+/evidence/submissions\.csv"
    assert re.search(rf"renewal-variants --scores \S+ {ledger}", out.stdout)
    assert "--si-copula" in out.stdout
    assert "--coupling" in out.stdout
    assert "--copula-rho" in out.stdout
    # Only randomwalknowcast is submitted, so only it is compared.
    assert "pairing-sensitivity" in out.stdout
    assert "--models randomwalknowcast " in out.stdout


def test_a_development_run_s_ebola_analyses_stop_at_the_prospective_rounds(
    tmp_path,
):
    # The Ebola analyses' development copies keep the rounds before the
    # first prospective one, which stay the paper run's; the German and
    # synthetic pairing analyses are not the paper's, and the renewal
    # variants, scored as issued, are a paper run's only.
    out = _dry_run(tmp_path, "development")
    assert out.returncode == 0, out.stderr + out.stdout
    for rule in ("pairing_ebola", "coupling_ebola"):
        assert f"rule {rule}:" in out.stdout
    for rule in ("pairing_germany", "pairing_synthetic", "renewal_variants"):
        assert f"rule {rule}:" not in out.stdout
    assert "--renewal-variants" not in out.stdout
    (day,) = set(re.findall(r"--ebola-before (\S+)", out.stdout))
    for step in ("pairing", "coupling"):
        assert re.search(rf"paperpipe {step} [^\n]*--before {day}", out.stdout)
    assert re.search(
        rf"paperpipe evidence [^\n]*--ebola-before {day}", out.stdout
    )
    assert "--si-copula" in out.stdout
    assert "--copula-rho" in out.stdout
