"""Every dataset scores the same reference models.

The German development half (germany.toml), the Ebola hub rounds and the
BDBV check (workflow/config.yaml) and the validation simulations (the
workflow's jobs) each take a list of them.
"""

import re

import pytest
import yaml
from flowlib import runs
from test_workflow_dryrun import (
    CONFIG,
    FT,
    ROOT,
    _jobs_of,
    _scores,
    _validation_checkpoints,
    dry_run,
)

from nowcasteval import labels
from nowcastgermany.evaluation import load_germany_config

LEFT_OUT = {
    # It would be one more GPU forecast of the validation simulations at
    # each Chronos-3 size. The paper scores it on the test simulations.
    "simulations": {"foundation_zeroshot_complete"},
}
"""The reference models a dataset leaves out on purpose, with why."""

SYNTHETIC_REFERENCE_RULES = (
    "validation_synthetic_base_shard",
    "validation_synthetic_reference_shard",
    "validation_synthetic_baseline_shard",
)


def _germany():
    config = load_germany_config(
        ROOT / "packages/nowcastgermany/config/germany.toml"
    )
    return set(config.models) - set(labels.FINETUNED)


def _simulations(tmp_path):
    _validation_checkpoints(tmp_path, "finetuned")
    target = _scores(tmp_path, "finetuned")
    out = dry_run(tmp_path, target, config=FT, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    return {
        re.search(r"--models (\S+)", job["shell"])[1]
        for rule in SYNTHETIC_REFERENCE_RULES
        for job in _jobs_of(out, rule)
    }


@pytest.mark.parametrize("dataset", ["simulations", "ebola_dev", "ft_check"])
def test_every_dataset_scores_germany_s_reference_models(tmp_path, dataset):
    if dataset == "simulations":
        models = _simulations(tmp_path)
    else:
        config = yaml.safe_load(CONFIG.read_text())
        models = set(config[dataset]["models"])
    assert models == _germany() - LEFT_OUT.get(dataset, set())


def test_every_dataset_is_scaled_to_the_same_model():
    config = yaml.safe_load(CONFIG.read_text())
    germany = load_germany_config(
        ROOT / "packages/nowcastgermany/config/germany.toml"
    )
    assert {
        runs.BASELINE_MODEL,
        germany.baseline,
        config["ebola_dev"]["reference"],
        config["ft_check"]["reference"],
    } == {runs.BASELINE_MODEL}
