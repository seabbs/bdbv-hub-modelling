"""`task workflow:status`'s steps, jobs and table of the scores in."""

import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import hpc
from flowlib import evaluations, scorestatus, scoring

LOG = """\
Job stats:
job            count
-----------  -------
score_run          3
total              3

rule score_run:
    jobid: 1
rule score_run:
    jobid: 2
Finished jobid: 1 (Rule: score_run)
1 of 3 steps (33%) done
Shell command: CHRONOS_SIZE=mini run /r/baselinenowcast-zero-shot-aaaaaaaaaaaa/s
Shell command: CHRONOS_SIZE=mini run /r/zero-shot-0123456789ab/shards/0.csv.gz
"""


def _touch(path: Path, text: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _root(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "mini-finetuned"
    for ck in ("n100", "n400", "n1600"):
        _touch(run / "train" / ck / "settings.json", "{}")
    _touch(run / "scores" / "germany-days" / "n400.done")
    _touch(run / "scores" / "germany-days" / "n1600.done")
    _touch(run / "scores" / "ebola-hub" / "n400.done")
    _touch(run / "train" / "n400" / "held-out.json")
    _touch(run / "train" / "evals" / "step-0000000.json")
    _touch(tmp_path / "runs" / "tiny-finetuned" / "seeds.txt")
    _touch(tmp_path / "scores" / "germany-days" / "reference-mini.done")
    _touch(
        tmp_path
        / "validation-synthetic/zero-shot-0123456789ab/zero-shot.csv.gz"
    )
    return tmp_path


def test_the_scores_in_are_listed_by_model_and_data(tmp_path):
    root = _root(tmp_path)
    _touch(root / "logs" / "controller-7.log", LOG)
    lines = scorestatus.summary(root).splitlines()
    assert (
        lines[0] == "Steps: 1 of 3 done (33%), 1 running, 1 waiting, 0 failed"
    )
    rows = {line.split("  ")[0]: line.split() for line in lines[1:]}
    assert rows["Scores in"][2:] == ["loss", "simulations", "Germany", "Ebola"]
    assert rows["zero-shot mini"][2:] == ["yes", "yes", "yes", "no"]
    # The log does not name tiny's simulations' folder yet.
    assert rows["zero-shot tiny"][2:] == ["no", "?", "no", "no"]
    # In order of simulations, not of name.
    assert rows["mini-finetuned"][1:] == [
        "n400", "none", "n400", "n1600", "n400",
    ]  # fmt: skip
    # A run with no checkpoint has nothing to score.
    assert "tiny-finetuned" not in rows


def test_a_loss_is_in_once_its_shards_are_done(tmp_path):
    train = _root(tmp_path) / "runs" / "mini-finetuned" / "train"
    for k in (0, 1):
        _touch(train / "evals" / "step-0000000-shards" / f"{k}.pkl")
        _touch(train / "n100" / "held-out-shards" / f"{k}.pkl")
    _touch(train / "n1600" / "held-out-shards" / "0.pkl")
    [row] = scorestatus.fine_tuned(tmp_path)
    assert row[:2] == ["mini-finetuned", "n100 n400"]


def test_a_root_with_nothing_says_nothing(tmp_path):
    assert scorestatus.summary(tmp_path) == ""


def test_the_files_looked_for_are_the_ones_the_rules_write():
    rules = Path(__file__).parents[1] / "rules"
    evaluate = (rules / "evaluate.smk").read_text()
    assert '/n{{n}}/validation-synthetic.csv.gz"' in evaluate
    assert '/zero-shot.csv.gz"' in evaluate
    assert '/evals/step-0000000.json"' in evaluate
    assert f"train/{{ck}}/{evaluations.SIDECAR}" in scorestatus.CHECKPOINT
    assert (
        f"scores/{scoring.GERMANY_UNIT}/{{ck}}.done" in scorestatus.CHECKPOINT
    )
    config = yaml.safe_load((rules.parent / "config.yaml").read_text())
    ebola = config["ebola_dev"]["unit"]
    assert f"scores/{ebola}/{{ck}}.done" in scorestatus.CHECKPOINT


def test_jobs_are_named_by_what_they_do():
    listed = "\n".join(
        [
            "rule_gpu-zero-shot-tiny_evaluate_base_shard_score_shard RUNNING",
            "rule_train_run_wildcards_tiny-finetuned_1 RUNNING",
            "rule_score_germany_cpu_shard_wildcards_reference-mini_2 RUNNING",
            "rule_score_germany_cpu_shard_wildcards_reference-mini_13 RUNNING",
        ]
    )
    got = subprocess.run(
        ["bash", "-c", f"printf '%s\\n' '{listed}' | {hpc.JOB_SED}"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()  # fmt: skip
    assert got == [
        "gpu-zero-shot-tiny RUNNING",
        "train_run tiny-finetuned RUNNING",
        *["score_germany_cpu_shard reference-mini RUNNING"] * 2,
    ]
    assert hpc.JOB_SED in hpc.status_command()
