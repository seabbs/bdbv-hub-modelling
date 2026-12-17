"""A run of a smaller Chronos-3 size is compared with zero-shot at its size.

Each zero-shot comparison a run gets (the validation simulations, the
German reference unit, the Ebola and BDBV check references) forecasts at
the run's size, under a key or label that names the size when it is not
base; base's keys and folders are as they were.
"""

import hashlib
import itertools
import json
import re

import yaml
from test_workflow_dryrun import (
    CONFIG,
    FT,
    _hub,
    _jobs_of,
    _scores,
    _validation_checkpoints,
    dry_run,
)

TWO = {
    **FT,
    "runs": {"finetuned": {}, "tiny-finetuned": {"size": "tiny"}},
    "train_runs": ["finetuned", "tiny-finetuned"],
    "score": {"validation": {"shards": 2}},
}
"""The base run and a tiny run, trained and scored together."""


def _both(tmp_path, *targets, config=TWO):
    """Return a dry run of `targets` with both runs' checkpoints there."""
    for run in ("finetuned", "tiny-finetuned"):
        _validation_checkpoints(tmp_path, run)
    out = dry_run(tmp_path, *targets, config=config, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    return out


def _by_run(out, rule, pattern):
    """Each run's match of `pattern` in its job of `rule`."""
    got = {}
    for job in _jobs_of(out, rule):
        run = re.search(r"--run-name (\S+)", job["shell"])
        got[run[1] if run else job["wildcards"]] = re.search(
            pattern, job["shell"]
        )[1]
    return got


def test_each_size_has_its_own_validation_zero_shot(tmp_path):
    out = _both(
        tmp_path,
        *(_scores(tmp_path, r) for r in ("finetuned", "tiny-finetuned")),
    )
    base = _by_run(out, "validation_scores", r"--base (\S+)")
    assert base["finetuned"] != base["tiny-finetuned"]
    assert len(_jobs_of(out, "validation_synthetic_base")) == 2
    shells = [
        j["shell"] for j in _jobs_of(out, "validation_synthetic_base_shard")
    ]
    tiny = [s for s in shells if "CHRONOS_SIZE=tiny" in s]
    assert len(tiny) == 2
    assert all("CHRONOS_SIZE=base" in s for s in shells if s not in tiny)
    walks = [
        j["shell"]
        for j in _jobs_of(out, "validation_synthetic_reference_shard")
    ]
    assert sum("CHRONOS_SIZE=tiny" in s for s in walks) == 2
    refs = _by_run(out, "validation_scores", r"--reference (\S+)")
    assert refs["finetuned"] != refs["tiny-finetuned"]


def test_a_smaller_size_s_zero_shot_key_names_its_size(tmp_path):
    out = _both(tmp_path, _scores(tmp_path, "tiny-finetuned"))
    (scores,) = _jobs_of(out, "validation_scores")
    seeds = [
        int(x)
        for x in re.search(r"--seeds ([\d ]+) --", scores["shell"])[1].split()
    ]
    validation = yaml.safe_load(CONFIG.read_text())["score"]["validation"]
    what = {
        "seeds": seeds,
        "outbreaks": validation["outbreaks"],
        "samples": validation["samples"],
        "model": "foundation_zeroshot",
        "size": "tiny",
    }
    key = hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()
    base = re.search(r"--base (\S+)", scores["shell"])[1]
    assert base.endswith(
        f"/validation-synthetic/zero-shot-{key[:12]}/zero-shot.csv.gz"
    )


def test_each_size_has_its_own_german_reference(tmp_path):
    out = _both(tmp_path, "finetune")
    labels = {
        re.search(r"label=(\S+?)(?:,|$)", j["wildcards"])[1]
        for j in _jobs_of(out, "score_germany")
    }
    assert labels == {"reference", "reference-tiny"}
    reports = {
        re.search(r"/runs/([^/]+)/", j["shell"])[1]: j["shell"]
        for j in _jobs_of(out, "german_report")
    }
    assert re.search(
        r"--from reference=\S+/reference-tiny\b", reports["tiny-finetuned"]
    )
    assert re.search(
        r"--from reference=\S+/reference(\s|$)", reports["finetuned"]
    )


def test_a_run_s_tables_read_its_size_s_reference(tmp_path):
    tables = [
        str(tmp_path / "runs" / r / "reports" / "checkpoint-scores.csv")
        for r in ("finetuned", "tiny-finetuned")
    ]
    out = _both(tmp_path, *tables)
    refs = {
        re.search(r"checkpoint run \S+ \S+ (\S+) (\S+) ", j["shell"])[
            2
        ]: re.search(r"checkpoint run \S+ \S+ (\S+) ", j["shell"])[1]
        for j in _jobs_of(out, "run_table")
    }
    assert refs["tiny-finetuned"].endswith("/reference-tiny")
    assert refs["finetuned"].endswith("/reference")
    # Tiny's randomwalknowcast rows are base's reference unit's.
    labels = {
        re.search(r"label=(\S+?)(?:,|$)", j["wildcards"])[1]
        for j in _jobs_of(out, "score_germany")
    }
    assert labels == {"reference", "reference-tiny"}


def test_each_size_has_its_own_ebola_references(tmp_path):
    _hub(tmp_path)
    out = _both(tmp_path, "finetune")
    shells = [j["shell"] for j in _jobs_of(out, "ft_check_forecast_shard")]
    tiny = [s for s in shells if re.search(r"foundation_zeroshot\S*-tiny@", s)]
    assert tiny
    assert all("CHRONOS_SIZE=tiny" in s for s in tiny)
    assert all("--model foundation_zeroshot" in s for s in tiny)
    assert not any(re.search(r"randomwalknowcast-tiny@", s) for s in shells)
    assert "ebola-hub/reference-tiny.done" in out.stdout
    assert "ebola-skill/reference-tiny.csv" in out.stdout
    skills = [j["shell"] for j in _jobs_of(out, "ebola_run_skill")]
    for s in skills:
        tiny_run = "/runs/tiny-finetuned/" in s
        assert bool(re.search(r"foundation_zeroshot-tiny@", s)) == tiny_run


def test_the_runs_train_in_speed_order_then_the_other_fine_tunes():
    config = yaml.safe_load(CONFIG.read_text())
    assert config["train_runs"] == [
        "tiny-finetuned",
        "mini-finetuned",
        "finetuned",
        "nobiases",
        "realdata",
    ]


def test_mini_has_its_own_size_references(tmp_path):
    three = {
        **TWO,
        "runs": {**TWO["runs"], "mini-finetuned": {"size": "mini"}},
        "train_runs": ["tiny-finetuned", "mini-finetuned", "finetuned"],
    }
    for run in ("finetuned", "tiny-finetuned", "mini-finetuned"):
        _validation_checkpoints(tmp_path, run)
    out = dry_run(tmp_path, "finetune", config=three, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    labels = {
        re.search(r"label=(\S+?)(?:,|$)", j["wildcards"])[1]
        for j in _jobs_of(out, "score_germany")
    }
    assert labels == {"reference", "reference-tiny", "reference-mini"}
    assert "ebola-hub/reference-mini.done" in out.stdout


def test_a_smaller_size_s_bdbv_check_page_is_against_its_size(tmp_path):
    _hub(tmp_path)
    for run, tag in (("finetuned", "aaaaaa"), ("tiny-finetuned", "bbbbbb")):
        # An interim checkpoint, released, its settings naming its hash.
        seg = tmp_path / "runs" / run / "train" / "interim" / "s100"
        seg.mkdir(parents=True)
        (seg / "settings.json").write_text(json.dumps({"hash": tag}))
        (seg / "published.json").write_text(json.dumps({"hash": tag}))
    out = dry_run(tmp_path, "finetune", config=TWO, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    pages = {
        re.search(r"--checkpoint (\S+)", j["shell"])[1]: j["shell"]
        for j in _jobs_of(out, "ft_check_page")
    }
    assert re.search(r"foundation_zeroshot-tiny@", pages["slots-bbbbbb"])
    assert not re.search(r"-tiny@", pages["slots-aaaaaa"])


def test_the_runs_train_in_order_each_after_the_one_before(tmp_path):
    # With one trainer GPU: tiny, then mini, then base, then nobiases,
    # each run's trainer of lower priority and waiting on the last
    # checkpoint of the run before it.
    order = ["tiny-finetuned", "mini-finetuned", "finetuned", "nobiases"]
    config = {
        **FT,
        "runs": {
            "tiny-finetuned": {"size": "tiny"},
            "mini-finetuned": {"size": "mini"},
            "finetuned": {},
            "nobiases": {"series_bias": False},
        },
        "train_runs": order,
    }
    out = dry_run(tmp_path, "finetune", config=config, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    first = {}
    for job in _jobs_of(out, "train_segment"):
        run = re.search(r"run=([^,\s]+)", job["wildcards"])[1]
        if "n=250" in job["wildcards"]:
            first[run] = job
    ranks = [first[r]["priority"] for r in order]
    assert ranks == sorted(ranks, reverse=True)
    for before, run in itertools.pairwise(order):
        last = f"runs/{before}/train/n500/settings.json"
        assert last in first[run]["shell"], run
