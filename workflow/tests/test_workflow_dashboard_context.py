"""A dashboard is configured from workflow config, the machine and the CLI."""

import pytest

pytest.importorskip("matplotlib")

from flowlib.dashboard import context

CONFIG = {
    "finetune": {
        "outbreaks": 8400,
        "learning_rate": 1e-5,
        "prefixes": [250, 500, 8400],
    },
    "runs": {"finetuned": {}, "nobiases": {}},
    "dashboard": {
        "references": [
            {
                "key": "rw",
                "label": "randomwalknowcast",
                "colour": "#666",
                "model": "^randomwalknowcast$",
            }
        ],
        "rule": "R",
        "mail_filter": "slots|ckpt",
        "datasets": [
            {
                "key": "germany",
                "label": "Germany",
                "truth": "t",
                "groups": [{"name": "national", "match": "^DE$"}],
            }
        ],
    },
}


def _workflow(tmp_path):
    """The config, and this machine's settings."""
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    return CONFIG, local


def test_runs_come_from_the_workflow_runs(tmp_path):
    cfg, local = _workflow(tmp_path)
    ctx = context.build(cfg, local)
    assert [r.key for r in ctx.runs] == ["finetuned", "nobiases"]
    assert ctx.runs[0].folder == tmp_path / "runs" / "finetuned"
    assert next(r for r in ctx.runs if r.live).key == "finetuned"


def test_a_run_is_picked_by_name(tmp_path):
    cfg, local = _workflow(tmp_path)
    ctx = context.build(cfg, local, runs=["nobiases"])
    assert [r.key for r in ctx.runs] == ["nobiases"]
    assert ctx.runs[0].live


def test_a_run_may_show_another_beside_it_for_comparison(tmp_path):
    # An SI run's dashboard needs nothing of the main run; named after
    # it, the main run is shown beside it, the SI run still live.
    cfg, local = _workflow(tmp_path)
    ctx = context.build(cfg, local, runs=["nobiases", "finetuned"])
    assert [r.key for r in ctx.runs] == ["nobiases", "finetuned"]
    assert [r.live for r in ctx.runs] == [True, False]


def test_an_unknown_run_name_is_an_error(tmp_path):
    cfg, local = _workflow(tmp_path)
    with pytest.raises(SystemExit, match="finetuned, nobiases"):
        context.build(cfg, local, runs=["other"])


def test_no_local_file_changes_the_dashboard(tmp_path):
    cfg, local = _workflow(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "dashboard.local.yaml").write_text(
        "rule: other\nruns: [{key: x, source: x-ft-}]\n"
    )
    path = tmp_path / "config" / "dashboard.local.yaml"
    ctx = context.build(cfg, {**local, "DASHBOARD_CONFIG": str(path)})
    assert ctx.rule == "R"
    assert [r.key for r in ctx.runs] == ["finetuned", "nobiases"]


def test_the_machine_gives_the_scores_and_mailbox(tmp_path):
    local = {
        "ROOT": str(tmp_path),
        "SCORE_CACHE": str(tmp_path / "s"),
        "MAILBOX": str(tmp_path / "m"),
    }
    ctx = context.build(CONFIG, local)
    assert [r.key for r in ctx.references] == ["rw"]
    assert ctx.rule == "R"
    assert ctx.outbreaks == 8400
    assert ctx.prefixes == (250, 500, 8400)
    assert (
        ctx.source.scores == tmp_path / "s" / "tables" / "checkpoint-scores.csv"
    )
    assert ctx.source.dataset("germany") == tmp_path / "s" / "germany"
    assert ctx.mailbox == tmp_path / "m"


def test_the_partial_scores_take_the_workflows_shard_counts(tmp_path):
    cfg, local = _workflow(tmp_path)
    cfg = {
        **cfg,
        "score": {"germany_shards": 8, "eval_shards": 8},
        "ebola_dev": {"shards": 6},
    }
    ctx = context.build(cfg, {**local, "EVAL_SHARDS": "4"})
    assert ctx.shards == {"germany-days": 8, "loss": 4, "ebola-hub": 6}


def test_no_runs_at_all_is_an_error(tmp_path):
    cfg = {**CONFIG, "runs": {}}
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    with pytest.raises(SystemExit, match="no runs"):
        context.build(cfg, local)


def test_a_reference_can_take_its_paper_colour(tmp_path):
    from flowlib.dashboard import paperstyle

    cfg = {
        **CONFIG,
        "dashboard": {
            **CONFIG["dashboard"],
            "references": [
                {
                    "key": "rw",
                    "label": "randomwalknowcast",
                    "model": "^randomwalknowcast$",
                    "paper_model": "randomwalknowcast",
                }
            ],
        },
    }
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    ctx = context.build(cfg, local)
    assert ctx.references[0].colour == paperstyle.model_colour(
        "randomwalknowcast"
    )


def test_runs_and_references_take_the_shared_display_names(tmp_path):
    from pathlib import Path

    import yaml
    from flowlib.dashboard import paperstyle

    cfg = {
        **CONFIG,
        "dashboard": {
            **CONFIG["dashboard"],
            "references": [
                {
                    "key": "rw",
                    "model": "^r$",
                    "paper_model": "randomwalknowcast",
                }
            ],
        },
    }
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    ctx = context.build(cfg, local)
    assert ctx.references[0].label == "Random walk nowcast"
    # A run with no label of its own is the fine-tuned model.
    assert ctx.runs[0].label == "Synthetic reporting (reporting triangle)"
    assert ctx.runs[0].colour == paperstyle.model_colour(context.RUN_MODEL)
    # The workflow's references are named and coloured from the paper.
    shipped = yaml.safe_load(
        (Path(__file__).parents[2] / "workflow" / "config.yaml").read_text()
    )["dashboard"]["references"]
    assert all("paper_model" in r and "label" not in r for r in shipped)
    names = {paperstyle.model_label(r["paper_model"]) for r in shipped}
    assert names == {
        "Zero-shot (reporting triangle)",
        "Zero-shot (complete data)",
        "Zero-shot (baselinenowcast)",
        "Random walk nowcast",
    }


def test_runs_take_the_shared_name_and_colour_whatever_their_label(tmp_path):
    # The live run is plain "Synthetic reporting (reporting triangle)", earlier
    # runs "Synthetic reporting (reporting triangle) - <grid> grid" (else their
    # key), never a configured label such as "grid r6 (live)".
    import json

    from flowlib.dashboard import paperstyle, runs

    blue = paperstyle.model_colour(context.RUN_MODEL)
    one = context.named_runs(
        [runs.make_run("r6", "/x", label="grid r6 (live)", colour="#db2777")]
    )
    assert (one[0].label, one[0].colour) == (
        "Synthetic reporting (reporting triangle)",
        blue,
    )
    old = tmp_path / "old"
    (old / "train" / "n250").mkdir(parents=True)
    (old / "train" / "n250" / "settings.json").write_text(
        json.dumps({"grid": "r5", "n_outbreaks": 250})
    )
    several = context.named_runs(
        [
            runs.make_run("a", str(old), label="grid r5"),
            runs.make_run("slots", None),
            runs.make_run("r6", "/y", label="grid r6 (live)", live=True),
        ]
    )
    assert [r.label for r in several] == [
        "Synthetic reporting (reporting triangle) - r5 grid",
        "Synthetic reporting (reporting triangle) - slots",
        "Synthetic reporting (reporting triangle)",
    ]
    # The live run is drawn in the model's colour, the others in its
    # shades, so every run reads as the fine-tuned model.
    assert several[2].colour == blue
    assert {several[0].colour, several[1].colour} <= set(context.RUN_SHADES)
    assert several[0].colour != several[1].colour


def test_references_take_their_line_style_from_the_shared_map():
    # Zero-shot dotted, complete data dashed, as in the paper.
    from flowlib.dashboard import paperstyle

    assert paperstyle.model_dash("foundation_zeroshot") == "dotted"
    assert paperstyle.model_dash("foundation_zeroshot_complete") == "dashed"
    assert paperstyle.model_dash("foundation") == "solid"


def test_the_machine_may_point_the_dashboard_at_another_root(tmp_path):
    # Standalone, from any checkout: DASHBOARD_ROOT names whose runs to show.
    cfg, local = _workflow(tmp_path)
    other = tmp_path / "elsewhere"
    ctx = context.build(cfg, {**local, "DASHBOARD_ROOT": str(other)})
    assert ctx.runs[0].folder == other / "runs" / "finetuned"


RUN_NAMES = {
    "nobiases": {"variant": "no attention biases"},
    "tiny": {"variant": "tiny"},
    "mini": {"variant": "mini"},
    "realdata": {"paper_model": "foundation_real"},
}


def _trained(root, *names):
    """Give each run a train/ folder, the last named the newest."""
    import os

    for i, name in enumerate(names):
        status = root / "runs" / name / "train" / "stream-status.json"
        status.parent.mkdir(parents=True)
        status.write_text("{}")
        os.utime(status, (1000 + i, 1000 + i))


def test_the_configured_live_run_is_the_model_whatever_trained_last(
    tmp_path,
):
    # The SI's no-attention-bias run training after the fine-tuned
    # model's run finished is
    # still the variant: the paper's live run (`live_run`) is the model.
    cfg = {
        **CONFIG,
        "live_run": "finetuned",
        "dashboard": {**CONFIG["dashboard"], "run_names": RUN_NAMES},
    }
    _trained(tmp_path, "finetuned", "nobiases")
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    ctx = context.build(cfg, local)
    # Newest first; the status follows the run training now.
    assert [r.key for r in ctx.runs] == ["nobiases", "finetuned"]
    assert ctx.runs[0].live
    assert [r.label for r in ctx.runs] == [
        "Synthetic reporting (reporting triangle), no attention biases",
        "Synthetic reporting (reporting triangle)",
    ]
    from flowlib.dashboard import paperstyle

    assert ctx.runs[1].colour == paperstyle.model_colour(context.RUN_MODEL)
    assert ctx.runs[0].colour in context.RUN_SHADES


def test_comparison_runs_are_named_from_the_dashboard_config():
    from flowlib.dashboard import runs

    got = context.named_runs(
        [
            runs.make_run(k, None, live=k == "tiny")
            for k in (
                "tiny",
                "mini",
                "realdata",
                "nobiases",
                "finetuned",
            )
        ],
        main="finetuned",
        names=RUN_NAMES,
    )
    assert {r.key: r.label for r in got} == {
        "finetuned": "Synthetic reporting (reporting triangle)",
        "nobiases": (
            "Synthetic reporting (reporting triangle), no attention biases"
        ),
        "realdata": "Real data (reporting triangle)",
        "tiny": "Synthetic reporting (reporting triangle), tiny",
        "mini": "Synthetic reporting (reporting triangle), mini",
    }


def test_a_run_shown_alone_keeps_its_variant_name():
    from flowlib.dashboard import runs

    got = context.named_runs(
        [runs.make_run("nobiases", None, live=True)],
        main="finetuned",
        names=RUN_NAMES,
    )
    assert got[0].label == (
        "Synthetic reporting (reporting triangle), no attention biases"
    )


def test_the_workflow_config_names_every_run():
    # Every workflow run but the paper's live run has a name of its own.
    from pathlib import Path

    import yaml

    root = Path(__file__).parents[2]
    wf = yaml.safe_load((root / "workflow" / "config.yaml").read_text())
    paper = yaml.safe_load(
        (root / "paper" / "workflow" / "config.yaml").read_text()
    )
    named = set(wf["dashboard"]["run_names"])
    assert named == set(wf["runs"]) - {paper["live_run"]}


def test_the_dashboard_script_reads_the_paper_s_live_run():
    import sys
    from pathlib import Path

    root = Path(__file__).parents[2]
    sys.path.insert(0, str(root / "workflow" / "scripts"))
    import dashboard

    config = dashboard.read_config(dashboard.CONFIG)
    assert config["live_run"] == "finetuned"
    assert "dashboard" in config
