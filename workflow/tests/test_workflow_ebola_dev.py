"""The fine-tuning workflow scores and shows every Ebola hub round.

The paper's prospective rounds (`ebola.prospective_from`) are labelled
there, never held out here.
"""

import copy
import json
import re
from pathlib import Path

import pytest
import yaml
from flowlib.dashboard import context, overview, page

ROOT = Path(__file__).parents[2]
CONFIG = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
PAPER = yaml.safe_load(
    (ROOT / "paper" / "workflow" / "config.yaml").read_text()
)


def _both():
    return copy.deepcopy({**CONFIG, **PAPER})


def _blocks(tmp_path, config, name):
    from test_workflow_dryrun import score_jobs

    blocks = score_jobs(tmp_path, config, target="finetune")
    return [b for b in blocks if b.startswith(f"rule {name}:")]


def _ft():
    pytest.importorskip("snakemake")
    from test_workflow_dryrun import FT

    return copy.deepcopy(FT)


def test_finetune_scores_the_ebola_development_rounds(tmp_path):
    from test_workflow_dryrun import _checkpoint, dry

    config = _ft()
    _checkpoint(tmp_path, 250)
    jobs = dry(tmp_path, "finetune", config=config)
    # The walk and each zero-shot, forecast once for every run.
    assert jobs["ft_check_forecast"] == 4
    assert jobs["ebola_reference"] == 1
    assert jobs["ebola_reference_skill"] == 1
    # Each checkpoint in reach, n250 saved and n500 to train.
    assert jobs["ebola_run_forecast"] == 2
    assert jobs["ebola_run_unit"] == 2
    assert jobs["ebola_run_skill"] == 2


def test_the_reference_is_the_walk_and_every_zero_shot(tmp_path):
    config = _ft()
    (unit,) = _blocks(tmp_path, config, "ebola_reference")
    cache = tmp_path / "scores"
    assert f"--out {cache}/ebola-hub/reference " in unit
    for model in (
        "randomwalknowcast",
        "foundation_zeroshot",
        "foundation_zeroshot_complete",
        "foundation_zeroshot_baselinenowcast",
    ):
        assert f"/hub/ft-check/forecasts/{model}@" in unit
    assert "--before" not in unit


def test_a_checkpoint_forecasts_from_its_own_segment(tmp_path):
    from test_workflow_dryrun import _checkpoint

    config = _ft()
    _checkpoint(tmp_path, 250)
    blocks = _blocks(tmp_path, config, "ebola_run_forecast")
    (fc,) = [b for b in blocks if "n250" in b]
    run = tmp_path / "runs" / "finetuned"
    assert f"--model foundation --checkpoint {run}/train/n250 " in fc
    assert f"--out {run}/scores/ebola-forecasts/n250 " in fc
    # Beside the trainer on the CPU, as the German units.
    assert "DEVICE=cpu" in fc
    (unit,) = [
        b for b in _blocks(tmp_path, config, "ebola_run_unit") if "n250" in b
    ]
    assert f"--out {run}/scores/ebola-hub/n250 " in unit
    (skill,) = [
        b for b in _blocks(tmp_path, config, "ebola_run_skill") if "n250" in b
    ]
    assert f"{run}/scores/ebola-skill/n250.csv" in skill
    assert f"--label n250={run}/scores/ebola-forecasts/n250 " in skill


def test_a_checkpoint_s_skill_reads_the_references_scores(tmp_path):
    # The references are scored once, by their skill table; a
    # checkpoint's skill scores only its own forecasts.
    from test_workflow_dryrun import _checkpoint

    config = _ft()
    _checkpoint(tmp_path, 250)
    cache = tmp_path / "scores"
    (ref,) = _blocks(tmp_path, config, "ebola_reference_skill")
    assert f"--save-scores {cache}/ebola-scores/reference.csv.gz " in ref
    (skill,) = [
        b for b in _blocks(tmp_path, config, "ebola_run_skill") if "n250" in b
    ]
    assert f"--scores {cache}/ebola-scores/reference.csv.gz " in skill
    assert "/hub/ft-check/forecasts/" not in skill


def test_a_complete_layout_checkpoint_runs_the_complete_model(tmp_path):
    from test_workflow_dryrun import _checkpoint

    config = _ft()
    _checkpoint(tmp_path, 250)
    settings = tmp_path / "runs" / "finetuned" / "train" / "n250"
    (settings / "settings.json").write_text(json.dumps({"layout": "complete"}))
    blocks = _blocks(tmp_path, config, "ebola_run_forecast")
    (fc,) = [b for b in blocks if "n250" in b]
    assert "--model foundation_complete " in fc


def test_every_round_is_forecast_and_scored(tmp_path):
    # The prospective rounds are not held out of model development.
    from test_workflow_dryrun import _checkpoint

    config = {**_ft(), **PAPER}
    _checkpoint(tmp_path, 250)
    for rule in (
        "ebola_reference",
        "ebola_reference_skill",
        "ebola_run_forecast",
        "ebola_run_unit",
        "ebola_run_skill",
    ):
        blocks = _blocks(tmp_path, config, rule)
        assert blocks, rule
        for b in blocks:
            assert "--before" not in b, rule


def test_the_dashboard_shows_ebola_beside_germany(tmp_path):
    ctx = context.build(
        _both(), {"ROOT": str(tmp_path), "SCORE_CACHE": str(tmp_path)}
    )
    keys = [d["key"] for d in ctx.datasets]
    assert keys[:2] == ["germany", "ebola"]
    ebola = ctx.datasets[1]
    assert ebola["unit"] == "ebola-hub"
    assert [g["name"] for g in ebola["groups"]] == ["national", "provinces"]
    assert "ebola" not in ctx.hidden_studies
    assert "ebola" in ctx.view["studies"]
    # No mailbox line is hidden for naming Ebola.
    assert not ctx.mail_hide
    # Every round is shown, the prospective ones included.
    assert "ebola" not in ctx.held_out_from
    assert ctx.held_out_from["germany"] == "2022-02-10"


def _skill(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = "level,model,rel_crps,rel_log_crps,crps,log_crps,n\n"
    path.write_text(head + "".join(",".join(map(str, r)) + "\n" for r in rows))


def test_the_tables_show_each_checkpoint_s_ebola_skill(tmp_path):
    from dashboard_helpers import saved_run

    cache = tmp_path / "scores"
    _skill(
        cache / "ebola-skill" / "reference.csv",
        [
            ("all", "randomwalknowcast", 1, 1, 2, 0.1, 10),
            ("all", "foundation_zeroshot", 0.8, 0.9, 1.6, 0.09, 10),
            ("national", "randomwalknowcast", 1, 1, 9, 0.1, 2),
        ],
    )
    run = saved_run(tmp_path / "runs" / "finetuned", "finetuned", ("abc",))
    _skill(
        tmp_path / "runs" / "finetuned" / "scores" / "ebola-skill" / "n1.csv",
        [
            ("all", "randomwalknowcast", 1, 1, 2, 0.1, 10),
            ("all", "n1", 0.7, 0.85, 1.4, 0.08, 10),
        ],
    )
    html = page.ebola_table([run], cache)
    assert "Ebola development" in html
    assert "random walk" in html.lower() or "randomwalknowcast" in html
    assert "0.70" in html
    assert "0.80" in html
    # The reference models' rows come once, from the reference's table,
    # and each checkpoint's own row from its table.
    assert html.count("<td>reference<td>") == 3
    assert html.count("<td>n1<td>") == 1


def test_the_overview_scales_ebola_to_zero_shot_on_a_nowcast(tmp_path):
    # At each size its reference table scores it.
    model = "foundation_zeroshot_baselinenowcast"
    cache = tmp_path / "scores"
    for name, value in (("reference", 0.8), ("reference-tiny", 0.9)):
        _skill(
            cache / "ebola-skill" / f"{name}.csv",
            [
                (level, m, v, v, 2, 0.1, 10)
                for level in ("national", "provinces")
                for m, v in (("randomwalknowcast", 1), (model, value))
            ],
        )
    refs = context.build(
        _both(), {"ROOT": str(tmp_path), "SCORE_CACHE": str(cache)}
    ).references
    got = overview.payload([], refs, cache, [], "R")
    key = "zero_baselinenowcast"
    assert got["bases"][0] == "rw"
    assert set(got["bases"][1:]) == {key, f"{key}@tiny"}
    assert got["values"]["ebola"][key][0] == 0.8
    assert got["values"]["ebola"][f"{key}@tiny"][0] == 0.9


def test_no_ebola_table_before_any_skill_is_written(tmp_path):
    from dashboard_helpers import saved_run

    run = saved_run(tmp_path / "runs" / "finetuned", "finetuned", ("abc",))
    assert page.ebola_table([run], tmp_path / "scores") == ""


def test_a_checkpoint_with_no_shared_forecast_shows_a_dash(tmp_path):
    # pairwise_skill gives no skill without shared forecasts: a blank
    # field in the CSV, which must not stop the page.
    from dashboard_helpers import saved_run

    cache = tmp_path / "scores"
    _skill(
        cache / "ebola-skill" / "reference.csv",
        [("all", "randomwalknowcast", 1, 1, 2, 0.1, 10)],
    )
    run = saved_run(tmp_path / "runs" / "finetuned", "finetuned", ("abc",))
    _skill(
        tmp_path / "runs" / "finetuned" / "scores" / "ebola-skill" / "n1.csv",
        [("all", "n1", "", "", 1.4, 0.08, 1)],
    )
    html = page.ebola_table([run], cache)
    assert "<td>n1<td>-<td>-<td>1.400" in html


def test_a_checkpoint_s_releases_are_forecast_in_shards_then_joined(tmp_path):
    from test_workflow_dryrun import _checkpoint

    config = _ft()
    _checkpoint(tmp_path, 250)
    shards = [
        b
        for b in _blocks(tmp_path, config, "ebola_run_forecast_shard")
        if "n250" in b
    ]
    n = CONFIG["ebola_dev"]["shards"]
    assert len(shards) == n
    run = tmp_path / "runs" / "finetuned"
    for k in range(n):
        assert any(f"--shard {k}/{n} " in b for b in shards)
    for b in shards:
        assert f"--out {run}/scores/ebola-forecasts/n250 " in b
    (join,) = [
        b
        for b in _blocks(tmp_path, config, "ebola_run_forecast")
        if "n250" in b
    ]
    assert "--shard" not in join
    stamps = re.findall(r"shards/n250-(\d+)\.done", join)
    assert sorted(map(int, set(stamps))) == list(range(n))
    reference = _blocks(tmp_path, config, "ft_check_forecast_shard")
    assert len(reference) == CONFIG["ft_check"]["shards"] * 4


def test_only_a_checkpoint_s_forecasts_keep_just_the_hub_s_targets(tmp_path):
    # Its unit and skill read nothing else; the reference folders are
    # the BDBV check's, whose page reads the zones too.
    from test_workflow_dryrun import _checkpoint

    config = _ft()
    _checkpoint(tmp_path, 250)
    for rule in ("ebola_run_forecast_shard", "ebola_run_forecast"):
        blocks = _blocks(tmp_path, config, rule)
        assert blocks
        assert all("--hub-only" in b for b in blocks)
    for rule in ("ft_check_forecast_shard", "ft_check_forecast"):
        blocks = _blocks(tmp_path, config, rule)
        assert blocks
        assert not any("--hub-only" in b for b in blocks)
