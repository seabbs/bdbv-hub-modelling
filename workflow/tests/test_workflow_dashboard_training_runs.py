"""Several runs training at once, each with its own current state.

Every run whose trainer runs is live: its status, ETA, checkpoint
table, attention bias and LoRA update show where it is now, and the page
has a tab per training run beside one of them all. A finished run shows
its saved checkpoints alone. One run training looks as it always has.
"""

import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from flowlib.dashboard import bias, level_loss_lora, page, runs
from test_workflow_dashboard_bias import NAMES
from test_workflow_dashboard_bias import _safetensors as _bias_tensors
from test_workflow_dashboard_level_loss_lora import _adapter, _lora
from test_workflow_dashboard_level_loss_lora import (
    _safetensors as _lora_tensors,
)
from test_workflow_dashboard_page import _machine, _status

PAGE = Path(page.__file__).parent / "page"
PLAN = (
    "2026-11-16 {t} [train] outbreaks {a}-{b}: 4000 blocks, "
    "1000000 series, {n} steps"
)
TIME = (
    "2026-11-16 {t} [train] chunk time: wait 0 s, cut 60 s, "
    "train 600 s, eval 0 s"
)


def _three(tmp_path):
    """Two runs training (mine and other) and one finished (done)."""
    ctx = _machine(tmp_path)
    live = ctx.runs[0].folder
    for name in ("other", "done"):
        shutil.copytree(live, tmp_path / name)
    _status(tmp_path / "other", step=120, outbreaks=110)
    # Only the other run has a finished chunk: its table alone.
    (tmp_path / "other" / "train" / "n250.log").write_text(
        PLAN.format(t="16:00:00", a=1, b=100, n=100)
        + "\n"
        + TIME.format(t="16:11:00")
        + "\n"
    )
    _status(tmp_path / "done", step=900, outbreaks=250, stage="finished")
    old = time.time() - 3600
    os.utime(tmp_path / "done" / "train" / "stream-status.json", (old, old))
    ctx.runs += [
        runs.make_run("other", tmp_path / "other", label="other run"),
        runs.make_run("done", tmp_path / "done", label="done run"),
    ]
    return ctx


def _status_section(out):
    return out.split("<h2>Status</h2>", 1)[1].split("<h2>", 1)[0]


def _blocks(status):
    """Return each run's status block, by run key."""
    found = re.findall(
        r'<div class=runtab data-run="(\w+)">(.*?)<!--/runtab-->',
        status,
        re.S,
    )
    return dict(found)


def test_every_run_whose_trainer_runs_is_training(tmp_path):
    ctx = _three(tmp_path)
    assert [r.key for r in page.training_runs(ctx)] == ["mine", "other"]


def test_with_no_trainer_running_the_configured_live_run_shows(tmp_path):
    ctx = _three(tmp_path)
    old = time.time() - 3600
    for r in ctx.runs:
        _status(r.folder, step=1, outbreaks=1, stage="finished")
        os.utime(r.folder / "train" / "stream-status.json", (old, old))
    assert [r.key for r in page.training_runs(ctx)] == ["mine"]


def test_each_training_run_has_its_own_status_block(tmp_path):
    status = _status_section(page.build(_three(tmp_path)))
    blocks = _blocks(status)
    assert list(blocks) == ["mine", "other"]
    assert "<h3><b>my run</b></h3>" in blocks["mine"]
    assert "<h3><b>other run</b></h3>" in blocks["other"]
    # Each its own step and ETA.
    assert ">290<" in blocks["mine"]
    assert ">120<" in blocks["other"]
    assert "ETA n8000" in blocks["mine"]
    assert "ETA n8000" in blocks["other"]
    # Each its own checkpoint table: only the other run timed a chunk.
    assert "Checkpoint timings" in blocks["other"]
    assert "Checkpoint timings" not in blocks["mine"]
    # The finished run has none, and no box of runs also training.
    assert "done run" not in status
    assert "Also training" not in status


def test_the_bar_has_a_tab_per_training_run_and_one_for_all(tmp_path):
    bar = page.sections(_three(tmp_path))["bar"]
    tabs = re.findall(r'data-tab="(\w+)"', bar)
    assert tabs == ["all", "mine", "other"]
    # Each run's tab says where it is.
    assert "290" in bar.split('data-tab="mine"', 1)[1]
    assert "120" in bar.split('data-tab="other"', 1)[1]
    assert "done" not in tabs


def test_one_run_training_has_no_tabs(tmp_path):
    out = page.sections(_machine(tmp_path))
    assert "data-tab" not in out["bar"]
    assert "class=runtab" not in out["status"]


def test_each_training_run_has_its_learning_rate_card(tmp_path, monkeypatch):
    monkeypatch.setattr(
        page,
        "lr_card",
        lambda _p, _s, run, *_a, **_k: f'<div class="card lrc" data-run={run}>',
    )
    out = page.sections(_three(tmp_path))["bias"]
    assert re.findall(r"class=\"card lrc\" data-run=(\w+)", out) == [
        "mine",
        "other",
    ]


def _bias_run(tmp_path, key, live):
    folder = tmp_path / key
    d = folder / "train" / "n250"
    _bias_tensors(
        d / "finetuned-ckpt" / "adapter_model.safetensors",
        {NAMES["delays"]: [[1.0, 3.0], [5.0, 7.0]]},
    )
    (d / "settings.json").write_text(
        json.dumps({"steps": 250, "n_outbreaks": 250, "series_bias": {}})
    )
    _bias_tensors(
        folder / "train" / "state" / "adapter_model.safetensors",
        {NAMES["delays"]: [[2.0, 2.0], [8.0, 8.0]]},
    )
    return runs.make_run(key, folder, live=live)


def test_every_training_run_s_bias_has_its_current_state(tmp_path):
    # Neither is the configured live run: each training run's step.
    rs = [
        _bias_run(tmp_path, "a", live=False),
        _bias_run(tmp_path, "b", live=False),
        _bias_run(tmp_path, "c", live=False),
    ]
    got = bias.payload(rs, {"a": 300, "b": 280})
    latest = {r["key"]: r["latest"]["n"] for r in got["runs"]}
    # The finished run c has its saved checkpoint alone.
    assert latest == {"a": 300, "b": 280, "c": 250}


def test_the_bias_payload_still_takes_one_live_step(tmp_path):
    rs = [
        _bias_run(tmp_path, "a", live=True),
        _bias_run(tmp_path, "b", live=False),
    ]
    got = bias.payload(rs, 300)
    latest = {r["key"]: r["latest"]["n"] for r in got["runs"]}
    assert latest == {"a": 300, "b": 250}


def _lora_run(tmp_path, key, state):
    folder = tmp_path / key
    a, b = _lora(0, 0, "q")
    _adapter(folder, "n250", {a: [[1.0, 0.0]], b: [[1.0], [0.0]]}, 250)
    if state:
        _lora_tensors(
            folder / "train" / "state" / "adapter_model.safetensors",
            {a: [[1.0, 0.0]], b: [[3.0], [0.0]]},
        )
    return runs.make_run(key, folder)


def test_every_training_run_s_lora_update_has_its_current_state(tmp_path):
    rs = [
        _lora_run(tmp_path, "a", state=True),
        _lora_run(tmp_path, "b", state=True),
        _lora_run(tmp_path, "c", state=True),
    ]
    got = level_loss_lora.payload(rs, live={"a": 300.0, "b": 280.0})
    by = {r["key"]: r for r in got["runs"]}
    assert by["a"]["n"] == [250, 300.0]
    assert by["b"]["n"] == [250, 280.0]
    # The finished run's saved checkpoint alone, though a state is left.
    assert by["c"]["n"] == [250]
    # The current update: B A = [[3, 0], [0, 0]], scaled by 1.
    time_a = by["a"]["size"]["time attention"]
    assert time_a[-1] == pytest.approx([3.0])
    assert by["a"]["change"]["time attention"][-1] == pytest.approx([2 / 3])


def test_a_live_state_without_a_saved_checkpoint_is_left_out(tmp_path):
    # Its scale (alpha / r) is in a saved adapter's config.
    folder = tmp_path / "a"
    a, b = _lora(0, 0, "q")
    _lora_tensors(
        folder / "train" / "state" / "adapter_model.safetensors",
        {a: [[1.0, 0.0]], b: [[3.0], [0.0]]},
    )
    run = runs.make_run("a", folder)
    got = level_loss_lora.payload([run], live={"a": 300.0})
    assert got["missing"] == [{"key": "a", "label": "a"}]


def test_the_page_gives_each_training_run_s_lora_its_state(
    tmp_path, monkeypatch
):
    seen = {}

    def fake(_runs, live=None):
        seen.update(live or {})
        return {"runs": [], "missing": [], "col": {}}

    monkeypatch.setattr(level_loss_lora, "payload", fake)
    page.sections(_three(tmp_path))
    assert set(seen) == {"mine", "other"}


def _node(fn, *args):
    script = (
        f"const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}(...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(PAGE / "tabs.js"), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_run_s_tab_selects_that_run_and_all_selects_every_run():
    every = ["mine", "other", "done"]
    refs = ["rw"]
    assert _node("tabSelection", "mine", every, refs) == ["mine", "rw"]
    assert _node("tabSelection", "all", every, refs) == every + refs


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_run_s_tab_shows_its_status_block_alone():
    assert _node("tabShows", "mine", "mine") is True
    assert _node("tabShows", "mine", "other") is False
    assert _node("tabShows", "all", "other") is True


def test_the_page_loads_the_tabs_script(tmp_path):
    out = page.build(_three(tmp_path))
    assert (PAGE / "tabs.js").read_text()[:200] in out


def test_the_bias_script_picks_the_learning_rate_card_of_its_run():
    js = (PAGE / "bias.js").read_text()
    assert ".lrc" in js


def test_a_replaced_part_tells_the_tabs():
    # The status section is replaced whole on an update: the tabs show
    # the picked run's block again.
    js = (PAGE / "live.js").read_text()
    assert "ftpart" in js
    assert "ftpart" in (PAGE / "tabs.js").read_text()


def test_a_run_marked_live_but_finished_is_not_training(tmp_path):
    ctx = _three(tmp_path)
    ctx.runs = [ctx.runs[2], *ctx.runs[:2]]
    ctx.runs[0] = dataclasses.replace(ctx.runs[0], live=True)
    ctx.runs[1] = dataclasses.replace(ctx.runs[1], live=False)
    assert [r.key for r in page.training_runs(ctx)] == ["mine", "other"]
