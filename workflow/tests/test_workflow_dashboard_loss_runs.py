"""The loss panels with several runs training at once.

Every training run is drawn alike, as the live run: its logged values
and its rolling mean in full. Each carries its own checkpoint marks and
zoom, so the "all runs" tab overlays every training run, and a run's tab
(which selects that run alone, page/tabs.js) shows that run's marks and
range, as the bias and LoRA panels do.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from flowlib.dashboard import page
from test_workflow_dashboard_training_runs import _three

JS = Path(page.__file__).parent / "page" / "loss.js"


def _ldata(ctx):
    loss = page.sections(ctx)["loss"]
    got = re.search(
        r'<script type="application/json" id=ldata>(.*?)</script>', loss, re.S
    )
    return json.loads(got[1])


def test_every_training_run_is_drawn_as_live(tmp_path):
    data = _ldata(_three(tmp_path))
    live = {r["key"]: r["live"] for r in data["runs"]}
    assert live == {"mine": True, "other": True, "done": False}


def test_each_training_run_has_its_own_marks_and_zoom(tmp_path):
    data = _ldata(_three(tmp_path))
    marked = {m[2] for m in data["marks"]}
    assert {"mine", "other"} <= marked
    zoom = {r["key"]: r.get("xlim") for r in data["runs"]}
    assert zoom["mine"]
    assert zoom["other"]
    assert zoom["done"] is None


def _node(fn, *args):
    script = (
        "const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}(...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(JS), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node"
)


@needs_node
def test_the_marks_shown_are_the_selected_runs_once_each():
    marks = [
        [250, "n250", "mine"],
        [250, "n250", "other"],
        [500, "n500?", "other"],
    ]
    assert _node("shownMarks", marks, ["mine"]) == [[250, "n250", "mine"]]
    assert _node("shownMarks", marks, ["mine", "other"]) == [
        [250, "n250", "mine"],
        [500, "n500?", "other"],
    ]


@needs_node
def test_the_zoom_covers_every_selected_training_run():
    runs = [
        {"key": "mine", "xlim": 300},
        {"key": "other", "xlim": 600},
        {"key": "done", "xlim": None},
    ]
    assert _node("zoomTo", runs, ["mine"], 50) == 300
    assert _node("zoomTo", runs, ["mine", "other", "done"], 50) == 600
    # No training run selected: the page's own.
    assert _node("zoomTo", runs, ["done"], 50) == 50
