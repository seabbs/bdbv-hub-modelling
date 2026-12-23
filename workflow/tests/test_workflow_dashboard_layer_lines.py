"""Each run's layers in the bias and LoRA panels, several runs at once."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[2] / "workflow" / "flowlib" / "dashboard"
PAGE = PAGE / "page"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node"
)


def _call(asset, fn, *args):
    script = (
        f"const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}("
        "...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(PAGE / asset), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def _bias_run(key, n):
    return {
        "key": key,
        "label": key,
        "pts": {"delays": [[0, 1.0, 0.0, 2.0], [10, 2.0, 1.0, 3.0]]},
        "layers": {
            "delays": [[0, [float(i) for i in range(n)]], [10, [1.0] * n]]
        },
    }


def test_the_bias_draws_every_selected_run_s_layers_at_once():
    runs = [_bias_run("tiny", 4), _bias_run("mini", 6)]
    got = _call("bias.js", "biasLines", runs, "delays", {})
    layers = [(g["run"], g["layer"]) for g in got]
    assert layers == [("tiny", i) for i in range(4)] + [
        ("mini", i) for i in range(6)
    ]
    # Each run has its own line style, its layers in the relation's hue.
    assert {g["dash"] for g in got if g["run"] == "tiny"} != {
        g["dash"] for g in got if g["run"] == "mini"
    }
    assert not any(g["muted"] for g in got)


def test_a_run_whose_layers_are_hidden_shows_its_mean():
    runs = [_bias_run("tiny", 4), _bias_run("mini", 6)]
    got = _call("bias.js", "biasLines", runs, "delays", {"tiny": True})
    tiny = [g for g in got if g["run"] == "tiny"]
    assert len(tiny) == 1
    assert tiny[0]["layer"] is None
    assert tiny[0]["muted"]
    assert tiny[0]["pts"] == [[0, 1.0], [10, 2.0]]
    assert len([g for g in got if g["run"] == "mini"]) == 6


def _lora_run(key, n):
    size = [[float(i) for i in range(n)], [2.0] * n]
    return {
        "key": key,
        "label": key,
        "n": [100, 200],
        "layers": n,
        "size": {"time attention": size, "group attention": size},
    }


def test_the_lora_update_draws_every_selected_run_s_layers_at_once():
    runs = [_lora_run("tiny", 4), _lora_run("mini", 6)]
    got = _call("lora.js", "loraLines", runs, "time attention", {})
    assert [(g["run"], g["layer"]) for g in got] == [
        ("tiny", i) for i in range(4)
    ] + [("mini", i) for i in range(6)]
    assert got[0]["pts"] == [[100, 0.0], [200, 2.0]]
    assert got[0]["dash"] != got[-1]["dash"]


def test_a_lora_run_whose_layers_are_hidden_is_one_muted_line():
    runs = [_lora_run("tiny", 4), _lora_run("mini", 6)]
    got = _call("lora.js", "loraLines", runs, "time attention", {"mini": 1})
    mini = [g for g in got if g["run"] == "mini"]
    assert len(mini) == 1
    assert mini[0]["muted"]
    assert mini[0]["layer"] is None
    assert mini[0]["pts"][1] == [200, 2.0]


def test_a_run_without_feed_forward_lora_has_no_line_there():
    runs = [_lora_run("old", 4), _lora_run("new", 4)]
    kind = "feed-forward"
    runs[1]["size"][kind] = runs[1]["size"]["time attention"]
    got = _call("lora.js", "loraLines", runs, kind, {})
    assert {g["run"] for g in got} == {"new"}
    # A run keeps its line style in every panel.
    time = _call("lora.js", "loraLines", runs, "time attention", {})
    assert got[0]["dash"] == time[-1]["dash"]
    assert _call("lora.js", "loraLines", runs, kind, {"old": 1}) == got
