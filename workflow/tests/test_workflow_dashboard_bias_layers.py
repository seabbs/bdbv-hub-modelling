"""The attention bias over training: a trajectory per layer or per head."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from flowlib.dashboard import bias, runs
from test_workflow_dashboard_bias import NAMES, _safetensors

PAGE = Path(__file__).parents[2] / "workflow" / "flowlib" / "dashboard"
PAGE = PAGE / "page"


def _run(tmp_path):
    """A run with a history entry, a checkpoint and its live state."""
    folder = tmp_path / "run"
    d = folder / "train" / "n250"
    _safetensors(
        d / "finetuned-ckpt" / "adapter_model.safetensors",
        {NAMES["delays"]: [[1.0, 3.0], [5.0, 7.0]]},
    )
    (d / "settings.json").write_text(
        json.dumps({"steps": 250, "n_outbreaks": 250, "series_bias": {}})
    )
    _safetensors(
        folder / "train" / "state" / "adapter_model.safetensors",
        {NAMES["delays"]: [[2.0, 2.0], [8.0, 8.0]]},
    )
    (folder / "train" / "history.json").write_text(
        json.dumps(
            [
                {
                    "step": 100,
                    "bias": {
                        "delays": {
                            "mean": 0.25,
                            "min": 0.0,
                            "max": 0.5,
                            "values": [[0.0, 0.0], [0.5, 0.5]],
                        }
                    },
                },
                # An entry with only the summary has no layers.
                {
                    "step": 200,
                    "bias": {"delays": {"mean": 0.3, "min": 0.1, "max": 0.5}},
                },
            ]
        )
    )
    return runs.make_run("r", folder, live=True)


def test_each_layer_s_mean_over_heads_from_history_checkpoints_and_state(
    tmp_path,
):
    got = bias.payload([_run(tmp_path)], live_step=300)
    layers = got["runs"][0]["layers"]["delays"]
    assert layers == [
        [100, [0.0, 0.5]],
        [250, [2.0, 6.0]],
        [300, [2.0, 8.0]],
    ]


def test_logged_steps_without_values_keep_the_run_s_mean(tmp_path):
    got = bias.payload([_run(tmp_path)], live_step=300)
    pts = got["runs"][0]["pts"]["delays"]
    # The summary-only entry still gives the run's mean at its step.
    assert [p[0] for p in pts] == [100, 200, 250, 300]
    assert pts[1][1] == 0.3


def _saved_run(tmp_path, name, values):
    """A run with a checkpoint of `values` and a logged step at half them."""
    folder = tmp_path / name
    d = folder / "train" / "n250"
    _safetensors(
        d / "finetuned-ckpt" / "adapter_model.safetensors",
        {NAMES["delays"]: values},
    )
    (d / "settings.json").write_text(
        json.dumps({"steps": 250, "n_outbreaks": 250, "series_bias": {}})
    )
    half = [
        [x / 2 for x in v] if isinstance(v, list) else v / 2 for v in values
    ]
    entry = {"mean": 1.5, "min": 0.0, "max": 3.0, "values": half}
    (folder / "train" / "history.json").write_text(
        json.dumps([{"step": 100, "bias": {"delays": entry}}])
    )
    return runs.make_run(name, folder)


def test_runs_of_every_layout_show_side_by_side(tmp_path):
    # Each from its logged steps and its saved checkpoints.
    saved = {
        "layer": [1.0, 5.0],
        "both": [[0.0, 2.0], [4.0, 6.0]],
        "head": [[0.0, 2.0, 4.0]],
    }
    run_list = [_saved_run(tmp_path, k, v) for k, v in saved.items()]
    got = {r["key"]: r for r in bias.payload(run_list, live_step=None)["runs"]}
    for key in ("layer", "both"):
        assert got[key]["layers"]["delays"] == [
            [100, [0.5, 2.5]],
            [250, [1.0, 5.0]],
        ]
        assert not got[key]["heads"]
    # One value a head, the same in every layer, has its line a head.
    assert got["head"]["heads"]["delays"] == [
        [100, [0.0, 1.0, 2.0]],
        [250, [0.0, 2.0, 4.0]],
    ]
    assert not got["head"]["layers"]
    latest = {k: r["latest"]["delays"] for k, r in got.items()}
    assert latest["layer"] == [[1.0], [5.0]]
    assert latest["both"] == saved["both"]
    assert latest["head"] == saved["head"]


def test_layer_means_average_each_row():
    assert bias.layer_means([[1.0, 3.0], [5.0, 7.0]]) == [2.0, 6.0]


def _shade(n):
    script = (
        "const {layerShade}=require(process.argv[1]);"
        "const n=+process.argv[2];"
        "console.log(JSON.stringify([...Array(n).keys()]"
        ".map(i=>layerShade('#123456',i,n))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(PAGE / "bias.js"), str(n)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_layers_shade_from_light_to_dark_in_the_relation_s_hue():
    got = _shade(12)
    assert len(set(got)) == 12
    assert all("#123456" in c for c in got)
    # Shallow layers are mixed into the card, deep ones with ink.
    assert "var(--card)" in got[0]
    assert "var(--fg)" in got[-1]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_one_layer_takes_the_relation_s_own_colour():
    assert _shade(1) == ["#123456"]


def test_the_panel_draws_layers_not_a_band():
    js = (PAGE / "bias.js").read_text()
    assert "<polygon" not in js
    assert "min to max" not in js
    assert "each layer, mean over heads" in js


def _vector_safetensors(path, tensors):
    """Write 1-D float32 tensors (one value a layer) as safetensors."""
    import struct

    header, data = {}, b""
    for name, values in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {
            "dtype": "F32",
            "shape": [len(values)],
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    head = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(head).to_bytes(8, "little") + head + data)


def _shared_run(tmp_path):
    """A run whose bias is one value a layer, shared by its heads."""
    folder = tmp_path / "shared"
    d = folder / "train" / "n250"
    _vector_safetensors(
        d / "finetuned-ckpt" / "adapter_model.safetensors",
        {"base_model.model.series_bias.delays": [1.0, 2.0, 3.0]},
    )
    (d / "settings.json").write_text(
        json.dumps({"steps": 250, "n_outbreaks": 250, "series_bias": {}})
    )
    (folder / "train" / "history.json").write_text(
        json.dumps(
            [
                {
                    "step": 100,
                    "bias": {
                        "delays": {
                            "mean": 0.5,
                            "min": 0.0,
                            "max": 1.0,
                            "values": [0.0, 0.5, 1.0],
                        }
                    },
                }
            ]
        )
    )
    return runs.make_run("s", folder)


def test_a_bias_shared_by_heads_gives_each_layer_its_line(tmp_path):
    got = bias.payload([_shared_run(tmp_path)], live_step=None)
    run = got["runs"][0]
    assert run["layers"]["delays"] == [
        [100, [0.0, 0.5, 1.0]],
        [250, [1.0, 2.0, 3.0]],
    ]
    assert run["pts"]["delays"][0][1:] == [0.5, 0.0, 1.0]
    # The latest is each layer's one value, as a column of the matrix.
    assert run["latest"]["delays"] == [[1.0], [2.0], [3.0]]
