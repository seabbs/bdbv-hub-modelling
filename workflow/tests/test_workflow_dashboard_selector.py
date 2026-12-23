"""The run selector lists each run's variant once, its checkpoints folded.

A run's variant model (`nowcasts.variant_of`) is one entry per run and
variant. On, the nowcast charts draw it at the checkpoints the run's
checkpoint picker has chosen. Each checkpoint's own variant series stays
in a collapsed fold under that entry.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from dashboard_helpers import saved_run
from flowlib.dashboard import context, nowcasts, page
from test_workflow_dashboard_nowcasts import PAGE as LEVELS
from test_workflow_dashboard_nowcasts import _setup
from test_workflow_dashboard_variants import _write

JS = Path(page.__file__).parent / "page"
VARIANT = "foundation_baselinenowcast"
HASHES = {"finetuned": ("aaaaaa", "a2a2a2"), "mini": ("bbbbbb", "b2b2b2")}
SIZES = {"aaaaaa": 200, "a2a2a2": 400, "bbbbbb": 200, "b2b2b2": 400}


def _two_runs(tmp_path):
    """Two runs of two checkpoints, each with its variant's forecasts."""
    for hs in HASHES.values():
        for h in hs:
            _write(
                tmp_path / f"slots-{h}" / "2022-02-09.csv.gz",
                {"foundation": (4, 1), VARIANT: (60, 0)},
            )
    rs = context.named_runs(
        [
            saved_run(Path(tempfile.mkdtemp()), k, hs, live=k == "finetuned")
            for k, hs in HASHES.items()
        ],
        main="finetuned",
        names={"finetuned": "Base", "mini": "Mini"},
    )
    _, refs = _setup()
    built = nowcasts.build(tmp_path, rs, refs, levels=LEVELS)
    return built, rs, refs


def _selector(tmp_path):
    built, rs, refs = _two_runs(tmp_path)
    ctx = page.Context.__new__(page.Context)
    ctx.runs, ctx.references = rs, refs
    ctx.datasets, ctx.view = [{"key": "germany"}], {}
    return json.loads(page.selector_data(ctx, {"germany": built}, SIZES))


def test_each_run_s_variant_is_one_entry(tmp_path):
    data = _selector(tmp_path)
    got = [r for r in data["refs"] if r.get("fold")]
    assert [(r["label"], len(r["fold"])) for r in got] == [
        ("Base, baselinenowcast", 2),
        ("Mini, baselinenowcast", 2),
    ]


def test_checkpoint_entries_are_only_in_the_fold(tmp_path):
    data = _selector(tmp_path)
    top = {r["key"] for r in data["refs"]}
    assert not any(nowcasts.variant_of(k) for k in top)
    folded = {
        f["key"]: f["label"] for r in data["refs"] for f in r.get("fold", [])
    }
    assert folded == {
        f"{VARIANT}:aaaaaa": "Base, baselinenowcast n200",
        f"{VARIANT}:a2a2a2": "Base, baselinenowcast n400",
        f"{VARIANT}:bbbbbb": "Mini, baselinenowcast n200",
        f"{VARIANT}:b2b2b2": "Mini, baselinenowcast n400",
    }


def test_the_defaults_are_unchanged(tmp_path):
    data = _selector(tmp_path)
    assert data["defaults"] == ["finetuned", "mini", "zero", "rw"]


def test_each_variant_series_names_its_entry_run_and_checkpoint(tmp_path):
    built, rs, refs = _two_runs(tmp_path)
    meta = {m["id"]: m for m in nowcasts.meta(built, rs, refs, SIZES)}
    keys = {r["key"] for r in _selector(tmp_path)["refs"]}
    one = meta[f"{VARIANT}:b2b2b2"]
    assert (one["of"], one["ck"]) == ("mini", "b2b2b2")
    assert one["group"] in keys
    assert meta[f"{VARIANT}:aaaaaa"]["group"] != one["group"]


needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node"
)


def _node(fn, *args):
    script = (
        "const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}(...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(JS / "sel.js"), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@needs_node
def test_the_fold_is_collapsed_and_holds_each_checkpoint(tmp_path):
    data = _selector(tmp_path)
    html = _node("selRefs", data["refs"], [], [])
    group = next(r for r in data["refs"] if r.get("fold"))
    fold = html.split(f'data-g="{group["key"]}"', 1)[1].split("</details>")[0]
    assert "open" not in fold.split(">", 1)[0]
    assert "all checkpoints" in fold
    for f in group["fold"]:
        assert f'data-k="{f["key"]}"' in fold
    # Opened, it stays open when the bar is drawn again.
    again = _node("selRefs", data["refs"], [], [group["key"]])
    assert f'data-g="{group["key"]}" open' in again


@needs_node
def test_every_entry_and_checkpoint_is_a_selector_key(tmp_path):
    data = _selector(tmp_path)
    keys = _node("selKeys", data)
    assert f"{VARIANT}:a2a2a2" in keys
    assert all(r["key"] in keys for r in data["refs"])


@needs_node
def test_a_variant_entry_draws_the_run_s_chosen_checkpoints(tmp_path):
    built, rs, refs = _two_runs(tmp_path)
    meta = {m["id"]: m for m in nowcasts.meta(built, rs, refs, SIZES)}
    late, early = meta[f"{VARIANT}:a2a2a2"], meta[f"{VARIANT}:aaaaaa"]
    chosen = {"finetuned": ["a2a2a2"], "mini": ["b2b2b2"]}
    on = [late["group"]]
    assert _node("refShown", late, on, chosen) is True
    assert _node("refShown", early, on, chosen) is False
    # A checkpoint's own entry, from the fold, draws it whatever is chosen.
    assert _node("refShown", early, [early["id"]], chosen) is True
    assert _node("refShown", late, [], chosen) is False


def test_the_nowcast_charts_ask_the_selector_which_references_to_draw():
    js = (JS / "nowcasts.js").read_text()
    assert "refShown(" in js


PRESETS = {
    "All sizes": ["tiny", "mini", "finetuned"],
    "Base and its variants": ["finetuned", "nobiases"],
    "Real data": ["realdata"],
}


def _presets(tmp_path):
    built, rs, refs = _two_runs(tmp_path)
    ctx = page.Context.__new__(page.Context)
    ctx.runs, ctx.references = rs, refs
    ctx.datasets = [{"key": "germany"}]
    ctx.view = {"presets": PRESETS}
    return json.loads(page.selector_data(ctx, {"germany": built}, SIZES))


def test_a_preset_is_the_shown_runs_it_names(tmp_path):
    # In its own order, left out with none of its runs here.
    assert _presets(tmp_path)["presets"] == [
        {"label": "All sizes", "runs": ["mini", "finetuned"]},
        {"label": "Base and its variants", "runs": ["finetuned"]},
    ]


def test_the_workflow_s_presets_name_its_runs():
    import yaml

    root = Path(__file__).parents[2]
    wf = yaml.safe_load((root / "workflow" / "config.yaml").read_text())
    presets = wf["dashboard"]["run_presets"]
    assert set(presets["All sizes"]) == {
        "tiny-finetuned",
        "mini-finetuned",
        "finetuned",
    }
    assert {r for rs in presets.values() for r in rs} == set(wf["runs"])


@needs_node
def test_the_bar_shows_the_presets_and_folds_every_other_button(tmp_path):
    data = _presets(tmp_path)
    on = ["mini", "finetuned", "zero"]
    html = _node("selBar", data, on, [])
    head, fold = html.split('<details class=selfold data-g="*"', 1)
    # The preset that matches the runs on is lit.
    assert 'class="tog on" data-p="0"' in head
    assert 'class="tog" data-p="1"' in head
    assert "data-k=" not in head
    # Folded, its line names what is on.
    assert not fold.startswith(" open")
    summary = fold.split("<summary", 1)[1].split("</summary>")[0]
    assert "Base; Mini" in summary
    assert "1 reference" in summary
    for r in data["runs"] + data["refs"]:
        assert f'data-k="{r["key"]}"' in fold
    assert 'data-g="*" open' in _node("selBar", data, on, ["*"])


@needs_node
def test_a_preset_selects_its_runs_and_keeps_the_references(tmp_path):
    data = _presets(tmp_path)
    got = _node("presetKeys", data, 1, ["mini", "finetuned", "zero", "rw"])
    assert got == ["finetuned", "zero", "rw"]
