"""Each run is compared with zero-shot Chronos-3 of its own size.

Every size forecasts the same validation outbreaks, so zero-shot's
shards of two sizes hold the same observations: a run's partial
validation takes its own size's zero-shot by key (`zero_shot_key`, as
rules/common.smk names the folder). A zero-shot reference is always
labelled with its size, and the score
panels and validation table have a mode relative to each run's own
zero-shot.
"""

import dataclasses
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from flowlib import runs as flowruns
from flowlib import segments
from flowlib.dashboard import context, nowcasts, page, partial, runs
from test_workflow_dashboard_nowcasts import PAGE as LEVELS
from test_workflow_dashboard_nowcasts import _quantiles, _setup
from test_workflow_dashboard_partial import _scores, _shard_files

JS = Path(page.__file__).parent / "page"


def _key(what):
    text = json.dumps(what, sort_keys=True).encode()
    return hashlib.sha256(text).hexdigest()[:12]


def _resolved(tmp_path):
    config = flowruns.load_config()
    return config, flowruns.resolve(config, {"ROOT": str(tmp_path)})


def test_the_zero_shot_key_is_the_workflow_s(tmp_path):
    config, resolved = _resolved(tmp_path)
    sim, val = config["simulate"], config["score"]["validation"]
    seeds = segments.round_seeds(
        int(resolved["tiny-finetuned"].ft["validation_round"]),
        sim["seed_base"],
        sim["batches"],
    )[: -(-val["outbreaks"] // sim["batch"])]
    what = {
        "seeds": seeds,
        "outbreaks": val["outbreaks"],
        "samples": val["samples"],
        "model": "foundation_zeroshot",
    }
    tiny = flowruns.zero_shot_key(resolved["tiny-finetuned"], config)
    assert tiny == _key({**what, "size": "tiny"})
    # The default size is not in the key.
    assert flowruns.zero_shot_key(resolved["finetuned"], config) == _key(what)


def test_the_dashboard_knows_each_run_s_size_and_zero_shot(tmp_path):
    config, resolved = _resolved(tmp_path)
    for name in ("tiny-finetuned", "finetuned"):
        (tmp_path / "runs" / name / "train").mkdir(parents=True)
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    ctx = context.build(config, local, runs=["tiny-finetuned", "finetuned"])
    got = {r.key: (r.size, r.zero_shot) for r in ctx.runs}
    assert got["tiny-finetuned"] == (
        "tiny",
        flowruns.zero_shot_key(resolved["tiny-finetuned"], config),
    )
    assert got["finetuned"] == (
        "base",
        flowruns.zero_shot_key(resolved["finetuned"], config),
    )


def _two_sizes(tmp_path):
    """A tiny run's shard; base's and tiny's zero-shot of the same outbreaks.

    Base's key sorts first, so a scan by observations alone takes it.
    """
    root = tmp_path / "root"
    run = root / "runs" / "tiny-finetuned"
    mine = run / "train" / "n200" / "validation-synthetic-shards"
    base = root / "validation-synthetic" / "zero-shot-aaaaaaaaaaaa" / "shards"
    tiny = root / "validation-synthetic" / "zero-shot-bbbbbbbbbbbb" / "shards"
    for folder in (mine, base, tiny):
        _shard_files(folder, 0, "obs 0")
    return run, mine, base, tiny


def test_a_run_s_partial_validation_takes_its_own_size_s_zero_shot(tmp_path):
    run, mine, _, tiny = _two_sizes(tmp_path)
    got = partial.zero_shot_shard(run, mine / "0.csv.gz", "bbbbbbbbbbbb")
    assert got == tiny / "0.csv.gz"


def test_with_two_sizes_and_no_key_no_zero_shot_is_guessed(tmp_path):
    run, mine, _, _ = _two_sizes(tmp_path)
    assert partial.zero_shot_shard(run, mine / "0.csv.gz") is None


def test_the_partial_validation_rows_divide_by_the_same_size(tmp_path):
    run, mine, base, tiny = _two_sizes(tmp_path)
    wis = {
        str(mine / "0.csv.gz"): _scores("foundation", 1.0, 0),
        str(base / "0.csv.gz"): _scores("foundation_zeroshot", 4.0, 0),
        str(tiny / "0.csv.gz"): _scores("foundation_zeroshot", 2.0, 0),
    }
    got = partial.validation(
        run, "tiny-finetuned", 8, lambda p: wis[str(p)], key="bbbbbbbbbbbb"
    )
    ((_, _, rows),) = got
    one = next(
        r for r in rows if r["horizons"] == "all" and r["level"] == "all"
    )
    assert one["rel_wis"] == pytest.approx(0.5)


def _sized(tmp_path, sizes=("tiny",)):
    """A dataset's zero-shot at base and at each of `sizes`."""
    _quantiles(
        tmp_path / "reference" / "2022-02-09.csv.gz", "foundation_zeroshot"
    )
    for s in sizes:
        _quantiles(
            tmp_path / f"reference-{s}" / "2022-02-09.csv.gz",
            "foundation_zeroshot",
            base=6.0,
        )
    _quantiles(tmp_path / "slots-aaaaaa" / "2022-02-09.csv.gz", "foundation")
    rs, refs = _setup()
    rs = [dataclasses.replace(rs[0], size="tiny")]
    built = nowcasts.build(tmp_path, rs, refs, levels=LEVELS)
    return built, nowcasts.meta(built, rs, refs, {}), rs, refs


def test_each_size_s_zero_shot_is_a_series_of_its_own(tmp_path):
    built, _, _, _ = _sized(tmp_path)
    by = built["series"]["DE"]
    assert {"zero", "zero@tiny"} <= set(by)
    assert by["zero"] != by["zero@tiny"]


def test_zero_shot_is_labelled_by_size(tmp_path):
    _, meta, _, _ = _sized(tmp_path)
    labels = {m["id"]: m["label"] for m in meta}
    assert labels["zero"] == "zero-shot base ragged"
    assert labels["zero@tiny"] == "zero-shot tiny ragged"
    colour = {m["id"]: m["color"] for m in meta}
    assert colour["zero@tiny"] == colour["zero"]


def test_one_size_shown_still_names_its_size(tmp_path):
    _, meta, _, _ = _sized(tmp_path, sizes=())
    labels = {m["id"]: m["label"] for m in meta}
    assert labels["zero"] == "zero-shot base ragged"


def test_tiny_s_zero_shot_alone_names_its_size(tmp_path):
    _quantiles(
        tmp_path / "reference-tiny" / "2022-02-09.csv.gz",
        "foundation_zeroshot",
    )
    rs, refs = _setup()
    built = nowcasts.build(tmp_path, rs, refs, levels=LEVELS)
    labels = {m["id"]: m["label"] for m in nowcasts.meta(built, rs, refs, {})}
    assert labels == {"zero@tiny": "zero-shot tiny ragged"}


def test_a_size_goes_after_zero_shot_else_at_the_end():
    assert (
        nowcasts.size_label("Zero-shot (complete data)", "tiny")
        == "Zero-shot tiny (complete data)"
    )
    assert nowcasts.size_label("Zero-shot", "mini") == "Zero-shot mini"
    assert nowcasts.size_label("my model", "tiny") == "my model (tiny)"


def test_each_series_names_its_own_size_s_zero_shot(tmp_path):
    _, meta, _, _ = _sized(tmp_path)
    zs = {m["id"]: m.get("zs") for m in meta}
    # The tiny run's checkpoint, and each zero-shot its own.
    assert zs["aaaaaa"] == "zero@tiny"
    assert zs["zero@tiny"] == "zero@tiny"
    assert zs["zero"] == "zero"


def test_a_base_run_s_zero_shot_is_the_unsized_one(tmp_path):
    _quantiles(
        tmp_path / "reference" / "2022-02-09.csv.gz", "foundation_zeroshot"
    )
    _quantiles(tmp_path / "slots-aaaaaa" / "2022-02-09.csv.gz", "foundation")
    rs, refs = _setup()
    built = nowcasts.build(tmp_path, rs, refs, levels=LEVELS)
    meta = nowcasts.meta(built, rs, refs, {})
    assert next(m for m in meta if m["id"] == "aaaaaa")["zs"] == "zero"


def test_the_selector_lists_each_size_s_zero_shot(tmp_path):
    built, _, rs, refs = _sized(tmp_path)
    ctx = page.Context.__new__(page.Context)
    ctx.runs, ctx.references = rs, refs
    ctx.datasets = [{"key": "germany"}]
    ctx.view = {}
    data = json.loads(page.selector_data(ctx, {"germany": built}))
    keys = {r["key"]: r["label"] for r in data["refs"]}
    assert keys["zero@tiny"] == "zero-shot tiny ragged"
    # The default size's references name it; others keep their label.
    assert keys["zero"] == "zero-shot base ragged"
    assert keys["rw"] == "randomwalknowcast"


def _node(fn, *args):
    script = (
        "const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}(...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(JS / "relative.js"), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node"
)


@needs_node
def test_a_mean_relative_to_zero_shot_is_over_the_same_dates():
    own = {"d1": 1.0, "d2": 3.0, "d3": 100.0}
    zs = {"d1": 2.0, "d2": 6.0}
    # d3 has no zero-shot score: left out of both means.
    assert _node("relMean", own, zs, ["d1", "d2", "d3"]) == pytest.approx(0.5)
    assert _node("relMean", own, {}, ["d1"]) is None


@needs_node
def test_a_line_relative_to_zero_shot_is_divided_point_by_point():
    own = [[0, 2.0], [7, 3.0], [14, 5.0]]
    zs = [[0, 4.0], [7, 6.0]]
    assert _node("relLine", own, zs) == [[0, 0.5], [7, 0.5]]


def test_the_score_panels_offer_relative_to_own_zero_shot():
    html = (JS / "nowcasts.html").read_text()
    assert 'data-scale="abs"' in html
    assert 'data-scale="zs"' in html
    assert "relative to own zero-shot" in html
    js = (JS / "nowcasts.js").read_text()
    assert "ftScale" in js
    assert "relMean" in js
    mode = (JS / "mode.js").read_text()
    assert "ftScale" in mode


def _table_runs():
    rows = {
        "run": "",
        "checkpoint": "n200",
        "outbreaks": "200",
        "level": "all",
        "horizons": "all",
        "wis": "1.0",
        "rel_wis": "0.5",
        "coverage_50": "0.5",
        "coverage_90": "0.9",
        "model": "foundation",
    }
    out = []
    for key, size in (("base-run", "base"), ("tiny-run", "tiny")):
        folder = Path(tempfile.mkdtemp())
        (folder / "reports").mkdir()
        path = folder / page.VALIDATION_SCORES
        path.write_text(",".join(rows) + "\n" + ",".join(rows.values()) + "\n")
        r = runs.make_run(key, folder, label=key)
        out.append(dataclasses.replace(r, size=size))
    return out


def test_the_validation_table_switches_to_own_zero_shot():
    out = page.validation_table(_table_runs())
    # Absolute by default; the relative column is each run's own size's.
    assert "class=vabs" in out
    assert "class=vrel" in out
    assert "WIS / own zero-shot" in out
    assert "zero-shot (tiny)" in out
    assert "zero-shot (base)" in out
    css = (JS / "style.css").read_text()
    assert "s-zs" in css


def test_one_size_s_validation_table_names_its_size():
    base = page.validation_table(_table_runs()[:1])
    assert "zero-shot (base)" in base
    tiny = page.validation_table(_table_runs()[1:])
    assert "zero-shot (tiny)" in tiny
    assert "zero-shot (base)" not in tiny
