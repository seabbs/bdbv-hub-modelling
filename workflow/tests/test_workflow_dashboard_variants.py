"""Each series takes its own model's rows, never another variant's.

A checkpoint's file holds `foundation` and its variants (on
baselinenowcast's point nowcast, which has no spread at horizons up to
0, and on complete counts); the reference folder holds the zero-shot forms
and `randomwalknowcast`.
"""

import csv
import gzip
import re
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml
from flowlib.dashboard import context, nowcasts, runs

CONFIG = Path(__file__).parents[1] / "config.yaml"
SEVEN = ("0.025", "0.1", "0.25", "0.5", "0.75", "0.9", "0.975")
DAY = "2022-02-01"


def _write(path, models):
    """Write one file with each model's quantiles (model: (base, step))."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model",
        "location",
        "target_end_date",
        "quantile",
        "value",
        "truth",
        "truth_vintage",
    ]
    with gzip.open(path, "wt") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for model, (base, step) in models.items():
            for i, q in enumerate(SEVEN):
                w.writerow(
                    {
                        "model": model,
                        "location": "DE",
                        "target_end_date": DAY,
                        "quantile": q,
                        "value": base + i * step,
                        "truth": 10,
                        "truth_vintage": "2022-03-01",
                    }
                )


def _refs():
    config = yaml.safe_load(CONFIG.read_text())
    return context.references(config["dashboard"]["references"])


def _build(tmp_path):
    cache = tmp_path / "cache" / "germany-days"
    _write(
        cache / "reference" / "2022-02-09.csv.gz",
        {
            "foundation_zeroshot": (1, 1),
            "foundation_zeroshot_complete": (2, 1),
            "foundation_zeroshot_baselinenowcast": (50, 0),
            "randomwalknowcast": (3, 1),
        },
    )
    run = tmp_path / "run"
    (run / "train" / "n100").mkdir(parents=True)
    (run / "train" / "n100" / "settings.json").write_text(
        '{"hash": "abc123def456", "n_outbreaks": 100}'
    )
    _write(
        run / "scores" / "germany-days" / "n100" / "2022-02-09.csv.gz",
        {
            "foundation": (4, 1),
            "foundation_baselinenowcast": (60, 0),
        },
    )
    rs = [runs.make_run("finetuned", str(run), live=True)]
    refs = _refs()
    built = nowcasts.build(
        cache,
        rs,
        refs,
        levels=(0.025, 0.25, 0.5, 0.75, 0.975),
        unit="germany-days",
    )
    return built, rs, refs


def _median(built, sid):
    return built["series"]["DE"][sid]["7day"]["daily"]["2022-02-09"]["q"][0][2]


def test_zero_shot_and_each_checkpoint_take_their_own_model(tmp_path):
    built, _, _ = _build(tmp_path)
    assert _median(built, "zero") == 4  # foundation_zeroshot: 1 + 3
    assert _median(built, "complete") == 5
    assert _median(built, "rw") == 6
    assert _median(built, "abc123def456") == 7  # foundation: 4 + 3


def test_the_variants_are_their_own_series(tmp_path):
    built, rs, refs = _build(tmp_path)
    assert _median(built, "zero_baselinenowcast") == 50
    assert _median(built, "foundation_baselinenowcast:abc123def456") == 60
    got = {
        m["id"]: m
        for m in nowcasts.meta(built, rs, refs, {"abc123def456": 100})
    }
    assert (
        got["zero_baselinenowcast"]["label"]
        == "Zero-shot base (baselinenowcast)"
    )
    two = got["foundation_baselinenowcast:abc123def456"]
    assert two["run"] == "ref"
    assert two["label"] == "Synthetic reporting (baselinenowcast) n100"


def test_the_variants_are_off_by_default(tmp_path):
    _, _, refs = _build(tmp_path)
    roles = {r.key: r.role for r in refs}
    assert roles["zero"] == "start"
    assert roles["zero_baselinenowcast"] not in ("start", "baseline")


def test_every_series_carries_its_interval_quantiles(tmp_path):
    built, _, _ = _build(tmp_path)
    for sid, by_target in built["series"]["DE"].items():
        for by_src in by_target.values():
            for by_origin in by_src.values():
                for entry in by_origin.values():
                    assert len(entry["q"][0]) == 5, sid
                    if "baselinenowcast" not in sid:
                        q = entry["q"][0]
                        assert q[0] < q[1] < q[2] < q[3] < q[4], sid


def _days(path, models, origin, offsets):
    """Write each model's quantiles on days around `origin`.

    A model is (base, step): its median moves with the day, its spread is
    `step` a level.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "model",
        "location",
        "target_end_date",
        "quantile",
        "value",
        "truth",
        "truth_vintage",
    ]
    day0 = date.fromisoformat(origin)
    with gzip.open(path, "wt") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for model, (base, step) in models.items():
            for k in offsets:
                day = (day0 + timedelta(days=k)).isoformat()
                for i, q in enumerate(SEVEN):
                    w.writerow(
                        {
                            "model": model,
                            "location": "DE",
                            "target_end_date": day,
                            "quantile": q,
                            "value": base + 2 * k + (i - 3) * step,
                            "truth": 20,
                            "truth_vintage": "2022-03-01",
                        }
                    )


def test_wis_by_horizon_is_the_checkpoint_s_own(tmp_path):
    # The dashboard's WIS at each day from the nowcast date matches WIS
    # computed straight from the checkpoint's own rows, with a variant's
    # rows (no spread) in the same file.
    origin, offsets = "2022-02-09", range(-3, 4)
    cache = tmp_path / "cache" / "germany-days"
    _days(
        cache / "reference" / f"{origin}.csv.gz",
        {"randomwalknowcast": (18, 1)},
        origin,
        offsets,
    )
    run = tmp_path / "run"
    (run / "train" / "n100").mkdir(parents=True)
    (run / "train" / "n100" / "settings.json").write_text(
        '{"hash": "abc123def456", "n_outbreaks": 100}'
    )
    _days(
        run / "scores" / "germany-days" / "n100" / f"{origin}.csv.gz",
        {"foundation": (15, 2), "foundation_baselinenowcast": (40, 0)},
        origin,
        offsets,
    )
    rs = [runs.make_run("finetuned", str(run), live=True)]
    built = nowcasts.build(cache, rs, _refs(), unit="germany-days")
    got = built["byday"]["DE"]["abc123def456"]["7day"]["daily"][origin]
    for k in offsets:
        q = [15 + 2 * k + (i - 3) * 2 for i in range(7)]
        assert got[str(k)] == pytest.approx(nowcasts.wis(q, 20), abs=1e-3)


def test_a_real_data_run_s_scores_say_it_trained_on_the_dates(tmp_path):
    config = yaml.safe_load(CONFIG.read_text())
    local = {"ROOT": str(tmp_path), "SCORE_CACHE": "/x", "MAILBOX": ""}
    names = ("finetuned", "realdata", "realdata-finetuned")
    for name in names:
        (tmp_path / "runs" / name / "train").mkdir(parents=True)
    ctx = context.build(config, local, runs=list(names))
    note = "trained on these dates"
    assert {r.key: r.note for r in ctx.runs} == {
        "finetuned": "",
        "realdata": note,
        "realdata-finetuned": note,
    }
    # Each series of the run carries it, its variants' included.
    run = runs.Run("realdata", "Real", hashes=("abc",), note=note)
    variant = nowcasts.variant_id("foundation_baselinenowcast", "abc")
    built = {"sets": ["abc", variant], "folders": {}}
    got = nowcasts.meta(built, [run], [], {"abc": 500})
    assert [m["note"] for m in got] == [note, note]
    plain = nowcasts.meta(built, [runs.Run("a", "A", hashes=("abc",))], [], {})
    assert not any("note" in m for m in plain)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_score_bars_star_and_explain_a_noted_series():
    js = (CONFIG.parent / "flowlib/dashboard/page/nowcasts.js").read_text()
    found = re.search(r"^function scoreNotes.*$", js, re.M)
    assert found
    script = found[0] + (
        'console.log(scoreNotes([{id:"a",note:"trained on these dates"},'
        '{id:"b"}],["a","b"]));console.log(scoreNotes([{id:"b"}],["b"]))'
    )
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    ).stdout.split("\n")
    assert "* Trained on these dates, so not out of sample." in out[0]
    assert out[1] == ""
    # Every row's label and the chart itself use them.
    assert "(m.note?" in js
    assert "scoreNotes(C.meta,sel)" in js


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_score_bar_s_long_name_drops_its_layout_where_it_would_be_cut():
    js = (CONFIG.parent / "flowlib/dashboard/page/nowcasts.js").read_text()
    found = re.search(r"^function fitLabel.*$", js, re.M)
    assert found
    script = found[0] + (
        "var n=function(t){return t.length};"
        'var a="Real data (reporting triangle) n1000 *";'
        "console.log(fitLabel(a,60,n));console.log(fitLabel(a,20,n));"
        'console.log(fitLabel("Synthetic reporting (mini) n800",20,n))'
    )
    out = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert out == [
        "Real data (reporting triangle) n1000 *",
        "Real data n1000 *",
        "Synthetic reporting (mini) n800",
    ]
    # The whole name stays on hover.
    assert "<title>'+shortLab(id)+'</title>" in js
