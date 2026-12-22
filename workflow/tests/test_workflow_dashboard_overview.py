"""The overview: relative skill across the validation set, Germany and Ebola.

One value per group and model, each the model's pairwise relative WIS
on the log scale (CRPS for Ebola's samples) against the random walk
nowcast, from the score tables the workflow writes. A group with no
table is missing; a model with no score in a group is missing there.
"""

import csv
import dataclasses
import itertools
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
from flowlib.dashboard import overview, page, runs

from nowcasteval import labels

JS = Path(page.__file__).parent / "page"
GERMAN = ("national", "age", "states")
GERMAN_COLUMNS = [
    "study",
    "level",
    "model",
    "checkpoint",
    "outbreaks",
    "n",
    "rel_wis",
    "rel_log_wis",
    "rule",
    "run",
    "target",
    "layout",
]
EBOLA_COLUMNS = ["level", "model", "rel_crps", "rel_log_crps", "crps", "n"]


def _csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)


def _settings(folder, name, n):
    d = folder / "train" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "settings.json").write_text(
        json.dumps({"hash": f"a00{n}", "n_outbreaks": n})
    )


def _german(level, model, checkpoint, n, value, count=30):
    """Return a row: a checkpoint's names its zero-shot (`base_model`)."""
    return {
        "study": "germany",
        "level": level,
        "model": model,
        "checkpoint": checkpoint,
        "outbreaks": n,
        "n": count,
        "rel_wis": value * 2,
        "rel_log_wis": value,
        "rule": "R",
        "run": "a",
        "target": "7day",
        "layout": "",
    }


def _ebola(level, model, value, count=21):
    return {
        "level": level,
        "model": model,
        "rel_crps": value * 2,
        "rel_log_crps": value,
        "crps": 1.0,
        "n": count,
    }


def _fixture(tmp_path):
    """Run a: German table and Ebola skill; run b: Ebola skill alone."""
    a, b, cache = tmp_path / "a", tmp_path / "b", tmp_path / "cache"
    for n in (200, 400):
        _settings(a, f"n{n}", n)
    _settings(b, "n200", 200)
    rows = []
    for level in GERMAN:
        rows += [
            _german(level, "randomwalknowcast", "zero-shot", 0, 1.0),
            _german(level, "foundation_zeroshot", "zero-shot", 0, 1.1),
            _german(level, "foundation_zeroshot", "n200", 200, 0.95),
            _german(level, "foundation_zeroshot", "n400", 400, 0.8),
        ]
    # A validation loss row and another rule's: never in the overview.
    rows.append({**_german("all", "", "n400", 400, 9.0), "study": "held_out"})
    rows.append({**_german("national", "foundation_zeroshot", "n400", 400, 9.0),
                 "rule": "other"})  # fmt: skip
    _csv(a / "reports" / "checkpoint-scores.csv", GERMAN_COLUMNS, rows)
    _csv(
        a / "scores" / "ebola-skill" / "n400.csv",
        EBOLA_COLUMNS,
        [
            _ebola(lv, m, v)
            for lv in ("all", "national", "provinces")
            for m, v in (("randomwalknowcast", 1.0), ("n400", 0.7))
        ],
    )
    _csv(
        b / "scores" / "ebola-skill" / "n200.csv",
        EBOLA_COLUMNS,
        [
            _ebola(lv, m, v)
            for lv in ("all", "national", "provinces")
            for m, v in (("randomwalknowcast", 1.0), ("n200", 1.3))
        ],
    )
    _csv(
        cache / "ebola-skill" / "reference.csv",
        EBOLA_COLUMNS,
        [
            _ebola(lv, m, v)
            for lv in ("all", "national", "provinces")
            for m, v in (
                ("randomwalknowcast", 1.0),
                ("foundation_zeroshot", 1.2),
            )
        ],
    )
    rs = [
        runs.make_run("a", a, label="run a", colour="#111111", live=True),
        runs.make_run("b", b, label="run b", colour="#222222"),
    ]
    refs = runs.load_references(
        [
            {
                "key": "zero",
                "label": "Zero-shot",
                "colour": "#333333",
                "model": "^foundation_zeroshot$",
                "checkpoint": "zero-shot",
            },
            {
                "key": "rw",
                "label": "randomwalknowcast",
                "colour": "#444444",
                "model": "^randomwalknowcast$",
            },
        ],
        [],
    )
    return rs, refs, cache


def _payload(tmp_path, cache=None):
    rs, refs, got = _fixture(tmp_path)
    return overview.payload(rs, refs, cache or got, [], "R")


def test_the_groups_are_the_tables_levels_in_order(tmp_path):
    got = _payload(tmp_path)
    assert [g["key"] for g in got["groups"]] == [
        "validation",
        "germany:national",
        "germany:age",
        "germany:states",
        "ebola:national",
        "ebola:provinces",
    ]
    # Health zones are not scored in the Ebola tables: no group.
    assert not any("zone" in g["label"].lower() for g in got["groups"])


def test_one_value_per_group_and_model(tmp_path):
    got = _payload(tmp_path)["values"]
    assert got["germany:national"] == {
        "rw": [1.0, 30],
        "zero": [1.1, 30],
        "a#200": [0.95, 30],
        "a#400": [0.8, 30],
    }
    assert got["ebola:provinces"] == {
        "rw": [1.0, 21],
        "zero": [1.2, 21],
        "a#400": [0.7, 21],
        "b#200": [1.3, 21],
    }


VALIDATION_COLUMNS = [
    "run",
    "checkpoint",
    "outbreaks",
    "model",
    "horizons",
    "level",
    "n",
    "wis",
    "rel_wis",
    "rel_log_wis_random_walk",
    "n_random_walk",
]


def _validation(folder, rows, columns=VALIDATION_COLUMNS):
    """Write a run's validation table: (model, n, value) at every horizon.

    Each with a nowcast row and a national one, never the overview's.
    """
    out = []
    for model, n, value in rows:
        row = {
            "run": folder.name,
            "checkpoint": f"n{n}" if n else "zero-shot",
            "outbreaks": n,
            "model": model,
            "horizons": "all",
            "level": "all",
            "n": 90,
            "wis": 3.0,
            "rel_wis": 5.0,
            "rel_log_wis_random_walk": value,
            "n_random_walk": 80,
        }
        out += [
            {**row, "horizons": "nowcast", "rel_log_wis_random_walk": 7.0},
            {**row, "level": "national", "rel_log_wis_random_walk": 8.0},
            row,
        ]
    path = folder / "reports" / "validation-scores.csv"
    _csv(path, columns, [{c: r[c] for c in columns} for r in out])


def test_the_validation_group_is_read_from_each_run_s_table(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    _validation(
        tmp_path / "a",
        [
            ("randomwalknowcast", 0, 1.0),
            ("foundation_zeroshot", 0, 1.4),
            ("foundation", 200, 0.9),
            ("foundation", 400, 0.6),
        ],
    )
    rs[1] = dataclasses.replace(rs[1], size="tiny")
    _validation(
        tmp_path / "b",
        [
            ("randomwalknowcast", 0, 1.0),
            ("foundation_zeroshot", 0, 1.5),
            ("foundation", 200, 1.2),
        ],
    )
    got = overview.payload(rs, refs, cache, [], "R")
    # On every horizon, over all levels, with the forecasts shared with
    # the random walk nowcast; each size's zero-shot its own.
    assert got["values"]["validation"] == {
        "rw": [1.0, 80],
        "zero": [1.4, 80],
        "a#200": [0.9, 80],
        "a#400": [0.6, 80],
        "zero@tiny": [1.5, 80],
        "b#200": [1.2, 80],
    }
    (group,) = [g for g in got["groups"] if g["key"] == "validation"]
    assert group["missing"] == ""
    assert "WIS" in group["score"]
    assert "log" in group["score"]


def test_a_validation_table_without_the_random_walk_says_why(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    _validation(
        tmp_path / "a",
        [("foundation_zeroshot", 0, 1.4), ("foundation", 200, 0.9)],
        VALIDATION_COLUMNS[:-2],
    )
    got = overview.payload(rs, refs, cache, [], "R")
    (group,) = [g for g in got["groups"] if g["key"] == "validation"]
    assert "random walk" in group["missing"]
    assert "validation" not in got["values"]


def test_the_random_walk_is_1_in_every_group_with_scores(tmp_path):
    got = _payload(tmp_path)
    for g in got["groups"]:
        if not g["missing"]:
            assert got["values"][g["key"]]["rw"][0] == 1.0
    assert got["reference"] == "rw"


def test_a_model_missing_a_group_is_missing_there(tmp_path):
    got = _payload(tmp_path)["values"]
    for level in GERMAN:
        assert "b#200" not in got[f"germany:{level}"]
    assert "b#200" in got["ebola:national"]


def test_a_group_with_no_table_is_missing_and_says_why(tmp_path):
    rs, refs, _ = _fixture(tmp_path)
    got = overview.payload(rs, refs, tmp_path / "none", [], "R")
    by = {g["key"]: g for g in got["groups"]}
    assert by["validation"]["missing"] == overview.NO_TABLE
    assert by["germany:national"]["missing"] == ""
    # The Ebola groups still have each run's skill tables.
    assert by["ebola:national"]["missing"] == ""
    shutil.rmtree(tmp_path / "a" / "scores")
    shutil.rmtree(tmp_path / "b" / "scores")
    got = overview.payload(rs, refs, tmp_path / "none", [], "R")
    by = {g["key"]: g for g in got["groups"]}
    assert by["ebola:national"]["missing"] == overview.NO_TABLE
    assert "ebola:national" not in got["values"]


def test_a_zero_shot_at_another_size_is_its_sized_series(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    shutil.copy(
        cache / "ebola-skill" / "reference.csv",
        cache / "ebola-skill" / "reference-tiny.csv",
    )
    got = overview.payload(rs, refs, cache, [], "R")
    assert "zero@tiny" in got["values"]["ebola:national"]
    assert "rw" in got["values"]["ebola:national"]
    assert "Zero-shot tiny" in got["series"]["zero@tiny"]["label"]


def test_the_cached_score_table_s_rows_count_too(tmp_path):
    _rs, refs, cache = _fixture(tmp_path)
    rows = [
        {
            **_german(
                "national", "foundation_zeroshot", "slots-a00400", 400, 0.5
            ),
            "rule": "R",
        },
        {**_german("national", "randomwalknowcast", "zero-shot", 0, 1.0)},
    ]
    shutil.rmtree(tmp_path / "a" / "reports")
    got = overview.payload(
        [runs.make_run("a", tmp_path / "a", label="run a", colour="#1")],
        refs,
        cache,
        [{k: str(v) for k, v in r.items()} for r in rows],
        "R",
    )
    assert got["values"]["germany:national"] == {
        "rw": [1.0, 30],
        "a#400": [0.5, 30],
    }


def test_the_page_has_the_overview_near_the_top_and_in_the_public_copy(
    tmp_path,
):
    from test_workflow_dashboard_page import _machine

    ctx = _machine(tmp_path)
    built = page.build(ctx)
    assert "id=overview" in built
    assert "id=ovdata" in built
    assert built.index("id=overview") < built.index("id=loss")
    assert "overview" not in page.LIVE_ONLY
    ctx.public = True
    assert "id=ovdata" in page.build(ctx)


needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="needs node"
)


def _node(fn, *args):
    script = (
        "const m=require(process.argv[1]);"
        f"console.log(JSON.stringify(m.{fn}(...JSON.parse(process.argv[2]))))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(JS / "overview.js"), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def _ids(bars):
    return [m["id"] for m in bars["models"]]


@needs_node
def test_the_selector_and_checkpoint_picks_change_the_bars(tmp_path):
    data = _payload(tmp_path)
    # Each run at its latest scored checkpoint, then the references on.
    got = _node("overviewBars", data, ["a", "b", "rw"], {})
    assert _ids(got) == ["a#400", "b#200", "rw"]
    # The nowcasts' checkpoint picker chooses a run's checkpoints.
    got = _node("overviewBars", data, ["a", "rw"], {"a": [200, 400]})
    assert _ids(got) == ["a#200", "a#400", "rw"]
    got = _node("overviewBars", data, ["b", "zero"], {})
    assert _ids(got) == ["b#200", "zero"]


@needs_node
def test_a_model_missing_a_group_has_no_bar_there(tmp_path):
    data = _payload(tmp_path)
    got = _node("overviewBars", data, ["b", "rw"], {})
    b = got["models"][0]
    assert b["values"]["germany:national"] is None
    assert b["values"]["ebola:national"] == [1.3, 21]
    assert got["models"][1]["values"]["germany:national"] == [1.0, 30]


@needs_node
def test_the_log_axis_has_many_ticks_and_1():
    got = _node("logTicks", 0.6, 1.4)
    assert 1 in got
    assert len(got) >= 5
    assert got == sorted(got)
    assert all(0.6 <= t <= 1.4 for t in got)


@needs_node
@pytest.mark.parametrize(
    ("lo", "hi"), [(0.93, 1.07), (0.86, 1.6), (0.3, 1.2), (0.05, 30)]
)
def test_the_log_axis_has_ticks_to_read_at_any_range(lo, hi):
    got = _node("logTicks", lo, hi)
    assert 1 in got
    assert 7 <= len(got) <= 23
    # No two so near that their labels run into each other.
    gaps = [math.log(b / a) for a, b in itertools.pairwise(got)]
    assert min(gaps) >= 0.04 * math.log(hi / lo)


VARIANT = "foundation_baselinenowcast"


def _with_variant(tmp_path):
    """Return the payload with run a's variant, before its own rows."""
    rs, refs, cache = _fixture(tmp_path)
    path = tmp_path / "a" / "reports" / "checkpoint-scores.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    more = [
        _german("national", labels.base_model(VARIANT), f"n{n}", n, v)
        for n, v in ((200, 0.6), (400, 0.5))
    ]
    more.append(_german("national", "a_team", "n400", 400, 0.1))
    _csv(path, GERMAN_COLUMNS, more + rows)
    return overview.payload(rs, refs, cache, [], "R")


def test_a_run_s_variant_is_not_its_own_model(tmp_path):
    got = _with_variant(tmp_path)
    national = got["values"]["germany:national"]
    assert national["a#400"] == [0.8, 30]
    assert national[f"{VARIANT}/a#400"] == [0.5, 30]
    # A model of neither kind is not shown.
    assert not any(v[0] == 0.1 for v in national.values())
    (variant,) = got["variants"]
    assert variant["key"] == f"{VARIANT}/a"
    assert variant["of"] == "a"
    assert variant["checkpoints"] == {
        f"{VARIANT}:a00200": 200,
        f"{VARIANT}:a00400": 400,
    }


def test_a_cached_variant_row_is_not_the_run_s_own_model(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    shutil.rmtree(tmp_path / "a" / "reports")
    row = _german(
        "national", labels.base_model(VARIANT), "slots-a00400", 400, 0.5
    )
    rows = [{k: str(v) for k, v in row.items()}]
    got = overview.payload(rs, refs, cache, rows, "R")
    assert got["values"]["germany:national"] == {f"{VARIANT}/a#400": [0.5, 30]}


@needs_node
def test_the_selector_shows_a_run_s_variant(tmp_path):
    data = _with_variant(tmp_path)
    key = f"{VARIANT}/a"
    # Its entry: at the run's chosen checkpoints, whether the run is on.
    assert _ids(_node("overviewBars", data, [key], {})) == [f"{key}#400"]
    got = _node("overviewBars", data, ["a", key], {"a": [200]})
    assert _ids(got) == ["a#200", f"{key}#200"]
    # One checkpoint's own entry, and both without repeating a bar.
    one = f"{VARIANT}:a00200"
    assert _ids(_node("overviewBars", data, [one], {})) == [f"{key}#200"]
    got = _node("overviewBars", data, [key, one], {"a": [200]})
    assert _ids(got) == [f"{key}#200"]


def test_each_group_names_its_score(tmp_path):
    by = {g["key"]: g["score"] for g in _payload(tmp_path)["groups"]}
    assert "WIS" in by["germany:age"]
    assert "CRPS" in by["ebola:national"]
    assert "log" in by["germany:age"]
    assert "log" in by["ebola:national"]
