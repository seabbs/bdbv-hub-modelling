"""The overview: relative skill across the validation set, Germany and Ebola.

One value per group and model, each the model's pairwise relative WIS
on the log scale (CRPS for Ebola's samples) against the random walk
nowcast, from the score tables the workflow writes. A group with no
table is missing; a model with no score in a group is missing there.
"""

import csv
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
    "horizons",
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
        "horizons": "all",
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


def test_the_groups_are_the_means_then_the_tables_levels(tmp_path):
    got = _payload(tmp_path)
    assert [g["key"] for g in got["groups"] if g["row"] == 0] == [
        "overall",
        "validation",
        "germany",
        "ebola",
    ]
    assert [g["key"] for g in got["groups"] if g["row"] == 1] == [
        "germany:national:daily",
        "germany:national",
        "germany:age:daily",
        "germany:age",
        "germany:states:daily",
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
    # No validation rows given: no random walk nowcast to scale to.
    assert "random walk" in by["validation"]["missing"]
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
    # Its buttons choose a run's checkpoints.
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
    assert "Germany by age" in by["germany"]
    assert "geometric mean" in by["overall"]


def test_a_mean_is_the_geometric_mean_of_every_part(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    table = tmp_path / "a" / "scores" / "ebola-skill" / "n400.csv"
    parts = (("national", 0.5), ("provinces", 0.8))
    _csv(table, EBOLA_COLUMNS, [_ebola(lv, "n400", v) for lv, v in parts])
    rows = {"a": [_validation("foundation", "n400", 400, 0.9)]}
    data = overview.payload(rs, refs, cache, [], "R", rows)
    got = data["values"]
    assert got["ebola"]["a#400"] == [round(0.4**0.5, 4), 42]
    assert got["germany"]["a#400"] == [0.8, 90]
    want = (0.9 * 0.8 * 0.4**0.5) ** (1 / 3)
    assert math.isclose(got["overall"]["a#400"][0], want, abs_tol=1e-3)
    # Run b has no German scores, and a#200 no Ebola ones: no mean.
    assert "b#200" not in got["germany"]
    assert "a#200" not in got["ebola"]
    assert list(got["overall"]) == ["a#400"]


def test_the_absolute_scores_have_their_own_values(tmp_path):
    got = _payload(tmp_path)
    # The fixture's absolute relative scores are twice its log-scale ones.
    assert got["natural"]["germany:national"]["a#400"] == [1.6, 30]
    assert got["natural"]["ebola:provinces"]["b#200"] == [2.6, 21]
    assert got["natural"]["germany"]["a#400"] == [1.6, 90]


@needs_node
def test_the_scale_switch_picks_the_values(tmp_path):
    data = _payload(tmp_path)
    key = "germany:national"
    assert _node("overviewView", data, "log")["values"][key]["a#400"][0] == 0.8
    assert _node("overviewView", data, "abs")["values"][key]["a#400"][0] == 1.6


@needs_node
def test_nowcasts_and_forecasts_have_their_own_values(tmp_path, monkeypatch):
    rs, refs, cache = _fixture(tmp_path)
    row = _german("national", "foundation_zeroshot", "n200", 200, 0.6)
    split = [{**row, "horizons": h, "rel_log_wis": v}
             for h, v in (("nowcast", 0.5), ("forecast", 0.7))]  # fmt: skip
    monkeypatch.setattr(overview.partial, "german", lambda *_: split)
    rows = {
        "b": [
            {**_validation("foundation", "n200", 200, v), "horizons": h}
            for h, v in (("all", 0.8), ("nowcast", 0.9), ("forecast", 0.7))
        ]
    }
    data = overview.payload(rs, refs, cache, [], "R", rows)
    for part, german, synthetic in (
        ("nowcast", 0.5, 0.9),
        ("forecast", 0.7, 0.7),
    ):
        got = _node("overviewPart", data, part)["values"]
        assert got["germany:national"]["b#200"][0] == german
        assert got["validation"]["b#200"][0] == synthetic
    assert data["values"]["validation"]["b#200"][0] == 0.8
    assert _node("overviewPart", data, "all")["values"] == data["values"]


def test_a_table_with_no_horizons_is_the_nowcasts(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    path = tmp_path / "a" / "reports" / "checkpoint-scores.csv"
    path.write_text(path.read_text().replace(",all\n", ",\n").replace(
        ",all\r\n", ",\r\n"))  # fmt: skip
    got = overview.payload(rs, refs, cache, [], "R")
    assert "germany:national" not in got["values"]
    nowcast = got["horizons"]["nowcast"]["values"]
    assert nowcast["germany:national"]["a#400"] == [0.8, 30]


ON_NOWCAST = "model:foundation_zeroshot_baselinenowcast"


@needs_node
def test_values_can_be_relative_to_zero_shot_on_a_nowcast(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    path = tmp_path / "a" / "reports" / "checkpoint-scores.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    rows += [
        _german(lv, "foundation_zeroshot_baselinenowcast", "zero-shot", 0, 0.5)
        for lv in GERMAN
    ]
    _csv(path, GERMAN_COLUMNS, rows)
    data = overview.payload(rs, refs, cache, [], "R")
    assert data["bases"] == ["rw", ON_NOWCAST]
    got = _node("overviewView", data, "log", ON_NOWCAST)
    assert got["reference"] == ON_NOWCAST
    assert got["values"]["germany:national"]["a#400"] == [1.6, 30]
    assert got["values"]["germany:national"]["rw"] == [2.0, 30]
    # These Ebola tables have no value for it: nothing to scale to.
    assert "ebola:national" not in got["values"]


@needs_node
def test_the_scores_themselves_have_their_parts(tmp_path, monkeypatch):
    rs, refs, cache = _fixture(tmp_path)
    parts = {"dispersion": 1.0, "overprediction": 0.0, "underprediction": 3.0}
    row = {
        **_german("national", "foundation_zeroshot", "n400", 400, 0.6),
        **parts,
        **{f"log_{k}": v / 10 for k, v in parts.items()},
        "wis": 4.0,
        "log_wis": 0.4,
    }
    monkeypatch.setattr(overview.partial, "german", lambda *_: [row])
    data = overview.payload(rs, refs, cache, [], "R")
    assert [p for p, _ in data["parts"]] == list(labels.WIS_PART_STACK)
    got = _node("overviewScores", data, "abs")
    national = got["values"]["germany:national"]
    assert national["a#400"] == [4.0, 30, [3.0, 1.0, 0.0]]
    log = _node("overviewScores", data, "log")["values"]
    assert log["germany:national"]["a#400"] == [0.4, 30, [0.3, 0.1, 0.0]]
    # A CRPS has no parts, and a mean of levels no score of its own.
    assert got["values"]["ebola:national"]["a#400"] == [1.0, 21, None]
    assert not {g["key"] for g in got["groups"]} & set(overview.MEANS)


@needs_node
def test_german_daily_counts_and_7_day_sums_are_their_own_groups(
    tmp_path, monkeypatch
):
    rs, refs, cache = _fixture(tmp_path)
    rows = [
        {
            **_german(level, "foundation_zeroshot", "n400", 400, value),
            "target": target,
            "horizons": part,
            "wis": value * 4,
            "log_wis": value * 3,
        }
        for level in GERMAN
        for target, value in (("daily", 2.0), ("7day", 0.6), ("other", 9.0))
        for part in overview.HORIZONS
    ]
    monkeypatch.setattr(overview.partial, "german", lambda *_: rows)
    data = overview.payload(rs[1:], refs, cache, [], "R")
    names = {g["key"]: g["label"] for g in data["groups"]}
    assert names["germany:national:daily"] == "Germany national, daily"
    assert names["germany:national"] == "Germany national, 7-day"
    for part in overview.HORIZONS:
        view = _node("overviewPart", data, part)
        scores = _node("overviewScores", view, "log")["values"]
        for level in GERMAN:
            daily, sums = f"germany:{level}:daily", f"germany:{level}"
            assert view["values"][daily] == {"b#400": [2.0, 30]}
            assert view["values"][sums] == {"b#400": [0.6, 30]}
            assert scores[daily]["b#400"][0] == 6.0
            assert scores[sums]["b#400"][0] == 1.8
        # The mean is over the 7-day sums alone, and says so.
        assert view["values"]["germany"] == {"b#400": [0.6, 90]}
    assert names["germany"] == "Germany mean, 7-day"
    by = {g["key"]: g["score"] for g in data["groups"]}
    assert "daily" not in by["germany"]
    assert "7-day" in by["overall"]


def test_a_row_with_no_target_is_the_7_day_sums(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    path = tmp_path / "a" / "reports" / "checkpoint-scores.csv"
    path.write_text(path.read_text().replace(",7day,", ",,"))
    got = overview.payload(rs, refs, cache, [], "R")["values"]
    assert got["germany:national"]["a#400"] == [0.8, 30]
    assert "germany:national:daily" not in got


@needs_node
def test_groups_are_wide_enough_for_their_names():
    for width in (300, 640, 900):
        assert width / _node("overviewFit", 8, 1, width)["per"] >= 84


@needs_node
def test_a_run_can_show_its_last_few_checkpoints(tmp_path):
    data = _payload(tmp_path)
    assert _node("overviewChosen", data, "a", {}, 2) == [200, 400]
    assert _node("overviewChosen", data, "b", {}, 2) == [200]
    assert _node("overviewChosen", data, "a", {}, "all") == [200, 400]
    # Its own picks come first.
    assert _node("overviewChosen", data, "a", {"a": [200]}, "all") == [200]


def _validation(model, checkpoint, n, walk):
    return {"level": "all", "horizons": "all", "model": model,
            "checkpoint": checkpoint, "outbreaks": n, "rel_wis": 5.0,
            "rel_wis_walk": walk * 2, "rel_log_wis_walk": walk,
            "n": 12}  # fmt: skip


def test_the_validation_set_is_scaled_to_the_random_walk(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    rows = {
        "a": [
            _validation("foundation", "n200", 200, 0.7),
            _validation("foundation_zeroshot", "zero-shot", 0, 0.9),
            _validation("randomwalknowcast", "zero-shot", 0, 1.0),
            {**_validation("foundation", "n400", 400, 9), "level": "places"},
        ],
        # Scored before the random walk nowcast had been.
        "b": [_validation("foundation", "n200", 200, float("nan"))],
    }
    got = overview.payload(rs, refs, cache, [], "R", rows)
    assert got["values"]["validation"] == {
        "a#200": [0.7, 12],
        "zero": [0.9, 12],
        "rw": [1.0, 12],
    }


def test_a_run_with_no_table_shows_its_finished_units(tmp_path, monkeypatch):
    rs, refs, cache = _fixture(tmp_path)
    row = {**_german("national", "foundation_zeroshot", "n200", 200, 0.6)}
    seen = []

    def german(folder, *_):
        seen.append(folder.name)
        return [row]

    monkeypatch.setattr(overview.partial, "german", german)
    got = overview.payload(rs, refs, cache, [], "R")["values"]
    assert got["germany:national"]["b#200"][0] == 0.6
    # A run with its own table takes its relative scores from that alone.
    assert got["germany:national"]["a#200"][0] == 0.95
    assert seen == ["a", "b"]


@needs_node
def test_a_run_s_buttons_are_its_scored_checkpoints(tmp_path):
    data = _payload(tmp_path)
    assert _node("overviewChecks", data, "a") == [200, 400]
    assert _node("overviewChecks", data, "b") == [200]
    # One scored in a single group so far has its button too.
    data["values"]["validation"] = {"b#800": [0.8, 5]}
    assert _node("overviewChecks", data, "b") == [200, 800]
    assert _node("overviewChecks", data, "none") == []


@needs_node
def test_a_run_shows_its_latest_checkpoint_until_one_is_picked(tmp_path):
    data = _payload(tmp_path)
    assert _node("overviewChosen", data, "a", {}) == [400]
    assert _node("overviewChosen", data, "a", {"a": [400, 200]}) == [200, 400]
    # A pick kept from another run's page, not scored here, is dropped.
    assert _node("overviewChosen", data, "a", {"a": [9]}) == [400]


def test_the_section_has_a_place_for_the_buttons(tmp_path):
    rs, refs, cache = _fixture(tmp_path)
    assert "id=ovck" in overview.section(rs, refs, cache, [], "R")


@needs_node
def test_groups_wrap_so_bars_stay_wide_as_models_are_added():
    few = _node("overviewFit", 9, 3, 900)
    many = _node("overviewFit", 9, 20, 900)
    assert few["per"] == 9
    assert many["per"] < 9
    for groups, models, width in itertools.product(
        (1, 4, 9), (0, 1, 3, 12, 40), (300, 900, 1600)
    ):
        got = _node("overviewFit", groups, models, width)
        assert 1 <= got["per"] <= groups
        # The bars of a group never run into the next one's.
        assert got["bar"] * models <= width / got["per"]
        # Bars go under their least width only where one group fills a row.
        assert got["bar"] >= 10 or got["per"] == 1
