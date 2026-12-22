from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcasteval.nowcast import relative_crps, relative_energy
from nowcasteval.scoresummary import (
    SKILL_MATCH,
    shared_cells,
    skill_key,
    summary_html,
    summary_rows,
)
from nowcasteval.scoring import pairwise_skill

SUMMARISE = Path(__file__).parents[3] / "docs" / "javascripts" / "summarise.js"
SUMMARY_JS = SUMMARISE.with_name("scoresummary.js")
MODELS = ["randomwalk", "a", "b"]
COLOURS = dict.fromkeys(MODELS, ("#000000", "#ffffff", ""))


def _scores() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for model in MODELS:
        for origin, release in (
            ("2026-10-17", "2026-10-24"),
            ("2026-10-17", "2026-11-01"),
            ("2026-10-24", "2026-11-01"),
        ):
            for loc in ("CD", "CD-IT", "CD-NK", "CD-IT-01"):
                for week in ("2026-10-10", "2026-10-17"):
                    # randomwalk has no forecast for CD-NK in one week, so
                    # those rows of the others are not matched.
                    if model == "randomwalk" and (loc, week) == (
                        "CD-NK",
                        "2026-10-17",
                    ):
                        continue
                    rows.append(
                        {
                            "model": model,
                            "target": "reported",
                            "origin": origin,
                            "truth_vintage": release,
                            "location": loc,
                            "target_end_date": week,
                            "horizon": -1 if week == "2026-10-10" else 0,
                            "crps": rng.gamma(2, 5),
                            "log_crps": rng.gamma(2, 0.1),
                            "coverage_50": float(rng.random() < 0.5),
                            "coverage_90": float(rng.random() < 0.9),
                            "bias": rng.uniform(-1, 1),
                        }
                    )
    return pd.DataFrame(rows)


def _node(
    data: dict[str, object],
    keep: str,
    group: str | None = None,
    baseline: int | None = None,
) -> list[dict[str, object]]:
    script = (
        f"const s = require({json.dumps(str(SUMMARISE))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        f"const keep = {keep};"
        f"const b = {json.dumps(baseline)};"
        f"const g = {json.dumps(group)};"
        "process.stdout.write(JSON.stringify(s(d, keep, b, g)));"
    )
    out = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize("pool", ["national", "provinces", "zones"])
def test_browser_summary_matches_relative_crps(pool: str) -> None:
    scores = _scores()
    depth = scores["location"].str.count("-")
    scores["pool"] = depth.map({0: "national", 1: "provinces", 2: "zones"})
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    places = [i for i, p in enumerate(data["places"]) if p["pool"] == pool]
    pools = [p["id"] for p in data["pools"]]
    got = _node(
        data,
        f"function (r) {{ return {places}.includes(r[3]); }}",
        skill_key(None, f"p{pools.index(pool)}", None),
    )
    want = relative_crps(scores, by=("pool",)).set_index(["pool", "model"])
    for row in got:
        exp = want.loc[(pool, MODELS[row["model"]])]
        assert row["n"] == exp["n"]
        assert row["rel"]["crps"] == pytest.approx(exp["rel_crps"], abs=1e-3)
        assert row["rel"]["log_crps"] == pytest.approx(
            exp["rel_log_crps"], abs=1e-3
        )
        for col in ("crps", "coverage_50", "coverage_90", "bias"):
            assert row["mean"][col] == pytest.approx(exp[col], abs=1e-3)
    assert len(got) == len(MODELS)


def test_summary_rows_index_every_key() -> None:
    names = {"CD-IT": "Ituri", "CD-NK": "Nord Kivu"}
    data = summary_rows(
        _scores(), MODELS, COLOURS, names, baseline="randomwalk"
    )
    assert data["baseline"] == 0
    assert [p["id"] for p in data["pools"]] == [
        "national",
        "provinces",
        "zones",
    ]
    assert data["places"][1] == {
        "id": "CD-IT",
        "name": "Ituri",
        "pool": "provinces",
    }
    assert len(data["rows"][0]) == 5 + len(data["metrics"])
    json.dumps(data)


def test_summary_html_names_the_view_and_fallback() -> None:
    html = summary_html(
        {"latest": "x.json"}, "Scores", view="place", static="a.svg"
    )
    assert 'data-view="place"' in html
    assert "a-dark.svg#only-dark" in html


ENERGY_JS = SUMMARISE.with_name("energy.js")


def _energy() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    rows = [
        {
            "model": model,
            "origin": origin,
            "truth_vintage": release,
            "scale": scale,
            "energy": rng.gamma(2, 5),
            "log_energy": rng.gamma(2, 0.1),
        }
        for model in MODELS
        for origin, release in (
            ("2026-10-17", "2026-10-24"),
            ("2026-10-17", "2026-11-01"),
            ("2026-10-24", "2026-11-01"),
        )
        for scale in ("national", "provinces", "zones")
        # randomwalk misses one release, so it is not matched.
        if not (model == "randomwalk" and release == "2026-10-24")
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("pool", ["national", "provinces", "zones"])
def test_browser_energy_matches_relative_energy(pool: str) -> None:
    energy = _energy()
    data = summary_rows(
        _scores(), MODELS, COLOURS, {}, energy=energy, baseline="randomwalk"
    )
    ids = [p["id"] for p in data["pools"]]
    script = (
        f"const s = require({json.dumps(str(ENERGY_JS))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        f"const keep = function (r) {{ return r[3] === {ids.index(pool)}; }};"
        "process.stdout.write(JSON.stringify(s(d, keep)));"
    )
    got = json.loads(
        subprocess.run(
            ["node", "-e", script],
            input=json.dumps(data),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    want = relative_energy(energy, by=("scale",)).set_index(["scale", "model"])
    assert len(got) == len(MODELS)
    for m, row in got.items():
        exp = want.loc[(pool, MODELS[int(m)])]
        assert row["n"] == exp["n_energy"] == 2
        for col in ("energy", "log_energy"):
            assert row["rel"][col] == pytest.approx(exp[f"rel_{col}"], abs=1e-3)


def test_a_zero_baseline_gives_no_relative_score() -> None:
    scores = _scores()
    base = (scores["model"] == "randomwalk") & (scores["location"] == "CD")
    scores.loc[base, ["crps", "log_crps"]] = 0.0
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    got = _node(
        data, "function (r) { return r[3] === 0; }", skill_key(None, "x0", None)
    )
    assert data["places"][0]["id"] == "CD"
    assert all(r["rel"]["crps"] is None for r in got)
    rel = relative_crps(scores.loc[scores["location"] == "CD"])
    assert not np.isfinite(rel["rel_crps"]).any()


def test_browser_summary_by_horizon_matches_relative_crps() -> None:
    scores = _scores()
    depth = scores["location"].str.count("-")
    scores["pool"] = depth.map({0: "national", 1: "provinces", 2: "zones"})
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    places = [
        i for i, p in enumerate(data["places"]) if p["pool"] == "provinces"
    ]
    got = _node(
        data,
        f"function (r, i) {{ return {places}.includes(r[3]) && "
        "d.horizons[i] === 0; }",
        skill_key(None, "p1", 0),
    )
    want = relative_crps(scores, by=("pool", "horizon")).set_index(
        ["pool", "horizon", "model"]
    )
    assert len(got) == len(MODELS)
    for row in got:
        exp = want.loc[("provinces", 0, MODELS[row["model"]])]
        assert row["n"] == exp["n"]
        assert row["rel"]["crps"] == pytest.approx(exp["rel_crps"], abs=1e-3)


@pytest.mark.parametrize("baseline", MODELS)
def test_browser_divides_python_pairwise_skill_for_every_baseline(
    baseline: str,
) -> None:
    # The browser only divides each model's skill by the baseline's; the
    # skill is nowcasteval.scoring.pairwise_skill, so any baseline gives
    # Python's relative scores, by place and by pool.
    scores = _scores()
    drop = (scores["model"] == "a") & (scores["location"] == "CD-IT")
    scores = scores.loc[~(drop & (scores["target_end_date"] == "2026-10-10"))]
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    for i, place in enumerate(data["places"]):
        got = _node(
            data,
            f"function (r) {{ return r[3] === {i}; }}",
            skill_key(None, f"x{i}", None),
            MODELS.index(baseline),
        )
        want = pairwise_skill(
            scores.loc[scores["location"] == place["id"]],
            baseline,
            metrics=("crps", "log_crps"),
            match_on=("origin", "truth_vintage", "location", "target_end_date"),
            rounds="origin",
        ).set_index("model")
        for row in got:
            exp = want.loc[MODELS[row["model"]]]
            for k in ("crps", "log_crps"):
                assert row["rel"][k] == pytest.approx(
                    exp[f"relative_{k}"], rel=1e-8
                )


def test_summary_html_offers_a_map_only_when_given_one() -> None:
    srcs = {"latest": "x.json"}
    assert 'data-map="m.geojson"' in summary_html(
        srcs, "Scores", view="place", map_src="m.geojson"
    )
    assert "data-map" not in summary_html(srcs, "Scores", view="place")


def test_summary_html_lists_each_target_in_order() -> None:
    html = summary_html({"complete": "c.json", "latest": "l.json"}, "Scores")
    assert (
        """data-targets='{"complete": "c.json", "latest": "l.json"}'""" in html
    )


def _node_with(
    js: Path, data: dict[str, object], keep: str, baseline: int
) -> object:
    script = (
        f"const s = require({json.dumps(str(js))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        f"const keep = {keep};"
        f"process.stdout.write(JSON.stringify(s(d, keep, {baseline})));"
    )
    out = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.parametrize("pool", ["national", "provinces", "zones"])
def test_browser_summary_takes_any_model_as_the_baseline(pool: str) -> None:
    # "a" has no forecast for one place and week, so the matched set, n
    # and the means move with the baseline, not only the relative scores.
    scores = _scores()
    drop = (scores["model"] == "a") & (scores["location"] == "CD-IT")
    drop &= scores["target_end_date"] == "2026-10-10"
    scores = scores.loc[~drop]
    depth = scores["location"].str.count("-")
    scores["pool"] = depth.map({0: "national", 1: "provinces", 2: "zones"})
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    places = [i for i, p in enumerate(data["places"]) if p["pool"] == pool]
    keep = f"function (r) {{ return {places}.includes(r[3]); }}"
    pools = [p["id"] for p in data["pools"]]
    got = _node(
        data,
        keep,
        skill_key(None, f"p{pools.index(pool)}", None),
        MODELS.index("a"),
    )
    assert isinstance(got, list)
    want = relative_crps(scores, by=("pool",), baseline="a").set_index(
        ["pool", "model"]
    )
    assert len(got) == len(MODELS)
    for row in got:
        exp = want.loc[(pool, MODELS[row["model"]])]
        assert row["n"] == exp["n"]
        assert row["rel"]["crps"] == pytest.approx(exp["rel_crps"], abs=1e-3)
        assert row["rel"]["log_crps"] == pytest.approx(
            exp["rel_log_crps"], abs=1e-3
        )
        for col in ("crps", "coverage_50", "coverage_90", "bias"):
            assert row["mean"][col] == pytest.approx(exp[col], abs=1e-3)


@pytest.mark.parametrize("pool", ["national", "provinces", "zones"])
def test_browser_energy_takes_any_model_as_the_baseline(pool: str) -> None:
    energy = _energy()
    data = summary_rows(
        _scores(), MODELS, COLOURS, {}, energy=energy, baseline="randomwalk"
    )
    ids = [p["id"] for p in data["pools"]]
    keep = f"function (r) {{ return r[3] === {ids.index(pool)}; }}"
    got = _node_with(ENERGY_JS, data, keep, MODELS.index("b"))
    assert isinstance(got, dict)
    want = relative_energy(energy, by=("scale",), baseline="b").set_index(
        ["scale", "model"]
    )
    assert len(got) == len(MODELS)
    for m, row in got.items():
        exp = want.loc[(pool, MODELS[int(m)])]
        assert row["n"] == exp["n_energy"]
        for col in ("energy", "log_energy"):
            assert row["rel"][col] == pytest.approx(exp[f"rel_{col}"], abs=1e-3)


def test_a_zero_energy_baseline_gives_no_relative_score() -> None:
    energy = _energy()
    energy.loc[energy["model"] == "a", ["energy", "log_energy"]] = 0.0
    data = summary_rows(
        _scores(), MODELS, COLOURS, {}, energy=energy, baseline="randomwalk"
    )
    got = _node_with(ENERGY_JS, data, "function () { return true; }", 1)
    assert isinstance(got, dict)
    assert all(r["rel"]["energy"] is None for r in got.values())
    rel = relative_energy(energy, by=(), baseline="a")
    assert rel["rel_energy"].isna().all()


def _node_rounds(
    data: dict[str, object], rounds: str, group: str | None = None
) -> list[dict[str, object]]:
    """Summarise in node over the rounds (origin indices, or null) given."""
    script = (
        f"const s = require({json.dumps(str(SUMMARISE))});"
        "const d = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        f"const g = {json.dumps(group)};"
        "const keep = s.inRounds("
        f"{rounds});"
        "const nat = (r, i) => keep(r, i) && r[3] === 0;"
        "process.stdout.write(JSON.stringify(s(d, nat, null, g)));"
    )
    out = subprocess.run(
        ["node", "-e", script],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def _check_against(got: list[dict[str, object]], scores: pd.DataFrame) -> None:
    # The national pool (place 0, CD).
    want = relative_crps(
        scores.loc[scores["location"] == "CD"], by=()
    ).set_index("model")
    assert len(got) == len(MODELS)
    for row in got:
        exp = want.loc[MODELS[row["model"]]]
        assert row["n"] == exp["n"]
        assert row["rel"]["crps"] == pytest.approx(exp["rel_crps"], abs=1e-6)
        for col in ("crps", "coverage_50", "coverage_90", "bias"):
            assert row["mean"][col] == pytest.approx(exp[col], abs=1e-6)


def test_one_round_scores_as_that_round_alone() -> None:
    scores = _scores()
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    first = data["origins"].index("2026-10-24")
    got = _node_rounds(data, f"[{first}]", skill_key(first, "p0", None))
    alone = scores.loc[scores["origin"] == "2026-10-24"]
    _check_against(got, alone)
    # One round, one release, CD and 2 weeks.
    assert {row["n"] for row in got} == {2}


def test_several_rounds_have_means_but_no_relative_scores() -> None:
    # Relative scores are computed per round and over every round only.
    scores = _scores()
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    both = [data["origins"].index(o) for o in ("2026-10-17", "2026-10-24")]
    got = _node_rounds(data, json.dumps(both))
    assert all(r["rel"]["crps"] is None for r in got)
    assert {row["n"] for row in got} == {6}


def test_all_rounds_keeps_every_row() -> None:
    scores = _scores()
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    _check_against(
        _node_rounds(data, "null", skill_key(None, "p0", None)), scores
    )


@pytest.mark.parametrize(
    ("baseline", "partial"),
    # randomwalk lacks one CD-NK week, which "a" and "b" have; "b" lacks
    # one CD-IT week, so it has as many forecasts as randomwalk.
    [("randomwalk", set()), ("a", {"b", "randomwalk"})],
)
def test_browser_summary_puts_a_model_lacking_cells_apart(
    baseline: str, partial: set[str]
) -> None:
    # A model with fewer forecasts of its own than the baseline is marked
    # partial so its row is not read beside the others.
    scores = _scores()
    drop = (scores["model"] == "b") & (scores["location"] == "CD-IT")
    drop &= scores["target_end_date"] == "2026-10-10"
    scores = scores.loc[~drop]
    data = summary_rows(scores, MODELS, COLOURS, {}, baseline="randomwalk")
    places = [i for i, p in enumerate(data["places"]) if p["pool"] != "zones"]
    keep = f"function (r) {{ return {places}.includes(r[3]); }}"
    got = _node(data, keep, None, MODELS.index(baseline))
    rows = {MODELS[r["model"]]: r for r in got}
    base_n = rows[baseline]["n"]
    assert all(r["cells"] == base_n for r in got)
    assert {m for m, r in rows.items() if r["partial"]} == partial
    assert all(rows[m]["n"] < base_n for m in partial)
    assert all(r["n"] >= base_n for m, r in rows.items() if m not in partial)


def test_bdbv_summaries_and_labels_say_crps() -> None:
    from nowcasteval.checks import _METRICS
    from nowcasteval.plots import _METRIC_LABELS
    from nowcasteval.scorechart import OVERALL_METRICS
    from nowcasteval.scoresummary import SUMMARY_METRICS

    keys = {m[0]: m[1] for m in SUMMARY_METRICS}
    assert keys["crps"] == "CRPS"
    assert keys["log_crps"] == "CRPS on the log scale"
    assert "wis" not in keys
    assert "log_wis" not in keys
    assert OVERALL_METRICS["rel_crps"][0] == "Relative CRPS"
    assert OVERALL_METRICS["rel_log_crps"][0] == (
        "Relative CRPS on the log scale"
    )
    assert not any("wis" in k for k in OVERALL_METRICS)
    assert _METRIC_LABELS["crps"] == "Mean CRPS"
    assert _METRIC_LABELS["log_crps"] == "Mean CRPS, log scale"
    assert set(_METRICS) == {"crps", "log_crps", "coverage_90"}
    assert not any("WIS" in v for v in _METRICS.values())


def _by_weeks(scores: pd.DataFrame, **more: object) -> dict[str, object]:
    return summary_rows(
        scores,
        MODELS,
        COLOURS,
        {},
        baseline="randomwalk",
        week_groups={"Weeks ahead": (0, None), "Past weeks": (None, -1)},
        round_groups={"Last round": ["2026-10-24"]},
        **more,
    )


@pytest.mark.parametrize(
    ("weeks", "horizon"), [("Weeks ahead", 0), ("Past weeks", -1)]
)
@pytest.mark.parametrize("last", [False, True])
def test_browser_summary_by_week_and_round_group(
    weeks: str, horizon: int, last: bool
) -> None:
    # The past weeks and the weeks ahead are scored apart, over every
    # round or a group of rounds, by pairwise_skill on those cells.
    scores = _scores()
    data = _by_weeks(scores)
    group = data["week_groups"][
        [w["label"] for w in data["week_groups"]].index(weeks)
    ]
    assert group["horizons"] == [horizon]
    assert [g["label"] for g in data["round_groups"]] == ["Last round"]
    rounds = data["round_groups"][0]["rounds"]
    assert [data["origins"][i] for i in rounds] == ["2026-10-24"]
    w = data["week_groups"].index(group)
    pool = [p["id"] for p in data["pools"]].index("provinces")
    places = [
        i for i, p in enumerate(data["places"]) if p["pool"] == "provinces"
    ]
    got = _node(
        data,
        f"function (r, i) {{ return {places}.includes(r[3]) && "
        f"d.horizons[i] === {horizon} && "
        f"({json.dumps(not last)} || {rounds}.includes(r[1])); }}",
        skill_key("g0" if last else None, f"p{pool}", f"w{w}"),
    )
    keep = scores["location"].isin(["CD-IT", "CD-NK"])
    keep &= scores["horizon"] == horizon
    if last:
        keep &= scores["origin"] == "2026-10-24"
    want = pairwise_skill(
        scores.loc[keep],
        "randomwalk",
        metrics=("crps", "log_crps"),
        match_on=SKILL_MATCH,
        rounds="origin",
    ).set_index("model")
    assert len(got) == len(MODELS)
    for row in got:
        exp = want.loc[MODELS[row["model"]]]
        assert row["n"] == exp["n"]
        for k in ("crps", "log_crps"):
            assert row["rel"][k] == pytest.approx(
                exp[f"relative_{k}"], rel=1e-8
            )


def test_a_model_with_too_few_shared_cells_has_no_relative_score() -> None:
    # "b" keeps one national cell of the baseline's: it is left out before
    # the models are paired, so it moves no other model's skill either.
    scores = _scores()
    few = (scores["model"] == "b") & (scores["location"] == "CD")
    scores = scores.drop(scores.index[few][1:])
    data = _by_weeks(scores, min_cells={"national": 2})
    assert data["min_cells"] == {"national": 2}
    skill = data["skill"][skill_key(None, "p0", None)]["crps"]
    assert skill[MODELS.index("b")] is None
    want = pairwise_skill(
        scores.loc[(scores["location"] == "CD") & (scores["model"] != "b")],
        "randomwalk",
        metrics=("crps",),
        match_on=SKILL_MATCH,
        rounds="origin",
    ).set_index("model")
    assert skill[MODELS.index("a")] == pytest.approx(
        want.loc["a", "skill_crps"]
    )
    # A scale with no minimum keeps every model.
    assert None not in data["skill"][skill_key(None, "p1", None)]["crps"]


def test_shared_cells_are_those_the_baseline_also_has() -> None:
    scores = _scores()
    got = shared_cells(scores, "randomwalk", ["location"])
    assert got.index.equals(scores.index)
    by = got.groupby([scores["model"], scores["location"]]).first()
    # randomwalk lacks one week of CD-NK, in all 3 origins and releases.
    assert by[("a", "CD-NK")] == 3
    assert by[("a", "CD")] == 6


def test_no_groups_leave_the_summary_as_it_was() -> None:
    data = summary_rows(_scores(), MODELS, COLOURS, {}, baseline="randomwalk")
    assert not {"week_groups", "round_groups", "min_cells"} & set(data)
    assert not [k for k in data["skill"] if "w" in k or "g" in k]


def test_week_groups_leave_out_scores_over_every_week() -> None:
    # An energy score is over all of a forecast's horizons, so it cannot
    # be read beside scores by group of weeks.
    with pytest.raises(ValueError, match="every horizon"):
        summary_rows(
            _scores(),
            MODELS,
            COLOURS,
            {},
            baseline="a",
            energy=pd.DataFrame(),
            week_groups={"Weeks ahead": (0, None)},
        )


def _score_note(data: dict[str, object]) -> str:
    """The note scoresummary.js shows above its chart."""
    script = f"""
      global.window = {{ bdbvToggles: {{ h: null }} }};
      global.document = {{ addEventListener: function () {{}} }};
      require({json.dumps(str(SUMMARY_JS))});
      console.log(window.bdbvScoreNote({json.dumps(data)}, 0));
    """
    return subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    ).stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_note_says_raw_means_are_not_comparable() -> None:
    data: dict[str, object] = {
        "models": [{"name": "a"}],
        "baseline": 0,
        "pools": [{"id": "zones", "label": "Health zones"}],
    }
    assert "not comparable" not in _score_note(data)
    note = _score_note({**data, "min_cells": {"zones": 50}})
    assert "pairwise relative skill" in note
    assert "at least 50 (health zones) cells" in note
    assert (
        "Means, coverage and bias are over each model's own cells, so they "
        "are not comparable between models that forecast different cells"
        in note
    )


def test_no_view_pools_the_groups_of_weeks() -> None:
    assert "All weeks" not in SUMMARY_JS.read_text()
