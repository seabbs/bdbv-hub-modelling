from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def sh():
    from nowcasteval import score_history

    return score_history


def test_source_sha_is_read_from_main_deploys_only(sh) -> None:
    sha = "0996814" + "0" * 33
    msg = f"Deploying to gh-pages from @ seabbs/bdbv-hub-modelling@{sha} 🚀"
    assert sh.source_sha(msg) == sha
    assert sh.source_sha("Deploy preview for PR 102 🛫") is None
    assert sh.source_sha("Remove preview for PR 93 🛬") is None


def _summary() -> dict[str, object]:
    # Models: randomwalk (baseline), good, "as reported".
    # Places: CD (national), CD-IT and CD-NK (provinces).
    # Rows: model, origin, release, place, week, crps, cov50; `horizons`
    # gives each row's horizon.
    return {
        "models": [
            {"name": "randomwalk"},
            {"name": "good"},
            {"name": "as reported"},
        ],
        "baseline": 0,
        "metrics": [
            {"key": "crps", "relative": True},
            {"key": "coverage_50", "relative": False},
        ],
        "origins": ["2026-10-24", "2026-10-31"],
        "releases": ["2026-11-01"],
        "weeks": ["2026-10-24"],
        "places": [
            {"id": "CD", "pool": "national"},
            {"id": "CD-IT", "pool": "provinces"},
            {"id": "CD-NK", "pool": "provinces"},
        ],
        "rows": [
            [0, 0, 0, 0, 0, 10.0, 1.0],
            [0, 1, 0, 0, 0, 30.0, 0.0],
            [1, 0, 0, 0, 0, 5.0, 1.0],
            [1, 1, 0, 0, 0, 30.0, 1.0],
            [0, 0, 0, 1, 0, 4.0, 1.0],
            [1, 0, 0, 1, 0, 2.0, 0.0],
            # No baseline forecast for CD-NK: left out.
            [1, 0, 0, 2, 0, 100.0, 0.0],
            [2, 0, 0, 0, 0, 1.0, 1.0],
        ],
        "horizons": [0, 1, 0, 1, 0, 0, 0, 0],
    }


def _full(df):
    """Every forecast, over all horizons."""
    return df.loc[(df["split"] == "week 2026-10-24") & ~df["common"]]


def test_history_flags_changes_in_what_is_scored(sh) -> None:
    base = _summary()
    later = _summary()
    later["origins"] = ["2026-10-31", "2026-11-07"]
    # Same origins and releases, but fewer of good's forecasts scored.
    fewer = _summary()
    fewer["origins"] = later["origins"]
    keep = [r[:2] != [1, 1] for r in fewer["rows"]]
    fewer["rows"] = [r for r, k in zip(fewer["rows"], keep, strict=True) if k]
    fewer["horizons"] = [
        h for h, k in zip(fewer["horizons"], keep, strict=True) if k
    ]
    deploys = [
        ("a" * 40, "2026-11-04T10:00:00+00:00", "p1", "latest", base),
        ("a" * 40, "2026-11-04T11:00:00+00:00", "p2", "latest", base),
        ("b" * 40, "2026-11-05T10:00:00+00:00", "p3", "latest", later),
        ("c" * 40, "2026-11-06T10:00:00+00:00", "p4", "latest", fewer),
    ]
    every = _full(sh.history(deploys))
    out = every.loc[every["baseline"] == "randomwalk"]
    first = out.loc[(out["model"] == "good") & (out["pool"] == "national")]
    assert list(first["source_sha"].str[:1]) == ["a", "a", "b", "c"]
    assert list(first["origins"])[2] == "2026-10-31;2026-11-07"
    assert list(first["break"]) == [True, False, True, True]
    assert list(first["releases"]) == ["2026-11-01"] * 4
    # The baseline's forecasts are unchanged at the last deploy.
    rw = out.loc[(out["model"] == "randomwalk") & (out["pool"] == "national")]
    assert list(rw["break"]) == [True, False, True, False]
    # Relative to good, whose forecasts changed, randomwalk breaks too.
    vs_good = every.loc[
        (every["baseline"] == "good")
        & (every["model"] == "randomwalk")
        & (every["pool"] == "national")
    ]
    assert list(vs_good["break"]) == [True, False, True, True]


def test_history_splits_by_target_week(sh) -> None:
    out = sh.history([("a" * 40, "t", "p1", "latest", _summary())])
    out = out.loc[
        ~out["common"]
        & (out["baseline"] == "randomwalk")
        & (out["model"] == "good")
        & (out["pool"] == "national")
    ].set_index("split")
    assert set(out.index) == {"week 2026-10-24"}
    assert out.loc["week 2026-10-24", "rel_crps"] == pytest.approx(35 / 40)


def _good_national(df):
    keep = (
        (df["split"] == "week 2026-10-24")
        & (df["baseline"] == "randomwalk")
        & (df["model"] == "good")
        & (df["pool"] == "national")
    )
    return df.loc[keep]


def test_common_forecasts_keep_the_scored_set_fixed(sh) -> None:
    more = _summary()
    # A third origin, scored by both, and good's first forecast refitted.
    more["origins"] = ["2026-10-24", "2026-10-31", "2026-11-07"]
    more["rows"] = [*more["rows"], [0, 2, 0, 0, 0, 8.0, 1.0]]
    more["rows"].append([1, 2, 0, 0, 0, 2.0, 1.0])
    more["rows"][2] = [1, 0, 0, 0, 0, 7.0, 1.0]
    more["horizons"] = [*more["horizons"], 0, 0]
    out = _good_national(
        sh.history(
            [
                ("a" * 40, "t1", "p1", "latest", _summary()),
                ("b" * 40, "t2", "p2", "latest", more),
            ]
        )
    )
    full = out.loc[~out["common"]]
    common = out.loc[out["common"]]
    assert list(full["n"]) == [2, 3]
    assert list(common["n"]) == [2, 2]
    assert list(common["crps"]) == pytest.approx([17.5, 18.5])
    assert list(common["break"]) == [True, False]


def test_common_window_starts_after_the_last_disjoint_deploy(sh) -> None:
    moved = _summary()
    moved["origins"] = ["2026-11-14", "2026-11-21"]
    out = _good_national(
        sh.history(
            [
                ("a" * 40, "t1", "p1", "latest", _summary()),
                ("b" * 40, "t2", "p2", "latest", _summary()),
                ("c" * 40, "t3", "p3", "latest", moved),
            ]
        )
    )
    common = out.loc[out["common"]]
    assert list(common["source_sha"].str[:1]) == ["c"]
    assert list(common["n"]) == [2]


def test_baselines_can_be_restricted(sh) -> None:
    out = sh.history(
        [("a" * 40, "t", "p1", "latest", _summary())], baselines=["randomwalk"]
    )
    assert set(out["baseline"]) == {"randomwalk"}


def test_repeated_deploys_of_a_commit_keep_the_latest(sh) -> None:
    first = ("a" * 40, "t1", "p1", "latest", _summary())
    again = ("a" * 40, "t2", "p2", "latest", _summary())
    other = ("b" * 40, "t3", "p3", "latest", _summary())
    kept = sh.latest_per_commit([first, again, other])
    assert [d[2] for d in kept] == ["p2", "p3"]


def test_current_build_is_read_from_its_figures(sh, tmp_path: Path) -> None:
    (tmp_path / "scoresummary-backtest-complete.json").write_text(
        json.dumps(_summary())
    )
    out = list(sh.current_deploys(tmp_path, "c" * 40, "2026-11-09T16:00"))
    assert [(d[0], d[2], d[3]) for d in out] == [("c" * 40, "", "complete")]


def test_score_history_imports_pandas_only() -> None:
    code = (
        "import sys\n"
        "import nowcasteval.score_history\n"
        "print(any(m.startswith(('bdbvhub', 'nowcastrenewal')) "
        "for m in sys.modules), 'jax' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "False"]


def test_common_window_keeps_the_most_forecast_deploys(sh) -> None:
    # B adds four national forecasts by both models: B alone has 7
    # common forecasts (7 forecast-deploys) and A to B 3 (6), so the
    # window is B alone.
    more = _summary()
    more["origins"] = [f"2026-1{i}-01" for i in range(6)]
    more["origins"][:2] = ["2026-10-24", "2026-10-31"]
    for o in (2, 3, 4, 5):
        more["rows"].append([0, o, 0, 0, 0, 8.0, 1.0])
        more["rows"].append([1, o, 0, 0, 0, 4.0, 1.0])
        more["horizons"] += [0, 0]
    out = _good_national(
        sh.history(
            [
                ("a" * 40, "t1", "p1", "latest", _summary()),
                ("b" * 40, "t2", "p2", "latest", more),
            ]
        )
    )
    common = out.loc[out["common"]]
    assert list(common["source_sha"].str[:1]) == ["b"]
    assert list(common["n"]) == [6]


def _new_week():
    """A deploy that adds week 2026-10-31, forecast by both models."""
    later = _summary()
    later["weeks"] = ["2026-10-24", "2026-10-31"]
    later["rows"].append([0, 1, 0, 0, 1, 6.0, 1.0])
    later["rows"].append([1, 1, 0, 0, 1, 3.0, 1.0])
    later["horizons"] += [2, 2]
    return later


def test_each_target_week_has_its_own_common_window(sh) -> None:
    out = sh.history(
        [
            ("a" * 40, "t1", "p1", "latest", _summary()),
            ("b" * 40, "t2", "p2", "latest", _new_week()),
        ]
    )
    good = out.loc[
        out["common"]
        & (out["baseline"] == "randomwalk")
        & (out["model"] == "good")
        & (out["pool"] == "national")
    ]
    old = good.loc[good["split"] == "week 2026-10-24"]
    new = good.loc[good["split"] == "week 2026-10-31"]
    assert list(old["source_sha"].str[:1]) == ["a", "b"]
    assert list(old["n"]) == [2, 2]
    assert list(new["source_sha"].str[:1]) == ["b"]
    assert list(new["rel_crps"]) == pytest.approx([0.5])


def test_common_sets_are_found_per_target(sh) -> None:
    out = sh.history(
        [
            ("a" * 40, "t1", "p1", "latest", _summary()),
            ("a" * 40, "t1", "p1", "complete", _summary()),
        ]
    )
    common = out.loc[out["common"]]
    assert set(common["target"]) == {"latest", "complete"}


def test_deploys_scored_by_wis_have_no_crps(sh) -> None:
    # Deploys before the switch to CRPS carry WIS only, which is not
    # relabelled: their CRPS is missing.
    new = _summary()
    old = json.loads(json.dumps(new).replace('"crps"', '"wis"'))
    hist = sh.history(
        [
            ("a" * 40, "2026-11-04T10:00:00+00:00", "p1", "latest", old),
            ("b" * 40, "2026-11-05T10:00:00+00:00", "p2", "latest", new),
        ]
    )
    good = hist.loc[(hist["model"] == "good") & (hist["pool"] == "national")]
    crps = good.groupby("source_sha")["rel_crps"]
    assert crps.count()["a" * 40] == 0
    assert crps.count()["b" * 40] > 0


def test_the_command_writes_this_build_s_scores(
    sh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sh, "walk", lambda _ref: [])
    (tmp_path / "scoresummary-backtest-latest.json").write_text(
        json.dumps(_summary())
    )
    out = tmp_path / "history.csv"
    sh.main(["--current", str(tmp_path), "--out", str(out)])
    assert out.read_text().startswith("deploy_time")
