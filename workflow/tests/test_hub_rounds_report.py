"""The hub rounds report scores every round, past weeks and ahead apart."""

import base64
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
REF = "seabbs-rwnowcast (submitted)"
MINE = "seabbs-renewal (submitted)"
RERUN = "renewalbvd (current code)"
ROUNDS = ("2026-11-07", "2026-11-14", "2026-11-21")


@pytest.fixture
def report():
    pytest.importorskip("bdbvhub")
    path = ROOT / "workflow" / "scripts" / "hub_rounds_report.py"
    spec = importlib.util.spec_from_file_location("hub_rounds_report", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(ahead=("2026-11-07",)):
    """Scores of 3 models and a small team; weeks ahead in `ahead` only."""
    import pandas as pd

    size = {REF: 1.0, MINE: 2.0, RERUN: 0.5, "Team-small": 0.1}
    rows = []
    for model, scale in size.items():
        for r, ref in enumerate(ROUNDS):
            for h in (-2, -1, 0, 1):
                if h >= 0 and ref not in ahead:
                    continue
                for p in range(30):
                    if model == "Team-small" and (p > 1 or r > 0):
                        continue
                    week = pd.Timestamp(ref) + pd.Timedelta(weeks=h)
                    rows.append(
                        {
                            "model": model,
                            "reference_date": ref,
                            "truth_vintage": "2026-12-20",
                            "location": f"CD-{p:02d}",
                            "target_end_date": f"{week:%Y-%m-%d}",
                            "horizon": h,
                            # Worse on past weeks, better ahead.
                            "wis": (1 + p) * (scale if h < 0 else 1 / scale),
                            "log_wis": scale,
                            "coverage_50": 0.5,
                            "coverage_90": 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_past_weeks_and_weeks_ahead_are_pairwise_skill_apart(report):
    from nowcasteval.scoring import pairwise_skill

    scores = _scores()
    tab = report.pairwise(scores, REF)
    assert set(tab["weeks"]) == {"Weeks ahead", "Past weeks"}
    assert set(tab["scale"]) == {"provinces"}
    for weeks, keep in (
        ("Weeks ahead", scores["horizon"] >= 0),
        ("Past weeks", scores["horizon"] < 0),
    ):
        part = scores.loc[keep & (scores["model"] != "Team-small")]
        want = pairwise_skill(
            part, REF, metrics=("wis", "log_wis"), match_on=report.MATCH
        ).set_index("model")
        got = tab.loc[tab["weeks"] == weeks].set_index("model")
        for m in (REF, MINE, RERUN):
            for k in ("wis", "log_wis"):
                assert got.loc[m, f"relative_{k}"] == pytest.approx(
                    want.loc[m, f"relative_{k}"], rel=1e-12
                )
    past = tab.loc[tab["weeks"] == "Past weeks"].set_index("model")
    assert past.loc[MINE, "cells"] == 180
    assert past.loc[MINE, "rounds"] == 3


def test_a_model_with_few_shared_cells_is_listed_apart(report):
    tab = report.pairwise(_scores(), REF)
    small = tab.loc[tab["model"] == "Team-small"]
    assert small["relative_wis"].isna().all()
    assert dict(zip(small["weeks"], small["cells"], strict=True)) == {
        "Weeks ahead": 4,
        "Past weeks": 4,
    }
    html = report.score_tables(tab)
    ranked, apart = html.split("Too few cells", 1)
    assert "Team-small" not in ranked
    assert "Team-small (4 cells, 4 shared, 1 round)" in apart


def test_coverage_is_marked_as_each_model_s_own_cells(report):
    tab = report.pairwise(_scores(), REF)
    ranked = report.score_tables(tab).split("Too few cells", 1)[0]
    assert "<th>50% cover, own cells</th>" in ranked
    assert "<th>90% cover, own cells</th>" in ranked
    # Ranked by the pairwise score alone: best first.
    ahead = ranked.split("<h3>Past weeks</h3>")[0]
    assert ahead.index(MINE) < ahead.index(REF) < ahead.index(RERUN)


def test_no_size_or_checkpoint_is_set_by_hand():
    pytest.importorskip("bdbvhub")
    import yaml

    from bdbvhub.store.store import FALLBACK_SIZE

    config = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())
    assert set(config["hub_rounds"]) == {"rounds", "models"}
    rules = (ROOT / "workflow" / "rules" / "report.smk").read_text()
    rule = rules.split("rule hub_comparison:")[1].split("\nrule ")[0]
    assert "FALLBACK_SIZE" in rule
    for name in ("hub_rounds_report.py", "this_round_report.py"):
        text = (ROOT / "workflow" / "scripts" / name).read_text()
        assert f'"{FALLBACK_SIZE}"' not in text
        assert '"base"' not in text


def test_the_summary_says_which_weeks_are_scored(report):
    scores = _scores()
    text = report.scored_text(scores, ROUNDS)
    assert "Weeks ahead are scored in 1 round" in text
    assert "horizons 0 to 1" in text
    assert "horizons -2 to -1" in text
    none = report.scored_text(_scores(ahead=()), ROUNDS)
    assert "No week ahead is complete" in none


def test_our_models_are_summed_up_by_weeks_and_scale(report):
    html = report.ours_table(report.pairwise(_scores(), REF))
    rows = {
        r.split("</td>")[0].split("<td>")[-1]: r for r in html.split("<tr>")
    }
    # Submitted and rerun apart, each score with its cells and rounds.
    ahead, past = rows[MINE].split("</td>")[2], rows[MINE].split("</td>")[5]
    assert "0.50" in ahead
    assert "60 cells, 1 round" in ahead
    assert "2.00" in past
    assert "180 cells, 3 rounds" in past
    assert RERUN in rows
    assert "Team-small" not in html


def test_all_rounds_are_shown_and_the_last_are_a_view(report):
    import pandas as pd

    q = pd.DataFrame(
        {
            "model": ["Team", *["seabbs-renewal"] * 3],
            "reference_date": ["2026-10-31", *ROUNDS],
        }
    )
    assert report.last_rounds(q, 2) == list(ROUNDS[-2:])


def test_a_rerun_is_labelled_apart_from_what_was_submitted(report):
    assert report.label("seabbs-renewal", "submitted") == MINE
    assert report.label("renewalbvd", "real") == RERUN
    sizes = {"foundation": "tiny"}
    assert (
        report.label("foundation", "real", sizes)
        == "foundation tiny (current code)"
    )


def test_a_rerun_s_size_and_older_code_come_from_the_store(report, tmp_path):
    import pandas as pd

    from bdbvhub.store import store

    status = []
    for origin, size, current in (
        ("2026-11-01", "tiny", True),
        ("2026-11-08", "tiny", False),
    ):
        made = json.dumps({"tag": "t", "hash": "slots-a", "size": size})
        files = {
            store.CHECKPOINT_FILE: base64.b64encode(made.encode()).decode()
        }
        meta = {"model": "foundation", "origin": origin, "key": "k",
                "status": "ok", "fitted_at": "x", "commit": "c"}  # fmt: skip
        empty = pd.DataFrame()
        store.write_fit(
            tmp_path / "store",
            store.StoredFit(meta, empty, empty, empty, files),
        )
        status.append({"model": "foundation", "origin": origin, "used": "k",
                       "current": current})  # fmt: skip
    status.append({"model": "renewalbvd", "origin": "2026-11-08",
                   "used": None, "current": False})  # fmt: skip
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / store.STATUS_FILE).write_text(json.dumps(status))
    runs = report.reruns(tmp_path)
    assert report.sizes_of(runs) == {"foundation": "tiny"}
    text = report.reruns_text(runs, list(ROUNDS))
    assert "Chronos-3 tiny" in text
    assert "slots-a" in text
    # The round of 2026-11-14 stands on a fit of older code, and one of
    # renewalbvd's is missing.
    assert "older code" in text
    assert "foundation 2026-11-14" in text
    assert "renewalbvd 2026-11-14" in text


def test_reruns_are_drawn_only_where_a_hub_team_forecast(report):
    import pandas as pd

    q = pd.DataFrame(
        {
            "model": ["Team", "seabbs-renewal", "renewalbvd", "renewalbvd"],
            "source": ["hub", "submitted", "real", "real"],
            "reference_date": "2026-11-07",
            "location": ["CD", "CD-IT", "CD", "CD-IT"],
            "target_end_date": "2026-11-07",
        }
    )
    got = report.drawn(q)
    assert list(got["location"]) == ["CD", "CD-IT", "CD"]


def test_every_submitted_model_of_ours_has_a_colour(report):
    # A model newly set to submit (seabbs-foundation) is one of ours on
    # the page, coloured as its registry model, without editing the report.
    assert report.OURS["seabbs-foundation"] == "foundation"
