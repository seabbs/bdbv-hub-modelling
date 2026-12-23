"""The comparison with Mantis 2 (`scripts/mantis_comparison.py`)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "mantis_comparison.py"


@pytest.fixture(scope="module")
def script():
    """Return the script as a module."""
    spec = importlib.util.spec_from_file_location("mantis_comparison", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(model: str, wis: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "study": "ebola",
            "model": model,
            "group": "ebola",
            "vintage": "2026-11-01",
            "location": "CD",
            "level": "national",
            "target_end_date": ["2026-10-31", "2026-11-07", "2026-11-14"][
                : len(wis)
            ],
            "horizon": [0, 1, 2][: len(wis)],
            "wis": wis,
            "log_wis": [w / 10 for w in wis],
            "coverage_50": 1.0,
            "coverage_90": 1.0,
        }
    )


def test_scores_are_relative_on_the_forecasts_every_model_made(script):
    scores = pd.concat(
        [
            _scores("randomwalknowcast", [2.0, 4.0, 100.0]),
            _scores("mantis2_complete", [1.0, 8.0]),
        ]
    )
    out = script.table(scores).set_index(["part", "model"])
    # The third week has no Mantis 2 forecast, so no model's counts.
    assert out.loc[("all", "mantis2_complete"), "n"] == 2
    assert out.loc[("all", "mantis2_complete"), "rel_wis"] == 9 / 6
    assert out.loc[("nowcast", "mantis2_complete"), "rel_log_wis"] == 0.5
    assert out.loc[("forecast", "mantis2_complete"), "rel_log_wis"] == 2
    assert (out.xs("randomwalknowcast", level="model")["rel_wis"] == 1).all()


def test_the_markdown_table_has_a_row_for_each_model(script):
    scores = pd.concat([_scores(m, [2.0, 4.0]) for m in script.names()])
    text = script.markdown(script.table(scores))
    lines = text.splitlines()
    assert len(lines) == 2 + len(script.names())
    assert lines[2].startswith("| Random walk nowcast | Triangle | 1.00")


def test_a_model_a_study_lacks_has_an_empty_cell(script):
    ebola = [_scores(m, [2.0]) for m in script.names()[:2]]
    germany = _scores(script.names()[0], [2.0]).assign(study="germany")
    text = script.markdown(script.table(pd.concat([*ebola, germany])))
    assert text.splitlines()[-1].endswith("1.00 / 1.00 |  |")


@pytest.mark.parametrize(
    ("first", "week"),
    [("2026-02-14", 7), ("2021-01-02", 52), ("2021-01-09", 1)],
)
def test_mantis_starts_at_the_first_week_of_the_history(script, first, week):
    model = script.build("mantis2_complete", {})
    history = pd.DataFrame({"target_end_date": ["2021-03-06", first]})
    if first > "2021-03-06":
        history = history.iloc[1:]
    task = SimpleNamespace(target_history=history)
    assert script.dated(model, task).checkpoint.start_week == week
    other = script.build("chronos2_complete", {})
    assert script.dated(other, task) is other


def test_no_forecasts_leave_a_note_in_place_of_the_table(
    script, tmp_path, monkeypatch
):
    table = tmp_path / "table.md"
    out = tmp_path / "scores.csv"
    monkeypatch.setattr(
        "sys.argv",
        [str(SCRIPT), "score", "--out", str(out), "--table", str(table)],
    )
    script.main()
    assert table.read_text() == script.WAITING
    assert out.is_file()
