"""The lag pattern comparison (`scripts/lag_patterns.py`)."""

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "lag_patterns.py"


@pytest.fixture(scope="module")
def script():
    """Return the script as a module."""
    spec = importlib.util.spec_from_file_location("lag_patterns", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(pattern: str, wis: list[float], series: int) -> pd.DataFrame:
    n = len(wis)
    return pd.DataFrame(
        {
            "study": "ebola",
            "model": pattern,
            "group": "ebola",
            "vintage": ["2026-10-29", "2026-11-05", "2026-11-12"][:n],
            "location": "CD",
            "level": "national",
            "target_end_date": "2026-11-14",
            "wis": wis,
            "log_wis": [w / 10 for w in wis],
            "coverage_50": 1.0,
            "coverage_90": 1.0,
            "series": series,
            "seconds": 1.0,
        }
    )


def test_scores_are_relative_to_every_lag_on_shared_forecasts(script):
    scores = pd.concat(
        [_scores("all", [2.0, 4.0, 90.0], 44), _scores("merge", [1.0, 8.0], 8)]
    )
    out = script.table(scores).set_index(["level", "pattern"])
    # The third date has no merged forecast, so no pattern's counts.
    assert out.loc[("all", "merge"), "n"] == 2
    assert out.loc[("all", "merge"), "rel_wis"] == 9 / 6
    assert out.loc[("all", "all"), "rel_wis_low"] == 1
    assert out.loc[("all", "merge"), "rel_wis_low"] == 0.5
    assert out.loc[("all", "merge"), "rel_wis_high"] == 2


def test_the_table_gives_each_patterns_share_of_the_series(script):
    scores = pd.concat(
        [_scores("all", [2.0, 4.0], 44), _scores("merge", [1.0, 8.0], 11)]
    )
    lines = script.markdown(script.table(scores)).splitlines()
    assert len(lines) == 2 + len(script.PATTERNS)
    assert lines[2] == "| Every lag | 1.00 / 1.00 / 100% |"
    assert lines[-2].endswith("/ 1.50 / 25% |")
    assert lines[-1].endswith("|  |")


def test_dates_are_spread_over_the_whole_period(script):
    assert script._spread(range(9), 3) == [0, 4, 8]
    assert script._spread(range(2), 3) == [0, 1]
    assert script._spread(range(4), None) == [0, 1, 2, 3]
