"""The model cards' scores (`workflow/scripts/card_scores.py`).

`workflow/huggingface-scores.csv` holds the published checkpoints' scores
on development data, which `release-hf` reads (`huggingface.scores`).
"""

import importlib.util
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("nowcastgermany")

from flowlib import runs  # noqa: E402

from nowcastfoundation import checkpoints, modelcard  # noqa: E402
from nowcastgermany.evaluation import load_germany_config  # noqa: E402

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="module")
def script():
    path = ROOT / "workflow" / "scripts" / "card_scores.py"
    spec = importlib.util.spec_from_file_location("card_scores", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def table():
    scores = runs.load_config()["huggingface"]["scores"]
    return pd.read_csv(ROOT / scores)


def test_the_scores_are_of_published_checkpoints(table):
    published = {
        p.hash.removeprefix("slots-") for p in checkpoints.PUBLISHED.values()
    }
    assert set(table["hash"]) <= published
    assert set(modelcard.SCORE_COLUMNS) <= set(table)
    assert not table["relative"].isna().any()


def test_no_held_out_german_date_is_scored(table):
    config = load_germany_config(
        ROOT / "packages/nowcastgermany/config/germany.toml"
    )
    german = table[table["study"].str.contains("German")]
    assert len(german)
    assert (german["last_origin"] < str(config.split_date)).all()


def _unit(model, values, origins=("2026-10-17", "2026-12-06")):
    """Quantile rows of a model, a nowcast and a forecast a release."""
    return pd.DataFrame(
        [
            {
                "model": model,
                "origin": origin,
                "location": "CD",
                "target_end_date": f"{origin}+{h}",
                "horizon": h,
                "quantile": q,
                "value": v,
                "truth": 10.0,
            }
            for origin in origins
            for h in (-7, 7)
            for q, v in zip((0.25, 0.5, 0.75), values, strict=True)
        ]
    )


def test_ebola_scores_are_relative_on_shared_retrospective_rounds(script):
    rows = pd.concat(
        [
            _unit("foundation", (10, 12, 14)),
            _unit("foundation_zeroshot", (10, 14, 18)),
            _unit("randomwalknowcast", (10, 11, 12)),
        ]
    )
    got = script.ebola(script.ebola_cells(rows, before="2026-12-05"))
    count = got[got["scale"] == "count"].set_index(["part", "reference"])
    assert count.loc[("nowcast", modelcard.RANDOM_WALK), "relative"] == 2
    assert count.loc[("forecast", modelcard.RAW), "relative"] == 0.5
    # The prospective release is left out.
    assert set(got["last_origin"]) == {"2026-10-17"}
    assert set(got["origins"]) == {1}


def test_a_reference_with_no_forecasts_has_no_row(script):
    rows = pd.concat(
        [
            _unit("foundation", (10, 12, 14)),
            _unit("randomwalknowcast", (10, 11, 12)),
        ]
    )
    got = script.ebola(script.ebola_cells(rows, before="2026-12-05"))
    assert set(got["reference"]) == {modelcard.RANDOM_WALK}


def test_the_date_with_most_of_the_error_is_named(script):
    rows = pd.concat(
        [
            _unit("foundation", (10, 30, 50), ["2026-10-17"]),
            _unit("foundation", (10, 11, 12), ["2026-10-24"]),
            _unit("randomwalknowcast", (10, 11, 12), ["2026-10-17"]),
            _unit("randomwalknowcast", (10, 11, 12), ["2026-10-24"]),
        ]
    )
    cells = script.ebola_cells(rows, before="2026-12-05")
    text = script.national_dates(cells)
    assert (
        "National forecasts are 2 scores from 2 releases, with 95% of this "
        "model's error from the release of 2026-10-17."
    ) in text
