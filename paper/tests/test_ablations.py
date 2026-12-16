"""The ablations on the held-out test data and both case studies: each
run's reported checkpoint forecasts as the fine-tuned model does, and the
paper quotes it relative to the fine-tuned model."""

from pathlib import Path

import pandas as pd
import pytest

from paperfigs.checkpoints import ABLATIONS, ablation_model, drop_ablations
from paperpipe.ablations import relabel
from paperpipe.outputs import ablation_table, score_tables
from paperpipe.summary import PENDING, study_summary

SPLIT = pd.Timestamp("2022-02-10")
SCORES = {
    "randomwalknowcast": 2.0,
    "foundation": 1.0,
    "foundation_nobiases": 1.2,
    "foundation_withinplace": 1.1,
    "foundation_parentchild": 0.9,
    "foundation_nodelays": 1.5,
}


def _scores(models: dict[str, float] = SCORES) -> pd.DataFrame:
    rows = []
    for model, score in models.items():
        for origin in ("2022-01-10", "2022-03-10"):
            for location, stratum in (("DE", "all"), ("DE-BY", "all")):
                held = origin >= "2022-02-10"
                rows.append(
                    {
                        "study": "germany",
                        "model": model,
                        "location": location,
                        "stratum": stratum,
                        "origin_date": pd.Timestamp(origin),
                        "target_date": pd.Timestamp(origin),
                        "horizon": 0,
                        "metric": "wis",
                        # Only the held-out rows hold ablation forecasts.
                        "score": score if held else 1.0,
                        "log_score": 0.1,
                        "bias": 0.0,
                        "coverage_50": 1.0,
                        "coverage_95": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_each_ablation_has_its_own_model_name() -> None:
    assert ABLATIONS == ("nobiases", "withinplace", "parentchild", "nodelays")
    assert [ablation_model(a) for a in ABLATIONS] == [
        "foundation_nobiases",
        "foundation_withinplace",
        "foundation_parentchild",
        "foundation_nodelays",
    ]


def test_an_ablation_s_forecasts_take_its_name() -> None:
    # The run's reported checkpoint forecasts as the fine-tuned model
    # (`foundation`, or `foundation_complete` without delays).
    frame = pd.DataFrame(
        {"model": ["foundation_complete"] * 2, "value": [1, 2]}
    )
    out = relabel(frame, "nodelays", "foundation_complete")
    assert out["model"].unique().tolist() == ["foundation_nodelays"]
    assert out["value"].tolist() == [1, 2]


def test_an_ablation_keeps_only_the_model_it_forecasts_as() -> None:
    # A checkpoint's German unit holds each model fine-tuned on
    # simulations: only the one the ablation forecasts as is kept.
    frame = pd.DataFrame(
        {
            "model": ["foundation", "foundation_baselinenowcast"],
            "value": [1, 2],
        }
    )
    out = relabel(frame, "nobiases", "foundation")
    assert out["model"].tolist() == ["foundation_nobiases"]
    assert out["value"].tolist() == [1]


def test_an_ablation_file_without_its_model_fails() -> None:
    frame = pd.DataFrame({"model": ["randomwalknowcast"]})
    with pytest.raises(ValueError, match="foundation"):
        relabel(frame, "nobiases", "foundation")


def test_ablations_are_dropped_from_the_other_outputs() -> None:
    df = pd.DataFrame({"model": list(SCORES)})
    assert drop_ablations(df)["model"].tolist() == [
        "randomwalknowcast",
        "foundation",
    ]


def test_each_ablation_is_scored_relative_to_the_fine_tuned_model() -> None:
    table = ablation_table(_scores(), SPLIT)
    held = table.loc[table["period"] == "held out"].set_index("model")
    assert set(held.index) == {"foundation", *map(ablation_model, ABLATIONS)}
    assert held.loc["foundation", "rel_score"] == pytest.approx(1.0)
    assert held.loc["foundation_nobiases", "rel_score"] == pytest.approx(1.2)
    assert held.loc["foundation_nodelays", "rel_score"] == pytest.approx(1.5)


def test_without_ablation_forecasts_the_table_is_empty() -> None:
    plain = {
        m: s
        for m, s in SCORES.items()
        if m in ("foundation", "randomwalknowcast")
    }
    assert ablation_table(_scores(plain), SPLIT).empty


def test_score_tables_write_the_ablations_apart_from_the_main_table(
    tmp_path: Path,
) -> None:
    locations = pd.DataFrame({"location": ["DE"], "delay_days": [40]})
    written = score_tables(
        "germany",
        _scores(),
        locations,
        tmp_path / "main",
        tmp_path / "si",
        split=SPLIT,
    )
    assert tmp_path / "si" / "germany-ablations.csv" in written
    ablations = pd.read_csv(tmp_path / "si" / "germany-ablations.csv")
    assert "foundation_nodelays" in set(ablations["model"])
    main = pd.read_csv(tmp_path / "main" / "germany-scores.csv")
    assert set(main["model"]) == {"randomwalknowcast", "foundation"}


def test_the_summary_quotes_each_ablation_on_the_scored_part() -> None:
    table = ablation_table(_scores(), SPLIT)
    main = pd.DataFrame(
        {
            "model": ["randomwalknowcast", "foundation"],
            "rel_score": [1.0, 0.5],
            "period": ["held out", "held out"],
        }
    )
    out = study_summary(
        {"study": "germany", "source": "real"}, main, ablations=table
    )
    assert out["ablations"] == {
        "nobiases": 1.2,
        "withinplace": 1.1,
        "parentchild": 0.9,
        "nodelays": 1.5,
    }


def test_the_summary_says_an_ablation_is_pending_without_scores() -> None:
    main = pd.DataFrame({"model": ["randomwalknowcast"], "rel_score": [1.0]})
    out = study_summary({"study": "synthetic", "source": "real"}, main)
    assert out["ablations"] == dict.fromkeys(ABLATIONS, PENDING)
