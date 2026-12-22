"""Each checkpoint's WIS on the validation simulations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paperfigs.scores import relative_scores, summarise_scores
from paperpipe.validation import (
    COLUMNS,
    HORIZON_PARTS,
    check_seeds,
    synthetic_level,
    validation_rows,
)


def test_each_synthetic_location_has_its_level() -> None:
    assert synthetic_level("33300-0001_CD") == "national"
    assert synthetic_level("33300-0001_CD-01") == "places"
    assert synthetic_level("33300-0001_CD-A2") == "age groups"
    assert synthetic_level("33300-0001_CD-01-A2") == "places by age"


def test_the_held_out_test_seeds_are_never_scored() -> None:
    check_seeds([33300, 33301], held_out=[33800, 33801])
    with pytest.raises(ValueError, match="33800"):
        check_seeds([33300, 33800], held_out=[33800, 33801])


def _scores(model: str, wis: float) -> pd.DataFrame:
    rows = []
    for location in ("1_CD", "1_CD-01"):
        for horizon in (-7, 0, 7, 21, 35):
            rows.append(
                {
                    "study": "synthetic",
                    "model": model,
                    "metric": "wis",
                    "location": location,
                    "stratum": "all",
                    "origin_date": "2026-01-03",
                    "target_date": "2026-01-03",
                    "horizon": horizon,
                    "score": wis * (2 if horizon > 0 else 1),
                    "log_score": 0.1,
                    "bias": 0.0,
                    "coverage_50": 1.0,
                    "coverage_90": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_a_checkpoint_is_scored_as_the_paper_scores_real_data() -> None:
    base = _scores("foundation_zeroshot", 2.0)
    tuned = _scores("foundation", 1.0)
    out = validation_rows(tuned, base, "finetuned", "n1600", 1600)
    assert set(out["horizons"]) == set(HORIZON_PARTS)
    assert set(out["level"]) == {"all", "national", "places"}
    assert {"wis", "rel_wis", "coverage_50", "coverage_90", "n"} <= set(
        out.columns
    )
    one = out.loc[(out["horizons"] == "all") & (out["level"] == "all")]
    tuned_row = one.loc[one["checkpoint"] == "n1600"].iloc[0]
    assert tuned_row["rel_wis"] == pytest.approx(0.5)
    assert tuned_row["outbreaks"] == 1600
    assert tuned_row["run"] == "finetuned"
    # Zero-shot is the reference, at 0 simulations.
    zero = one.loc[one["checkpoint"] == "zero-shot"].iloc[0]
    assert zero["rel_wis"] == pytest.approx(1.0)
    assert zero["outbreaks"] == 0
    # Forecasts reach four weeks: the 35-day rows are left out.
    fc = out.loc[
        (out["horizons"] == "forecast")
        & (out["level"] == "all")
        & (out["checkpoint"] == "n1600")
    ].iloc[0]
    assert fc["n"] == 4
    now = out.loc[
        (out["horizons"] == "nowcast")
        & (out["level"] == "national")
        & (out["checkpoint"] == "n1600")
    ].iloc[0]
    assert now["n"] == 2
    assert now["wis"] == pytest.approx(1.0)


def test_the_step_refuses_the_held_out_test_seeds(tmp_path) -> None:
    from paperpipe.__main__ import main

    with pytest.raises(ValueError, match="33800"):
        main(
            [
                "validation-scores",
                "--run-name",
                "finetuned",
                "--base",
                str(tmp_path / "base.csv.gz"),
                "--checkpoint",
                f"n100=100={tmp_path / 'n100.csv.gz'}",
                "--seeds",
                "33300",
                "33800",
                "--held-out-seeds",
                "33800",
                "--out",
                str(tmp_path / "out.csv"),
            ]
        )


def _runner_file(tmp_path, name: str, model: str, value: float):
    """A synthetic runner output of one outbreak, as run_synthetic writes."""
    from test_synthetic_runner import _Constant, _counts

    from paperdata import synthetic_runner as runner
    from paperdata.synthetic import outputs

    counts = runner.hub_codes(_counts(("P01", "P02")))
    settings = pd.DataFrame({"outbreak": ["9-0001"], "n_places": [2]})
    path = tmp_path / f"{name}.csv.gz"
    runner.evaluate(counts, [_Constant(model, value)], 2, 20).to_csv(
        path, index=False
    )
    _, obs, factors = outputs(path)
    runner.observation_table(counts, "9-0001", 2).to_csv(obs, index=False)
    runner.factor_table(counts, settings).to_csv(factors, index=False)
    return path


def test_a_checkpoint_s_runner_forecasts_are_scored_end_to_end(
    tmp_path,
) -> None:
    from paperpipe.__main__ import main

    base = _runner_file(tmp_path, "base", "foundation_zeroshot", 3.0)
    tuned = _runner_file(tmp_path, "n100", "foundation", 10.0)
    out = tmp_path / "validation-scores.csv"
    main(
        [
            "validation-scores",
            "--run-name",
            "finetuned",
            "--base",
            str(base),
            "--checkpoint",
            f"n100=100={tuned}",
            "--seeds",
            "9",
            "--out",
            str(out),
        ]
    )
    rows = pd.read_csv(out)
    assert set(rows["checkpoint"]) == {"zero-shot", "n100"}
    assert set(rows["horizons"]) == set(HORIZON_PARTS)
    assert {"all", "national", "places"} <= set(rows["level"])
    one = rows.loc[
        (rows["checkpoint"] == "n100")
        & (rows["horizons"] == "all")
        & (rows["level"] == "all")
    ].iloc[0]
    assert one["wis"] > 0
    assert one["rel_wis"] > 0
    assert 0 <= one["coverage_90"] <= 1


def _layouts_file(tmp_path, name: str, model: str, value: float):
    """A runner output of one outbreak with a further layout's rows.

    The weekly rows again as `7day`, with their observations, so both
    are scorable.
    """
    from paperdata.synthetic import outputs

    path = _runner_file(tmp_path, name, model, value)
    _, obs_file, _ = outputs(path)
    for f in (path, obs_file):
        rows = pd.read_csv(f)
        pd.concat([rows, rows.assign(target="7day")], ignore_index=True).to_csv(
            f, index=False
        )
    return path


def test_only_the_weekly_totals_are_scored(tmp_path) -> None:
    # The runner forecasts some outbreaks under further layouts;
    # the validation WIS is of the weekly totals alone, as the paper's.
    from paperpipe.validation import score_file

    path = _layouts_file(tmp_path, "n100", "foundation", 10.0)
    assert set(pd.read_csv(path)["target"]) == {"weekly", "7day"}
    scores = score_file(path, [9])
    assert not scores.empty
    assert set(scores["target"]) == {"weekly"}


def test_zero_shot_on_the_random_walk_nowcast_is_a_reference_row() -> None:
    # A further zero-shot model is a row of its own at 0
    # simulations, relative to zero-shot as the checkpoints are.
    base = _scores("foundation_zeroshot", 2.0)
    tuned = _scores("foundation", 1.0)
    walk = _scores("foundation_zeroshot_baselinenowcast", 3.0)
    out = validation_rows(
        tuned, base, "finetuned", "n1600", 1600, references=[walk]
    )
    one = out.loc[(out["horizons"] == "all") & (out["level"] == "all")]
    row = one.loc[one["model"] == "foundation_zeroshot_baselinenowcast"]
    assert len(row) == 1
    assert row.iloc[0]["checkpoint"] == "zero-shot"
    assert row.iloc[0]["outbreaks"] == 0
    assert row.iloc[0]["rel_wis"] == pytest.approx(1.5)
    tuned_row = one.loc[one["checkpoint"] == "n1600"].iloc[0]
    assert tuned_row["rel_wis"] == pytest.approx(0.5)


def test_the_step_scores_the_further_zero_shot_models_once(tmp_path) -> None:
    from paperpipe.__main__ import main

    base = _runner_file(tmp_path, "base", "foundation_zeroshot", 3.0)
    walk = _runner_file(
        tmp_path, "walk", "foundation_zeroshot_baselinenowcast", 4.0
    )
    checkpoints = [
        _runner_file(tmp_path, f"n{n}", "foundation", 10.0) for n in (1, 2)
    ]
    out = tmp_path / "validation-scores.csv"
    main(
        [
            "validation-scores",
            "--run-name",
            "finetuned",
            "--base",
            str(base),
            "--reference",
            str(walk),
            "--checkpoint",
            f"n1=1={checkpoints[0]}",
            "--checkpoint",
            f"n2=2={checkpoints[1]}",
            "--seeds",
            "9",
            "--out",
            str(out),
        ]
    )
    rows = pd.read_csv(out)
    one = rows.loc[(rows["horizons"] == "all") & (rows["level"] == "all")]
    assert sorted(one["model"]) == [
        "foundation",
        "foundation",
        "foundation_zeroshot",
        "foundation_zeroshot_baselinenowcast",
    ]


def _varied(model: str, seed: int) -> pd.DataFrame:
    """Scores that differ from cell to cell, on both scales."""
    rng = np.random.default_rng(seed)
    out = _scores(model, 1.0)
    n = len(out)
    return out.assign(
        score=rng.gamma(2.0, 3.0, n),
        log_score=rng.gamma(2.0, 0.2, n),
        coverage_50=rng.integers(0, 2, n).astype(float),
        coverage_90=rng.integers(0, 2, n).astype(float),
    )


NATURAL = (
    "run",
    "checkpoint",
    "outbreaks",
    "model",
    "horizons",
    "level",
    "n",
    "wis",
    "rel_wis",
    "coverage_50",
    "coverage_90",
)
"""The columns that do not depend on the random walk nowcast's scores."""


def _varied_rows(walk: pd.DataFrame | None) -> pd.DataFrame:
    """Two untuned references' and a checkpoint's rows, with `walk`'s."""
    return validation_rows(
        _varied("foundation", 1),
        _varied("foundation_zeroshot", 2),
        "finetuned",
        "n1600",
        1600,
        references=[
            _varied("foundation_zeroshot_baselinenowcast", 3),
            *([] if walk is None else [walk]),
        ],
    )


def test_the_random_walk_changes_no_other_model_s_values() -> None:
    # It skips a cell, as it skips an outbreak with nothing to start from.
    walk = _varied("randomwalknowcast", 4).iloc[1:]
    without, given = _varied_rows(None), _varied_rows(walk)
    assert tuple(COLUMNS[: len(NATURAL)]) == NATURAL
    others = given.loc[given["model"] != "randomwalknowcast"]
    pd.testing.assert_frame_equal(
        others[list(NATURAL)].reset_index(drop=True),
        without[list(NATURAL)],
        check_exact=True,
    )
    # Each value is the mean, and its ratio to zero-shot's, bit for bit.
    scores = pd.concat(
        [
            _varied("foundation", 1),
            _varied("foundation_zeroshot", 2),
            _varied("foundation_zeroshot_baselinenowcast", 3),
        ],
        ignore_index=True,
    )
    scores = scores.assign(level=scores["location"].map(synthetic_level))
    for part, keep in HORIZON_PARTS.items():
        rows = scores.loc[keep(scores["horizon"])]
        got = others.loc[
            (others["horizons"] == part) & (others["level"] != "all")
        ].set_index(["model", "level"])
        mean = summarise_scores(rows, by=["level"])
        rel = relative_scores(rows, ["level"], "foundation_zeroshot")
        want = mean.set_index(["model", "level"])
        ratio = rel.set_index(["model", "level"])["rel_score"]
        assert got["wis"].to_dict() == want["score"].to_dict()
        assert got["rel_wis"].to_dict() == ratio.to_dict()
        for c in ("n", "coverage_50", "coverage_90"):
            assert got[c].to_dict() == want[c].to_dict()


def test_the_step_adds_the_random_walk_and_moves_no_other_value(
    tmp_path,
) -> None:
    from paperpipe.__main__ import main

    base = _runner_file(tmp_path, "base", "foundation_zeroshot", 3.0)
    tuned = _runner_file(tmp_path, "n1", "foundation", 10.0)
    walk = _runner_file(tmp_path, "walk", "randomwalknowcast", 7.0)
    tables = {}
    for name, more in (("without", []), ("with", ["--reference", str(walk)])):
        out = tmp_path / f"{name}.csv"
        args = ["--run-name", "finetuned", "--base", str(base), *more]
        args += ["--checkpoint", f"n1=1={tuned}", "--seeds", "9"]
        main(["validation-scores", *args, "--out", str(out)])
        # As text: the file's own digits.
        tables[name] = pd.read_csv(out, dtype=str, keep_default_na=False)
    given = tables["with"]
    walks = given["model"] == "randomwalknowcast"
    assert walks.any()
    pd.testing.assert_frame_equal(
        given.loc[~walks, list(NATURAL)].reset_index(drop=True),
        tables["without"][list(NATURAL)],
    )


def test_the_random_walk_is_a_reference_row_of_its_own() -> None:
    out = _varied_rows(_varied("randomwalknowcast", 4))
    rows = out.loc[out["model"] == "randomwalknowcast"]
    assert len(rows) == len(HORIZON_PARTS) * 3
    assert set(rows["checkpoint"]) == {"zero-shot"}
    assert set(rows["outbreaks"]) == {0}
    assert (rows["rel_log_wis_random_walk"] == 1.0).all()


def test_the_log_scale_wis_is_relative_on_the_forecasts_both_made() -> None:
    walk = _varied("randomwalknowcast", 4).iloc[1:]
    out = _varied_rows(walk)
    one = out.loc[(out["horizons"] == "all") & (out["level"] == "all")]
    row = one.set_index("model").loc["foundation"]
    tuned, base = _varied("foundation", 1), _varied("foundation_zeroshot", 2)
    kept = tuned["horizon"] <= 28
    log = tuned.loc[kept, "log_score"]
    assert row["log_wis"] == pytest.approx(log.mean())
    assert row["rel_log_wis"] == pytest.approx(
        log.sum() / base.loc[kept, "log_score"].sum()
    )
    # Against the random walk, only on the cells it forecast.
    assert row["n"] == 8
    assert row["n_random_walk"] == 7
    assert row["rel_log_wis_random_walk"] == pytest.approx(
        log.iloc[1:].sum() / walk.loc[walk["horizon"] <= 28, "log_score"].sum()
    )


def test_with_no_random_walk_the_columns_against_it_are_empty() -> None:
    out = _varied_rows(None)
    assert out["rel_log_wis"].notna().all()
    assert out["rel_log_wis_random_walk"].isna().all()
    assert out["n_random_walk"].isna().all()
