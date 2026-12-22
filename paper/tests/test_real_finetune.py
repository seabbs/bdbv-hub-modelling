"""The SI comparison of Chronos-3 fine-tuned on real data with the model
fine-tuned on simulations."""

from pathlib import Path

import pandas as pd

from paperfigs.checkpoints import drop_real_data
from paperpipe.outputs import real_finetune_table, score_tables

SPLIT = pd.Timestamp("2022-02-10")
MODELS = {
    "randomwalknowcast": 2.0,
    "foundation_zeroshot": 3.0,
    "foundation": 1.5,
    "foundation_real": 1.0,
    "foundation_finetuned_real": 0.8,
}


def _scores() -> pd.DataFrame:
    rows = []
    for model, score in MODELS.items():
        for origin in ("2022-01-10", "2022-03-10"):
            for location, stratum in (
                ("DE", "all"),
                ("DE-BY", "all"),
                ("DE", "00-04"),
            ):
                # The real-data model is best in-sample.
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
                        "score": score if held else score / 10,
                        "log_score": 0.1,
                        "bias": 0.0,
                        "coverage_50": 1.0,
                        "coverage_95": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_real_data_models_are_dropped_from_the_other_outputs() -> None:
    df = pd.DataFrame({"model": ["foundation_real", "foundation_zeroshot"]})
    assert drop_real_data(df)["model"].tolist() == ["foundation_zeroshot"]


def test_the_comparison_is_on_the_held_out_half_by_level() -> None:
    table = real_finetune_table(_scores(), SPLIT)
    assert set(table["level"]) == {"all", "national", "states", "age groups"}
    assert set(table["model"]) == set(MODELS)
    de = table.loc[
        (table["model"] == "foundation_real") & (table["level"] == "all")
    ]
    # Held-out scores only: 1.0 against randomwalknowcast's 2.0.
    assert de["rel_score"].item() == 0.5
    assert de["n"].item() == 3


def test_german_score_tables_add_the_comparison_and_leave_it_out_elsewhere(
    tmp_path: Path,
) -> None:
    written = score_tables(
        "germany",
        _scores(),
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        split=SPLIT,
        baseline="randomwalknowcast",
    )
    table = tmp_path / "si" / "germany-real-finetune.csv"
    assert table in written
    assert table.with_suffix(".md").exists()
    counts = tmp_path / "main" / "germany-scored.csv"
    for path in written:
        # Every other table of models; `scored` counts dates.
        if path not in (table, counts):
            models = set(pd.read_csv(path)["model"])
            assert not {m for m in models if m.endswith("_real")}


def _ebola_scores() -> pd.DataFrame:
    rows = []
    for model, score in MODELS.items():
        for origin in ("2026-11-08", "2026-11-15"):
            for location in ("CD", "CD-NK", "CD-NK-14"):
                rows.append(
                    {
                        "study": "ebola",
                        "model": model,
                        "location": location,
                        "stratum": "all",
                        "origin_date": pd.Timestamp(origin),
                        "target_date": pd.Timestamp(origin),
                        "horizon": 0,
                        "metric": "crps",
                        "score": score if origin > "2026-11-08" else 0.1,
                        "log_score": 0.1,
                        "bias": 0.0,
                        "coverage_50": 1.0,
                        "coverage_90": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_bdbv_scores_only_rounds_after_the_last_release_trained_on() -> None:
    table = real_finetune_table(_ebola_scores(), None, after="2026-11-08")
    assert set(table["level"]) == {"all", "national", "provinces", "zones"}
    real = table.loc[
        (table["model"] == "foundation_real") & (table["level"] == "all")
    ]
    assert real["rel_score"].item() == 0.5
    assert real["n"].item() == 3


def test_ebola_score_tables_add_the_comparison_pending_until_rounds_score(
    tmp_path: Path,
) -> None:
    scores = _ebola_scores()
    early = scores.loc[scores["origin_date"] <= "2026-11-08"]
    written = score_tables(
        "ebola",
        early,
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        baseline="randomwalknowcast",
        after="2026-11-08",
    )
    table = tmp_path / "si" / "ebola-real-finetune.csv"
    assert table in written
    assert "Pending" in table.with_suffix(".md").read_text()


def test_the_si_text_states_the_bdbv_cut_in_config() -> None:
    import tomllib

    root = Path(__file__).parents[2]
    cut = tomllib.loads(
        (
            root / "packages" / "nowcastfoundation" / "config" / "finetune.toml"
        ).read_text()
    )["realdata_bdbv"]
    text = (root / "paper" / "si.qmd").read_text()
    for key in ("release", "cutoff", "truth_until"):
        assert cut[key] in text
    assert f"{cut['truth_delay']} days" in text


def test_score_tables_keep_the_hub_target(tmp_path: Path) -> None:
    rows = _scores()
    daily = rows.assign(target="daily", score=100.0)
    both = pd.concat([rows.assign(target="7day"), daily], ignore_index=True)
    score_tables(
        "germany",
        both,
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        split=SPLIT,
        baseline="randomwalknowcast",
    )
    plain = tmp_path / "plain"
    score_tables(
        "germany",
        rows,
        pd.DataFrame(),
        plain / "main",
        plain / "si",
        split=SPLIT,
        baseline="randomwalknowcast",
    )
    got = pd.read_csv(tmp_path / "main" / "germany-scores.csv")
    want = pd.read_csv(plain / "main" / "germany-scores.csv")
    pd.testing.assert_frame_equal(got, want)


def test_one_real_data_table_has_germany_and_bdbv_as_columns() -> None:
    from paperpipe.outputs import real_finetune_combined

    def rows(study: str, levels: list[str], value: float) -> pd.DataFrame:
        out = []
        for model in (
            "foundation",
            "foundation_real",
        ):
            for level in ["all", *levels]:
                out.append(
                    {
                        "study": study,
                        "model": model,
                        "level": level,
                        "rel_score": value,
                    }
                )
        return pd.DataFrame(out)

    germany = rows("germany", ["national", "states", "age groups"], 0.9)
    ebola = rows("ebola", ["national", "provinces", "zones"], 1.2)
    t = real_finetune_combined(germany, ebola)
    assert list(t.columns) == ["Model", "Level", "German held-out", "BDBV"]
    # One row per model and level, never pooled across levels.
    assert len(t) == 6
    assert set(t["Level"]) == {
        "National",
        "States / provinces",
        "Age groups / zones",
    }
    # BDBV cells are blank until it has scored rounds.
    t = real_finetune_combined(germany, None)
    assert (t["BDBV"] == "").all()


def test_score_tables_give_pairwise_skill_on_both_scales(
    tmp_path: Path,
) -> None:
    score_tables(
        "germany",
        _scores(),
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        split=SPLIT,
        baseline="randomwalknowcast",
    )
    for path in (
        tmp_path / "main" / "germany-scores.csv",
        tmp_path / "si" / "germany-scores-by-horizon.csv",
        tmp_path / "si" / "germany-scores-by-location.csv",
    ):
        table = pd.read_csv(path)
        assert {"pair_score", "pair_log_score"} <= set(table.columns), path
        ref = table.loc[table["model"] == "randomwalknowcast"]
        assert (ref["pair_score"] == 1).all()


def test_the_table_names_each_start_of_the_real_data_training() -> None:
    from paperpipe.outputs import real_finetune_combined, to_markdown

    germany = real_finetune_table(_scores(), SPLIT)
    text = to_markdown(real_finetune_combined(germany, None))
    # From the reference first to the most trained.
    names = (
        "Zero-shot (reporting triangle)",
        "Fine-tuned (reporting triangle)",
        "Fine-tuned on real data (reporting triangle)",
        "Fine-tuned on simulations, then real data (reporting triangle)",
    )
    where = [text.index(f"| {name} |") for name in names]
    assert where == sorted(where)
    assert "foundation" not in text
