"""The live fine-tuning run's checkpoints in the paper's evidence."""

import pandas as pd
import yaml

from paperpipe.evidence import EVIDENCE, write_evidence

RULE = "own-quantile-wis_crps-1000-common"
MODELS = ("foundation_zeroshot",)


def _scores() -> pd.DataFrame:
    """Checkpoint scores: zero-shot, the live run, no biases, another run."""
    rows = []
    for ck, run, n in [
        ("zero-shot", "zero-shot", 0),
        ("slots-a", "one-model", 125),
        ("slots-b", "one-model", 1000),
        ("plain", "no-slots", 1000),
        ("slots-z", "slots-zeroinit", 500),
    ]:
        for model in MODELS:
            for level in ("national", "states"):
                rows.append(
                    {
                        "study": "germany",
                        "level": level,
                        "model": model,
                        "checkpoint": ck,
                        "run": run,
                        "outbreaks": n,
                        "n": 10,
                        "rule": RULE,
                        "target": "7day",
                        "rel_wis": 3.0 - n / 1000,
                    }
                )
            rows.append(
                {
                    "study": "ebola",
                    "level": "national",
                    "model": model,
                    "checkpoint": ck,
                    "run": run,
                    "outbreaks": n,
                    "n": 10,
                    "rule": RULE,
                    "target": "7day",
                    "rel_crps": 2.0 - n / 1000,
                    "rel_log_crps": 1.5,
                    "last_origin": "2026-11-08",
                }
            )
        if n:
            rows.append(
                {
                    "study": "held_out",
                    "level": "all",
                    "model": "foundation_zeroshot",
                    "checkpoint": ck,
                    "run": run,
                    "outbreaks": n,
                    "rule": RULE,
                    "target": "7day",
                    "loss": 0.4 - n / 10000,
                    "loss_zero_shot": 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_the_curve_keeps_zero_shot_and_the_live_run_by_level() -> None:
    from paperpipe.evidence import checkpoint_rows

    out = checkpoint_rows(_scores(), "one-model")
    assert set(out["checkpoint"]) == {"zero-shot", "slots-a", "slots-b"}
    # Each level is kept, for its own panel, and BDBV is left out.
    assert set(out["level"]) == {"national", "states"}
    assert set(out["study"]) == {"germany"}


def test_the_attention_bias_comparison_comes_from_checkpoint_scores() -> None:
    from paperpipe.evidence import COMPARISONS, comparison_rows

    labels = COMPARISONS["nobiases"][1]
    out = comparison_rows(_scores(), "one-model", "no-slots", labels)
    assert set(out["run"]) == {"Fine-tuned", "No attention biases"}
    # One set per study and level, not pooled.
    assert {"German national, daily", "German states, daily"} <= set(out["set"])
    assert not any(name.startswith("BDBV") for name in out["set"])
    assert "Validation loss, all" not in set(out["set"])
    assert set(out.columns) >= {"set", "run", "outbreaks", "score"}


def test_the_evidence_has_the_compact_tables_and_labels(tmp_path) -> None:
    rows = tmp_path / "scores.csv"
    _scores().to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"checkpoint_scores": rows}
    write_evidence(
        paths,
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
        run="one-model",
        comparisons={"nobiases": "no-slots"},
    )
    table = (tmp_path / "si" / "checkpoint-table.md").read_text()
    assert "Zero-shot" in table
    assert "slots-z" not in table
    summary = (tmp_path / "si" / "slots-summary.md").read_text()
    assert "No attention biases" in summary
    assert (tmp_path / "si" / "live-summary.md").is_file()
    assert (tmp_path / "fig" / "compare-nobiases.png").is_file()
    live = yaml.safe_load((tmp_path / "e.yml").read_text())["evidence"]["live"]
    # The evidence reads no BDBV scores, so it quotes no BDBV checkpoint.
    assert "ebola" not in live
    assert live["germany"]["label"] == (
        "Preliminary: fine-tuned on 1,000 of 8,000 simulations."
    )


def test_the_runs_are_compared_at_matched_sizes() -> None:
    from paperpipe.evidence import slots_summary

    extra = _scores()
    extra = extra.loc[extra["run"] == "no-slots"].assign(
        checkpoint="plain2", outbreaks=2000, rel_crps=0.1, loss=0.01
    )
    out = slots_summary(pd.concat([_scores(), extra]), "one-model", "no-slots")
    # Both runs reached 1,000, so both rows give 1,000, not 2,000.
    assert out.iloc[2]["BDBV CRPS"] == "1.00 (1,000)"
    assert out.iloc[1]["BDBV CRPS"] == "1.00 (1,000)"


def test_the_curve_keeps_the_hub_target_only() -> None:
    from paperpipe.evidence import checkpoint_rows

    rows = _scores()
    daily = rows.assign(target="daily", rel_crps=9.0, rel_wis=9.0)
    out = checkpoint_rows(pd.concat([rows, daily]), "one-model")
    assert (out["rel_wis"].dropna() < 9).all()
    assert not out.duplicated(["study", "level", "model", "checkpoint"]).any()


def test_each_comparison_pairs_the_live_run_with_its_variant() -> None:
    from paperpipe.evidence import comparison_rows

    labels = ("with delays", "without delays")
    out = comparison_rows(_scores(), "one-model", "no-slots", labels)
    assert set(out["run"]) == set(labels)
    assert {"German national, daily", "German states, daily"} <= set(out["set"])
    # A variant with no scored checkpoint gives no rows.
    assert comparison_rows(_scores(), "one-model", "nodelays", labels).empty


def _real_only(scores: pd.DataFrame) -> pd.DataFrame:
    """A real-only run's checkpoints n125 and n1000, with no outbreaks."""
    real = scores.loc[
        (scores["run"] == "no-slots") & (scores["study"] != "ebola")
    ]
    parts = [
        real.assign(run="realdata", checkpoint=ck, outbreaks=0, rel_wis=wis)
        for ck, wis in (("n125", 2.5), ("n1000", 2.2))
    ]
    return pd.concat([scores, *parts], ignore_index=True)


def test_a_run_on_real_data_alone_is_its_final_checkpoint() -> None:
    # The real-only run has steps, not outbreaks: its final checkpoint is
    # drawn across the live run's checkpoints, a line to compare with.
    from paperpipe.evidence import comparison_rows

    labels = ("Fine-tuned", "Real data")
    out = comparison_rows(
        _real_only(_scores()), "one-model", "realdata", labels
    )
    real = out.loc[out["run"] == labels[1]]
    assert not real.empty
    assert set(real["outbreaks"]) == {125, 1000}
    assert set(real["score"]) == {2.2}
    # Its loss is on real-data validation blocks, not the validation round.
    assert not real["set"].str.startswith("Validation").any()
    assert set(out.loc[out["run"] == labels[0], "outbreaks"]) == {125, 1000}


def test_a_run_on_real_data_alone_is_its_selected_checkpoint() -> None:
    # Once selected, the reported checkpoint (the lowest validation loss),
    # not the final one, is the line.
    from paperpipe.evidence import comparison_rows

    labels = ("Fine-tuned", "Real data")
    out = comparison_rows(
        _real_only(_scores()),
        "one-model",
        "realdata",
        labels,
        selected={"realdata": 125},
    )
    real = out.loc[out["run"] == labels[1]]
    assert set(real["score"]) == {2.5}


def test_the_comparisons_wait_on_the_variants_they_name(tmp_path) -> None:
    rows = tmp_path / "scores.csv"
    _scores().to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"checkpoint_scores": rows}
    pairs = {"nobiases": "no-slots", "nodelays": "nodelays"}
    numbers = write_evidence(
        paths,
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
        run="one-model",
        comparisons=pairs,
    )
    from paperpipe.evidence import COMPARISONS

    waiting = numbers["evidence"]["waiting"]
    assert COMPARISONS["nobiases"][0] not in waiting
    assert COMPARISONS["nodelays"][0] in waiting
    assert (tmp_path / "fig" / "compare-nodelays.png").is_file()
    # The real-data run is quoted from its held-out scores alone.
    assert not (tmp_path / "fig" / "compare-realdata.png").exists()


def test_the_trainer_s_loss_is_named_the_validation_loss() -> None:
    from paperpipe.evidence import COMPARISONS, comparison_rows

    scores = _scores()
    scores.loc[scores["study"] == "held_out", "level"] = "national"
    labels = COMPARISONS["nobiases"][1]
    out = comparison_rows(scores, "one-model", "no-slots", labels)
    assert "Validation loss, national" in set(out["set"])
    assert not out["set"].str.startswith("Held-out").any()


def _with_subsets() -> pd.DataFrame:
    """Checkpoint scores with two bias subset runs beside no biases."""
    rows = _scores()
    plain = rows.loc[rows["run"] == "no-slots"]
    return pd.concat(
        [
            rows,
            plain.assign(run="same-only", checkpoint="same"),
            plain.assign(run="parent-only", checkpoint="parent"),
        ],
        ignore_index=True,
    )


PAIRS = {
    "nobiases": "no-slots",
    "withinplace": "same-only",
    "parentchild": "parent-only",
}


def test_the_attention_bias_setups_are_compared_together() -> None:
    from paperpipe.evidence import compared, comparison_rows

    others, labels = compared("nobiases", PAIRS)
    assert others == ["no-slots", "same-only", "parent-only"]
    assert labels == (
        "Fine-tuned",
        "No attention biases",
        "Within place only",
        "Parent and child only",
    )
    out = comparison_rows(_with_subsets(), "one-model", others, labels)
    assert set(out["run"]) == set(labels)
    # The subsets join the no-biases comparison only.
    assert compared("nodelays", PAIRS | {"nodelays": "nodelays"})[0] == [
        "nodelays"
    ]


def test_the_bias_summary_has_a_row_per_setup_scored() -> None:
    from paperpipe.evidence import compared, slots_summary

    others, labels = compared("nobiases", PAIRS)
    out = slots_summary(_with_subsets(), "one-model", others, labels)
    assert list(out["Run"]) == ["Zero-shot", *labels]
    # A setup not yet scored has no row.
    out = slots_summary(_scores(), "one-model", others, labels)
    assert list(out["Run"]) == [
        "Zero-shot",
        "Fine-tuned",
        "No attention biases",
    ]


def test_the_bias_setups_share_the_slots_figure_and_table(tmp_path) -> None:
    rows = tmp_path / "scores.csv"
    _with_subsets().to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"checkpoint_scores": rows}
    numbers = write_evidence(
        paths,
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
        run="one-model",
        comparisons=PAIRS,
    )
    summary = (tmp_path / "si" / "slots-summary.md").read_text()
    assert "Within place only" in summary
    assert "Parent and child only" in summary
    assert not (tmp_path / "fig" / "compare-withinplace.png").exists()
    from paperpipe.evidence import COMPARISONS

    assert COMPARISONS["nobiases"][0] not in numbers["evidence"]["waiting"]
