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
        ("plain", "flat", 1000),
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


def test_the_bias_comparison_comes_from_checkpoint_scores() -> None:
    from paperpipe.evidence import COMPARISONS, comparison_rows

    labels = COMPARISONS["nobiases"][1]
    out = comparison_rows(_scores(), "one-model", "flat", labels)
    assert set(out["run"]) == {"Synthetic reporting", "No attention biases"}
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
        comparisons={"nobiases": "flat"},
    )
    table = (tmp_path / "si" / "checkpoint-table.md").read_text()
    assert "Zero-shot" in table
    assert "slots-z" not in table
    assert (tmp_path / "si" / "live-summary.md").is_file()
    assert (tmp_path / "fig" / "compare-nobiases.png").is_file()
    live = yaml.safe_load((tmp_path / "e.yml").read_text())["evidence"]["live"]
    # The evidence reads no BDBV scores, so it quotes no BDBV checkpoint.
    assert "ebola" not in live
    assert live["germany"]["label"] == (
        "Preliminary: fine-tuned on 1,000 of 8,000 simulations."
    )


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
    out = comparison_rows(_scores(), "one-model", "flat", labels)
    assert set(out["run"]) == set(labels)
    assert {"German national, daily", "German states, daily"} <= set(out["set"])
    # A variant with no scored checkpoint gives no rows.
    assert comparison_rows(_scores(), "one-model", "unscored", labels).empty


def _real_only(scores: pd.DataFrame) -> pd.DataFrame:
    """A real-only run's checkpoints n125 and n1000, with no outbreaks."""
    real = scores.loc[(scores["run"] == "flat") & (scores["study"] != "ebola")]
    parts = [
        real.assign(run="realdata", checkpoint=ck, outbreaks=0, rel_wis=wis)
        for ck, wis in (("n125", 2.5), ("n1000", 2.2))
    ]
    return pd.concat([scores, *parts], ignore_index=True)


def test_a_run_on_real_data_alone_is_its_final_checkpoint() -> None:
    # The real-only run has steps, not outbreaks: its final checkpoint is
    # drawn across the live run's checkpoints, a line to compare with.
    from paperpipe.evidence import comparison_rows

    labels = ("Synthetic reporting", "Real data")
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

    labels = ("Synthetic reporting", "Real data")
    out = comparison_rows(
        _real_only(_scores()),
        "one-model",
        "realdata",
        labels,
        selected={"realdata": 125},
    )
    real = out.loc[out["run"] == labels[1]]
    assert set(real["score"]) == {2.5}


def test_a_comparison_waits_on_the_variant_it_names(tmp_path) -> None:
    from paperpipe.evidence import COMPARISONS

    rows = tmp_path / "scores.csv"
    _scores().to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"checkpoint_scores": rows}
    for variant, waits in (("flat", False), ("unscored", True)):
        numbers = write_evidence(
            paths,
            tmp_path / "si",
            tmp_path / "fig",
            tmp_path / "e.yml",
            run="one-model",
            comparisons={"nobiases": variant},
        )
        waiting = numbers["evidence"]["waiting"]
        assert (COMPARISONS["nobiases"][0] in waiting) is waits
        assert (tmp_path / "fig" / "compare-nobiases.png").is_file()
    # The real-data run is quoted from its held-out scores alone.
    assert not (tmp_path / "fig" / "compare-realdata.png").exists()


def test_the_trainer_s_loss_is_named_the_validation_loss() -> None:
    from paperpipe.evidence import COMPARISONS, comparison_rows

    scores = _scores()
    scores.loc[scores["study"] == "held_out", "level"] = "national"
    labels = COMPARISONS["nobiases"][1]
    out = comparison_rows(scores, "one-model", "flat", labels)
    assert "Validation loss, national" in set(out["set"])
    assert not out["set"].str.startswith("Held-out").any()
