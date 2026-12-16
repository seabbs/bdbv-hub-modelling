import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from paperpipe.evidence import (
    EVIDENCE,
    realism_reference,
    write_evidence,
)


def _germany_stats() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"kind": k, "statistic": s, "value": v}
            for k, base in (("national", 1.0), ("states", 2.0), ("ages", 3.0))
            for s, v in (("zero_share", base / 10), ("delay_q99", base * 10))
        ]
        + [{"kind": "national", "statistic": "only_germany", "value": 1.0}]
    )


def test_realism_compares_the_simulations_with_germany_only() -> None:
    sims = pd.DataFrame(
        {
            "outbreak": [f"o{i}" for i in range(101)],
            "zero_share": np.linspace(0, 1, 101),
            "delay_q99": np.linspace(0, 100, 101),
        }
    )
    ref = realism_reference(_germany_stats(), sims)
    assert list(ref.columns) == [
        "Germany national",
        "Germany states",
        "Germany ages",
        "sim_q5",
        "sim_q50",
        "sim_q95",
    ]
    assert sorted(ref.index) == ["delay_q99", "zero_share"]
    assert ref.loc["zero_share", "Germany states"] == 0.2
    assert ref.loc["delay_q99", "sim_q95"] == pytest.approx(95.0)


def test_the_realism_step_writes_the_rounds_and_the_reference(tmp_path) -> None:
    from paperpipe.__main__ import main

    germany = tmp_path / "germany.csv"
    _germany_stats().to_csv(germany, index=False)
    rounds = []
    for r in (34, 35):
        path = tmp_path / f"r{r}.csv"
        pd.DataFrame({"outbreak": ["a", "b"], "zero_share": [0.1, 0.3]}).to_csv(
            path, index=False
        )
        rounds.append(str(path))
    sims, ref = tmp_path / "sims.csv", tmp_path / "ref.csv"
    main(
        [
            "realism",
            "--germany",
            str(germany),
            "--out-sims",
            str(sims),
            "--out-reference",
            str(ref),
            *rounds,
        ]
    )
    assert len(pd.read_csv(sims)) == 4
    got = pd.read_csv(ref, index_col=0)
    assert list(got.index) == ["zero_share"]
    assert "BDBV" not in got.columns


def test_missing_evidence_leaves_a_note_and_no_numbers(tmp_path) -> None:
    out = write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    assert "waits on" in (tmp_path / "si" / "sim-diseases.md").read_text()
    assert (tmp_path / "fig" / "sim-realism.png").is_file()
    doc = yaml.safe_load((tmp_path / "e.yml").read_text())
    zero = doc["evidence"]["realism"]["zero_share"]
    assert zero == {
        "sim_q95": "(not yet available)",
        "Germany_states": "(not yet available)",
    }
    from paperpipe.evidence import COMPARISONS, EBOLA_EVIDENCE

    waiting = out["evidence"]["waiting"]
    assert len(waiting) == (
        len(EVIDENCE) + len(EBOLA_EVIDENCE) + len(COMPARISONS)
    )


def test_a_paper_run_fails_while_evidence_is_missing(tmp_path) -> None:
    from paperpipe.__main__ import main

    with pytest.raises(ValueError, match="waits on"):
        main(
            [
                "evidence",
                "--mode",
                "paper",
                "--si-dir",
                str(tmp_path),
                "--fig-dir",
                str(tmp_path),
                "--out",
                str(tmp_path / "e.yml"),
                "--live-run",
                "finetuned",
                "--selected",
                "finetuned=1000",
            ]
        )


def test_checkpoint_panels_show_n_and_grey_thin_ones() -> None:
    from paperpipe.evidence import checkpoint_figure, checkpoint_numbers

    rows = pd.DataFrame(
        {
            "study": ["ebola"] * 3 + ["germany"] * 3,
            "level": "national",
            "model": "foundation_zeroshot",
            "outbreaks": [0, 1000, 2000] * 2,
            "n": [1] * 3 + [400] * 3,
            "rel_wis": [2.0, 1.5, 1.2] * 2,
        }
    )
    fig = checkpoint_figure(rows)
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in axes] == [
        "ebola, national (n = 1)",
        "germany, national (n = 400)",
    ]
    assert "too few cells" in axes[0].texts[0].get_text()
    assert not axes[1].texts
    numbers = checkpoint_numbers(rows)
    assert numbers["germany"]["national"]["n"] == 400
    assert numbers["ebola"]["national"]["foundation_zeroshot"] == {
        "zero-shot": 2.0,
        "n1000": 1.5,
        "n2000": 1.2,
    }


def test_the_paper_has_no_scale_floor_test() -> None:
    # Inference applies no scale floor and the code has no switch for
    # one, so there is no test with and without it to quote.

    config = yaml.safe_load(
        (Path(__file__).parents[1] / "workflow" / "config.yaml").read_text()
    )
    assert "scale_floor" not in EVIDENCE
    assert "scale_floor" not in config["evidence"]
    si = (Path(__file__).parents[1] / "si.qmd").read_text()
    assert "evidence.scale_floor" not in si


def test_pair_is_blank_when_either_value_is_missing() -> None:
    from paperpipe.evidence import _pair

    a = pd.Series([0.5, np.nan, 0.5])
    b = pd.Series([0.25, 0.25, np.nan])
    assert _pair(a, b) == ["0.50 / 0.25", "", ""]


def test_checkpoint_models_keep_one_colour_across_panels() -> None:
    from paperpipe.evidence import checkpoint_figure

    rows = pd.DataFrame(
        {
            "study": ["ebola"] * 4 + ["germany"] * 2,
            "level": "national",
            "model": ["a", "a", "b", "b", "b", "b"],
            "outbreaks": [0, 1000] * 3,
            "n": 400,
            "rel_wis": [2.0, 1.5, 1.8, 1.2, 1.1, 0.9],
        }
    )
    fig = checkpoint_figure(rows)
    colours = {
        (ax.get_title(), line.get_label()): line.get_color()
        for ax in fig.axes
        for line in ax.get_lines()
        if line.get_label() in {"a, fine-tuned", "b, fine-tuned"}
    }
    assert (
        colours[("ebola, national (n = 400)", "b, fine-tuned")]
        == colours[("germany, national (n = 400)", "b, fine-tuned")]
    )


def test_checkpoint_rows_keep_one_grid_and_the_current_rule() -> None:
    from paperpipe.evidence import CHECKPOINT_RULE, checkpoint_rows

    base = {"level": "national", "model": "foundation_zeroshot", "n": 9}
    rows = pd.DataFrame(
        [
            {
                **base,
                "study": "germany",
                "checkpoint": "zero-shot",
                "outbreaks": 0,
                "grid": None,
                "rule": CHECKPOINT_RULE,
                "rel_wis": 2.0,
                "rel_crps": None,
            },
            {
                **base,
                "study": "germany",
                "checkpoint": "a",
                "run": "other",
                "outbreaks": 1000,
                "grid": "r3",
                "rule": CHECKPOINT_RULE,
                "rel_wis": 1.5,
                "rel_crps": None,
            },
            {
                **base,
                "study": "germany",
                "checkpoint": "b",
                "run": "one-model",
                "outbreaks": 1000,
                "grid": "r4",
                "rule": CHECKPOINT_RULE,
                "rel_wis": 1.2,
                "rel_crps": None,
            },
            {
                **base,
                "study": "germany",
                "checkpoint": "b",
                "run": "one-model",
                "outbreaks": 1000,
                "grid": "r4",
                "rule": "samples-100",
                "rel_wis": 9.0,
                "rel_crps": None,
            },
            {
                **base,
                "study": "germany",
                "level": "states",
                "checkpoint": "b",
                "run": "one-model",
                "outbreaks": 1000,
                "grid": "r4",
                "rule": CHECKPOINT_RULE,
                "rel_wis": None,
                "rel_crps": 0.8,
            },
            {
                **base,
                "study": "held_out",
                "checkpoint": "b",
                "run": "one-model",
                "outbreaks": 1000,
                "grid": "r4",
                "rule": CHECKPOINT_RULE,
                "rel_wis": None,
                "rel_crps": None,
            },
        ]
    )
    out = checkpoint_rows(rows, "one-model")
    assert set(out["study"]) == {"germany"}
    assert sorted(out["checkpoint"]) == ["b", "b", "zero-shot"]
    # A row with no relative WIS stays empty, never filled from CRPS.
    assert pd.isna(out.set_index("level").loc["states", "rel_wis"])
    # Old tables, with no run, grid or rule, give the zero-shot rows only.
    old = rows.drop(columns=["run", "grid", "rule", "rel_crps"]).iloc[:2]
    assert list(checkpoint_rows(old, "one-model")["checkpoint"]) == [
        "zero-shot"
    ]


def test_checkpoint_rows_of_other_runs_leave_only_zero_shot() -> None:
    from paperpipe.evidence import checkpoint_rows

    rows = pd.DataFrame(
        {
            "study": ["germany", "germany"],
            "level": "national",
            "model": "foundation_zeroshot",
            "checkpoint": ["zero-shot", "deadbeef0006"],
            "outbreaks": [0, 1000],
            "n": 9,
            "rel_wis": [2.0, 1.5],
        }
    )
    out = checkpoint_rows(rows, "one-model")
    assert list(out["checkpoint"]) == ["zero-shot"]


def test_checkpoint_rows_keep_only_the_live_run() -> None:
    from paperpipe.evidence import checkpoint_rows

    rows = pd.DataFrame(
        {
            "study": "germany",
            "level": "national",
            "model": "foundation_zeroshot",
            "checkpoint": ["a", "b", "c"],
            "outbreaks": [1000, 2000, 4000],
            "n": 9,
            "rel_wis": 1.0,
            "grid": ["r4", "r4.1", "r3"],
            "run": ["other", "one-model", "slots-zeroinit"],
        }
    )
    # Only the live run's checkpoints, whatever their grid.
    assert list(checkpoint_rows(rows, "one-model")["checkpoint"]) == ["b"]


def test_checkpoint_curves_show_the_untuned_models_as_lines() -> None:
    # The fine-tuned checkpoints are the curve; zero-shot Chronos-3 on the
    # reporting-triangle layout and on complete data are horizontal lines, and
    # randomwalknowcast is the line at 1.
    from paperpipe.evidence import checkpoint_figure

    rows = pd.DataFrame(
        {
            "study": "germany",
            "level": "national",
            "model": [
                "foundation_zeroshot",
                "foundation_zeroshot",
                "foundation_zeroshot",
                "foundation_zeroshot_complete",
            ],
            "checkpoint": ["zero-shot", "a", "b", "zero-shot"],
            "outbreaks": [0, 1000, 2000, 0],
            "n": 400,
            "rel_wis": [2.0, 1.5, 1.2, 1.7],
        }
    )
    fig = checkpoint_figure(rows)
    ax = next(a for a in fig.axes if a.get_visible())
    lines = {line.get_label(): line for line in ax.get_lines()}
    curve = lines["Fine-tuned (reporting triangle)"]
    assert list(curve.get_xdata()) == [1000, 2000]
    zero = lines["Zero-shot (reporting triangle)"]
    complete = lines["Zero-shot (complete data)"]
    assert set(zero.get_ydata()) == {2.0}
    assert set(complete.get_ydata()) == {1.7}
    # One colour per source, the references in other line styles.
    assert zero.get_color() == curve.get_color() == complete.get_color()
    assert len({zero.get_linestyle(), complete.get_linestyle()}) == 2
    assert set(lines["Random walk nowcast"].get_ydata()) == {1}
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Zero-shot (complete data)" in legend
    assert "Random walk nowcast" in legend


def _comparison() -> pd.DataFrame:
    """Rows of a fine-tuning comparison: two runs scored by set."""
    return pd.DataFrame(
        {
            "set": ["validation weekly"] * 4 + ["germany national"] * 2,
            "run": [
                "full",
                "full",
                "no delays",
                "no delays",
                "full",
                "no delays",
            ],
            "outbreaks": [1000, 2000, 1000, 2000, 1000, 1000],
            "score": [0.5, 0.4, 0.7, 0.6, 0.9, 1.1],
        }
    )


def test_a_comparison_figure_draws_each_run_by_checkpoint() -> None:
    from paperpipe.evidence import comparison_figure

    fig = comparison_figure(_comparison())
    axes = [ax for ax in fig.axes if ax.get_visible()]
    assert [ax.get_title() for ax in axes] == [
        "validation weekly",
        "germany national",
    ]
    lines = {line.get_label(): line for line in axes[0].get_lines()}
    assert list(lines["no delays"].get_xdata()) == [1000, 2000]


def test_the_block_combinations_table_waits_then_shows_its_rows(
    tmp_path,
) -> None:
    write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    table = tmp_path / "si" / "block-combinations.md"
    assert "waits on" in table.read_text()
    rows = tmp_path / "combos.csv"
    pd.DataFrame(
        {"layout": ["daily"], "batched": [True], "share": [0.02]}
    ).to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"block_combinations": rows}
    write_evidence(paths, tmp_path / "si", tmp_path / "fig", tmp_path / "e.yml")
    assert "daily" in table.read_text()


def test_the_daily_nowcasts_have_a_figure(tmp_path) -> None:
    rows = tmp_path / "daily.csv"
    _comparison().to_csv(rows, index=False)
    paths = dict.fromkeys(EVIDENCE) | {"compare_daily": rows}
    write_evidence(paths, tmp_path / "si", tmp_path / "fig", tmp_path / "e.yml")
    assert (tmp_path / "fig" / "compare-daily.png").is_file()


def _si_copula() -> pd.DataFrame:
    """Ebola rows of `nowcasteval.pairing.summarise_pairing`.

    Zones, sums over weeks and per-cell rows of the zones are in the
    rows, as the sensitivity gives them, but not in the figure.
    """
    rows = []
    for study, levels in [("bdbv", ["national", "provinces", "zones"])]:
        for level in levels:
            for variant, value in (("off", 2.0), ("rolling", 1.0)):
                for target, metric in (
                    ("cell", "crps"),
                    ("cell", "cover90"),
                    ("joint", "log_energy"),
                    ("sum_weeks", "crps"),
                ):
                    rows.append(
                        {
                            "study": study,
                            "level": level,
                            "model": "randomwalknowcast",
                            "variant": variant,
                            "target": target,
                            "metric": metric,
                            "value": value,
                            "n": 10,
                        }
                    )
    return pd.DataFrame(rows)


def test_the_copula_figure_has_the_ebola_national_and_provinces() -> None:
    from paperpipe.evidence import copula_figure

    fig = copula_figure(_si_copula())
    drawn = [ax for ax in fig.axes if ax.get_visible() and ax.has_data()]
    titles = {ax.get_title().split(" (")[0] for ax in drawn}
    assert titles == {"Ebola, national", "Ebola, provinces"}
    labels = {t.get_text() for t in drawn[0].get_xticklabels()}
    assert labels == {"CRPS", "90% coverage", "ES (log)"}


def test_the_copula_figure_waits_then_draws(tmp_path) -> None:
    write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    assert (tmp_path / "fig" / "copula-impact.png").is_file()
    rows = tmp_path / "si-copula.csv"
    _si_copula().to_csv(rows, index=False)
    paths = {"si_copula": rows}
    out = write_evidence(
        paths, tmp_path / "si", tmp_path / "fig", tmp_path / "e.yml"
    )
    assert (tmp_path / "fig" / "copula-impact.png").stat().st_size > 20000
    # Pairing halved every score, so the national CRPS changed by -50%.
    pairing = out["evidence"]["pairing"]["randomwalknowcast"]
    assert pairing["national_crps"] == "-50.0%"


def test_the_pairing_change_waits_on_its_rows(tmp_path) -> None:
    out = write_evidence(
        {}, tmp_path / "si", tmp_path / "fig", tmp_path / "e.yml"
    )
    pairing = out["evidence"]["pairing"]["randomwalknowcast"]
    assert pairing["national_crps"] == "(not yet available)"
    assert set(out["evidence"]["pairing"]) == {"randomwalknowcast"}
    assert set(out["evidence"]["rho"]) == {"randomwalknowcast"}


def _copula_rho() -> pd.DataFrame:
    """The walk models' Ebola rho_p rows, one per model and origin."""
    return pd.DataFrame(
        {
            "model": ["randomwalknowcast"] * 4 + ["randomwalk"] * 2,
            "origin": ["2026-10-04", "2026-10-11", "2026-10-18"] * 2,
            "level": ["provinces"] * 3 + ["zones"] + ["provinces"] * 2,
            "n_scores": [40, 44, 0, 40, 40, 44],
            "rho_provinces": [0.5, 0.7, 0.7, 0.1, 0.3, 0.4],
            "n_pairs": [120, 130, 0, 120, 120, 130],
            "fallback": [False, False, True, False, False, False],
        }
    )


def test_rho_medians_give_provinces_rho_p_only_without_fallbacks() -> None:
    from paperpipe.evidence import rho_medians

    out = rho_medians(_copula_rho())
    # Only randomwalknowcast is submitted, so only its rho_p is quoted.
    assert out == {
        "randomwalknowcast": {"rho_p": 0.6, "origins": 3, "fallback": 1},
    }


def test_rho_p_is_quoted_once_its_rows_exist(tmp_path) -> None:
    out = write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    rho = out["evidence"]["rho"]["randomwalknowcast"]
    assert rho["rho_p"] == "(not yet available)"
    rows = tmp_path / "copula-rho.csv"
    _copula_rho().to_csv(rows, index=False)
    paths = {"copula_rho": rows}
    out = write_evidence(
        paths, tmp_path / "si", tmp_path / "fig", tmp_path / "e.yml"
    )
    assert out["evidence"]["rho"]["randomwalknowcast"]["rho_p"] == 0.6
    # `randomwalk` is not submitted, so it has no rho key.
    assert set(out["evidence"]["rho"]) == {"randomwalknowcast"}


def test_drop_bdbv_keeps_no_bdbv_score_rows() -> None:
    from paperpipe.evidence import drop_bdbv

    rows = pd.DataFrame(
        {
            "study": ["germany", "ebola", "bdbv", "held_out"],
            "set": ["German national", "BDBV national", "x", "y"],
        }
    )
    assert list(drop_bdbv(rows)["study"]) == ["germany", "held_out"]
    floor = pd.DataFrame(
        {"source": [None, "daily"], "relative_wis": [None, 0.9]}
    )
    assert len(drop_bdbv(floor)) == 1


def test_waiting_notes_name_no_sessions_or_retired_grids() -> None:
    # The notes are rendered into the SI, so they say what each input is.
    code = re.compile(r"\bfm-|germany-chronos2|\br[3-6]\b")
    assert not [v for v in EVIDENCE.values() if code.search(v)]


def test_no_evidence_input_is_bdbv_scores() -> None:
    # The Ebola study is held out, so no development BDBV rows are inputs.
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "workflow" / "config.yaml").read_text()
    )
    assert not [n for n in EVIDENCE if "bdbv" in n]
    assert not [n for n in config["evidence"] if "bdbv" in n]


def test_the_ebola_evidence_is_kept_apart_from_the_development_inputs() -> None:
    from paperpipe.evidence import EBOLA_EVIDENCE

    assert not set(EBOLA_EVIDENCE) & set(EVIDENCE)
    assert {"si_copula", "copula_rho"} <= set(EBOLA_EVIDENCE)


def test_a_development_run_reads_ebola_evidence(tmp_path) -> None:
    from paperpipe.__main__ import main

    rows = tmp_path / "si-copula.csv"
    _si_copula().to_csv(rows, index=False)
    main(
        [
            "evidence",
            "--mode",
            "development",
            "--si-copula",
            str(rows),
            "--si-dir",
            str(tmp_path),
            "--fig-dir",
            str(tmp_path),
            "--out",
            str(tmp_path / "e.yml"),
        ]
    )
    assert (tmp_path / "e.yml").is_file()


def test_a_development_run_refuses_rho_from_a_prospective_round(
    tmp_path,
) -> None:
    from paperpipe.__main__ import main

    rho = tmp_path / "rho.csv"
    _copula_rho().to_csv(rho, index=False)
    args = [
        "evidence",
        "--mode",
        "development",
        "--copula-rho",
        str(rho),
        "--si-dir",
        str(tmp_path),
        "--fig-dir",
        str(tmp_path),
        "--out",
        str(tmp_path / "e.yml"),
    ]
    # 2026-10-18 feeds the round of 2026-10-24.
    with pytest.raises(ValueError, match="prospective"):
        main([*args, "--ebola-before", "2026-10-24"])
    main([*args, "--ebola-before", "2026-10-31"])


def test_the_ebola_evidence_keeps_its_bdbv_rows(tmp_path) -> None:
    # The development inputs drop BDBV rows; the Ebola ones are BDBV rows.
    rows = tmp_path / "copula-rho.csv"
    _copula_rho().to_csv(rows, index=False)
    out = write_evidence(
        {"copula_rho": rows},
        tmp_path / "si",
        tmp_path / "f",
        tmp_path / "e.yml",
    )
    assert out["evidence"]["rho"]["randomwalknowcast"]["rho_p"] == 0.6


def test_no_aggregation_evidence_is_read_or_written(tmp_path) -> None:
    assert "aggregation_scores" not in EVIDENCE
    write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "f",
        tmp_path / "e.yml",
    )
    numbers = yaml.safe_load((tmp_path / "e.yml").read_text())["evidence"]
    assert "aggregation" not in numbers
    assert not (tmp_path / "f" / "aggregation.png").exists()


def test_no_lag_horizon_evidence_is_read_or_written(tmp_path) -> None:
    assert "lag_germany" not in EVIDENCE
    write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "f",
        tmp_path / "e.yml",
    )
    numbers = yaml.safe_load((tmp_path / "e.yml").read_text())["evidence"]
    assert "lag" not in numbers


def test_the_pairing_step_summarises_the_scores(tmp_path) -> None:
    from paperpipe.__main__ import main

    base = {
        "level": "national",
        "model": "randomwalk",
        "target": "sum",
        "metric": "crps",
        "n": 1,
    }
    paths = []
    for study in ("germany", "synthetic"):
        rows = pd.DataFrame(
            [
                {**base, "study": study, "variant": v, "origin": o, "value": x}
                for v, x in (("off", 2.0), ("rolling", 1.0))
                for o in ("a", "b")
            ]
        )
        path = tmp_path / f"{study}.csv.gz"
        rows.to_csv(path, index=False)
        paths.append(str(path))
    out = tmp_path / "si-copula.csv"
    main(["pairing", *paths, "--out", str(out)])
    got = pd.read_csv(out)
    assert sorted(got["study"].unique()) == ["germany", "synthetic"]
    rolling = got.loc[got["variant"] == "rolling", "relative"]
    assert (rolling == 0.5).all()


def test_a_development_pairing_keeps_the_rounds_before_the_cut(
    tmp_path,
) -> None:
    # The scores and rho_p of releases feeding a round from the cut are
    # dropped before the summary.
    from paperpipe.__main__ import main

    base = {
        "level": "national",
        "model": "randomwalknowcast",
        "target": "sum",
        "metric": "crps",
        "n": 1,
        "study": "bdbv",
    }
    scores = pd.DataFrame(
        [
            {**base, "variant": v, "origin": o, "value": x}
            for v, x in (("off", 2.0), ("rolling", 1.0))
            for o in ("2026-10-04", "2026-10-11", "2026-10-18")
        ]
    )
    path = tmp_path / "pairing-bdbv.csv.gz"
    scores.to_csv(path, index=False)
    rho = tmp_path / "pairing-bdbv-rho.csv.gz"
    _copula_rho().to_csv(rho, index=False)
    out = tmp_path / "si-copula.csv"
    cut = {"scores": tmp_path / "cut.csv.gz", "rho": tmp_path / "rho.csv.gz"}
    main(
        [
            "pairing",
            str(path),
            "--out",
            str(out),
            "--before",
            "2026-10-24",
            "--out-scores",
            str(cut["scores"]),
            "--rho",
            str(rho),
            "--out-rho",
            str(cut["rho"]),
        ]
    )
    # 2026-10-18 feeds the round of 2026-10-24.
    assert sorted(pd.read_csv(cut["scores"])["origin"].unique()) == [
        "2026-10-04",
        "2026-10-11",
    ]
    assert "2026-10-18" not in set(pd.read_csv(cut["rho"])["origin"])
    # The inputs are left as they were.
    assert "2026-10-18" in set(pd.read_csv(rho)["origin"])
    assert out.is_file()


def _coupling() -> pd.DataFrame:
    """`paperpipe.coupling` summary rows against the drawn trajectories."""
    return pd.DataFrame(
        [
            {
                "model": "foundation",
                "level": level,
                "coupling": c,
                "score": s,
                "ratio": r * scale,
                "lower": r * scale,
                "upper": r * scale,
                "cover90": cover,
                "n_origins": 8,
            }
            for level, scale in (("national", 1.0), ("provinces", 2.0))
            for c, r, cover in (
                ("gaussian", 1.0, 0.9),
                ("independent", 1.05, 0.7),
                ("comonotone", 0.98, 0.95),
            )
            for s in ("energy", "log_energy", "sum_crps")
        ]
    )


def test_the_coupling_change_is_quoted_and_tabled(tmp_path) -> None:
    out = write_evidence(
        {}, tmp_path / "si", tmp_path / "f", tmp_path / "e.yml"
    )
    coupling = out["evidence"]["coupling"]
    assert coupling["zones"]["independent"] == "(not yet available)"
    assert "waits on" in (tmp_path / "si" / "coupling.md").read_text()
    rows = tmp_path / "coupling.csv"
    _coupling().to_csv(rows, index=False)
    out = write_evidence(
        {"coupling": rows}, tmp_path / "si", tmp_path / "f", tmp_path / "e.yml"
    )
    # By level, never pooled across them.
    coupling = out["evidence"]["coupling"]
    assert coupling["national"] == {
        "independent": "+5.0%",
        "comonotone": "-2.0%",
    }
    assert coupling["provinces"]["independent"] == "+110.0%"
    assert coupling["zones"]["comonotone"] == "(not yet available)"
    table = (tmp_path / "si" / "coupling.md").read_text()
    assert "Independent" in table
    assert "Comonotone" in table
    assert "As drawn" in table
    # Each level's rows, with the 90% coverage of the nowcast sums.
    assert "Provinces" in table
    assert "0.70" in table


def _ablations(nohierarchy: dict[int, float] | None = None) -> pd.DataFrame:
    """German national checkpoint rows of the live run and its ablation."""
    from paperpipe.evidence import CHECKPOINT_RULE

    rows = []
    for run, rel in (
        ("finetuned", {1000: 0.9, 2000: 0.8}),
        ("nohierarchy", nohierarchy or {1000: 1.0, 2000: 0.88}),
    ):
        for n, value in rel.items():
            rows.append(
                {
                    "study": "germany",
                    "level": "national",
                    "model": "foundation_zeroshot",
                    "run": run,
                    "checkpoint": f"n{n}",
                    "outbreaks": n,
                    "rule": CHECKPOINT_RULE,
                    "rel_wis": value,
                    "n": 9,
                }
            )
    return pd.DataFrame(rows)


PAIRS = {"nohierarchy": "nohierarchy"}


def test_the_ablation_s_change_is_at_its_last_shared_checkpoint() -> None:
    from paperpipe.evidence import ablation_numbers

    out = ablation_numbers(_ablations(), "finetuned", PAIRS)
    assert out["nohierarchy"] == "+10.0%"
    assert out["nohierarchy_simulations"] == "2,000"
    # Labelled, so the text cannot call it the reported checkpoint.
    assert out["nohierarchy_checkpoint"] == "last shared, not selected"
    # With only its first checkpoint scored, that is the last shared one.
    out = ablation_numbers(_ablations({1000: 1.08}), "finetuned", PAIRS)
    assert out["nohierarchy"] == "+20.0%"
    assert out["nohierarchy_simulations"] == "1,000"


def test_an_ablation_not_named_is_not_yet_available() -> None:
    from paperpipe.evidence import ablation_numbers

    out = ablation_numbers(_ablations(), "finetuned", {})
    assert out["nohierarchy"] == "(not yet available)"
    assert out["nohierarchy_checkpoint"] == "(not yet available)"


def test_the_ablation_s_change_is_at_each_run_s_reported_checkpoint() -> None:
    # Once selected, each run is compared at its own reported
    # checkpoint, its lowest validation loss, not the last shared one.
    from paperpipe.evidence import ablation_numbers

    selected = {"finetuned": 1000, "nohierarchy": 2000}
    out = ablation_numbers(_ablations(), "finetuned", PAIRS, selected)
    # 0.88 at n2000 against the fine-tuned run's 0.9 at n1000.
    assert out["nohierarchy"] == "-2.2%"
    assert out["nohierarchy_simulations"] == "2,000"
    assert out["nohierarchy_checkpoint"] == "reported"
    # A run not yet selected waits rather than read another checkpoint.
    out = ablation_numbers(
        _ablations(), "finetuned", PAIRS, {"finetuned": 1000}
    )
    assert out["nohierarchy"] == "(not yet available)"


def test_a_paper_run_needs_the_ablation_run_s_selection() -> None:
    # A paper run quotes the ablation at each run's reported checkpoint,
    # never the development fallback.
    from paperpipe.evidence import check_selected

    pairs = PAIRS | {"daily": "d"}
    check_selected({"finetuned": 1000, "nohierarchy": 2000}, "finetuned", pairs)
    with pytest.raises(ValueError, match="nohierarchy"):
        check_selected({"finetuned": 1000}, "finetuned", pairs)
    with pytest.raises(ValueError, match="finetuned"):
        check_selected({"nohierarchy": 2000}, "finetuned", pairs)


def test_a_paper_evidence_run_fails_without_selections(tmp_path) -> None:
    from paperpipe import __main__ as cli

    args = [
        "evidence",
        "--mode",
        "paper",
        "--si-dir",
        str(tmp_path),
        "--fig-dir",
        str(tmp_path),
        "--out",
        str(tmp_path / "e.yml"),
        "--live-run",
        "finetuned",
        "--comparison",
        "nohierarchy=nohierarchy",
        "--selected",
        "finetuned=1000",
    ]
    # The live run is selected; its ablation's run is not.
    with pytest.raises(ValueError, match="but nohierarchy has no selection"):
        cli.main(args)


def test_the_summaries_join_their_round_s_settings() -> None:
    from paperpipe.evidence import SIM_SETTINGS, with_settings

    summaries = pd.DataFrame(
        {"outbreak": ["34400-0001", "34400-0002"], "strata": [1, 4]}
    )
    settings = pd.DataFrame(
        {
            "outbreak": ["34400-0001", "34400-0002"],
            "strata": ["single", "places"],
            "delay_family": ["gamma", "lognormal"],
            "host": ["archie", "archie"],
        }
    )
    got = with_settings(summaries, settings, 34)
    assert list(got["outbreak"]) == ["34400-0001", "34400-0002"]
    # The summaries' strata count stays; the settings' layout is renamed.
    assert list(got["strata"]) == [1, 4]
    assert list(got["layout"]) == ["single", "places"]
    assert list(got["delay_family"]) == ["gamma", "lognormal"]
    assert set(got["round"]) == {34}
    # Only the settings the figures read join.
    assert "host" not in got
    assert "delay_family" in SIM_SETTINGS


def test_the_realism_step_joins_the_rounds_settings(tmp_path) -> None:
    from paperpipe.__main__ import main

    germany = tmp_path / "germany.csv"
    _germany_stats().to_csv(germany, index=False)
    summaries, folders = [], []
    for r in (34, 35):
        sims = tmp_path / f"r{r}" / "sims"
        sims.mkdir(parents=True)
        out = tmp_path / f"r{r}" / "summaries" / "outbreaks.csv"
        out.parent.mkdir()
        ids = [f"{30000 + 100 * r}-0001", f"{30000 + 100 * r}-0002"]
        pd.DataFrame({"outbreak": ids, "zero_share": [0.1, 0.3]}).to_csv(
            out, index=False
        )
        pd.DataFrame({"outbreak": ids, "shocks": ["none", "backlog"]}).to_csv(
            sims / f"settings-{30000 + 100 * r}.csv", index=False
        )
        summaries.append(str(out))
        folders.append(str(sims))
    sims_out, ref = tmp_path / "sims.csv", tmp_path / "ref.csv"
    main(
        [
            "realism",
            "--germany",
            str(germany),
            "--out-sims",
            str(sims_out),
            "--out-reference",
            str(ref),
            "--sims",
            *folders,
            "--",
            *summaries,
        ]
    )
    got = pd.read_csv(sims_out)
    assert list(got["round"]) == [34, 34, 35, 35]
    assert list(got["shocks"]) == ["none", "backlog"] * 2


def test_the_simulation_numbers_are_quantiles_over_the_rounds() -> None:
    from paperpipe.evidence import SIM_NUMBERS, sims_numbers

    sims = pd.DataFrame(
        {
            "outbreak": [f"o{i}" for i in range(101)],
            "round": [34, 35, 36, 37, 39, 40, 41, 42] * 12 + [34] * 5,
            **{name: np.linspace(0, 1, 101) for name in SIM_NUMBERS},
        }
    )
    got = sims_numbers(sims)
    assert got["n"] == 101
    assert got["rounds"] == "34 to 37 and 39 to 42"
    assert got["label"] == ""
    assert "101 simulations" in got["note"]
    for name in SIM_NUMBERS:
        assert got[name] == {"q5": 0.05, "q50": 0.5, "q95": 0.95}


def test_the_layer_figures_and_numbers_wait_then_draw(tmp_path) -> None:
    from paperpipe.evidence import SIM_LAYERS

    out = write_evidence(
        dict.fromkeys(EVIDENCE),
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    for layer in SIM_LAYERS:
        assert (tmp_path / "fig" / f"sim-layer-{layer}.png").is_file()
    sims = out["evidence"]["sims"]
    assert sims["label"].startswith("Not yet available")
    assert sims["n"] == "(not yet available)"
    path = tmp_path / "sims.csv"
    pd.DataFrame(
        {
            "outbreak": ["a", "b", "c"],
            "round": [34, 35, 36],
            "delay_q50": [1.0, 2.0, 3.0],
            "delay_family": ["gamma", "gamma", "lognormal"],
        }
    ).to_csv(path, index=False)
    out = write_evidence(
        {**dict.fromkeys(EVIDENCE), "sim_summaries": path},
        tmp_path / "si",
        tmp_path / "fig",
        tmp_path / "e.yml",
    )
    assert out["evidence"]["sims"]["n"] == 3
    assert out["evidence"]["sims"]["label"] == ""
    assert (tmp_path / "fig" / "sim-layer-delays.png").stat().st_size > 10_000


def test_summaries_without_matching_settings_fail() -> None:
    from paperpipe.evidence import with_settings

    summaries = pd.DataFrame({"outbreak": ["34400-0001", "34400-0002"]})
    unmatched = pd.DataFrame(
        {"outbreak": ["34400-0001"], "delay_family": ["gamma"]}
    )
    with pytest.raises(ValueError, match="34400-0002"):
        with_settings(summaries, unmatched, 34)
    doubled = pd.DataFrame(
        {
            "outbreak": ["34400-0001", "34400-0001", "34400-0002"],
            "delay_family": ["gamma", "lognormal", "gamma"],
        }
    )
    with pytest.raises(ValueError, match="34400-0001"):
        with_settings(summaries, doubled, 34)


def test_a_round_without_settings_files_names_its_folder(tmp_path) -> None:
    from paperpipe.__main__ import _round_summaries

    sims = tmp_path / "r0" / "sims"
    sims.mkdir(parents=True)
    out = tmp_path / "r0" / "summaries" / "outbreaks.csv"
    out.parent.mkdir()
    pd.DataFrame({"outbreak": ["00000-0001"]}).to_csv(out, index=False)
    with pytest.raises(FileNotFoundError, match=str(sims)):
        _round_summaries(out, sims)
    pd.DataFrame({"outbreak": ["00000-0001"], "shocks": ["none"]}).to_csv(
        sims / "settings-00000.csv", index=False
    )
    # Round 0 is a round, not a missing one.
    assert set(_round_summaries(out, sims)["round"]) == {0}


def test_an_all_missing_summary_is_not_yet_available() -> None:
    from paperpipe.evidence import NOT_YET, SIM_NUMBERS, sims_numbers

    name = SIM_NUMBERS[0]
    sims = pd.DataFrame({"round": [34, 34], name: [np.nan, np.nan]})
    assert sims_numbers(sims)[name] == dict.fromkeys(
        ("q5", "q50", "q95"), NOT_YET
    )
