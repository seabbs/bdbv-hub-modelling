"""Checkpoint evaluation: each published checkpoint's scores."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import pytest

from nowcastgermany import checkpoint as ck
from nowcastutils import workers


def test_german_dates_forecast_together_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SCORE_DATES", raising=False)
    assert ck.score_dates() == 5
    monkeypatch.setenv("SCORE_DATES", "40")
    assert ck.score_dates() == 40


def test_a_unit_records_the_precision_it_forecast_in(tmp_path, monkeypatch):
    # fp16, bf16 and fp32 rows must not pass for one another; a unit run
    # before precisions were recorded ran in fp32.
    assert ck.unit_precision(tmp_path) == "fp32"
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("PRECISION", "bf16")
    ck.record_precision(tmp_path)
    assert ck.unit_precision(tmp_path) == "bf16"
    assert "precision" in ck.COLUMNS


def test_each_label_runs_the_german_config_s_models(tmp_path):
    # Germany is daily only: the units run the models the German config
    # lists, the reference its zero-shot ones, a checkpoint its `_ft` ones.
    config = tmp_path / "germany.toml"
    config.write_text(
        "[nowcast]\n"
        'models = ["randomwalk", "randomwalknowcast",'
        ' "foundation_zeroshot_complete", "foundation_zeroshot",'
        ' "foundation"]\n'
    )
    assert ck.label_models("reference", config) == (
        "randomwalknowcast",
        "foundation_zeroshot_complete",
        "foundation_zeroshot",
    )
    assert ck.label_models("abc123", config) == ("foundation",)


def test_a_segment_s_layout_is_read_from_its_settings(tmp_path):
    import json

    (tmp_path / "settings.json").write_text(json.dumps({"note": "x"}))
    assert ck.segment_layout(tmp_path) == "ragged"
    assert ck.segment_layout(None) == "ragged"
    (tmp_path / "settings.json").write_text(json.dumps({"layout": "complete"}))
    assert ck.segment_layout(tmp_path) == "complete"


def test_the_german_config_has_no_weekly_models():
    models = ck.german_models()
    assert models
    assert not [m for m in models if "weekly" in m]


@pytest.mark.parametrize(
    ("settings", "run"),
    [
        (
            {"series_bias": True, "sources": ["daily", "weekly", "3day"]},
            "one-model",
        ),
        ({"series_bias": True, "sources": ["daily"]}, "one-model"),
        ({"series_slots": {"init": "zero"}}, "slots-zeroinit"),
        ({"series_slots": {"init": "x"}}, "slots"),
        ({}, "no-slots"),
    ],
)
def test_run_of_a_checkpoint(settings, run):
    assert ck.run_of(settings) == run


def test_outbreaks_and_grid_come_from_settings_only():
    # A checkpoint's settings.json holds both; release text is not read.
    assert ck.outbreaks_and_grid({"n_outbreaks": 500, "grid": "r5"}) == (
        500,
        "r5",
    )
    assert ck.outbreaks_and_grid({}) == (0, "unknown")


def _scores(models, checkpoints, levels, base=1.0):
    rows = []
    for model, chk in zip(models, checkpoints, strict=True):
        for level in levels:
            for origin in ("2026-10-01", "2026-10-08"):
                rows.append(
                    {
                        "model": model,
                        "checkpoint": chk,
                        "level": level,
                        "origin": origin,
                        "truth_vintage": "v",
                        "location": "CD",
                        "target_end_date": "w",
                        "crps": base
                        * (2 if model == "randomwalknowcast" else 1),
                        "log_crps": 1.0,
                        "coverage_50": 1.0,
                        "coverage_90": 1.0,
                        "coverage_95": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def test_relative_divides_by_the_baseline_by_level():
    rows = _scores(
        ["randomwalknowcast", "foundation_zeroshot"],
        ["zero-shot", "abc"],
        ["national", "zones"],
    )
    got = ck.relative(
        ck.matched(rows, ck.GERMANY_CELL), "ebola", ("crps", "log_crps")
    )
    mine = got.loc[got["checkpoint"] == "abc"]
    assert list(mine["rel_crps"]) == [0.5, 0.5]
    assert set(got["rule"]) == {ck.RULE}
    assert list(got.columns) == ck.COLUMNS


def test_coverage_is_50_and_90_but_95_for_the_german_hub_levels():
    # The German hub's quantiles have no 0.05 or 0.95, so its rows keep
    # the 95% interval the hub scored; BDBV rows have 50% and 90%.
    assert ck.COVERAGE == (50, 90)
    assert ck.GERMANY_COVERAGE == (50, 95)
    rows = _scores(
        ["randomwalknowcast", "foundation_zeroshot"],
        ["zero-shot", "abc"],
        ["national"],
    )
    bdbv = ck.relative(rows.drop(columns="coverage_95"), "ebola", ("crps",))
    assert bdbv["coverage_90"].notna().all()
    assert bdbv["coverage_95"].isna().all()
    german = rows.drop(columns="coverage_90").assign(coverage_80=1.0)
    de = ck.relative(german, "germany", ("crps",))
    assert de["coverage_95"].notna().all()
    assert de["coverage_90"].isna().all()
    assert "coverage_80" not in de


def test_merge_keeps_other_checkpoints_rule_rows():
    old = pd.DataFrame(
        [{"study": "ebola", "rule": ck.RULE, "checkpoint": "old", "level": "x"}]
    )
    new = pd.DataFrame(
        [{"study": "ebola", "rule": ck.RULE, "checkpoint": "abc", "level": "y"}]
    )
    got = ck.merge_evidence(old, new)
    assert sorted(got["checkpoint"]) == ["abc", "old"]


def test_merge_keeps_only_the_rules_rows():
    old = pd.DataFrame(
        [
            {"study": "ebola", "rule": ck.RULE, "checkpoint": "abc"},
            {"study": "ebola", "rule": "other", "checkpoint": "old"},
            {"study": "ebola", "rule": None, "checkpoint": "old"},
        ]
    ).assign(level="x")
    new = pd.DataFrame(
        [{"study": "ebola", "rule": ck.RULE, "checkpoint": "abc", "level": "y"}]
    )
    got = ck.merge_evidence(old, new)
    assert got["level"].tolist() == ["y"]
    assert set(got["rule"]) == {ck.RULE}


def test_validation_loss_rows_from_settings():
    settings = {
        "held_out_loss": 1.5,
        "held_out_loss_start": 2.0,
        "held_out_loss_by_level": {"leaf": 1.2},
        "n_validation": 30,
    }
    got = ck.validation_loss_rows("abc", settings)
    assert list(got["level"]) == ["all", "leaf"]
    assert got["loss"].tolist() == [1.5, 1.2]
    assert list(got.columns) == ck.COLUMNS


def test_the_cli_names_its_units():
    with pytest.raises(SystemExit):
        ck.main(["nope", "cache"])


MAIN = "checkpoint-finetuned"


def _releases(monkeypatch, assets):
    """Serve release assets from `assets`, by (tag, name); record reads."""
    from nowcastgermany import store

    reads = []

    def read(tag, name):
        reads.append((tag, name))
        return assets.get((tag, name))

    monkeypatch.setattr(store, "release_file", read)
    return reads


def test_release_unit_reads_the_main_run_s_release_that_holds_it(
    tmp_path, monkeypatch
):
    settings = {"hash": "abc", "series_bias": True, "grid": "r5"}
    reads = _releases(monkeypatch, {(MAIN, "settings.json"): settings})
    ck.release_unit(tmp_path, "slots-abc")
    got = json.loads((tmp_path / "heldout" / "slots-abc.json").read_text())
    assert got == settings
    # Only the release that holds it is read, never a staged name.
    assert {tag for tag, _ in reads} == {MAIN}


def test_release_unit_merges_an_offloaded_release_s_validation_losses(
    tmp_path, monkeypatch
):
    _releases(
        monkeypatch,
        {
            (MAIN, "settings.json"): {"hash": "abc", "grid": "r6"},
            (MAIN, "held-out.json"): {"held_out_loss": 0.2, "grid": "x"},
        },
    )
    ck.release_unit(tmp_path, "abc")
    got = json.loads((tmp_path / "heldout" / "abc.json").read_text())
    assert got == {"hash": "abc", "grid": "r6", "held_out_loss": 0.2}


def test_release_unit_fails_for_a_checkpoint_no_release_holds(
    tmp_path, monkeypatch
):
    reads = _releases(monkeypatch, {(MAIN, "settings.json"): {"hash": "other"}})
    with pytest.raises(FileNotFoundError, match="abc"):
        ck.release_unit(tmp_path, "abc")
    assert {tag for tag, _ in reads} == {MAIN}


def test_release_unit_reads_a_named_release(tmp_path, monkeypatch):
    # A hub round's release names the checkpoint it holds.
    tag = "foundation-hub-submission-2026-12-05"
    _releases(monkeypatch, {(tag, "settings.json"): {"grid": "r8"}})
    ck.release_unit(tmp_path, tag)
    got = json.loads((tmp_path / "heldout" / f"{tag}.json").read_text())
    assert got == {"grid": "r8"}


def test_release_unit_reads_a_staged_checkpoint_first(tmp_path, monkeypatch):
    # A checkpoint staged under the local root (`nowcastutils.endpoints`)
    # is read in place, with its validation losses: no release is read.
    from nowcastutils import endpoints

    staged = endpoints.local_dir("checkpoint-abc")
    staged.mkdir(parents=True)
    (staged / "settings.json").write_text(json.dumps({"grid": "r7"}))
    (staged / "held-out.json").write_text(json.dumps({"held_out_loss": 0.1}))

    reads = _releases(monkeypatch, {})
    ck.release_unit(tmp_path, "abc")
    got = json.loads((tmp_path / "heldout" / "abc.json").read_text())
    assert got == {"grid": "r7", "held_out_loss": 0.1}
    assert reads == []


def test_cached_draws_keep_the_7day_target(tmp_path):
    rows = pd.DataFrame(
        {
            "origin": ["2026-10-01"] * 2,
            "location": ["CD"] * 2,
            "target_end_date": ["2026-10-03"] * 2,
            "value": [1.0, 2.0],
            "target": ["7day", "daily"],
        }
    )
    rows.to_csv(tmp_path / "2026-10-01.csv.gz", index=False)
    got = ck._cached(tmp_path)
    assert got["value"].tolist() == [1.0]
    assert "target" not in got


def test_relative_rows_mean_the_wis_components():
    rows = _scores(
        ["randomwalknowcast", "foundation_zeroshot"],
        ["zero-shot", "abc"],
        ["national"],
    ).assign(wis=3.0, dispersion=1.0, overprediction=0.5, underprediction=1.5)
    got = ck.relative(rows, "ebola", ("crps", "log_crps"))
    row = got.loc[got["checkpoint"] == "abc"].iloc[0]
    assert row["wis"] == 3.0
    assert (
        row["dispersion"] + row["overprediction"] + row["underprediction"]
        == 3.0
    )


def test_tables_score_no_bdbv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # BDBV is the BDBV check's: the tables compute no BDBV rows, and
    # rows already in them stay.
    monkeypatch.setattr(
        ck, "germany_rows", lambda *_a: pd.DataFrame(columns=ck.COLUMNS)
    )
    old = pd.DataFrame(
        [{"study": "ebola", "rule": ck.RULE, "checkpoint": "old",
          "level": "national", "model": "m"}]
    )  # fmt: skip
    evidence = tmp_path / "scores.csv"
    old.reindex(columns=ck.COLUMNS).to_csv(evidence, index=False)
    ck.table(tmp_path, evidence, tmp_path / "checkpoints.csv", [])
    kept = pd.read_csv(evidence)
    assert kept["study"].tolist() == ["ebola"]


def test_a_german_unit_scores_a_run_s_own_segment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A run scores each segment from its folder, before any release, under
    # the label the rule gives it.
    from nowcastfoundation import forecaster

    seen = []
    monkeypatch.setattr(
        ck,
        "germany_unit",
        lambda cache, label, segment=None: seen.append((cache, label, segment)),
    )
    ck.main(["germany", str(tmp_path), "n100", str(tmp_path / "n100")])
    assert seen == [(tmp_path, "n100", tmp_path / "n100")]
    monkeypatch.delenv(forecaster.FINETUNED_ENV, raising=False)
    ck._pin("n100", tmp_path / "n100")
    assert os.environ[forecaster.FINETUNED_ENV] == str(tmp_path / "n100")
    ck._pin("abc")
    assert os.environ[forecaster.FINETUNED_ENV] == "abc"


def _saved(train: Path, n: int, **settings) -> Path:
    where = train / f"n{n}"
    where.mkdir(parents=True)
    (where / "settings.json").write_text(
        json.dumps({"hash": f"h{n}", "n_outbreaks": n, **settings})
    )
    return where


def test_a_run_s_table_scores_its_own_saved_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run's checkpoints are scored from its own folder, under the run's
    # name, beside the shared zero-shot reference.
    train, scores, ref = tmp_path / "train", tmp_path / "s", tmp_path / "r"
    _saved(train, 100, held_out_loss=0.5, held_out_loss_start=0.7)
    offloaded = _saved(train, 200)
    (offloaded / "held-out.json").write_text(
        json.dumps({"held_out_loss": 0.4, "held_out_loss_start": 0.7})
    )
    (train / "n400").mkdir()  # still training: no settings yet
    (scores / "n100").mkdir(parents=True)
    seen = {}

    def germany(folders):
        seen.update(folders)
        return pd.DataFrame(
            [{"study": "germany", "checkpoint": c, "level": "national"}
             for c in ("zero-shot", "n100")]
        ).reindex(columns=ck.COLUMNS)  # fmt: skip

    monkeypatch.setattr(ck, "germany_rows", germany)
    got = ck.run_table(train, scores, ref, "finetuned")
    assert seen == {ck.REFERENCE: ref, "n100": scores / "n100"}
    held = got.loc[got["study"] == "held_out"].set_index("checkpoint")
    assert held.loc["n200", "loss"] == 0.4
    assert held.loc["n100", "loss"] == 0.5
    by = got.drop_duplicates("checkpoint").set_index("checkpoint")
    assert by.loc["n200", "outbreaks"] == 200
    assert by.loc["n100", "run"] == "finetuned"
    assert by.loc["zero-shot", "run"] == "zero-shot"


def test_the_comparison_holds_each_run_and_one_zero_shot() -> None:
    def rows(run: str) -> pd.DataFrame:
        return pd.DataFrame(
            [{"study": "germany", "level": "national", "checkpoint": c,
              "run": r, "model": "m"}
             for c, r in (("zero-shot", "zero-shot"), ("n100", run))]
        ).reindex(columns=ck.COLUMNS)  # fmt: skip

    got = ck.comparison([rows("finetuned"), rows("nobiases")])
    assert sorted(got["run"]) == ["finetuned", "nobiases", "zero-shot"]


def test_the_german_config_scores_four_weeks_ahead_too() -> None:
    from nowcastgermany.evaluation import load_germany_config

    config = load_germany_config("packages/nowcastgermany/config/germany.toml")
    assert config.horizons == tuple(range(28, -29, -1))


TASKS = "tasks-0123456789ab"
"""The stubbed task store's name (`_unit_stubs`)."""


def _unit_stubs(monkeypatch: pytest.MonkeyPatch, seen: list) -> None:
    from nowcastgermany import data as dg
    from nowcastgermany import evaluation as de

    def forecasts(
        _models, _triangle, dates, *_args, horizons, targets, **_kwargs
    ):
        seen.append((list(dates), tuple(horizons), tuple(targets)))
        return pd.DataFrame(
            [
                {"origin": d, "horizon": h, "target": t}
                for d in dates
                for h in horizons
                for t in targets
            ]
        )

    monkeypatch.setattr(dg, "hub_triangle", lambda _path: pd.DataFrame())
    monkeypatch.setattr(de, "germany_forecasts", forecasts)
    monkeypatch.setattr(de, "with_truth", lambda fc, *_a: fc)
    monkeypatch.setattr(de, "truth_context", lambda *_a: pd.DataFrame())
    monkeypatch.setattr(ck, "record_precision", lambda _root: None)
    monkeypatch.setattr(ck, "_free", lambda: None)
    monkeypatch.setattr(ck, "german_tasks_dir", lambda *_a: Path(TASKS))
    monkeypatch.setattr(ck, "score_dates", lambda: 1000)


def test_a_german_unit_forecasts_the_config_s_horizons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Every label, the zero-shot reference and each checkpoint, takes the
    # German config's horizons, forecast days included.
    from nowcastgermany.evaluation import load_germany_config

    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "reference")
    want = load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    ).horizons
    assert {h for _, h, _ in seen} == {want}
    out = pd.read_csv(
        tmp_path / ck.GERMANY_UNIT / "reference" / f"{seen[0][0][0]}.csv.gz"
    )
    assert out["horizon"].max() == max(want)


def test_a_german_unit_redoes_dates_without_the_forecast_days(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A file written before forecast days were scored is forecast again;
    # one that reaches the last horizon is kept.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    first, second, *_ = de.nowcast_dates(config, held_out=False)
    root = tmp_path / ck.GERMANY_UNIT / "n100"
    root.mkdir(parents=True)
    pd.DataFrame({"origin": [first], "horizon": [0]}).to_csv(
        root / f"{first}.csv.gz", index=False
    )
    pd.DataFrame(
        {
            "origin": second,
            "horizon": max(config.horizons),
            "target": list(config.targets),
        }
    ).to_csv(root / f"{second}.csv.gz", index=False)
    keys = ck.unit_keys(ck.label_models("n100"), TASKS)
    (root / ck.WRITTEN_FILE).write_text(
        "".join(f"{second}\t{m}\t{k}\n" for m, k in keys.items())
    )
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "n100")
    done = seen[0][0]
    assert first in done
    assert second not in done


def test_the_evidence_table_scores_the_hub_s_horizons_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Forecast days are for the page; the table stays on the hub's 0 to
    # 28 days back, as the paper scores the teams.
    from nowcastgermany import evaluation as de

    root = tmp_path / ck.GERMANY_UNIT / "reference"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "model": "m",
            "origin": "2021-11-22",
            "target_end_date": ["2021-11-22", "2021-11-29"],
            "horizon": [0, 7],
            "value": 1.0,
            "truth": 1.0,
        }
    ).to_csv(root / "2021-11-22.csv.gz", index=False)
    seen: list = []

    def score(fc, _delay):
        seen.append(set(fc["horizon"]))
        return pd.DataFrame(columns=["model", *ck.GERMANY_CELL, "wis"])

    monkeypatch.setattr(de, "score_germany", score)
    monkeypatch.setattr(ck, "relative", lambda sc, *_a: sc)
    monkeypatch.setattr(ck, "matched", lambda sc, _cell: sc)
    ck.germany_rows({"reference": root})
    assert seen
    assert all(s == {0} for s in seen)


def test_the_german_config_gives_both_daily_views() -> None:
    # Germany is shown as daily counts and as the hub's 7-day sums.
    from nowcastgermany.evaluation import load_germany_config

    config = load_germany_config("packages/nowcastgermany/config/germany.toml")
    assert config.targets == ("7day", "daily")


def test_a_german_unit_forecasts_the_config_s_targets_and_redoes_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A date file with the 7-day sums alone, to the last horizon, is
    # forecast again for its daily counts.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    first = de.nowcast_dates(config, held_out=False)[0]
    root = tmp_path / ck.GERMANY_UNIT / "n100"
    root.mkdir(parents=True)
    pd.DataFrame(
        {"origin": [first], "horizon": [max(config.horizons)],
         "target": ["7day"]}
    ).to_csv(root / f"{first}.csv.gz", index=False)  # fmt: skip
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "n100")
    assert first in seen[0][0]
    assert {t for *_, t in seen} == {config.targets}


def _daily_unit(folder: Path, model: str, spread: float) -> None:
    # One origin's daily rows of `model` at DE: quantiles `spread` either
    # side of a truth of 100, so the WIS grows with `spread`.
    levels = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "model": model,
                "target": target,
                "origin": "2021-11-22",
                "location": "DE",
                "target_end_date": "2021-11-20",
                "horizon": -2,
                "quantile": q,
                "value": 100 + spread * (q - 0.5) * 4,
                "truth": 130.0,
                "truth_vintage": "2021-12-30",
            }
            for target in ("7day", "daily")
            for q in levels
        ]
    ).to_csv(folder / "2021-11-22.csv.gz", index=False)


def test_daily_rows_are_relative_to_the_config_s_daily_reference(
    tmp_path: Path,
) -> None:
    from nowcastgermany.evaluation import load_germany_config

    config = load_germany_config("packages/nowcastgermany/config/germany.toml")
    assert config.daily_baseline == "foundation_zeroshot"
    ref, n100 = tmp_path / "reference", tmp_path / "n100"
    _daily_unit(ref, "foundation_zeroshot", 10.0)
    _daily_unit(n100, "foundation", 40.0)
    rows = ck.germany_rows(
        {ck.REFERENCE: ref, "n100": n100},
        target="daily",
        baseline=config.daily_baseline,
    )
    assert set(rows["target"]) == {"daily"}
    one = rows.set_index("checkpoint")["rel_wis"]
    assert one["zero-shot"] == pytest.approx(1.0)
    # Wider quantiles reach the truth of 130: a lower WIS than zero-shot.
    assert one["n100"] < 1.0


def test_a_run_s_daily_table_holds_both_views_by_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The SI's daily comparison: each checkpoint's relative WIS on daily
    # counts and on the 7-day sums, by level, in the comparison layout.
    train = tmp_path / "train"
    _saved(train, 100)
    _saved(train, 200)
    scores = tmp_path / "s"
    for n in (100, 200):
        (scores / f"n{n}").mkdir(parents=True)
    seen = []

    def germany(folders, target="7day", baseline=ck.BASELINE):
        seen.append((target, baseline, sorted(folders)))
        return pd.DataFrame(
            [{"checkpoint": c, "level": "national", "target": target,
              "model": "foundation_zeroshot",
              "rel_wis": {"zero-shot": 1.0, "n100": 0.8, "n200": 0.6}[c]}
             for c in ("zero-shot", "n100", "n200")]
        ).reindex(columns=ck.COLUMNS)  # fmt: skip

    monkeypatch.setattr(ck, "germany_rows", germany)
    got = ck.daily_table(train, scores, tmp_path / "r", "finetuned")
    assert {(t, b) for t, b, _ in seen} == {
        ("7day", "randomwalknowcast"),
        ("daily", "foundation_zeroshot"),
    }
    assert list(got.columns) == ["set", "run", "outbreaks", "score"]
    assert sorted(got["set"].unique()) == [
        "Germany, 7-day sums, national",
        "Germany, daily counts, national",
    ]
    assert set(got["run"]) == {"finetuned"}
    by = got.set_index(["set", "outbreaks"])["score"]
    assert by[("Germany, daily counts, national", 200)] == 0.6


def test_a_german_unit_redoes_dates_forecast_from_other_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A complete date file is kept only if it was forecast from the
    # current task store: files from other task-building code, or with no
    # record, are forecast again, and each date written is recorded.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    old, unrecorded, current, *_ = de.nowcast_dates(config, held_out=False)
    root = tmp_path / ck.GERMANY_UNIT / "n100"
    root.mkdir(parents=True)
    for date in (old, unrecorded, current):
        pd.DataFrame(
            {
                "origin": date,
                "horizon": max(config.horizons),
                "target": list(config.targets),
            }
        ).to_csv(root / f"{date}.csv.gz", index=False)
    keys = ck.unit_keys(ck.label_models("n100"), TASKS)
    (root / ck.WRITTEN_FILE).write_text(
        f"{old}\ttasks-ffffffffffff\n"
        + "".join(f"{current}\t{m}\t{k}\n" for m, k in keys.items())
    )
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "n100")
    done = seen[0][0]
    assert old in done
    assert unrecorded in done
    assert current not in done
    rec = ck.written(root).items()
    got = {k for (d, m), k in rec if d == old and m != ck.EVERY}
    assert got == set(keys.values())


def test_a_reference_unit_redoes_only_the_models_whose_code_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The reference's forecasts do not depend on a checkpoint, so each
    # date's rows of a model are kept until that model's code or the
    # German config changes (`model_key`); a change redoes that model's
    # rows alone and keeps the others'.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    dates = de.nowcast_dates(config)
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    asked: list = []
    real = de.germany_forecasts

    def forecasts(models, *args, **kwargs):
        asked.append(tuple(models))
        return real(models, *args, **kwargs).assign(model=models[0])

    monkeypatch.setattr(ck, "label_models", lambda *_a, **_k: ("a", "b"))
    keys = {"a": "code-a", "b": "code-b"}
    monkeypatch.setattr(ck, "model_key", lambda m: keys[m])
    root = tmp_path / ck.GERMANY_UNIT / ck.REFERENCE
    monkeypatch.setattr(de, "germany_forecasts", forecasts)
    ck.germany_unit(tmp_path, ck.REFERENCE)
    assert asked == [("a", "b")]
    keys["b"] = "code-b2"
    asked.clear()
    ck.germany_unit(tmp_path, ck.REFERENCE)
    assert asked == [("b",)]
    one = pd.read_csv(root / f"{dates[0]}.csv.gz")
    assert set(one["model"]) == {"a", "b"}
    asked.clear()
    ck.germany_unit(tmp_path, ck.REFERENCE)
    assert asked == []


def test_a_checkpoint_unit_keys_its_dates_on_the_task_store_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A checkpoint's forecasts are its own: its dates are kept while the
    # task store is the same, whatever the models' code.
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    monkeypatch.setattr(ck, "model_key", lambda _m: "changes every call")
    ck.germany_unit(tmp_path, "n100")
    seen.clear()
    ck.germany_unit(tmp_path, "n100")
    assert seen == []


def test_scores_are_the_hub_window_and_plots_start_earlier() -> None:
    # German nowcast dates are the hub's submission window in the
    # development half; the plots' truth starts at plot_start as context.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    assert config.plot_start == "2021-05-10"
    assert not hasattr(de, "development_dates")
    dates = de.nowcast_dates(config)
    assert (dates[0], dates[-1]) == ("2021-11-22", "2022-02-09")


def test_a_german_unit_forecasts_only_the_hub_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nowcastgermany import evaluation as de

    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "n100")
    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    done = [d for dates, *_ in seen for d in dates]
    assert done == de.nowcast_dates(config)


def test_units_sharing_a_cache_write_through_their_own_temporary_files(
    tmp_path,
):
    # Two units in one cache both write the shared truth file; a fixed
    # temporary name let one rename away the other's (FileNotFoundError).
    # Another writer's temporary file in the way does not stop this one.
    import pandas as pd

    from nowcastgermany.checkpoint import _write

    path = tmp_path / "truth.csv.gz"
    (tmp_path / "truth.csv.gz.tmp").mkdir()
    _write(pd.DataFrame({"a": [1]}), path)
    assert pd.read_csv(path)["a"].tolist() == [1]
    assert [p.name for p in tmp_path.iterdir() if p.is_file()] == [path.name]


def test_a_unit_drops_the_rows_of_a_model_it_no_longer_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A renamed model (b to c) is forecast under its new name, and the old
    # name's rows go from every date, also those nothing else redoes.
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    dates = de.nowcast_dates(config)
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    asked: list = []
    real = de.germany_forecasts

    def forecasts(models, *args, **kwargs):
        asked.append(tuple(models))
        out = real(models, *args, **kwargs)
        return pd.concat([out.assign(model=m) for m in models])

    names = ["a", "b"]
    monkeypatch.setattr(ck, "label_models", lambda *_a, **_k: tuple(names))
    monkeypatch.setattr(ck, "model_key", lambda m: f"code-{m}")
    monkeypatch.setattr(de, "germany_forecasts", forecasts)
    root = tmp_path / ck.GERMANY_UNIT / ck.REFERENCE
    ck.germany_unit(tmp_path, ck.REFERENCE)
    names[:] = ["a", "c"]
    asked.clear()
    ck.germany_unit(tmp_path, ck.REFERENCE)
    assert asked == [("c",)]
    for d in dates:
        assert set(pd.read_csv(root / f"{d}.csv.gz")["model"]) == {"a", "c"}
    # A model dropped with nothing new: no forecast, its rows still go.
    names[:] = ["a"]
    asked.clear()
    ck.germany_unit(tmp_path, ck.REFERENCE)
    assert asked == []
    for d in dates:
        assert set(pd.read_csv(root / f"{d}.csv.gz")["model"]) == {"a"}


@pytest.mark.parametrize(
    ("part", "kept"),
    [("nowcast", {-7, 0}), ("forecast", {7}), ("all", {-7, 0, 7})],
)
def test_german_rows_score_the_horizons_asked_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, part: str, kept: set
) -> None:
    # Nowcasts are the hub's days back (0 and before), forecasts the days
    # after the origin, and `all` both.
    from nowcastgermany import evaluation as de

    root = tmp_path / ck.GERMANY_UNIT / "reference"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "model": "m",
            "origin": "2021-11-22",
            "target_end_date": ["2021-11-15", "2021-11-22", "2021-11-29"],
            "horizon": [-7, 0, 7],
            "value": 1.0,
            "truth": 1.0,
        }
    ).to_csv(root / "2021-11-22.csv.gz", index=False)
    seen: list = []

    def score(fc, _delay):
        seen.append(set(fc["horizon"]))
        return pd.DataFrame(columns=["model", *ck.GERMANY_CELL, "wis"])

    monkeypatch.setattr(de, "score_germany", score)
    monkeypatch.setattr(ck, "relative", lambda sc, *_a: sc)
    monkeypatch.setattr(ck, "matched", lambda sc, _cell: sc)
    ck.germany_rows({"reference": root}, horizons=part)
    assert seen
    assert all(s == kept for s in seen)


def test_a_run_s_horizon_table_scores_each_part_of_its_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run's saved checkpoints with zero-shot, once per part of the
    # horizons, each row tagged with its part, outbreaks and run.
    train, scores, ref = tmp_path / "train", tmp_path / "s", tmp_path / "r"
    _saved(train, 100)
    (scores / "n100").mkdir(parents=True)
    seen: list = []

    def germany(folders, horizons="nowcast"):
        seen.append((dict(folders), horizons))
        return pd.DataFrame(
            [{"study": "germany", "checkpoint": c, "level": "national",
              "rel_wis": 1.0}
             for c in ("zero-shot", "n100")]
        ).reindex(columns=ck.COLUMNS)  # fmt: skip

    monkeypatch.setattr(ck, "germany_rows", germany)
    got = ck.horizon_table(train, scores, ref, "finetuned")
    assert [h for _, h in seen] == list(ck.HORIZON_PARTS)
    assert seen[0][0] == {ck.REFERENCE: ref, "n100": scores / "n100"}
    assert sorted(set(got["horizons"])) == sorted(ck.HORIZON_PARTS)
    by = got.drop_duplicates("checkpoint").set_index("checkpoint")
    assert by.loc["n100", "outbreaks"] == 100
    assert by.loc["n100", "run"] == "finetuned"
    assert by.loc["zero-shot", "outbreaks"] == 0
    assert by.loc["zero-shot", "run"] == "zero-shot"


def test_a_unit_s_workers_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ck.WORKERS_ENV, raising=False)
    assert ck.score_workers() == 1
    monkeypatch.setenv(ck.WORKERS_ENV, "4")
    assert ck.score_workers() == 4


def _unit_files(root: Path) -> dict[str, pd.DataFrame]:
    return {p.name: pd.read_csv(p) for p in sorted(root.glob("*.csv.gz"))}


def test_a_unit_s_card_log_leaves_its_rows_as_they_were(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The card's log (`nowcastutils.gpulog`) only reads the card and
    # writes gpu.csv: a unit sampling every field nvidia-smi gives writes
    # the rows, records and timings of a unit that logs no card.
    from nowcastutils import gpulog

    full = {
        "util": 90.0,
        "mb": 30000.0,
        "sm_mhz": 1740.0,
        "mem_mhz": 7250.0,
        "power_w": 280.0,
        "power_limit_w": 300.0,
        "temp_c": 71.0,
        "throttle": 4,
        "pcie_gen": 4.0,
        "pcie_width": 16.0,
        "gpu": "00000000:41:00.0",
    }
    monkeypatch.setattr(gpulog, "read_card", lambda: full)
    _unit_stubs(monkeypatch, [])
    monkeypatch.setattr(ck, "score_dates", lambda: 3)
    monkeypatch.setenv(ck.WORKERS_ENV, "1")
    out = {}
    for device in ("cpu", "cuda"):
        monkeypatch.setenv("DEVICE", device)
        root = tmp_path / device / ck.GERMANY_UNIT / "n100"
        ck.germany_unit(tmp_path / device, "n100")
        timings = pd.read_csv(root / "timings.csv").drop(
            columns="seconds", errors="ignore"
        )
        out[device] = (_unit_files(root), ck.written(root), timings)
    cpu, cuda = out["cpu"], out["cuda"]
    assert cpu[0].keys() == cuda[0].keys()
    for name, rows in cpu[0].items():
        pd.testing.assert_frame_equal(rows, cuda[0][name])
    assert cpu[1] == cuda[1]
    pd.testing.assert_frame_equal(cpu[2], cuda[2])
    # Only the CUDA unit logs its card, with its clocks and power.
    unit = Path(ck.GERMANY_UNIT) / "n100" / ck.GPU_LOG
    assert not (tmp_path / "cpu" / unit).exists()
    log = pd.read_csv(tmp_path / "cuda" / unit)
    assert list(log.columns) == list(gpulog.COLUMNS)
    sampled = log.loc[log["samples"] > 0]
    assert len(sampled) > 0
    assert (sampled["power_limit_w"] == 300).all()


def test_a_unit_on_its_own_gpu_feeds_its_workers_from_one_model_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # On a GPU of its own the unit's workers ask one model server, which
    # holds the model, for their passes: started once the checkpoint is
    # pinned, so it loads the unit's, and stopped once the unit is done.
    # The card's log takes the server's torch memory. A unit forecasting
    # in one process holds the model itself.
    import contextlib

    from nowcastfoundation.backends import served
    from nowcastutils import gpulog

    events: list = []

    class Server:
        def memory(self) -> dict[str, float]:
            return {"reserved_mb": 1234.0, "allocated_peak_mb": 567.0}

    @contextlib.contextmanager
    def serve(_loader=None):
        events.append(("serve", os.environ.get("BDBV_CHRONOS_FT")))
        monkeypatch.setattr(served, "client", Server)
        try:
            yield
        finally:
            events.append("stop")
            monkeypatch.setattr(served, "client", lambda: None)

    def chunk_results(unit, triangle, chunks, n_workers, _start):
        events.append(("chunks", n_workers))
        for need, chunk in chunks:
            yield (need, chunk), ck._forecast_chunk(unit, triangle, need, chunk)

    monkeypatch.setattr(gpulog, "read_card", lambda: None)
    _unit_stubs(monkeypatch, [])
    monkeypatch.setattr(ck, "score_dates", lambda: 3)
    monkeypatch.setattr(served, "serve", serve)
    monkeypatch.setattr(served, "client", lambda: None)
    monkeypatch.setattr(ck, "_chunk_results", chunk_results)
    monkeypatch.setenv("DEVICE", "cuda")
    monkeypatch.setenv(ck.CUDA_WORKERS_ENV, "3")
    ck.germany_unit(tmp_path / "served", "n100")
    assert events[:2] == [("serve", "n100"), ("chunks", 3)]
    assert events[-1] == "stop"
    assert events.count("stop") == 1
    root = tmp_path / "served" / ck.GERMANY_UNIT / "n100"
    log = pd.read_csv(root / ck.GPU_LOG)
    assert len(log) > 0
    assert (log["reserved_mb"] == 1234.0).all()
    assert (log["allocated_peak_mb"] == 567.0).all()
    events.clear()
    monkeypatch.setenv(ck.CUDA_WORKERS_ENV, "1")
    ck.germany_unit(tmp_path / "one", "n100")
    assert events[0] == ("chunks", 1)
    assert "stop" not in events


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
@pytest.mark.parametrize("step", [1, 3])
def test_a_unit_split_over_workers_writes_what_one_process_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: int
) -> None:
    # The dates are forecast in the chunks one process forecasts them
    # in, split over the workers, so every date's rows, records and
    # timings are the same. Forked here, so the workers see the stubs.
    import multiprocessing

    from nowcastgermany import evaluation as de

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("no fork on this platform")
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    real = de.germany_forecasts

    def forecasts(models, *args, **kwargs):
        out = real(models, *args, **kwargs)
        # Rows that depend on the chunk, as Chronos-3's batched passes
        # may: a split that changed the chunks would change them.
        return out.assign(
            model=models[0], value=len(args[1]) * 10 + out["horizon"]
        )

    monkeypatch.setattr(de, "germany_forecasts", forecasts)
    monkeypatch.setattr(ck, "score_dates", lambda: step)
    monkeypatch.setattr(ck, "START_METHOD", "fork")
    out = {}
    for n in (1, 3):
        monkeypatch.setenv(ck.WORKERS_ENV, str(n))
        cache = tmp_path / f"w{n}"
        ck.germany_unit(cache, "n100")
        root = cache / ck.GERMANY_UNIT / "n100"
        timings = pd.read_csv(root / "timings.csv")
        out[n] = (
            _unit_files(root),
            ck.written(root),
            len(timings),
            sorted(timings["dates"]),
        )
    one, three = out[1], out[3]
    assert one[0].keys() == three[0].keys()
    assert len(one[0]) == 80
    for name, rows in one[0].items():
        pd.testing.assert_frame_equal(rows, three[0][name])
    assert one[1:] == three[1:]
    # Resumed in one process, the split unit has nothing left to do.
    monkeypatch.setenv(ck.WORKERS_ENV, "1")
    seen.clear()
    ck.germany_unit(tmp_path / "w3", "n100")
    assert seen == []


def test_a_worker_pins_itself_to_its_share_of_the_unit_s_cores(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import multiprocessing

    from nowcastgermany import data as dg
    from nowcastutils import devices

    pinned: list = []
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda _pid, c: pinned.append(c), raising=False
    )
    monkeypatch.setattr(devices, "allowed_cpus", lambda: [4, 5, 6, 7])
    monkeypatch.setattr(dg, "hub_triangle", lambda _path: pd.DataFrame())
    monkeypatch.delenv("BDBV_CHRONOS_FT", raising=False)
    monkeypatch.setattr(workers, "watch_parent", lambda _parent: None)
    counter = multiprocessing.Value("i", 0)
    for _ in range(2):
        ck._start_worker("abc", None, tmp_path, counter, 2, os.getpid())
    assert pinned == [[4, 5], [6, 7]]
    assert os.environ["BDBV_CHRONOS_FT"] == "abc"


def test_a_unit_on_cuda_forecasts_in_one_process_unless_its_gpu_is_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On a shared card one process holds the unit's share; on a GPU of
    # its own (`CUDA_WORKERS_ENV`) its workers each feed the card.
    monkeypatch.setenv(ck.WORKERS_ENV, "4")
    monkeypatch.delenv(ck.CUDA_WORKERS_ENV, raising=False)
    monkeypatch.setenv("DEVICE", "cuda")
    assert ck.score_workers() == 1
    monkeypatch.setenv(ck.CUDA_WORKERS_ENV, "8")
    assert ck.score_workers() == 8
    monkeypatch.setenv("DEVICE", "cpu")
    assert ck.score_workers() == 4


def test_a_worker_watches_its_coordinator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import multiprocessing

    from nowcastgermany import data as dg

    watched: list = []
    monkeypatch.setattr(workers, "watch_parent", watched.append)
    monkeypatch.setattr(dg, "hub_triangle", lambda _path: pd.DataFrame())
    monkeypatch.delenv("BDBV_CHRONOS_FT", raising=False)
    counter = multiprocessing.Value("i", 0)
    ck._start_worker("abc", None, tmp_path, counter, 2, 1234)
    assert watched == [1234]


_HELPER = """
import os
import time
from pathlib import Path

from nowcastutils import workers


def start(label, segment, path, counter, n_workers, parent):
    if WATCH:
        workers.watch_parent(parent)


def chunk(unit, need, dates):
    (unit.root / f"{os.getpid()}.pid").touch()
    time.sleep(120)
    return []
"""

_COORDINATOR = """
import sys
from pathlib import Path

import helper
from nowcastgermany import checkpoint as ck

if __name__ == "__main__":
    ck._start_worker = helper.start
    ck._worker_chunk = helper.chunk
    root = Path(sys.argv[1])
    unit = ck._Unit(root, root, ("m",))
    chunks = [(("m",), [str(i)]) for i in range(4)]
    for _ in ck._chunk_results(unit, None, chunks, 2, ("abc", None, root)):
        pass
"""


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize(
    ("signal_name", "watch"), [("SIGKILL", True), ("SIGTERM", False)]
)
def test_a_unit_s_workers_stop_with_their_coordinator(
    tmp_path: Path, signal_name: str, watch: bool
) -> None:
    # A killed coordinator leaves no worker forecasting on: a worker
    # watches its parent, and a coordinator stopped by SIGTERM stops its
    # workers itself.
    import signal
    import subprocess
    import sys
    import time

    (tmp_path / "helper.py").write_text(f"WATCH = {watch}\n{_HELPER}")
    (tmp_path / "coordinator.py").write_text(_COORDINATOR)
    root = tmp_path / "unit"
    root.mkdir()
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(tmp_path), os.environ.get("PYTHONPATH", "")]
        ),
    }
    proc = subprocess.Popen(
        [sys.executable, str(tmp_path / "coordinator.py"), str(root)], env=env
    )
    try:
        deadline = time.monotonic() + 60
        while len(list(root.glob("*.pid"))) < 2:
            assert proc.poll() is None, "the coordinator stopped early"
            assert time.monotonic() < deadline, "the workers never started"
            time.sleep(0.1)
        pids = [int(p.stem) for p in root.glob("*.pid")]
        proc.send_signal(getattr(signal, signal_name))
        proc.wait(timeout=30)
        deadline = time.monotonic() + 10
        while not all(_gone(p) for p in pids):
            assert time.monotonic() < deadline, "a worker outlived its unit"
            time.sleep(0.1)
    finally:
        proc.kill()
        for p in root.glob("*.pid"):
            if not _gone(int(p.stem)):
                os.kill(int(p.stem), signal.SIGKILL)


def test_a_model_revision_redoes_only_that_model_s_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A checkpoint date written before a model's revision redoes that
    # model's rows alone (rows keyed on their tasks and no code key).
    from nowcastgermany import evaluation as de

    monkeypatch.setattr(ck, "model_key", lambda _m: "")

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    date = de.nowcast_dates(config, held_out=False)[0]
    root = tmp_path / ck.GERMANY_UNIT / "n100"
    root.mkdir(parents=True)
    models = ck.label_models("n100")
    pd.DataFrame(
        {
            "model": models[0],
            "origin": date,
            "horizon": max(config.horizons),
            "target": list(config.targets),
        }
    ).to_csv(root / f"{date}.csv.gz", index=False)
    (root / ck.WRITTEN_FILE).write_text(f"{date}\t{TASKS}\n")
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    asked: list = []
    real = de.germany_forecasts

    def forecasts(models_, triangle, dates, *args, **kwargs):
        if date in dates:
            asked.append(tuple(models_))
        out = real(models_, triangle, dates, *args, **kwargs)
        return out.assign(model=models_[0])

    monkeypatch.setattr(de, "germany_forecasts", forecasts)
    ck.germany_unit(tmp_path, "n100")
    revised = tuple(m for m in models if m in ck.MODEL_REVISIONS)
    assert revised
    assert asked == [revised]


def test_a_german_unit_s_shards_and_join_write_what_one_unit_does(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Each shard forecasts its share of the dates into the per-date
    # cache; the unit run after them forecasts nothing more.
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    monkeypatch.setattr(ck, "score_dates", lambda: 2)
    one, sharded = tmp_path / "one", tmp_path / "sharded"
    ck.germany_unit(one, "n100")
    whole = [d for dates, _, _ in seen for d in dates]
    seen.clear()
    for k in range(3):
        monkeypatch.setenv(ck.SHARD_ENV, f"{k}/3")
        ck.germany_unit(sharded, "n100")
    shards = [d for dates, _, _ in seen for d in dates]
    assert sorted(shards) == sorted(whole)
    assert len(shards) == len(set(shards))
    seen.clear()
    monkeypatch.setenv(ck.SHARD_ENV, ck.CHECK)
    ck.germany_unit(sharded, "n100")
    assert seen == []
    a, b = one / ck.GERMANY_UNIT / "n100", sharded / ck.GERMANY_UNIT / "n100"
    files = sorted(p.name for p in a.glob("*.csv.gz"))
    assert files == sorted(p.name for p in b.glob("*.csv.gz"))
    for name in files:
        pd.testing.assert_frame_equal(
            pd.read_csv(a / name), pd.read_csv(b / name)
        )
    assert ck.written(a) == ck.written(b)


@pytest.mark.parametrize("given", ["3/3", "x/2", "1", "checks"])
def test_a_shard_outside_its_count_is_an_error(
    monkeypatch: pytest.MonkeyPatch, given: str
) -> None:
    monkeypatch.setenv(ck.SHARD_ENV, given)
    with pytest.raises(ValueError, match=ck.SHARD_ENV):
        ck.score_shard()


def test_a_check_run_fails_on_a_date_its_shards_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    monkeypatch.setenv(ck.SHARD_ENV, "0/2")
    ck.germany_unit(tmp_path, "n100")
    seen.clear()
    monkeypatch.setenv(ck.SHARD_ENV, ck.CHECK)
    with pytest.raises(RuntimeError, match="not done by its shards"):
        ck.germany_unit(tmp_path, "n100")
    assert seen == []


def test_a_shard_cleans_dropped_models_from_its_own_dates_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nowcastgermany import evaluation as de

    seen: list = []
    _unit_stubs(monkeypatch, seen)
    ck.germany_unit(tmp_path, "n100")
    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    dates = sorted(de.nowcast_dates(config, held_out=False))
    root = tmp_path / ck.GERMANY_UNIT / "n100"
    for d in dates[:2]:
        (root / ck.WRITTEN_FILE).open("a").write(f"{d}\tdropped\tkey\n")
        old = pd.read_csv(root / f"{d}.csv.gz")
        ck._write(old.assign(model="dropped"), root / f"{d}.csv.gz")
    monkeypatch.setenv(ck.SHARD_ENV, "0/2")
    ck.germany_unit(tmp_path, "n100")
    # Its own date is cleaned; the other shard's is left to that shard.
    assert pd.read_csv(root / f"{dates[0]}.csv.gz").empty
    assert set(pd.read_csv(root / f"{dates[1]}.csv.gz")["model"]) == {"dropped"}


def test_a_size_s_reference_runs_the_reference_s_models_at_its_size(
    tmp_path, monkeypatch
):
    # `reference-<size>` is zero-shot at a smaller size: the reference's
    # models, its rows zero-shot's, forecast at that size; `reference`
    # leaves the size to the environment.
    config = tmp_path / "germany.toml"
    config.write_text(
        '[nowcast]\nmodels = ["randomwalknowcast", "foundation_zeroshot",'
        ' "foundation"]\n'
    )
    assert ck.reference_label("base") == "reference"
    assert ck.reference_label("tiny") == "reference-tiny"
    assert ck.is_reference("reference-tiny")
    assert not ck.is_reference("reference-nope")
    assert not ck.is_reference("abc123")
    # The baseline too, so a size's reference files hold every model its
    # runs are compared with, whether or not base's reference runs.
    assert ck.label_models("reference-tiny", config) == (
        "randomwalknowcast",
        "foundation_zeroshot",
    )
    rows = pd.DataFrame({"model": ["foundation_zeroshot"]})
    assert ck.tag(rows, "reference-tiny")["checkpoint"].tolist() == [
        "zero-shot"
    ]
    # Recorded before `_pin` writes them, so both are restored after.
    monkeypatch.setenv("CHRONOS_SIZE", "base")
    monkeypatch.setenv("BDBV_CHRONOS_FT", "")
    monkeypatch.delenv("CHRONOS_SIZE")
    ck._pin("reference-tiny")
    assert os.environ["CHRONOS_SIZE"] == "tiny"
    assert os.environ["BDBV_CHRONOS_FT"] == ck.REFERENCE_PIN
    monkeypatch.delenv("CHRONOS_SIZE", raising=False)
    ck._pin("reference")
    assert "CHRONOS_SIZE" not in os.environ


def test_a_size_s_reference_keeps_its_own_baseline_rows(tmp_path):
    # A size's unit that holds randomwalknowcast takes none from base's.
    for label in ("reference", "reference-tiny"):
        (tmp_path / label).mkdir()
        pd.DataFrame(
            {
                "model": ["randomwalknowcast", "foundation_zeroshot"],
                "origin": ["2022-01-01"] * 2,
            }
        ).to_csv(tmp_path / label / "2022-01-01.csv.gz", index=False)
    got = ck.unit_cached("reference-tiny", tmp_path / "reference-tiny")
    assert sorted(got["model"]) == ["foundation_zeroshot", "randomwalknowcast"]


def test_label_models_change_only_which_models_a_size_s_reference_runs():
    # Each model's rows are forecast on their own (`germany_forecasts`),
    # so running the baseline in a size's reference leaves every other
    # model's rows, and every unit's at base, as they were.
    config = Path("packages/nowcastgermany/config/germany.toml")
    models = ck.german_models(config)
    zero = tuple(m for m in models if m.startswith(ck.ZERO_SHOT))
    assert ck.label_models("reference", config) == (ck.BASELINE, *zero)
    for size in ("tiny", "mini", "small", "large"):
        got = ck.label_models(f"reference-{size}", config)
        assert got == ck.label_models("reference", config)
    assert all(not m.startswith(ck.ZERO_SHOT) for m in ck.label_models("n1"))


def test_a_size_s_reference_takes_the_baseline_from_base_s_unit(tmp_path):
    # `reference-<size>` forecasts no randomwalknowcast: its rows come
    # from base's `reference` unit beside it; base's own are as cached.
    def write(folder, models):
        folder.mkdir(parents=True)
        pd.DataFrame(
            {"model": models, "origin": ["2022-01-01"] * len(models)}
        ).to_csv(folder / "2022-01-01.csv.gz", index=False)

    write(tmp_path / "reference", ["randomwalknowcast", "foundation_zeroshot"])
    write(tmp_path / "reference-tiny", ["foundation_zeroshot"])
    got = ck.unit_cached("reference-tiny", tmp_path / "reference-tiny")
    assert sorted(got["model"]) == ["foundation_zeroshot", "randomwalknowcast"]
    base = ck.unit_cached("reference", tmp_path / "reference")
    assert sorted(base["model"]) == ["foundation_zeroshot", "randomwalknowcast"]


def test_the_models_on_cpus_are_the_label_s_non_chronos_ones() -> None:
    # Chronos-3 (`foundation*`) takes the unit's GPU; randomwalknowcast
    # needs none.
    assert ck.cpu_models(ck.label_models(ck.REFERENCE)) == (ck.BASELINE,)
    assert ck.cpu_models(ck.label_models("reference-tiny")) == (ck.BASELINE,)
    assert ck.cpu_models(ck.label_models("n100")) == ()


def _split_stubs(monkeypatch: pytest.MonkeyPatch, asked: list) -> None:
    """A reference of a CPU model and a Chronos-3 one, each its own rows."""
    from nowcastgermany import evaluation as de

    seen: list = []
    _unit_stubs(monkeypatch, seen)
    real = de.germany_forecasts

    def forecasts(models, *args, **kwargs):
        asked.append(tuple(models))
        out = real(models, *args, **kwargs)
        return pd.concat(
            [out.assign(model=m, value=len(m)) for m in models],
            ignore_index=True,
        )

    names = ("randomwalknowcast", "foundation_zeroshot")
    monkeypatch.setattr(ck, "label_models", lambda *_a, **_k: names)
    monkeypatch.setattr(ck, "model_key", lambda m: f"code-{m}")
    monkeypatch.setattr(de, "germany_forecasts", forecasts)


def _rows(root: Path) -> pd.DataFrame:
    """Every date file's rows of a unit, in one order."""
    frames = [pd.read_csv(p) for p in sorted(root.glob("*.csv.gz"))]
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(list(out.columns)).reset_index(drop=True)


def test_a_reference_s_cpu_pass_forecasts_its_cpu_models_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # With SCORE_MODELS=cpu the unit forecasts only the models that need
    # no GPU (`cpu_models`), on CPUs; the unit's GPU pass then finds
    # them done and forecasts Chronos-3 alone. The rows are those of one
    # pass with every model.
    asked: list = []
    _split_stubs(monkeypatch, asked)
    precision: list = []
    monkeypatch.setattr(ck, "record_precision", precision.append)
    monkeypatch.setenv(ck.MODELS_ENV, "cpu")
    ck.germany_unit(tmp_path / "split", ck.REFERENCE)
    assert asked == [("randomwalknowcast",)]
    # The CPU pass records no precision: the GPU pass's is the unit's.
    assert precision == []
    root = tmp_path / "split" / ck.GERMANY_UNIT / ck.REFERENCE
    assert set(_rows(root)["model"]) == {"randomwalknowcast"}
    asked.clear()
    # Run again, it has nothing left to do.
    ck.germany_unit(tmp_path / "split", ck.REFERENCE)
    assert asked == []
    monkeypatch.delenv(ck.MODELS_ENV)
    ck.germany_unit(tmp_path / "split", ck.REFERENCE)
    assert asked == [("foundation_zeroshot",)]
    assert len(precision) == 1
    asked.clear()
    ck.germany_unit(tmp_path / "whole", ck.REFERENCE)
    assert asked == [("randomwalknowcast", "foundation_zeroshot")]
    whole = tmp_path / "whole" / ck.GERMANY_UNIT / ck.REFERENCE
    pd.testing.assert_frame_equal(_rows(root), _rows(whole))
    # Each date and model is recorded with the key of one pass.
    assert ck.written(root) == ck.written(whole)


def test_a_checkpoint_s_cpu_pass_forecasts_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A checkpoint runs Chronos-3 alone: nothing for CPUs.
    seen: list = []
    _unit_stubs(monkeypatch, seen)
    monkeypatch.setenv(ck.MODELS_ENV, "cpu")
    ck.germany_unit(tmp_path, "n100")
    assert seen == []


def test_the_models_setting_is_checked() -> None:
    with pytest.raises(ValueError, match=ck.MODELS_ENV):
        ck.only_models(("a",), "gpu")
    assert ck.only_models(("a", "foundation"), "") == ("a", "foundation")
    assert ck.only_models(("a", "foundation"), "cpu") == ("a",)
