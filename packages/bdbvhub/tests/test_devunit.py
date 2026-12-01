"""Ebola development scores for the fine-tuning dashboard (bdbvhub.devunit).

The fine-tuning workflow shows the Ebola hub's development rounds beside
the German development half: each model's forecasts as the dashboard's
quantile files, on the hub's targets with the 42-day truth, and the
pairwise relative scores on shared forecasts. The test part, from the
round `heldout.ebola_from` names, is never written.
"""

import gzip

import numpy as np
import pandas as pd
import pytest


def _samples(models=("randomwalknowcast", "foundation_zeroshot")):
    """Samples of two releases: 2026-10-24 (round 2026-10-31) and 2026-11-01
    (round 2026-11-07), for the country and one province, ten draws."""
    rows = []
    for model in models:
        for origin, ref in (
            ("2026-10-24", "2026-10-31"),
            ("2026-11-01", "2026-11-07"),
        ):
            ref = pd.Timestamp(ref)
            # One week before the hub's horizons, its eight, one after.
            weeks = [ref + pd.Timedelta(weeks=h) for h in range(-5, 5)]
            for loc in ("CD", "CD-IT"):
                for week in weeks:
                    for s in range(10):
                        rows.append(
                            {
                                "location": loc,
                                "target_end_date": f"{week:%Y-%m-%d}",
                                "sample": s + 1,
                                "value": float(s),
                                "model": model,
                                "origin": origin,
                            }
                        )
    return pd.DataFrame(rows)


def _truth():
    weeks = pd.date_range("2026-09-01", "2026-12-31", freq="W-SAT")
    return pd.DataFrame(
        [
            {
                "location": loc,
                "target_end_date": f"{w:%Y-%m-%d}",
                "truth": 4.0,
                "truth_vintage": f"{w + pd.Timedelta(days=42):%Y-%m-%d}",
            }
            for loc in ("CD", "CD-IT")
            for w in weeks
            if w <= pd.Timestamp("2026-10-24")
        ]
    )


def test_every_release_is_development_until_the_test_part_is_set():
    from bdbvhub.devunit import development

    releases = ["2026-10-17", "2026-10-24", "2026-11-01", "2026-11-08"]
    assert development(releases, None) == releases
    # 2026-11-01 feeds the round of 2026-11-07, the test part's first.
    assert development(releases, "2026-11-07") == ["2026-10-17", "2026-10-24"]


def test_a_release_s_round_is_the_hub_s():
    from bdbvhub.devunit import round_of

    # A Saturday release feeds the round a week later; a Friday one the
    # round eight days later, its own having closed on the Tuesday.
    assert round_of("2026-10-24") == "2026-10-31"
    assert round_of("2026-10-23") == "2026-10-31"
    assert round_of("2026-10-27") == "2026-10-31"
    assert round_of("2026-10-28") == "2026-11-07"


def test_the_unit_rows_are_the_hub_s_targets_as_dashboard_quantiles():
    from bdbvhub.devunit import QUANTILES, TARGET, unit_rows

    rows = unit_rows(_samples(), _truth())
    assert set(rows.columns) >= {
        "model",
        "target",
        "origin",
        "location",
        "target_end_date",
        "horizon",
        "quantile",
        "value",
        "truth",
        "truth_vintage",
    }
    assert (rows["target"] == TARGET).all()
    # Nine levels, the dashboard's seven and the 90% interval's ends.
    assert sorted(rows["quantile"].unique(), key=float) == [
        str(q) for q in QUANTILES
    ]
    assert {"0.025", "0.1", "0.5", "0.9", "0.975", "0.05", "0.95"} <= set(
        rows["quantile"]
    )
    # Weeks -4 to +3 from each release's round, so eight a place.
    one = rows.loc[
        (rows["model"] == "randomwalknowcast")
        & (rows["origin"] == "2026-10-24")
        & (rows["location"] == "CD")
        & (rows["quantile"] == "0.5")
    ]
    weeks = pd.to_datetime(one["target_end_date"])
    ref = pd.Timestamp("2026-10-31")
    assert len(one) == 8
    assert weeks.min() == ref - pd.Timedelta(weeks=4)
    assert weeks.max() == ref + pd.Timedelta(weeks=3)
    # Horizons are days from the release, as the dashboard's are.
    assert (
        one["horizon"]
        == (weeks - pd.Timestamp("2026-10-24")).dt.days.to_numpy()
    ).all()
    # The median of draws 0..9.
    assert one["value"].iloc[0] == pytest.approx(4.5)


def test_a_week_has_the_42_day_truth_or_none_yet():
    from bdbvhub.devunit import unit_rows

    rows = unit_rows(_samples(), _truth())
    known = rows.loc[rows["target_end_date"] <= "2026-10-24"]
    later = rows.loc[rows["target_end_date"] > "2026-10-24"]
    assert (known["truth"] == 4.0).all()
    assert known["truth_vintage"].notna().all()
    assert later["truth"].isna().all()


def test_no_row_of_the_test_part_is_written():
    from bdbvhub.devunit import unit_rows

    rows = unit_rows(_samples(), _truth(), before="2026-11-07")
    assert set(rows["origin"]) == {"2026-10-24"}


def test_the_unit_is_one_file_a_release_and_the_truth_beside_it(tmp_path):
    from bdbvhub.devunit import TRUTH_FILE, unit_rows, write_unit

    out = tmp_path / "ebola-hub" / "reference"
    written = write_unit(unit_rows(_samples(), _truth()), _truth(), out)
    assert sorted(p.name for p in written) == [
        "2026-10-24.csv.gz",
        "2026-11-01.csv.gz",
    ]
    with gzip.open(out / "2026-10-24.csv.gz", "rt") as f:
        first = pd.read_csv(f)
    assert set(first["origin"]) == {"2026-10-24"}
    truth = pd.read_csv(tmp_path / "ebola-hub" / TRUTH_FILE)
    assert set(truth.columns) >= {
        "location",
        "target",
        "target_end_date",
        "truth",
        "truth_vintage",
    }


def test_a_rerun_drops_releases_no_longer_written(tmp_path):
    # A test part set later removes its releases' files.
    from bdbvhub.devunit import unit_rows, write_unit

    out = tmp_path / "unit"
    write_unit(unit_rows(_samples(), _truth()), _truth(), out)
    write_unit(
        unit_rows(_samples(), _truth(), before="2026-11-07"), _truth(), out
    )
    assert sorted(p.name for p in out.glob("*.csv.gz")) == ["2026-10-24.csv.gz"]


def _scores():
    """CRPS of the walk, zero-shot and two checkpoints on shared weeks."""
    rows = []
    crps = {"randomwalknowcast": 2.0, "foundation_zeroshot": 1.0, "n100": 4.0}
    for model, value in crps.items():
        for origin in ("2026-10-24", "2026-11-01"):
            for loc in ("CD", "CD-IT"):
                for week in ("2026-10-10", "2026-10-17"):
                    rows.append(
                        {
                            "model": model,
                            "origin": origin,
                            "target": "complete",
                            "truth_vintage": "2026-11-28",
                            "location": loc,
                            "target_end_date": week,
                            "crps": value,
                            "log_crps": value / 2,
                        }
                    )
    # A checkpoint with one shared forecast only.
    rows.append({**rows[0], "model": "n200", "crps": 1.0, "log_crps": 0.5})
    return pd.DataFrame(rows)


def test_the_skill_is_pairwise_on_shared_forecasts_scaled_to_the_walk():
    from bdbvhub.devunit import skill_rows

    got = skill_rows(_scores(), "randomwalknowcast")
    got = got.set_index(["level", "model"])
    assert set(got.index.get_level_values("level")) == {
        "all",
        "national",
        "provinces",
    }
    assert got.loc[("all", "randomwalknowcast"), "rel_crps"] == pytest.approx(1)
    assert got.loc[("all", "foundation_zeroshot"), "rel_crps"] == pytest.approx(
        0.5
    )
    assert got.loc[("all", "n100"), "rel_crps"] == pytest.approx(2.0)
    assert got.loc[("all", "n100"), "rel_log_crps"] == pytest.approx(2.0)
    # Each model's own forecasts and the releases they span.
    assert got.loc[("all", "n100"), "n"] == 8
    assert got.loc[("national", "n100"), "n"] == 4
    assert got.loc[("all", "n200"), "n"] == 1
    assert np.isfinite(got.loc[("all", "n200"), "rel_crps"])


def test_the_skill_leaves_out_the_test_part():
    from bdbvhub.devunit import skill_rows

    got = skill_rows(_scores(), "randomwalknowcast", before="2026-11-07")
    assert (got["last_origin"] == "2026-10-24").all()


def test_a_checkpoint_folder_s_model_takes_its_label():
    from bdbvhub.devunit import relabel
    from nowcasteval.nowcast import ReleaseForecasts

    run = ReleaseForecasts(
        runs=pd.DataFrame(
            {"origin": ["2026-10-24"], "model": ["foundation"], "status": ["x"]}
        ),
        samples=_samples(models=("foundation",)),
        delays=pd.DataFrame(),
        fits=pd.DataFrame(),
    )
    got = relabel(run, "nodelays n100")
    assert set(got.samples["model"]) == {"nodelays n100"}
    assert set(got.runs["model"]) == {"nodelays n100"}


def test_the_check_s_cli_writes_units_and_skill_with_a_test_cut():
    from bdbvhub.cli import build_parser

    args = build_parser().parse_args(
        ["ft-check", "unit", "--out", "o", "--before", "2026-11-07", "a", "b"]
    )
    assert (args.action, args.before, args.parts) == (
        "unit",
        "2026-11-07",
        ["a", "b"],
    )
    args = build_parser().parse_args(
        ["ft-check", "skill", "--out", "o.csv", "--label", "n100=x", "a"]
    )
    assert args.label == ["n100=x"]
    args = build_parser().parse_args(
        ["ft-check", "forecast", "--model", "m", "--out", "o"]
    )
    assert args.before is None


@pytest.mark.parametrize("first", ["2026-12-05", "2026-11-28", "2027-01-02"])
def test_the_first_release_of_the_test_part_feeds_its_first_round(first):
    from bdbvhub.devunit import first_release, round_of

    day = pd.Timestamp(first_release(first))
    assert round_of(f"{day:%Y-%m-%d}") == first
    assert round_of(f"{day - pd.Timedelta(days=1):%Y-%m-%d}") < first
