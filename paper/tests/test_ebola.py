"""Tests of the Ebola hub loader and scoring."""

import gzip
import zipfile

import pandas as pd
import pytest

from paperdata import ebola


def test_hub_samples_keep_weekly_target_only(hub):
    s = ebola.hub_samples(hub)
    assert set(s["model"]) == {"team-a"}
    assert len(s) == 200
    assert s["origin_date"].iloc[0] == pd.Timestamp("2026-10-31")


def test_hub_samples_keep_latest_forecast_date(hub):
    path = hub / "model-output/team-a/2026-10-31-team-a.csv"
    first = pd.read_csv(path)
    later = first.assign(forecast_date="2026-10-28", value=first["value"] * 2)
    pd.concat([first, later]).to_csv(path, index=False)
    s = ebola.hub_samples(hub)
    assert len(s) == 200
    assert s["value"].max() == 200


def _release(folder, ref, models, vintage="2026-10-25"):
    """Write a round release's `hub.zip` with each model's samples."""
    out = folder / f"round-{ref}"
    out.mkdir(parents=True)
    with zipfile.ZipFile(out / "hub.zip", "w") as z:
        for model, value in models.items():
            rows = pd.DataFrame(
                {
                    # A model's file also holds the next round's rows.
                    "reference_date": [ref] * 100 + ["2026-11-07"] * 100,
                    "forecast_date": vintage,
                    "target": ebola.TARGET,
                    "target_end_date": "2026-11-07",
                    "location": "CD",
                    "output_type": "sample",
                    "output_type_id": list(range(1, 101)) * 2,
                    "value": value,
                }
            )
            z.writestr(
                f"hub/{vintage}/{model}-samples.csv.gz",
                gzip.compress(rows.to_csv(index=False).encode()),
            )
            z.writestr(f"hub/{vintage}/{model}-quantiles.csv.gz", b"")
    return out / "hub.zip"


def _ledger(path, rows):
    pd.DataFrame(
        rows, columns=["reference_date", "hub_id", "status", "model"]
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def releases(tmp_path):
    """Round releases of two rounds and the ledger of what each sent."""
    folder = tmp_path / "releases"
    archives = {
        "round-2026-10-31": _release(
            folder, "2026-10-31", {"renewal": 5, "randomwalknowcast": 7}
        ),
        # A round whose release has no `hub.zip` yet gives nothing.
        "round-2026-11-07": folder / "round-2026-11-07" / "hub.zip",
    }
    ledger = _ledger(
        tmp_path / "submissions.csv",
        [
            [
                "2026-10-31",
                "seabbs-rwnowcast",
                "submitted",
                "randomwalknowcast",
            ],
            ["2026-10-31", "seabbs-renewal", "failed", "renewal"],
        ],
    )
    return archives, ledger


def test_round_releases_give_the_unsubmitted_models_of_each_round(releases):
    s = ebola.release_samples(*releases)
    # The submitted walk is the hub's copy; only its round's rows are kept.
    assert set(s["model"]) == {"renewal"}
    assert set(s["origin_date"]) == {pd.Timestamp("2026-10-31")}
    assert len(s) == 100
    assert (s["value"] == 5).all()


def test_the_round_releases_file_is_what_load_reads(releases, hub, tmp_path):
    path = tmp_path / "round-releases.csv.gz"
    assert ebola.write_release_samples(*releases, path) == 100
    pd.testing.assert_frame_equal(
        ebola.round_samples(path), ebola.release_samples(*releases)
    )
    table = ebola.load(hub, releases=path)
    assert set(table["model"]) == {"team-a", "renewal"}
    assert set(table.loc[table["model"] == "renewal", "value"]) == {5}


def test_round_close_is_tuesday_before():
    close = ebola.round_close(pd.Timestamp("2026-11-14"))
    assert close == pd.Timestamp("2026-11-10 22:59", tz="UTC")


def test_hub_samples_keep_trajectory_ids(hub):
    s = ebola.hub_samples(hub)
    assert sorted(s["sample_id"].unique()) == list(range(1, 101))


def test_load_gives_sample_schema(hub):
    table = ebola.load(hub)
    assert list(table.columns) == list(ebola.COLUMNS)
    assert "sample_id" in table
    assert table["quantile_level"].isna().all()
    assert set(table["study"]) == {"ebola"}
    assert set(table["horizon"]) == {-1, 1}
    assert len(table) == 200
    assert table["truth"].isna().all()


def test_hub_baseline_is_the_hub_model():
    assert ebola.HUB_BASELINE == "BDBVHub-baseline"


def test_release_observations_date_each_release_by_its_cutoff(tmp_path):
    pd.DataFrame(
        {
            "kind": ["real", "real", "simulated"],
            "vintage": ["2026-11-03", "2026-11-10", "2026-11-10"],
            "location": "CD",
            "location_name": "DRC",
            "target_end_date": "2026-10-24",
            "observed": 1,
            "imputed": 0,
            "total": [10, 12, 99],
            "cutoff": ["2026-11-01", "2026-11-08", "2026-11-08"],
        }
    ).to_csv(tmp_path / "target.csv", index=False)
    obs = ebola.release_observations(tmp_path)
    assert obs["as_of_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-11-01",
        "2026-11-08",
    ]
    assert obs["value"].tolist() == [10.0, 12.0]


def test_a_release_feeds_the_first_round_still_open_on_its_day() -> None:
    from paperdata.ebola import round_of

    # Round 2026-11-21 closes on Tuesday 2026-11-17.
    assert round_of(pd.Timestamp("2026-11-17")) == pd.Timestamp("2026-11-21")
    assert round_of(pd.Timestamp("2026-11-11")) == pd.Timestamp("2026-11-21")
    assert round_of(pd.Timestamp("2026-11-10")) == pd.Timestamp("2026-11-14")
    assert round_of(pd.Timestamp("2026-11-18")) == pd.Timestamp("2026-11-28")


# Our models' forecasts as issued (#1305) ---------------------------------


def _hub_rows(model, ref, value, n=2):
    """`hub_samples`-layout rows of one model and round, all `value`."""
    return pd.DataFrame(
        {
            "model": model,
            "location": "CD",
            "origin_date": pd.Timestamp(ref),
            "target_date": pd.Timestamp(ref),
            "sample_id": range(1, n + 1),
            "value": float(value),
        }
    )


def _backtest_rows(model, vintage, value, n=2):
    """Release-backtest rows in the paper's schema, dated by `vintage`."""
    return pd.DataFrame(
        {
            "study": "ebola",
            "model": model,
            "location": "CD",
            "origin_date": pd.Timestamp(vintage),
            "target_date": pd.Timestamp("2026-10-24"),
            "horizon": -2,
            "quantile_level": float("nan"),
            "sample_id": range(1, n + 1),
            "value": float(value),
            "truth": float("nan"),
        }
    )


def _sent(path, rows):
    """A ledger with `chain_start`: hub id, round, model, first choice."""
    pd.DataFrame(
        [
            [ref, hub_id, "submitted", model, start]
            for ref, hub_id, model, start in rows
        ],
        columns=["reference_date", "hub_id", "status", "model", "chain_start"],
    ).to_csv(path, index=False)
    return path


def test_as_issued_names_each_hub_copy_by_the_model_the_ledger_names(
    tmp_path,
):
    ledger = _sent(
        tmp_path / "s.csv",
        [
            ["2026-11-07", "seabbs-renewal", "renewalbvd", "renewalbvd"],
            [
                "2026-11-07",
                "seabbs-rwnowcast",
                "randomwalknowcast",
                "randomwalknowcast",
            ],
        ],
    )
    hub = pd.concat(
        [
            _hub_rows("seabbs-renewal", "2026-11-07", 2),
            _hub_rows("seabbs-rwnowcast", "2026-11-07", 3),
            _hub_rows("team-a", "2026-11-07", 9),
        ]
    )
    releases = _hub_rows("renewal", "2026-11-07", 5)
    got = ebola.as_issued(hub, releases, ledger)
    by = got.groupby("model").agg(
        value=("value", "first"), source=("source", "first")
    )
    # Hub teams are not ours; our hub ids carry the model that went out.
    assert set(by.index) == {"renewalbvd", "randomwalknowcast", "renewal"}
    assert by.loc["renewalbvd"].tolist() == [2.0, "hub"]
    assert by.loc["randomwalknowcast"].tolist() == [3.0, "hub"]
    assert by.loc["renewal"].tolist() == [5.0, "release"]


def test_as_issued_keeps_one_hub_copy_when_a_fallback_sends_a_model_twice(
    tmp_path,
):
    # seabbs-renewal fell back to the walk, which seabbs-rwnowcast also
    # sent: the walk's own hub id is its copy.
    ledger = _sent(
        tmp_path / "s.csv",
        [
            ["2026-11-14", "seabbs-renewal", "randomwalknowcast", "renewalbvd"],
            [
                "2026-11-14",
                "seabbs-rwnowcast",
                "randomwalknowcast",
                "randomwalknowcast",
            ],
        ],
    )
    hub = pd.concat(
        [
            _hub_rows("seabbs-renewal", "2026-11-14", 1),
            _hub_rows("seabbs-rwnowcast", "2026-11-14", 3),
        ]
    )
    got = ebola.as_issued(hub, _hub_rows("x", "2026-11-14", 0).iloc[:0], ledger)
    assert len(got) == 2
    assert set(got["value"]) == {3.0}


def test_as_issued_takes_a_submitted_model_from_the_hub_not_the_release(
    tmp_path,
):
    ledger = _sent(
        tmp_path / "s.csv",
        [
            [
                "2026-11-07",
                "seabbs-rwnowcast",
                "randomwalknowcast",
                "randomwalknowcast",
            ]
        ],
    )
    hub = _hub_rows("seabbs-rwnowcast", "2026-11-07", 3)
    releases = _hub_rows("randomwalknowcast", "2026-11-07", 99)
    got = ebola.as_issued(hub, releases, ledger)
    assert got["value"].tolist() == [3.0, 3.0]
    assert set(got["source"]) == {"hub"}


def _issued():
    """Issued forecasts of rounds 11-07 and 11-14 (11-14: hub only)."""
    return pd.concat(
        [
            _hub_rows("randomwalknowcast", "2026-11-07", 3).assign(
                source="hub"
            ),
            _hub_rows("randomwalk", "2026-11-07", 5).assign(source="release"),
            _hub_rows("foundation", "2026-11-07", 7).assign(source="release"),
            _hub_rows("randomwalknowcast", "2026-11-14", 4).assign(
                source="hub"
            ),
        ],
        ignore_index=True,
    )


def _backtest():
    """Backtest releases feeding rounds 10-31, 11-07 and 11-14.

    The vintages are release days, not the rounds' Saturdays, so a match
    on the date alone would miss every one of them.
    """
    parts = [
        _backtest_rows(m, v, 1)
        for m in (
            "randomwalknowcast",
            "randomwalk",
            "foundation",
            "foundation_zeroshot",
        )
        for v in ("2026-10-27", "2026-11-03", "2026-11-10")
    ]
    return pd.concat(parts, ignore_index=True)


def test_the_backtest_gives_its_models_every_round():
    # Our models' retrospective forecasts are the release backtest's on
    # every round: an issued copy of a backtest model never replaces it.
    renewal = _hub_rows("renewal", "2026-11-07", 6).assign(source="release")
    issued = pd.concat([_issued(), renewal], ignore_index=True)
    backtest, kept = ebola.choose_sources(_backtest(), issued)
    pd.testing.assert_frame_equal(backtest, _backtest())
    # Models the backtest lacks, the renewal variants, stay as issued.
    assert set(kept["model"]) == {"renewal"}
    table = ebola.source_table(backtest, kept).set_index(["round", "model"])
    src = table["source"]
    r07 = pd.Timestamp("2026-11-07")
    for m in ("randomwalknowcast", "randomwalk", "foundation"):
        assert src[(r07, m)] == "backtest"
    assert src[(r07, "renewal")] == "release"


def test_no_model_and_round_comes_from_both_the_backtest_and_issued():
    backtest, issued = ebola.choose_sources(_backtest(), _issued())
    rounds = backtest["origin_date"].map(ebola.round_of)
    old = set(zip(backtest["model"], rounds, strict=True))
    new = set(zip(issued["model"], issued["origin_date"], strict=True))
    assert not old & new


def test_our_hub_submissions_are_their_own_rows(tmp_path):
    # What each of our hub ids sent, in the rounds the ledger records,
    # named as submitted, whatever model went out under it.
    hub = pd.concat(
        [
            _hub_rows("seabbs-foundation", "2026-12-05", 7),
            _hub_rows("seabbs-renewal", "2026-11-07", 2),
            _hub_rows("seabbs-rwnowcast", "2026-11-07", 3),
            _hub_rows("seabbs-rwnowcast", "2026-10-31", 9),
            _hub_rows("team-a", "2026-11-07", 1),
        ],
        ignore_index=True,
    )
    ledger = _sent(
        tmp_path / "s.csv",
        [
            ("2026-12-05", "seabbs-foundation", "foundation", "foundation"),
            ("2026-11-07", "seabbs-renewal", "randomwalknowcast", "renewal"),
            ("2026-11-07", "seabbs-rwnowcast", "randomwalknowcast", ""),
        ],
    )
    got = ebola.submitted_samples(hub, ledger)
    by = got.groupby("model")["value"].agg(set).to_dict()
    assert by == {
        "foundation_submitted": {7.0},
        "renewal_submitted": {2.0},
        "randomwalknowcast_submitted": {3.0},
    }
    # A round the ledger does not record is left out.
    assert pd.Timestamp("2026-10-31") not in set(got["origin_date"])
    # Without a ledger, every file of our hub ids is a submission.
    assert len(ebola.submitted_samples(hub, None)) == 8


def test_no_submissions_of_ours_give_no_rows(tmp_path):
    team = _hub_rows("team-a", "2026-11-07", 1)
    assert ebola.submitted_samples(team, None).empty
    # A ledger with no round of our hub files keeps none of them.
    ledger = _sent(
        tmp_path / "s.csv",
        [("2026-10-31", "seabbs-rwnowcast", "randomwalknowcast", "")],
    )
    ours = _hub_rows("seabbs-rwnowcast", "2026-11-07", 3)
    assert ebola.submitted_samples(ours, ledger).empty


def test_the_ledger_s_dates_match_the_hub_s_whatever_their_type(tmp_path):
    # The ledger's dates are read as text and the hub's as timestamps.
    ledger = _sent(
        tmp_path / "s.csv",
        [("2026-11-07", "seabbs-rwnowcast", "randomwalknowcast", "")],
    )
    ours = _hub_rows("seabbs-rwnowcast", "2026-11-07", 3)
    assert len(ebola.submitted_samples(ours, ledger)) == len(ours)


def test_our_group_s_epiforecasts_models_are_our_submissions(tmp_path):
    # Our group's epiforecasts-* models are ours, though our ledger does
    # not record them: every file is a real-time row of ours.
    hub = pd.concat(
        [
            _hub_rows("epiforecasts-renewal", "2026-10-31", 4),
            _hub_rows("epiforecasts-integral", "2026-11-07", 5),
            _hub_rows("seabbs-rwnowcast", "2026-11-07", 3),
        ],
        ignore_index=True,
    )
    ledger = _sent(
        tmp_path / "s.csv",
        [("2026-11-07", "seabbs-rwnowcast", "randomwalknowcast", "")],
    )
    got = ebola.submitted_samples(hub, ledger)
    assert set(got["model"]) == {
        "epiforecasts_renewal_submitted",
        "epiforecasts_integral_submitted",
        "randomwalknowcast_submitted",
    }


def test_the_fine_tuned_first_submission_is_read_though_the_ledger_failed(
    tmp_path,
):
    # The ledger records the 5 Dec 2026 seabbs-foundation round as failed,
    # but its file was merged on the hub by hand (hub PR #175): the hub's
    # file is what was submitted, so it is the real-time fine-tuned row.
    ledger = tmp_path / "s.csv"
    pd.DataFrame(
        [
            ["2026-12-05", "seabbs-foundation", "failed", "", "foundation"],
            [
                "2026-12-05",
                "seabbs-rwnowcast",
                "submitted",
                "randomwalknowcast",
                "randomwalknowcast",
            ],
        ],
        columns=["reference_date", "hub_id", "status", "model", "chain_start"],
    ).to_csv(ledger, index=False)
    hub = pd.concat(
        [
            _hub_rows("seabbs-foundation", "2026-12-05", 7),
            _hub_rows("seabbs-rwnowcast", "2026-12-05", 3),
        ],
        ignore_index=True,
    )
    got = ebola.submitted_samples(hub, ledger)
    assert set(got["model"]) == {
        "foundation_submitted",
        "randomwalknowcast_submitted",
    }
    assert set(got.loc[got["model"] == "foundation_submitted", "value"]) == {
        7.0
    }
