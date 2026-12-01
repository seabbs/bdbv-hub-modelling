"""The Sierra Leone Ebola line list's real-data training blocks."""

import datetime as dt
import itertools
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub import sierra_leone_blocks as sl
from nowcastfoundation.finetune import realdata as fr
from nowcastfoundation.finetune.stream import BLOCK_KEYS
from nowcastutils.base import NATIONAL
from nowcastutils.hierarchy import province_of

ROOT = Path(__file__).resolve().parents[3]

# The published layout: a byte order mark, a trailing space in the onset
# column's name, day-month-year dates and blank unknowns.
PUBLISHED = (
    "﻿ID,Name,Age,Sex,Date of symptom onset ,Date of sample tested,"
    "District,Chiefdom\n"
    "1,*****,20,F,18-May-14,23-May-14,Kailahun,Kissi Teng\n"
    "2,*****,,M,20-May-14,20-May-14,Kailahun,Kissi Tonge\n"
    "3,*****,61,,21-May-14,2-Jun-14,Western Urban,Central I\n"
    "4,*****,30,F,,2-Jun-14,Western Urban,Central I\n"
)


def _csv(tmp_path: Path, text: str = PUBLISHED) -> Path:
    path = tmp_path / "linelist.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_line_list_is_read_as_published(tmp_path):
    got = sl.read_linelist(_csv(tmp_path))
    # A case without an onset date cannot be placed in the triangle.
    assert len(got) == 3
    assert list(got["onset_date"]) == ["2014-05-18", "2014-05-20", "2014-05-21"]
    assert list(got["report_date"]) == [
        "2014-05-23",
        "2014-05-20",
        "2014-06-02",
    ]
    assert list(got["district"]) == ["Kailahun", "Kailahun", "Western Urban"]
    assert list(got["chiefdom"]) == ["Kissi Teng", "Kissi Tonge", "Central I"]
    assert got["age"].isna().tolist() == [False, True, False]
    assert list(got["sex"]) == ["F", "M", ""]


def test_the_source_is_pinned_with_its_checksum():
    raw = tomllib.loads(
        (ROOT / "packages/nowcastfoundation/config/finetune.toml").read_text()
    )["realdata_sierra_leone"]
    cfg = sl.realdata_sierra_leone()
    assert cfg.repo == raw["repo"] == "epinowcast/primarycensored-paper"
    assert len(cfg.commit) == 40
    assert cfg.path.endswith(".csv")
    assert len(cfg.sha256) == 64
    assert cfg.truth_delay == raw["truth_delay"]
    assert cfg.max_delay == raw["max_delay"]
    assert cfg.cut_every == raw["cut_every"]


def test_a_file_whose_checksum_differs_is_refused():
    x = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    sl.check_sha256(b"x", x)
    with pytest.raises(ValueError, match="sha256"):
        sl.check_sha256(b"not the line list", x)


def test_a_contents_reply_without_the_file_body_is_an_error():
    # The GitHub contents API leaves `content` empty for files over 1 MB.
    body = {"encoding": "base64", "content": "eA=="}
    assert sl.contents_bytes(body) == b"x"
    with pytest.raises(ValueError, match="1 MB"):
        sl.contents_bytes({"encoding": "none", "content": ""})


def _linelist(days: int = 120, seed: int = 1) -> pd.DataFrame:
    # A synthetic outbreak, not the data: two districts, three chiefdoms,
    # cases rising then falling, tested 0 to 10 days after onset.
    rng = np.random.default_rng(seed)
    start = dt.date(2014, 6, 1)
    rows = []
    places = [
        ("Bo", "Baoma"),
        ("Bo", "Kakua"),
        ("Western Urban", "Central I"),
    ]
    for t in range(days):
        mean = 8 * np.exp(-(((t - days / 2) / (days / 4)) ** 2))
        for district, chiefdom in places:
            for _ in range(rng.poisson(mean)):
                onset = start + dt.timedelta(days=t)
                tested = onset + dt.timedelta(days=int(rng.integers(0, 11)))
                known = rng.random() > 0.1
                age = float(rng.integers(0, 80)) if known else np.nan
                sex = str(rng.choice(["F", "M", ""]))
                rows.append(
                    (
                        onset.isoformat(),
                        tested.isoformat(),
                        district,
                        chiefdom,
                        age,
                        sex,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "onset_date",
            "report_date",
            "district",
            "chiefdom",
            "age",
            "sex",
        ],
    )


def test_the_place_hierarchy_is_country_districts_and_chiefdoms():
    lines = _linelist()
    tri = sl.triangle(lines, "places")
    places = set(tri["location"])
    assert NATIONAL in places
    assert {"CD-Bo", "CD-WesternUrban"} <= places
    chiefdoms = {p for p in places if p.count("-") == 2}
    # Each chiefdom is a zone of its district, numbered in name order.
    assert chiefdoms == {"CD-Bo-01", "CD-Bo-02", "CD-WesternUrban-01"}
    assert {province_of(c) for c in chiefdoms} == {"CD-Bo", "CD-WesternUrban"}
    # Each level sums to the one above on every onset and report day.
    keys = ["reference_date", "report_date"]
    total = tri.loc[tri["location"] == NATIONAL].set_index(keys)["count"]
    districts = (
        tri.loc[tri["location"].isin({"CD-Bo", "CD-WesternUrban"})]
        .groupby(keys)["count"]
        .sum()
    )
    pd.testing.assert_series_equal(
        total.sort_index(), districts.sort_index(), check_names=False
    )
    bo = tri.loc[tri["location"] == "CD-Bo"].set_index(keys)["count"]
    zones = (
        tri.loc[tri["location"].isin({"CD-Bo-01", "CD-Bo-02"})]
        .groupby(keys)["count"]
        .sum()
    )
    pd.testing.assert_series_equal(
        bo.sort_index(), zones.sort_index(), check_names=False
    )
    assert total.sum() == len(lines)


@pytest.mark.parametrize("by", ["ages", "sexes"])
def test_age_and_sex_strata_sum_to_the_country(by):
    # Unknown age or sex is a stratum of its own, so the strata sum to
    # the country.
    lines = _linelist()
    tri = sl.triangle(lines, by)
    strata = sorted(set(tri["location"]) - {NATIONAL})
    want = len(sl.AGE_BANDS) + 1 if by == "ages" else len(sl.SEXES) + 1
    assert len(strata) == want
    assert all(s.count("-") == 1 for s in strata)
    sums = tri.groupby(tri["location"] == NATIONAL)["count"].sum()
    assert sums[True] == sums[False] == len(lines)


def test_the_triangle_counts_cases_by_onset_and_test_date(tmp_path):
    lines = sl.read_linelist(_csv(tmp_path))
    tri = sl.triangle(lines, "places")
    national = tri.loc[tri["location"] == NATIONAL]
    got = sorted(
        zip(
            national["reference_date"],
            national["report_date"],
            national["count"],
            strict=True,
        )
    )
    assert got == [
        ("2014-05-18", "2014-05-23", 1),
        ("2014-05-20", "2014-05-20", 1),
        ("2014-05-21", "2014-06-02", 1),
    ]


def test_each_day_s_release_holds_the_cases_tested_by_then():
    lines = _linelist()
    tri = sl.triangle(lines, "places")
    rel = sl.releases(tri, "2014-07-31")
    assert set(rel.columns) >= {
        "vintage",
        "location",
        "onset_date",
        "observed",
        "imputed",
        "cutoff",
    }
    # Every day from the first test to the last day is a release.
    days = sorted(rel["vintage"].unique())
    first = dt.date.fromisoformat(days[0])
    assert days[0] == min(lines["report_date"])
    assert days[-1] == "2014-07-31"
    assert len(days) == (dt.date(2014, 7, 31) - first).days + 1
    assert (rel["cutoff"] == rel["vintage"]).all()
    # A release's count is the cases with that onset tested by it.
    for vintage in ("2014-07-01", "2014-07-31"):
        own = rel.loc[
            (rel["vintage"] == vintage) & (rel["location"] == NATIONAL)
        ]
        seen = lines.loc[lines["report_date"] <= vintage]
        want = seen.groupby("onset_date").size()
        got = own.set_index("onset_date")["observed"]
        pd.testing.assert_series_equal(
            got.sort_index().astype("int64"),
            want.sort_index().astype("int64"),
            check_names=False,
        )


def test_the_tasks_of_a_cut_are_the_three_groupings():
    lines = _linelist()
    cfg = sl.realdata_sierra_leone()
    tasks = sl.cut_tasks(lines, "2014-07-15", cfg.max_delay)
    assert [t.vintage for t in tasks] == ["2014-07-15"] * 3
    places, ages, sexes = tasks
    assert places.locations == ("CD-Bo", "CD-WesternUrban")
    assert places.zone_codes == ("CD-Bo-01", "CD-Bo-02", "CD-WesternUrban-01")
    assert places.zone_daily_history is not None
    assert all(len(t.locations) > 1 for t in (ages, sexes))
    for t in tasks:
        assert t.max_delay == cfg.max_delay
        assert t.daily_history["vintage"].max() <= "2014-07-15"
        assert NATIONAL in set(t.daily_history["location"])


def test_the_cuts_end_four_weeks_before_the_truth_date():
    lines = _linelist()
    cfg = sl.realdata_sierra_leone()
    as_of, truth_until = sl.window(lines, cfg.truth_delay)
    assert as_of == max(lines["report_date"])
    cuts = sl.cut_dates(lines, truth_until, cfg.cut_every)
    assert cuts[0] == min(lines["report_date"])
    last = dt.date.fromisoformat(cuts[-1]) + dt.timedelta(weeks=4)
    assert last.isoformat() <= truth_until
    gaps = {
        (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
        for a, b in itertools.pairwise(cuts)
    }
    assert gaps == {cfg.cut_every}


@pytest.mark.slow
def test_the_blocks_are_the_tasks_as_forecast_with_truth_to_its_date():
    lines = _linelist(days=150)
    cfg = sl.realdata_sierra_leone()
    _, truth_until = sl.window(lines, 20)
    cuts = sl.cut_dates(lines, truth_until, 14)
    blocks = sl.realdata_blocks(
        lines, 20, cfg.max_delay, cuts, block_limit=1000
    )
    assert blocks
    assert {b["cut"] for b in blocks} <= set(cuts)
    groups = {
        frozenset(p for p in b["places"] if p != NATIONAL) for b in blocks
    }
    assert any("CD-Bo-01" in g for g in groups)
    assert any("CD-A0" in g for g in groups)
    assert any("CD-S0" in g for g in groups)
    for b in blocks:
        assert set(BLOCK_KEYS) <= set(b)
        assert (b["data"], b["mix"]) == ("sierra_leone", "sierra_leone")
        # The joint block of the country, or a district's own block of
        # itself and its chiefdoms, as BDBV's provinces.
        top = b["places"][0]
        assert top == NATIONAL or all(
            province_of(p) == top for p in b["places"][1:]
        )
        assert b["truth_end"] <= truth_until
        late = [i for i, t in enumerate(b["times"]) if t > truth_until]
        assert np.isnan(b["context"][: b["n_targets"], late]).all()


def test_the_real_data_trainer_trains_and_counts_the_sierra_leone_blocks():
    # Every Sierra Leone block trains, as the BDBV blocks do, and the
    # checkpoint's settings count them and hash the cutter.
    assert "packages/bdbvhub/src/bdbvhub/sierra_leone_blocks.py" in fr.CODE
    blocks = [
        {"data": d, "cut": c}
        for d, c in [
            ("germany", "2021-11-01"),
            ("germany", "2021-11-15"),
            ("sierra_leone", "2014-07-01"),
            ("sierra_leone", "2015-07-01"),
        ]
    ]
    blocks = [b | _padded(b["cut"]) for b in blocks]
    train, held = fr.split_blocks(blocks, validation_dates=1)
    assert [b["cut"] for b in held] == ["2021-11-15"]
    assert fr.block_counts(train) == {
        "germany": 1,
        "bdbv": 0,
        "sierra_leone": 2,
    }


def _padded(cut: str) -> dict:
    # A padded block of one daily target row, its targets the 28 days
    # after its cut.
    from nowcastfoundation.finetune import chronos as ft

    day = dt.date.fromisoformat(cut)
    days = [(day + dt.timedelta(days=i)).isoformat() for i in range(1, 29)]
    times = [""] * ft.CONTEXT + days
    context = np.ones((1, len(times)), dtype=np.float32)
    return {
        "source": "daily",
        "times": times,
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
        "n_targets": 1,
    }
