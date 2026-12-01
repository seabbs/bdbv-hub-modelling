"""The Sierra Leone Ebola line list's real-data training blocks."""

import dataclasses
import datetime as dt
import itertools
import socket
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bdbvhub import sierra_leone_blocks as sl
from nowcastfoundation.finetune import realdata as fr
from nowcastfoundation.finetune.stream import BLOCK_KEYS
from nowcastutils.base import NATIONAL

ROOT = Path(__file__).resolve().parents[3]
LINELIST = "data/sierra-leone-ebola/ebola_sierra_leone_2014_2016.csv"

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


def test_the_source_is_the_committed_file_with_its_checksum():
    raw = tomllib.loads(
        (ROOT / "packages/nowcastfoundation/config/finetune.toml").read_text()
    )["realdata_sierra_leone"]
    cfg = sl.realdata_sierra_leone()
    assert cfg.path == ROOT / raw["path"] == ROOT / LINELIST
    assert len(cfg.sha256) == 64
    assert cfg.truth_delay == raw["truth_delay"]
    assert cfg.validation_weeks == raw["validation_weeks"] > 0
    # Nothing is fetched: the file is in the repository.
    assert "repo" not in raw
    assert "commit" not in raw
    assert not hasattr(sl, "fetch_linelist")
    # Every day is a nowcast date, and the lags follow the forecasts'
    # rule, as the simulated blocks' do.
    assert "cut_every" not in raw
    assert "max_delay" not in raw


def test_the_committed_line_list_matches_its_checksum():
    cfg = sl.realdata_sierra_leone()
    sl.check_sha256(cfg.path.read_bytes(), cfg.sha256)
    # It sits with its licence and a README that cites the source.
    folder = cfg.path.parent
    assert (folder / "LICENSE").is_file()
    readme = (folder / "README.md").read_text()
    assert "10.1073/pnas.1518587113" in readme
    assert cfg.sha256 in readme


def test_the_committed_line_list_is_read_without_network_or_token(
    monkeypatch,
):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def no_network(*_args, **_kwargs):
        raise AssertionError("the line list needs no network")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    lines = sl.load_linelist()
    # Fang et al.'s 8,358 cases, less those without an onset date or
    # tested before their onset.
    assert 8000 < len(lines) <= 8358
    assert lines["onset_date"].min() >= "2014-05-01"
    assert lines["report_date"].max() <= "2015-09-30"
    assert lines["district"].nunique() == 14


def test_a_line_list_whose_checksum_differs_is_not_read(tmp_path):
    cfg = sl.realdata_sierra_leone()
    other = dataclasses.replace(cfg, path=_csv(tmp_path))
    with pytest.raises(ValueError, match="sha256"):
        sl.load_linelist(other)


def test_a_file_whose_checksum_differs_is_refused():
    x = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
    sl.check_sha256(b"x", x)
    with pytest.raises(ValueError, match="sha256"):
        sl.check_sha256(b"not the line list", x)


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


@pytest.mark.parametrize("system", sl.SYSTEMS)
def test_each_system_is_laid_out_as_the_grid_lays_out_strata(system):
    # Chiefdoms nest in districts as the grid's places nest in regions;
    # districts by age as the grid's places by ages (`P-A<k>`); sexes are
    # flat strata, as the grid's flat places. Each leaf's cases sum to
    # the line list's.
    lines = _linelist()
    tri = sl.counts(lines, system)
    assert set(tri.columns) == {
        "location",
        "reference_date",
        "report_date",
        "count",
    }
    leaves = set(tri["location"])
    want = {
        "chiefdoms": {"Bo-01", "Bo-02", "WesternUrban-01"},
        "ages": {
            f"{d}-A{i}"
            for d in ("Bo", "WesternUrban")
            for i in range(len(sl.AGE_BANDS) + 1)
        },
        "sexes": {f"S{i}" for i in range(len(sl.SEXES) + 1)},
    }[system]
    assert leaves <= want
    assert NATIONAL not in leaves
    assert tri["count"].sum() == len(lines)


def test_the_triangle_counts_cases_by_onset_and_test_date(tmp_path):
    lines = sl.read_linelist(_csv(tmp_path))
    tri = sl.counts(lines, "chiefdoms")
    got = sorted(
        zip(
            tri["location"],
            tri["reference_date"],
            tri["report_date"],
            tri["count"],
            strict=True,
        )
    )
    assert got == [
        ("Kailahun-01", "2014-05-18", "2014-05-23", 1),
        ("Kailahun-02", "2014-05-20", "2014-05-20", 1),
        ("WesternUrban-01", "2014-05-21", "2014-06-02", 1),
    ]


def test_every_day_and_every_seventh_day_are_nowcast_dates():
    lines = _linelist()
    cfg = sl.realdata_sierra_leone()
    as_of, truth_until = sl.window(lines, cfg.truth_delay)
    assert as_of == max(lines["report_date"])
    daily = sl.cut_dates(lines, truth_until)
    assert daily[0] == min(lines["report_date"])
    last = dt.date.fromisoformat(daily[-1]) + dt.timedelta(weeks=4)
    assert last.isoformat() == truth_until
    gaps = {
        (dt.date.fromisoformat(b) - dt.date.fromisoformat(a)).days
        for a, b in itertools.pairwise(daily)
    }
    assert gaps == {1}
    cuts = sl.cuts(lines, truth_until)
    assert [c for c, cadence in cuts if cadence == "daily"] == daily
    weekly = [c for c, cadence in cuts if cadence == "weekly"]
    assert weekly == daily[::-7][::-1]


def test_the_last_weeks_validate_and_earlier_targets_stop_before_them():
    lines = _linelist(days=150)
    _, truth_until = sl.window(lines, 20)
    dates = sl.cut_dates(lines, truth_until)
    first = sl.validation_start(dates, 3)
    assert first == dates[-21]
    blocks = [
        {"cut": c, "target_days": (c, c)} for c in dates
    ]  # targets on their own day only
    roles = sl.assign_roles(blocks, first)
    held = [b["cut"] for b in roles if b["role"] == "validation"]
    assert held == dates[-21:]
    # A training block's targets end before the first day a validation
    # target depends on.
    span_first = min(b["target_days"][0] for b in roles if b["cut"] >= first)
    for b in roles:
        if b["role"] == "train":
            assert b["target_days"][1] < span_first
    # A block whose targets reach the validation span is dropped.
    late = {"cut": dates[-22], "target_days": (dates[-22], dates[-1])}
    assert sl.assign_roles([late, *blocks[-21:]], first)[0] is None


@pytest.mark.slow
def test_the_blocks_cover_the_cadences_layouts_and_systems():
    lines = _linelist(days=150)
    _, truth_until = sl.window(lines, 20)
    every = sl.cuts(lines, truth_until)
    some = [c for i, c in enumerate(every) if i % 9 == 0 or c[1] == "weekly"]
    blocks = sl.realdata_blocks(lines, 20, 2, some, block_limit=1000)
    assert blocks
    assert {b["cadence"] for b in blocks} == {"daily", "weekly"}
    assert {b["role"] for b in blocks} == {"train", "validation"}
    sources = {b["source"] for b in blocks}
    assert sources <= set(sl.LAYOUTS)
    assert len(sources) > 2
    places = {p for b in blocks for p in b["places"]}
    assert {"Bo-01", "Bo-A0", "S0"} & places
    assert {"Bo", "A0"} & places
    for b in blocks:
        assert set(BLOCK_KEYS) <= set(b)
        assert (b["data"], b["mix"]) == ("sierra_leone", "sierra_leone")
        assert b["context"].shape[0] <= 1000
        first, last = b["target_days"]
        assert first <= b["cut"] < last
        if b["cadence"] == "weekly":
            assert b["source"] != "3day"


def test_the_real_data_trainer_validates_on_the_held_sierra_leone_blocks():
    # The cutter's validation blocks join the German ones; the rest
    # train, counted by dataset, and the cutter is hashed.
    assert "packages/bdbvhub/src/bdbvhub/sierra_leone_blocks.py" in fr.CODE
    blocks = [
        {"data": d, "cut": c}
        for d, c in [
            ("germany", "2021-11-01"),
            ("germany", "2021-11-15"),
            ("sierra_leone", "2014-07-01"),
            ("sierra_leone", "2014-08-01"),
            ("sierra_leone", "2015-07-01"),
        ]
    ]
    blocks = [b | _padded(b["cut"]) for b in blocks]
    for b in blocks[2:]:
        b["role"] = "validation" if b["cut"] == "2015-07-01" else "train"
        del b["times"]
    train, held = fr.split_blocks(blocks, validation_dates=1)
    assert [(b["data"], b["cut"]) for b in held] == [
        ("germany", "2021-11-15"),
        ("sierra_leone", "2015-07-01"),
    ]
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
