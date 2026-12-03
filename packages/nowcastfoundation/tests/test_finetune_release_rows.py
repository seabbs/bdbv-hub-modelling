"""`finetune.releases` against a plain pandas reference on real outbreaks.

The reference builds each cut-off's rows as its own frame and parses
every row's location. The outbreaks are five simulated ones of round 33:
places with age strata, one place alone, ages alone, and revisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation.finetune import releases
from nowcastutils.base import NATIONAL

DATA = Path(__file__).parent / "data" / "release-rows-outbreaks.csv.gz"


def _reference_rows(
    counts: pd.DataFrame, cutoffs: Sequence[str]
) -> pd.DataFrame:
    keys = ["location", "reference_date"]
    rows = pd.DataFrame(
        counts.groupby([*keys, "report_date"], as_index=False)["count"].sum()
    ).sort_values([*keys, "report_date"], kind="stable")
    cell = rows.groupby(keys, sort=False).ngroup().to_numpy()
    cells = rows.drop_duplicates(keys)[keys].reset_index(drop=True)
    cumulative = rows.groupby(keys, sort=False)["count"].cumsum().to_numpy()
    day = rows["report_date"].to_numpy().astype("datetime64[D]").astype(int)
    span = int(day.max() - day.min()) + 2
    key = cell * span + (day - day.min())
    frames = []
    for cutoff in cutoffs:
        at = np.datetime64(cutoff, "D").astype(int) - day.min()
        at = np.clip(at, -1, span - 1)
        wanted = np.arange(len(cells)) * span + at
        last = np.searchsorted(key, wanted, side="right") - 1
        seen = (last >= 0) & (cell[np.maximum(last, 0)] == cells.index)
        part = cells.loc[seen].copy()
        part["count"] = cumulative[last[seen]]
        part.insert(0, "vintage", cutoff)
        part.insert(1, "cutoff", cutoff)
        frames.append(part)
    return pd.DataFrame(pd.concat(frames, ignore_index=True))


def _reference(
    counts: pd.DataFrame,
    source: str,
    cutoffs: Sequence[str],
    totals: bool = False,
    country: pd.DataFrame | None = None,
) -> pd.DataFrame:
    def dated(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.assign(
            reference_date=pd.to_datetime(frame["reference_date"]),
            report_date=pd.to_datetime(frame["report_date"]),
        )

    counts = dated(counts)
    country = dated(counts if country is None else country).assign(
        location=NATIONAL
    )
    counts = counts.loc[counts["location"] != NATIONAL]
    frames = [country, counts]
    if totals:
        parts = counts["location"].str.split("-")
        nested = counts["location"].str.contains("-")
        frames.append(counts.loc[nested].assign(location=parts.str[0]))
        ages = nested & parts.str[1].str.fullmatch(r"A\d+").fillna(False)
        frames.append(counts.loc[ages].assign(location=parts.str[1]))
    counts = pd.concat(frames, ignore_index=True)
    if source == "weekly":
        days = counts["reference_date"].dt.day_of_week
        counts["reference_date"] += pd.to_timedelta((5 - days) % 7, unit="D")
    out = _reference_rows(counts, cutoffs)
    out["reference_date"] = out["reference_date"].dt.strftime("%Y-%m-%d")
    if source == "weekly":
        return out.rename(
            columns={"reference_date": "target_end_date", "count": "total"}
        )
    out["imputed"] = 0
    return out.rename(
        columns={"reference_date": "onset_date", "count": "observed"}
    )


def _outbreaks() -> dict[str, pd.DataFrame]:
    counts = pd.read_csv(DATA)
    return {
        name: frame.drop(columns=["outbreak", "timestep"]).reset_index(
            drop=True
        )
        for name, frame in counts.groupby("outbreak")
    }


OUTBREAKS = _outbreaks()


def _nested(counts: pd.DataFrame) -> bool:
    """Whether an outbreak has strata, so blocks take its totals."""
    return bool(counts["location"].str.contains("-").any())


def _cutoffs(counts: pd.DataFrame, every: int) -> list[str]:
    """Every `every`-th day from before the first report to past the last."""
    first = pd.Timestamp(counts["reference_date"].min()) - pd.Timedelta(days=3)
    last = pd.Timestamp(counts["report_date"].max()) + pd.Timedelta(days=3)
    days = pd.date_range(first, last, freq=f"{every}D")
    return [d.date().isoformat() for d in days]


@pytest.mark.parametrize("totals", [False, True])
@pytest.mark.parametrize("source", ["daily", "weekly"])
@pytest.mark.parametrize("name", sorted(OUTBREAKS))
def test_releases_match_the_reference_on_real_outbreaks(
    name: str, source: str, totals: bool
) -> None:
    counts = OUTBREAKS[name]
    if totals and not _nested(counts):
        pytest.skip("blocks take totals only of outbreaks with strata")
    cutoffs = _cutoffs(counts, 1 if source == "daily" else 7)
    pd.testing.assert_frame_equal(
        releases(counts, source, cutoffs, totals=totals),
        _reference(counts, source, cutoffs, totals=totals),
    )


@pytest.mark.parametrize("name", sorted(OUTBREAKS))
def test_releases_match_the_reference_with_a_country_of_its_own(
    name: str,
) -> None:
    counts = OUTBREAKS[name]
    country = counts.loc[counts.index % 3 != 0]
    cutoffs = _cutoffs(counts, 4)
    totals = _nested(counts)
    pd.testing.assert_frame_equal(
        releases(counts, "daily", cutoffs, totals=totals, country=country),
        _reference(counts, "daily", cutoffs, totals=totals, country=country),
    )


def test_releases_match_the_reference_for_one_cutoff_before_any_report() -> (
    None
):
    counts = OUTBREAKS[sorted(OUTBREAKS)[0]]
    cutoffs = ["2020-01-01", _cutoffs(counts, 1)[10]]
    pd.testing.assert_frame_equal(
        releases(counts, "daily", cutoffs, totals=True),
        _reference(counts, "daily", cutoffs, totals=True),
    )


def test_releases_match_the_reference_with_float_counts() -> None:
    counts = OUTBREAKS[sorted(OUTBREAKS)[0]]
    counts = counts.assign(count=counts["count"] * 0.37)
    cutoffs = _cutoffs(counts, 2)
    pd.testing.assert_frame_equal(
        releases(counts, "daily", cutoffs, totals=True),
        _reference(counts, "daily", cutoffs, totals=True),
    )
