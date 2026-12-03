"""Training sees the forecasts' active-zone split of a system over the limit."""

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune.chronos import NATIONAL

PLACES = (
    NATIONAL,
    "R1",
    "R2",
    "R1-P1",
    "R1-P2",
    "R1-P3",
    "R2-P4",
    "R2-P5",
    "R2-P6",
)


def test_the_joint_view_holds_the_most_active_leaves():
    recent = {"R1-P1": 1, "R1-P2": 30, "R1-P3": 0, "R2-P4": 12, "R2-P6": 5}
    views = ft.active_views(PLACES, 5, recent)
    kind, joint, collapsed = views[0]
    assert kind == "active"
    # The country, every region, then as many of the busiest leaves as
    # fit: two of five places here.
    assert joint == (NATIONAL, "R1", "R2", "R1-P2", "R2-P4")
    assert collapsed == []
    # Each region with its leaves, as many as fit, so every leaf has a
    # block of its own region.
    trees = [v for k, v, _ in views[1:] if k == "subtree"]
    assert all(v[0] in ("R1", "R2") and len(v) <= 5 for v in trees)
    assert {p for v in trees for p in v[1:]} == set(PLACES[3:])


def test_too_many_regions_for_the_joint_view_fall_back_to_system_views():
    assert ft.active_views(PLACES, 2, {}) == ft.system_views(PLACES, 2)


def test_flat_places_fall_back_to_system_views():
    flat = (NATIONAL, "P1", "P2", "P3", "P4")
    assert ft.active_views(flat, 3, {"P1": 9}) == ft.system_views(flat, 3)


def test_recent_cases_are_those_known_at_the_cut_off():
    counts = pd.DataFrame(
        {
            "location": ["A", "A", "A", "B"],
            "reference_date": [
                "2026-01-01",
                "2026-01-20",
                "2026-01-25",
                "2026-01-26",
            ],
            "report_date": [
                "2026-01-02",
                "2026-01-21",
                "2026-02-10",
                "2026-01-27",
            ],
            "count": [5, 3, 7, 2],
        }
    )
    # Up to 2026-02-01: onsets in the 28 days to it, reported by then.
    assert ft.recent_cases(counts, "2026-02-01") == {"A": 3, "B": 2}


def _counts_of(places, days=140):
    rows = [
        (p, onset, onset + pd.Timedelta(days=d), 3 + i)
        for i, p in enumerate(places)
        for onset in pd.date_range("2026-01-03", periods=days)
        for d in (0, 3, 9)
    ]
    counts = pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )
    for col in ("reference_date", "report_date"):
        counts[col] = counts[col].dt.date.astype(str)
    return counts


def _cut(monkeypatch, share):
    from nowcastfoundation.finetune.chronos import outbreak_blocks

    monkeypatch.setattr(ft, "UNIVARIATE_SHARE", 0.0)
    monkeypatch.setattr(ft, "MARGINS_SHARE", 0.0)
    monkeypatch.setattr(ft, "SOURCES", ("daily",))
    monkeypatch.setattr(ft, "RELEASE_LAYER", None)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE", share)
    places = [f"P{p}" for p in range(1, 7)]
    nest = {p: f"R{(i // 3) + 1}-{p}" for i, p in enumerate(places)}
    counts = _counts_of(places)
    monkeypatch.setattr(ft, "BLOCK_LIMIT", None)
    whole = outbreak_blocks(
        counts, places, np.random.default_rng(0), 1, 4, place_regions=nest
    )
    limit = max(b["context"].shape[0] for b in whole) // 2
    monkeypatch.setattr(ft, "BLOCK_LIMIT", limit)
    return outbreak_blocks(
        counts, places, np.random.default_rng(0), 1, 4, place_regions=nest
    )


@pytest.mark.slow
def test_share_zero_cuts_as_system_views_and_share_one_as_active(monkeypatch):
    ft.use_grid()
    try:
        none = _cut(monkeypatch, 0.0)
        kinds = {b["view"]["kind"] for b in none}
        assert "active" not in kinds
        assert "top" in kinds
        every = _cut(monkeypatch, 1.0)
        kinds = {b["view"]["kind"] for b in every}
        assert "active" in kinds
        assert "top" not in kinds
        # The draws other than the split are as without it.
        assert [b["cut"] for b in none if b["view"]["kind"] == "whole"] == [
            b["cut"] for b in every if b["view"]["kind"] == "whole"
        ]
    finally:
        ft.PARENTS = None


def test_the_share_is_in_the_settings():
    from nowcastfoundation.finetune import stream

    assert stream.view_settings(1000, 0.05)["active_view_share"] == 0.05
    assert ft.workflow_finetune("active_view_share") == 0.4


def test_active_leaves_follow_the_forecasters_rule(monkeypatch):
    # At least `cases` cases in the `weeks` weeks to the cut-off and one in
    # the last `recent` weeks, as reported then.
    monkeypatch.setattr(ft, "active_rule", lambda: (5, 8, 4))
    counts = pd.DataFrame(
        {
            "location": ["R1-P1", "R1-P2", "R1-P2", "R2-P4"],
            "reference_date": [
                "2026-01-25",
                "2025-12-20",
                "2026-01-01",
                "2026-01-28",
            ],
            "report_date": [
                "2026-01-26",
                "2025-12-21",
                "2026-01-02",
                "2026-01-29",
            ],
            "count": [6, 4, 3, 2],
        }
    )
    leaves = ["R1-P1", "R1-P2", "R2-P4"]
    # P1: 6 recent; P2: 7 in eight weeks but none in the last four; P4: 2.
    assert ft.active_leaves(counts, "2026-02-01", leaves) == ["R1-P1"]
    # Without a case threshold every leaf is active, as forecasts take it.
    monkeypatch.setattr(ft, "active_rule", lambda: (None, 8, 4))
    assert ft.active_leaves(counts, "2026-02-01", leaves) == leaves


def test_the_fit_split_is_the_joint_block_and_each_region_whole():
    views = ft.active_split(PLACES, ["R1-P2", "R2-P4"])
    joint = (NATIONAL, "R1", "R2", "R1-P2", "R2-P4")
    assert views[0] == ("active", joint, [])
    assert views[1:] == [
        ("subtree", ("R1", "R1-P1", "R1-P2", "R1-P3"), []),
        ("subtree", ("R2", "R2-P4", "R2-P5", "R2-P6"), []),
    ]


def _fit(monkeypatch, share):
    from nowcastfoundation.finetune.chronos import outbreak_blocks

    monkeypatch.setattr(ft, "UNIVARIATE_SHARE", 0.0)
    monkeypatch.setattr(ft, "MARGINS_SHARE", 0.0)
    monkeypatch.setattr(ft, "SOURCES", ("daily",))
    monkeypatch.setattr(ft, "RELEASE_LAYER", None)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE", 0.0)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE_FIT", share)
    monkeypatch.setattr(ft, "BLOCK_LIMIT", 100_000)
    places = [f"P{p}" for p in range(1, 7)]
    nest = {p: f"R{(i // 3) + 1}-{p}" for i, p in enumerate(places)}
    return outbreak_blocks(
        _counts_of(places),
        places,
        np.random.default_rng(0),
        1,
        4,
        place_regions=nest,
    )


@pytest.mark.slow
def test_fit_share_zero_keeps_whole_systems_and_one_splits_them(monkeypatch):
    ft.use_grid()
    try:
        none = _fit(monkeypatch, 0.0)
        assert {b["view"]["kind"] for b in none} == {"whole"}
        every = _fit(monkeypatch, 1.0)
        kinds = {b["view"]["kind"] for b in every}
        assert "active" in kinds
        assert "whole" not in kinds
        assert all(b["context"].shape[0] <= 100_000 for b in every)
    finally:
        ft.PARENTS = None


def test_flat_systems_are_never_split_when_they_fit():
    assert not ft.multi_tier((NATIONAL, "P1", "P2", "P3"))
    assert ft.multi_tier(PLACES)


def test_the_fit_share_is_in_the_settings():
    from nowcastfoundation.finetune import stream

    got = stream.view_settings(1000, 0.4, 0.05)
    assert got["active_view_share_fit"] == 0.05
    assert ft.workflow_finetune("active_view_share_fit") == 0.05
