"""Blocks of places by ages laid out by age: age totals over place leaves."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune.chronos import NATIONAL

STRATA = [f"P{p:02d}-A{a}" for p in range(1, 5) for a in range(1, 4)]
AGES = ("A1", "A2", "A3")
BY_AGE = (NATIONAL, *AGES, *sorted(STRATA))


def _counts():
    days = pd.date_range("2026-01-01", periods=140)
    rows = [
        (
            s,
            str(d.date()),
            str((d + pd.Timedelta(days=k)).date()),
            1 + i + d.day % 3,
        )
        for i, s in enumerate(STRATA)
        for d in days
        for k in (0, 3, 9)
    ]
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


def _blocks(monkeypatch, limit, grouped=0.0, views=0.0, cuts=12):
    ft.use_grid()
    monkeypatch.setattr(ft, "BLOCK_LIMIT", limit)
    monkeypatch.setattr(ft, "RELEASE_LAYER", None)
    monkeypatch.setattr(ft, "AGE_GROUPED_SHARE", grouped)
    monkeypatch.setattr(ft, "AGE_VIEW_SHARE", views)
    try:
        return ft.outbreak_blocks(
            _counts(), STRATA, np.random.default_rng(3), 1, cuts
        )
    finally:
        ft.PARENTS = None


def _digest(blocks):
    h = hashlib.sha256()
    for b in blocks:
        h.update(np.ascontiguousarray(b["context"]).tobytes())
        h.update(
            repr(
                (b["places"], b["mix"], b["parent"], b["source"], b.get("cut"))
            ).encode()
        )
    return len(blocks), h.hexdigest()[:16]


def _rows(block):
    places = block["places"]
    return {
        places[t]: block["context"][i]
        for i, t in enumerate(block["target_places"])
    }


def test_a_whole_system_of_places_by_ages_can_be_laid_out_by_age(
    monkeypatch,
):
    monkeypatch.setattr(ft, "AGE_GROUPED_SHARE", 0.25)
    rng, age_rng = np.random.default_rng(0), np.random.default_rng(1)
    drawn = [ft.whole_system(STRATA, rng, age_rng) for _ in range(4000)]
    by_age = [p for p, mix in drawn if mix == "age_grouped"]
    # The country, the age totals and the leaves: no place totals.
    assert by_age
    assert all(p == BY_AGE for p in by_age)
    full = [m for _, m in drawn if m in ("all_levels", "age_grouped")]
    assert abs(len(by_age) / len(full) - 0.25) < 0.03
    # Systems without ages are never laid out by age.
    flat = [f"P{i:02d}" for i in range(1, 6)]
    regions = [f"R{1 + i % 2}-P{i:02d}" for i in range(1, 6)]
    for system in (flat, regions):
        assert all(
            ft.whole_system(system, rng, age_rng)[1] != "age_grouped"
            for _ in range(500)
        )


def test_a_system_by_ages_over_the_limit_can_be_cut_by_age():
    views = ft.system_views(BY_AGE, 5, by_age=True)
    assert views[0] == ("top", (NATIONAL, *AGES), ["strata"])
    trees = [v for k, v, _ in views[1:] if k == "subtree"]
    # Each age's total with its place leaves, every leaf in one.
    assert all(v[0] in AGES and len(v) <= 5 for v in trees)
    assert all(p.split("-")[1] == v[0] for v in trees for p in v[1:])
    assert sorted(p for v in trees for p in v[1:]) == sorted(STRATA)
    # Systems without ages are cut by place as before.
    flat = (NATIONAL, "P1", "P2", "P3", "P4")
    assert ft.system_views(flat, 3, by_age=True) == ft.system_views(flat, 3)


@pytest.mark.slow
def test_with_the_shares_at_zero_the_blocks_are_as_they_were(monkeypatch):
    assert _digest(_blocks(monkeypatch, None)) == (36, "27d9da2a0d81c88d")
    assert _digest(_blocks(monkeypatch, 40)) == (180, "f55b9def45a6bc49")


@pytest.mark.slow
def test_the_age_layouts_take_only_their_own_draws(monkeypatch):
    none = _blocks(monkeypatch, None)
    some = _blocks(monkeypatch, None, grouped=0.5)
    assert len(none) == len(some)
    assert "age_grouped" in {b["mix"] for b in some}
    for a, b in zip(none, some, strict=True):
        assert (a["cut"], a["source"], a["parent"]) == (
            b["cut"],
            b["source"],
            b["parent"],
        )
        if b["mix"] != "age_grouped":
            assert a["places"] == b["places"]
            assert np.array_equal(a["context"], b["context"], equal_nan=True)


@pytest.mark.slow
def test_age_totals_are_sums_of_their_simulated_leaves(monkeypatch):
    blocks = _blocks(monkeypatch, None, grouped=1.0)
    by_age = [b for b in blocks if b["mix"] == "age_grouped"]
    assert by_age
    for b in by_age:
        assert b["places"] == BY_AGE
        rows = _rows(b)
        for age in AGES:
            leaves = [rows[p] for p in STRATA if p.endswith(f"-{age}")]
            assert np.allclose(rows[age], sum(leaves), equal_nan=True)
    cut = _blocks(monkeypatch, 40, views=1.0)
    trees = [
        b
        for b in cut
        if b["view"]["kind"] == "subtree" and b["places"][0] in AGES
    ]
    assert trees
    for b in trees:
        rows = _rows(b)
        age = b["places"][0]
        assert all(p.endswith(f"-{age}") for p in b["places"][1:])
        # A subtree of only some leaves has the whole age's total.
        assert age in rows


@pytest.mark.slow
def test_age_views_appear_at_about_their_share(monkeypatch):
    blocks = _blocks(monkeypatch, 40, views=0.25, cuts=48)
    tops = [
        b for b in blocks if b["view"]["kind"] == "top" and len(b["places"]) > 1
    ]
    by_age = [b for b in tops if set(b["places"][1:]) <= set(AGES)]
    assert 0.1 < len(by_age) / len(tops) < 0.4


def test_the_age_shares_are_in_the_settings():
    from nowcastfoundation.finetune import stream

    got = stream.age_settings(0.25, 0.25)
    assert got == {"age_grouped_share": 0.25, "age_view_share": 0.25}
    # At zero they add nothing, so the hash is as without them.
    assert stream.age_settings(0.0, 0.0) == {}
    assert ft.workflow_finetune("age_grouped_share") == 0.25
    assert ft.workflow_finetune("age_view_share") == 0.25


@pytest.mark.parametrize(
    "split",
    [
        lambda places: ft.system_views(places, 5),
        lambda places: ft.active_views(places, 5, {"P01-A1": 3.0}),
        lambda places: ft.active_split(places, ["P01-A1", "P02-A2"]),
    ],
    ids=["system_views", "active_views", "active_split"],
)
def test_a_system_laid_out_by_age_splits_into_its_own_places(split):
    # Laid out by age there are no place totals: a split without `by_age`
    # keeps to the system's places, so no view asks for a total it lacks,
    # and every leaf is still in a view.
    views = split(BY_AGE)
    assert views
    for _, view, _ in views:
        assert view
        assert set(view) <= set(BY_AGE), view
    assert set(STRATA) <= {p for _, view, _ in views for p in view}


def test_a_system_laid_out_by_age_over_the_limit_trains_without_by_age(
    monkeypatch,
):
    # Charlotte's case: every system laid out by age and cut without
    # `by_age`, by `system_views` and by the active-zone views. No margins
    # layout, whose place totals are its own.
    monkeypatch.setattr(ft, "MARGINS_SHARE", 0.0)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE", 0.5)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE_FIT", 0.5)
    blocks = _blocks(monkeypatch, 6, grouped=1.0, views=0.0)
    assert blocks
    for b in blocks:
        assert set(b["places"]) <= set(BY_AGE), b["places"]
