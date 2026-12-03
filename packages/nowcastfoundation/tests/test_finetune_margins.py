"""Blocks of places by ages can hold their margins, without the leaves."""

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import chronos
from nowcastfoundation.finetune.chronos import NATIONAL

STRATA = [f"P{p:02d}-A{a}" for p in range(1, 4) for a in range(1, 4)]
MARGINS = (NATIONAL, "P01", "P02", "P03", "A1", "A2", "A3")


def test_a_whole_system_of_places_by_ages_can_be_its_margins():
    rng = np.random.default_rng(0)
    drawn = [chronos.whole_system(STRATA, rng) for _ in range(4000)]
    margins = [p for p, mix in drawn if mix == "margins"]
    assert all(p == MARGINS for p in margins)
    # A share of the multivariate blocks; the whole system keeps the rest.
    multivariate = [m for _, m in drawn if m != "national"]
    share = len(margins) / len(multivariate)
    assert abs(share - chronos.MARGINS_SHARE) < 0.03
    assert "all_levels" in multivariate
    # Systems without ages have no margins.
    flat = [f"P{i:02d}" for i in range(1, 6)]
    regions = [f"R{1 + i % 2}-P{i:02d}" for i in range(1, 6)]
    for system in (flat, regions):
        assert all(
            chronos.whole_system(system, rng)[1] != "margins"
            for _ in range(500)
        )


def test_margins_are_totals_not_leaves():
    assert chronos.target_levels(MARGINS) == (
        "national",
        *["intermediate"] * 6,
    )
    # Age groups alone are the leaves of a system of ages.
    assert chronos.target_levels((NATIONAL, "A1", "A2")) == (
        "national",
        "leaf",
        "leaf",
    )


def test_drawn_places_can_be_margins():
    rng = np.random.default_rng(1)
    drawn = [chronos.choose_places(STRATA, 6, rng) for _ in range(2000)]
    margins = [p for p, mix in drawn if mix == "margins"]
    assert margins
    for places in margins:
        assert places[0] == NATIONAL
        assert not any("-" in p for p in places)
        assert {"A1", "A2", "A3"} <= set(places)


def test_margin_blocks_sum_the_strata(monkeypatch):
    monkeypatch.setattr(chronos, "MARGINS_SHARE", 1.0)
    monkeypatch.setattr(chronos, "UNIVARIATE_SHARE", 0.0)
    days = pd.date_range("2026-01-01", periods=140)
    rows = [
        (s, str(d.date()), str((d + pd.Timedelta(days=2)).date()), 1 + i)
        for i, s in enumerate(STRATA)
        for d in days
    ]
    counts = pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )
    blocks = chronos.outbreak_blocks(
        counts, STRATA, np.random.default_rng(0), 1, 2
    )
    assert blocks
    for b in blocks:
        assert b["mix"] == "margins"
        assert b["places"] == MARGINS
        assert "leaf" not in b["levels"]
