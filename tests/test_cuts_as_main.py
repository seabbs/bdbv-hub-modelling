"""The forecasts and the training data are cut exactly as main cuts them.

`fixtures/cuts/main.json` holds main's cuts, before Chronos-3, of an
Ebola-shaped task (active-zone views), a German-shaped task (one whole
block) and synthetic training blocks of each step width, with and
without a block limit. Only the grouping inside the model changed.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster as fc
from nowcastfoundation.finetune import chronos as ft
from nowcastgermany.evaluation import _german

MAIN = json.loads(
    (Path(__file__).parent / "fixtures" / "cuts" / "main.json").read_text()
)


def tri_of(places, seed):
    rng = np.random.default_rng(seed)
    days = [
        str(pd.Timestamp("2026-06-01") + pd.Timedelta(days=i))[:10]
        for i in range(120)
    ]
    rate = rng.choice([0.0, 0.05, 0.5, 3.0], size=len(places))
    final = rng.poisson(rate[:, None], (len(places), 120)).astype(float)
    partial = np.repeat(final[:, :, None], 5, axis=2) * 0.5
    return fc.HubTriangle(days, final, partial, last=119)


def model():
    cases, w, r = fc.active_zone_rule()
    return fc.FoundationModel(
        "foundation",
        "daily",
        "ragged",
        None,
        active_zone_cases=cases,
        active_zone_weeks=w,
        active_zone_recent_weeks=r,
    )


def counts_of(places, days=140):
    rows = [
        (p, onset, onset + pd.Timedelta(days=d), 3 + i)
        for i, p in enumerate(places)
        for onset in pd.date_range("2026-01-03", periods=days)
        for d in (0, 3, 9)
    ]
    c = pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )
    for col in ("reference_date", "report_date"):
        c[col] = c[col].dt.date.astype(str)
    return c


def views(found):
    return [list(map(list, v)) for v in found]


def test_an_ebola_task_has_main_s_active_zone_views():
    places = ["CD", "CD-NK", "CD-SK", "CD-IT"] + [
        f"CD-{p}-Z{i}"
        for p, n in (("NK", 12), ("SK", 9), ("IT", 7))
        for i in range(n)
    ]
    assert views(model()._views(places, tri_of(places, 1))) == MAIN["ebola"]


def test_a_german_task_is_one_whole_block():
    ages = [f"A{i}" for i in range(7)]
    states = ["BY", "BE", "NW", "HE"]
    places = (
        ["CD"]
        + [f"CD-{s}" for s in states]
        + [f"CD-{a}" for a in ages]
        + [f"CD-{s}-{a}" for s in states for a in ages]
    )
    got = views(_german(model())._views(places, tri_of(places, 2)))
    assert got == MAIN["germany"]
    assert got == [[places, places]]


@pytest.mark.parametrize("key", sorted(MAIN["synthetic"]))
def test_synthetic_blocks_are_main_s(monkeypatch, key):
    source, limit = key.rsplit("-", 1)
    ft.use_grid()
    monkeypatch.setattr(ft, "UNIVARIATE_SHARE", 0.0)
    monkeypatch.setattr(ft, "MARGINS_SHARE", 0.0)
    monkeypatch.setattr(ft, "RELEASE_LAYER", None)
    monkeypatch.setattr(ft, "SOURCES", (source,))
    monkeypatch.setattr(
        ft, "BLOCK_LIMIT", None if limit == "None" else int(limit)
    )
    places = [f"P{p}" for p in range(1, 10)]
    nest = {p: f"R{(i // 3) + 1}-{p}" for i, p in enumerate(places)}
    blocks = ft.outbreak_blocks(
        counts_of(places),
        places,
        np.random.default_rng(0),
        1,
        4,
        place_regions=nest,
    )
    got = [
        [list(b["places"]), int(b["n_targets"]), list(b["context"].shape)]
        for b in blocks
    ]
    assert got == MAIN["synthetic"][key]
