"""A system over the block limit is read once for all its views."""

import hashlib
import pickle

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import finetune
from nowcastfoundation.finetune import chronos as ft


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


def _cut(monkeypatch, limit):
    from nowcastfoundation.finetune.chronos import outbreak_blocks

    monkeypatch.setattr(ft, "UNIVARIATE_SHARE", 0.0)
    monkeypatch.setattr(ft, "MARGINS_SHARE", 0.0)
    monkeypatch.setattr(ft, "SOURCES", ("daily", "weekly"))
    monkeypatch.setattr(ft, "RELEASE_LAYER", None)
    monkeypatch.setattr(ft, "ACTIVE_VIEW_SHARE", 0.5)
    monkeypatch.setattr(ft, "BLOCK_LIMIT", limit)
    places = [f"P{p}" for p in range(1, 13)]
    nest = {p: f"R{(i // 3) + 1}-{p}" for i, p in enumerate(places)}
    return outbreak_blocks(
        _counts_of(places),
        places,
        np.random.default_rng(3),
        1,
        4,
        place_regions=nest,
    )


def _digest(blocks):
    """Return a digest of every block's arrays and records, in order."""
    h = hashlib.sha256()
    for b in blocks:
        for k in sorted(b):
            v = b[k]
            h.update(k.encode())
            if isinstance(v, np.ndarray):
                h.update(str(v.dtype).encode() + str(v.shape).encode())
                h.update(np.ascontiguousarray(v).tobytes())
            else:
                h.update(pickle.dumps(v, protocol=4))
    return h.hexdigest()[:16]


@pytest.fixture
def grid():
    ft.use_grid()
    yield
    ft.PARENTS = None


@pytest.mark.usefixtures("grid")
def test_a_system_s_releases_are_read_once_for_all_its_views(monkeypatch):
    calls = []
    real = finetune.releases

    def counted(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(finetune, "releases", counted)
    blocks = _cut(monkeypatch, 40)
    cuts = {(b["source"], b["cut"]) for b in blocks}
    assert any(b["view"]["kind"] != "whole" for b in blocks)
    # One read of the releases to the cut and one of the truth a block
    # for each way its views relate the country to its places (the
    # block's, and exact for a view without the country), however many
    # views it is cut into.
    assert len(calls) <= 4 * len(cuts)


@pytest.mark.usefixtures("grid")
def test_the_views_are_as_they_were_bit_for_bit(monkeypatch):
    blocks = _cut(monkeypatch, 40)
    assert sum(b["view"]["kind"] != "whole" for b in blocks) > 4
    # The lag pattern is recorded since the digest was taken.
    assert {b.pop("lag_pattern") for b in blocks} == {"all"}
    assert _digest(blocks) == "1d98f91d283670cd"
