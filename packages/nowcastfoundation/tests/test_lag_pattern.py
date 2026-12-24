"""Lag patterns: fewer lag series a place than one per lag.

A pattern groups the lags. Skipping gives each group's first lag;
merging gives each step's latest count within the group, so no step's
latest count is lost whatever the days releases fall on. The last
complete step is the full triangle's either way.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from nowcastfoundation.forecaster import (
    FoundationModel,
    HubTriangle,
    LagPattern,
    layout_block,
)

SKIP = LagPattern(step=7)
DENSE = LagPattern(step=7, dense=7)
MERGE = LagPattern(step=7, merge=True)


def _triangle(every: int, steps: int = 40, lags: int = 14) -> HubTriangle:
    """One place, a release every `every` days to the last step.

    A step's count at lag `d` is `100 * step + d`, so each cell is unique.
    """
    partial = np.full((1, steps, lags), np.nan)
    for release in range(steps - 1, -1, -every):
        for d in range(min(lags, release + 1)):
            partial[0, release - d, d] = 100 * (release - d) + d
    times = [f"t{i}" for i in range(steps)]
    return HubTriangle(times, np.zeros((1, steps)), partial, steps - 1)


def _series(tri: HubTriangle, pattern: LagPattern) -> dict[str, np.ndarray]:
    block = layout_block(tri, "ragged", ["CD"], tri.n_context, pattern)
    return {
        name: np.concatenate([past, block["future_covariates"][name]])
        for name, past in block["past_covariates"].items()
    }


def _latest(rows: np.ndarray) -> np.ndarray:
    """Each step's count at the longest lag it was seen at."""
    return np.nanmax(rows, axis=0, initial=-1.0)


@pytest.mark.parametrize(
    ("pattern", "lags", "bands"),
    [
        (LagPattern(), 3, [(0, 0), (1, 1), (2, 2)]),
        (SKIP, 14, [(0, 6), (7, 13)]),
        (MERGE, 16, [(0, 6), (7, 13), (14, 15)]),
        (LagPattern(step=3, dense=2), 7, [(0, 0), (1, 1), (2, 4), (5, 6)]),
        (DENSE, 4, [(0, 0), (1, 1), (2, 2), (3, 3)]),
        (LagPattern(starts=(0, 1, 3)), 7, [(0, 0), (1, 2), (3, 6)]),
        # Groups past the last lag are left out.
        (LagPattern(starts=(0, 2, 9)), 5, [(0, 1), (2, 4)]),
    ],
)
def test_the_groups_cover_every_lag_once(pattern, lags, bands) -> None:
    assert pattern.bands(lags) == bands


def test_the_default_gives_every_lag() -> None:
    tri = _triangle(1)
    got = _series(tri, LagPattern())
    assert list(got) == [f"CD_lag_{d}" for d in range(14)]
    rows = np.stack(list(got.values()))
    np.testing.assert_array_equal(rows, tri.partial[0].T)


def test_skipping_keeps_the_first_lag_of_each_group() -> None:
    tri = _triangle(1)
    got = _series(tri, SKIP)
    assert list(got) == ["CD_lag_0", "CD_lag_7"]
    np.testing.assert_array_equal(got["CD_lag_7"], tri.partial[0, :, 7])
    assert list(_series(tri, DENSE)) == [f"CD_lag_{d}" for d in range(8)]


@pytest.mark.parametrize("every", [1, 3, 7])
def test_merging_keeps_every_steps_latest_count(every) -> None:
    tri = _triangle(every)
    got = np.stack(list(_series(tri, MERGE).values()))
    assert got.shape[0] == 2
    np.testing.assert_array_equal(_latest(got), _latest(tri.partial[0].T))


def test_merging_weekly_releases_loses_no_cell() -> None:
    tri = _triangle(7)
    got = np.stack(list(_series(tri, MERGE).values()))
    cells = tri.partial[~np.isnan(tri.partial)]
    np.testing.assert_array_equal(np.sort(got[~np.isnan(got)]), np.sort(cells))


def test_skipping_weekly_releases_leaves_most_steps_with_no_count() -> None:
    tri = _triangle(7)
    got = np.stack(list(_series(tri, SKIP).values()))
    # One weekday of onsets is at a multiple of 7 days from a release.
    assert (~np.isnan(got)).any(axis=0).sum() == len(range(39, -1, -7))


def test_a_pattern_moves_no_context() -> None:
    tri = _triangle(1)
    for pattern in (SKIP, DENSE, MERGE):
        block = layout_block(tri, "ragged", ["CD"], tri.n_context, pattern)
        assert block["target"].shape[1] == tri.n_context


@pytest.mark.parametrize(
    "bad",
    [
        {"step": 0},
        {"dense": -1},
        {"starts": ()},
        {"starts": (1, 2)},
        {"starts": (0, 3, 3)},
        {"starts": (0, 3), "step": 7},
    ],
)
def test_a_bad_pattern_is_refused(bad) -> None:
    with pytest.raises(ValueError, match="lag pattern"):
        LagPattern(**bad)


def test_the_block_limit_counts_the_series_given() -> None:
    model = FoundationModel(
        "m", "daily", "ragged", block_limit=60, active_zone_cases=None
    )
    tri = _triangle(1)
    places = ["CD", *(f"CD-{i:02d}" for i in range(9))]
    tri = replace(tri, partial=np.repeat(tri.partial, 10, axis=0))
    # Ten places of 15 series are over the limit; of 3 series, within it.
    assert len(model._views(places, tri)) > 1
    merged = replace(model, lag_pattern=MERGE)
    assert len(merged._views(places, tri)) == 1


def test_a_default_pattern_keeps_the_stored_fits_keys() -> None:
    assert "lag_pattern" not in repr(FoundationModel("m", "daily", "ragged"))
