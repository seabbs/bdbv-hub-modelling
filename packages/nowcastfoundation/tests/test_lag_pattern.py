"""Low memory: fewer lag series a place than one per lag.

The lags are grouped, and a group is one series holding each step's latest
count within it, so no step's latest count is lost whatever the days
releases fall on. The last complete step is the full triangle's.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from nowcastfoundation.forecaster import (
    LOW_MEMORY,
    FoundationModel,
    HubTriangle,
    LagPattern,
    layout_block,
    low_memory_pattern,
)

WEEKS = LagPattern((0, 7))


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


def _series(tri: HubTriangle, low_memory) -> dict[str, np.ndarray]:
    block = layout_block(tri, "ragged", ["CD"], tri.n_context, low_memory)
    return {
        name: np.concatenate([past, block["future_covariates"][name]])
        for name, past in block["past_covariates"].items()
    }


def _latest(rows: np.ndarray) -> np.ndarray:
    """Each step's count at the longest lag it was seen at."""
    return np.nanmax(rows, axis=0, initial=-1.0)


@pytest.mark.parametrize(
    ("starts", "lags", "bands"),
    [
        ((0, 1, 3), 7, [(0, 0), (1, 2), (3, 6)]),
        ((0,), 3, [(0, 2)]),
        # Groups past the last lag are left out.
        ((0, 2, 9), 5, [(0, 1), (2, 4)]),
    ],
)
def test_the_groups_cover_every_lag_once(starts, lags, bands) -> None:
    assert LagPattern(starts).bands(lags) == bands


@pytest.mark.parametrize(
    ("option", "lags", "starts"),
    [
        ("widening", 43, (0, 1, 3, 7, 15, 31)),
        ("widening", 7, (0, 1, 3)),
        ("equal", 43, (0, 7, 14, 21, 28, 35, 42)),
        ("equal", 7, (0, 3, 6)),
        # Half of the lags are kept, and the rest are one group.
        ("tail", 43, tuple(range(23))),
        ("tail", 7, (0, 1, 2, 3, 4)),
        ("tail:0.25", 43, tuple(range(12))),
        ("tail:0.75", 7, (0, 1, 2, 3, 4, 5)),
    ],
)
def test_an_option_s_groups_follow_the_lag_count(option, lags, starts) -> None:
    assert low_memory_pattern(option, lags).starts == starts


@pytest.mark.parametrize("option", LOW_MEMORY)
@pytest.mark.parametrize("lags", [1, 2, 3, 15, 112])
def test_an_option_gives_fewer_series(option, lags) -> None:
    bands = low_memory_pattern(option, lags).bands(lags)
    assert [d for a, b in bands for d in range(a, b + 1)] == list(range(lags))
    assert len(bands) < lags or lags == 1


@pytest.mark.parametrize(
    "option", ["tail:0", "tail:1", "tail:x", "tail:", "equal:0.5"]
)
def test_a_share_that_cannot_be_kept_is_refused(option) -> None:
    with pytest.raises(ValueError, match="low_memory"):
        low_memory_pattern(option, 43)


def test_an_unknown_option_is_refused() -> None:
    with pytest.raises(ValueError, match="widening, equal, tail"):
        low_memory_pattern("other", 7)
    with pytest.raises(ValueError, match="low_memory"):
        FoundationModel("m", "daily", "ragged", low_memory="other")


def test_the_default_gives_every_lag() -> None:
    tri = _triangle(1)
    got = _series(tri, None)
    assert list(got) == [f"CD_lag_{d}" for d in range(14)]
    rows = np.stack(list(got.values()))
    np.testing.assert_array_equal(rows, tri.partial[0].T)


@pytest.mark.parametrize("every", [1, 3, 7])
@pytest.mark.parametrize("option", LOW_MEMORY)
def test_every_step_keeps_its_latest_count(option, every) -> None:
    tri = _triangle(every)
    got = np.stack(list(_series(tri, option).values()))
    assert got.shape[0] < 14
    np.testing.assert_array_equal(_latest(got), _latest(tri.partial[0].T))


def test_weeks_of_weekly_releases_lose_no_cell() -> None:
    tri = _triangle(7)
    got = np.stack(list(_series(tri, WEEKS).values()))
    cells = tri.partial[~np.isnan(tri.partial)]
    np.testing.assert_array_equal(np.sort(got[~np.isnan(got)]), np.sort(cells))


@pytest.mark.parametrize("option", LOW_MEMORY)
def test_low_memory_moves_no_context(option) -> None:
    tri = _triangle(1)
    block = layout_block(tri, "ragged", ["CD"], tri.n_context, option)
    assert block["target"].shape[1] == tri.n_context


@pytest.mark.parametrize("starts", [(), (1, 2), (0, 3, 3)])
def test_bad_groups_are_refused(starts) -> None:
    with pytest.raises(ValueError, match="lag pattern"):
        LagPattern(starts)


def test_the_block_limit_counts_the_series_given() -> None:
    model = FoundationModel(
        "m", "daily", "ragged", block_limit=60, active_zone_cases=None
    )
    tri = _triangle(1)
    places = ["CD", *(f"CD-{i:02d}" for i in range(9))]
    tri = replace(tri, partial=np.repeat(tri.partial, 10, axis=0))
    # Ten places of 15 series are over the limit; of 5 series, within it.
    assert len(model._views(places, tri)) > 1
    low = replace(model, low_memory="widening")
    assert len(low._views(places, tri)) == 1


def test_a_low_memory_model_keeps_its_own_stored_fits() -> None:
    model = FoundationModel("m", "daily", "ragged")
    # A model with every lag keeps the key it had before the option.
    assert "low_memory" not in repr(model)
    assert repr(model).startswith("FoundationModel(name='m', source='daily'")
    low = replace(model, low_memory="tail")
    assert repr(low) == repr(model)[:-1] + ", low_memory='tail')"
