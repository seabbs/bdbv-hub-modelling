"""A daily source's totals over any window length, from the head.

Each target is the `window_days` days ending on its target end date: its
days up to the context as the steps hold them, plus the aggregation
head's total of its days past the context (`window_quantiles`).
"""

import numpy as np
import pandas as pd
import pytest

from nowcastfoundation import forecaster
from nowcastfoundation.forecaster import FoundationModel

DAYS = [
    str(pd.Timestamp("2026-09-27") + pd.Timedelta(days=i))[:10]
    for i in range(14)
]
PLACES = ("A", "B")
START = 8
"""Days 0 to 7 are context, days 8 to 13 past it."""
HEAD = 100.0
"""The stand-in head's total per day of a window past the context."""


class _Pipeline:
    quantiles = (0.1, 0.5, 0.9)


@pytest.fixture
def head(monkeypatch: pytest.MonkeyPatch) -> list:
    """The head's total of a window is `HEAD` a day; each call recorded."""
    seen: list = []

    def totals(_pipeline, groups, horizon, windows, levels):
        masks = np.asarray(windows, dtype=bool)
        seen.append((horizon, masks))
        days = masks.sum(axis=1).astype(float)
        return [
            np.broadcast_to(
                HEAD * days[None, :, None],
                (np.atleast_2d(g["target"]).shape[0], len(masks), len(levels)),
            ).copy()
            for g in groups
        ]

    monkeypatch.setattr(forecaster.backend3, "window_quantiles", totals)
    monkeypatch.setattr(forecaster, "_chronos", lambda *_: _Pipeline())
    return seen


def _totals(model: FoundationModel, ends: list[str]) -> np.ndarray:
    """The model's totals ending on `ends`, at the median, `[L, W]`."""
    steps = np.arange(len(PLACES) * len(DAYS), dtype=float).reshape(
        1, len(PLACES), len(DAYS)
    )
    values = np.zeros((1, len(PLACES), len(ends)))
    block = (
        [{"target": steps[0, :, :START]}],
        [(PLACES, PLACES)],
        PLACES,
        True,
    )
    model._head_windows(
        values, steps, DAYS, ends, START, block, np.array([0.5]), 0
    )
    return values[0]


def _want(ends: list[str], k: int) -> np.ndarray:
    """Each window's context days summed, plus `HEAD` per day past it."""
    steps = np.arange(len(PLACES) * len(DAYS), dtype=float).reshape(
        len(PLACES), len(DAYS)
    )
    out = np.zeros((len(PLACES), len(ends)))
    for w, end in enumerate(ends):
        last = DAYS.index(end)
        days = range(max(0, last - k + 1), last + 1)
        for d in days:
            out[:, w] += steps[:, d] if d < START else HEAD
    return out


def test_the_window_length_is_seven_days_by_default():
    assert FoundationModel("x", "daily", "ragged").window_days == 7


def test_three_day_totals_are_non_overlapping_head_windows(head):
    model = FoundationModel("x", "daily", "ragged", window_days=3)
    # The origin and every third day either side.
    ends = DAYS[1::3]
    got = _totals(model, ends)
    (horizon, masks), *rest = head
    assert not rest
    assert horizon == len(DAYS) - START
    # The windows past the context: days 8 to 10 and 11 to 13.
    want = np.zeros((2, horizon), dtype=bool)
    want[0, 0:3] = True
    want[1, 3:6] = True
    np.testing.assert_array_equal(masks, want)
    assert masks.sum(axis=0).max() == 1
    np.testing.assert_allclose(got, _want(ends, 3))


def test_three_day_rolling_sums_are_a_head_window_ending_each_day(head):
    model = FoundationModel("x", "daily", "ragged", window_days=3)
    got = _totals(model, DAYS)
    (horizon, masks), *rest = head
    assert not rest
    # A window ending on each day past the context, its days past it.
    want = np.zeros((len(DAYS) - START, horizon), dtype=bool)
    for j in range(horizon):
        want[j, max(0, j - 2) : j + 1] = True
    np.testing.assert_array_equal(masks, want)
    np.testing.assert_allclose(got, _want(DAYS, 3))


def test_weekly_totals_are_seven_day_head_windows(head):
    model = FoundationModel("x", "daily", "ragged")
    ends = [DAYS[6], DAYS[13]]
    got = _totals(model, ends)
    (_, masks), *_ = head
    np.testing.assert_array_equal(masks, np.ones((1, 6), dtype=bool))
    np.testing.assert_allclose(got, _want(ends, 7))


def test_windows_wholly_in_the_context_ask_nothing_of_the_head(head):
    model = FoundationModel("x", "daily", "ragged", window_days=3)
    ends = DAYS[1:8:3]
    got = _totals(model, ends)
    assert head == []
    np.testing.assert_allclose(got, _want(ends, 3))


@pytest.mark.parametrize("source", ["weekly", "3day"])
def test_other_windows_need_daily_steps(source):
    with pytest.raises(ValueError, match="window_days"):
        FoundationModel("x", source, "ragged", window_days=3)


def test_the_baselinenowcast_model_keeps_seven_day_windows():
    with pytest.raises(ValueError, match="window_days"):
        FoundationModel(
            "x", "daily", "complete", baselinenowcast=True, window_days=3
        )


def test_three_day_windows_need_the_task_s_daily_releases():
    from types import SimpleNamespace

    from nowcastfoundation.forecaster import FROM_DATA
    from nowcastutils.base import ModelUnavailableError

    model = FoundationModel("x", FROM_DATA, "ragged", window_days=3)
    task = SimpleNamespace(daily_history=None, vintage="2026-10-10")
    with pytest.raises(ModelUnavailableError, match="daily releases"):
        model.for_task(task)
