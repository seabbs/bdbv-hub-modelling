"""The 7-day check: the aggregation head's 7-day totals against the sums
of the same rows' daily medians.

Per checkpoint on validation sims, (i) coherence, the head's 7-day
totals against the 7-day sums of the same block's daily medians (median
ratio, and how often the sums fall in the head's 90% interval), and (ii)
weekday leak, the roughness of the head's median totals (mean absolute
second difference of its log) against the truth's 7-day sums.
"""

import numpy as np
import pytest

from nowcastfoundation.finetune import evaluate as fe

H = 28
PAST = 14
K = H - fe.SEVEN_DAY + 1


def block_of(daily: np.ndarray) -> dict:
    """A one-place block over `daily`, the last `H` steps its future."""
    return {
        "context": daily[None, :].astype(np.float32),
        "n_targets": 1,
        "prediction_length": H,
        "source": "daily",
    }


def weekly_pattern(n: int) -> np.ndarray:
    """Daily counts with a day-of-week cycle around a slow rise."""
    t = np.arange(n)
    return (100 + t) * (1 + 0.5 * np.sin(2 * np.pi * t / 7))


def sums_of(median: np.ndarray) -> np.ndarray:
    """Each row's 7-day sums, one for each window of the horizon."""
    days = np.lib.stride_tricks.sliding_window_view(median, fe.SEVEN_DAY, 1)
    return days.sum(axis=-1)[:, :K]


def totals(row: np.ndarray, width: float = 0.1) -> np.ndarray:
    """Head totals `[rows, K, 3]` with a 90% interval of +/- `width`."""
    return np.stack([row * (1 - width), row, row * (1 + width)], axis=-1)


def test_the_windows_are_every_7_days_in_the_horizon():
    pytest.importorskip("torch")
    got = fe.seven_day_windows(2, 10).numpy()
    assert got.shape == (2, 4, 10)
    assert (got.sum(axis=-1) == 7).all()
    assert got[0, 3].tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]


def test_totals_that_sum_the_daily_medians_are_coherent_and_smooth():
    block = block_of(weekly_pattern(PAST + H))
    median = block["context"][:, -H:]
    got = fe.summarise_seven_day(
        [fe.seven_day_parts(block, median, totals(sums_of(median)))]
    )
    assert got["ratio"] == pytest.approx(1, abs=1e-3)
    assert got["inside90"] == 1
    assert got["rough_ratio"] == pytest.approx(1, abs=0.05)
    assert got["n"] == K


def test_totals_that_copy_the_daily_cycle_are_flagged():
    daily = weekly_pattern(PAST + H)
    block = block_of(daily)
    median = block["context"][:, -H:]
    # Leakage: the totals move with the daily row's weekday swings.
    leak = 7 * median[:, :K]
    got = fe.summarise_seven_day(
        [fe.seven_day_parts(block, median, totals(leak, 0.02))]
    )
    assert got["rough_ratio"] > 3
    assert got["inside90"] < 0.5


def test_a_horizon_under_7_days_is_skipped():
    block = {**block_of(weekly_pattern(PAST + 5)), "prediction_length": 5}
    median = block["context"][:, -5:]
    assert fe.seven_day_parts(block, median, np.ones((1, 1, 3))) is None
    assert fe.summarise_seven_day([None]) == {}


def test_windows_past_the_truth_are_left_out():
    block = block_of(weekly_pattern(PAST + H))
    block["context"][:, -3:] = np.nan
    median = np.nan_to_num(block["context"][:, -H:], nan=1.0)
    got = fe.summarise_seven_day(
        [fe.seven_day_parts(block, median, totals(sums_of(median)))]
    )
    assert got["n"] == K - 3
