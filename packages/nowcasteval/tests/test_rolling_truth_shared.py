"""The release backtest's truth takes the shared rule, unchanged."""

import numpy as np
import pandas as pd
import pytest

import nowcastutils.truth as shared
from nowcasteval.nowcast import rolling_truth


def _old_rolling_truth(target: pd.DataFrame, delay: int) -> pd.DataFrame:
    """`rolling_truth` as it was before the shared rule, frozen."""
    due = pd.to_datetime(target["target_end_date"]) + pd.Timedelta(days=delay)
    late = target.loc[pd.to_datetime(target["cutoff"]) >= due]
    first = late.sort_values(["cutoff", "vintage"]).drop_duplicates(
        ["location", "target_end_date"]
    )
    out = first.rename(columns={"total": "truth", "vintage": "truth_vintage"})
    return out[
        ["location", "target_end_date", "truth", "truth_vintage"]
    ].reset_index(drop=True)


def _target(seed: int) -> pd.DataFrame:
    """Irregular releases of two places, some sharing a cut-off."""
    rng = np.random.default_rng(seed)
    rows = []
    cut = pd.Timestamp("2026-08-01")
    for r in range(25):
        cut += pd.Timedelta(days=int(rng.choice([0, 2, 3, 7, 11])))
        vintage = (cut + pd.Timedelta(days=int(rng.integers(1, 3)))).date()
        for loc in ("CD", "CD-KS"):
            if loc == "CD-KS" and rng.random() < 0.2:
                continue
            first = pd.Timestamp("2026-07-04")
            for w in range(int((cut - first).days // 7) + 1):
                week = first + pd.Timedelta(weeks=w)
                rows.append(
                    (
                        f"{vintage}-{r}",
                        str(cut.date()),
                        loc,
                        str(week.date()),
                        int(rng.integers(20)),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=["vintage", "cutoff", "location", "target_end_date", "total"],
    )


@pytest.mark.parametrize("delay", [0, 10, 35, 42])
def test_the_backtest_truth_is_unchanged_by_the_shared_rule(delay) -> None:
    for seed in range(3):
        target = _target(seed)
        got = rolling_truth(target, delay)
        want = _old_rolling_truth(target, delay)
        key = ["location", "target_end_date"]
        pd.testing.assert_frame_equal(
            got.sort_values(key, ignore_index=True),
            want.sort_values(key, ignore_index=True),
        )


def test_the_backtest_truth_takes_the_shared_rule(monkeypatch) -> None:
    calls = []
    real = shared.truth_release

    def spy(*args, **kwargs):
        calls.append(kwargs.get("first_after", False))
        return real(*args, **kwargs)

    monkeypatch.setattr(shared, "truth_release", spy)
    rolling_truth(_target(0), 10)
    assert calls == [True]
