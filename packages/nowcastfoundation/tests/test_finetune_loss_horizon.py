"""The workflow trains on the whole forecast horizon, to four weeks ahead."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import training_block
from nowcastutils.base import NATIONAL

ROOT = Path(__file__).parents[3]
CONFIG = yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())

FORECAST_DAYS = 28
"""Days after the cut-off the German forecasts run to."""


def _counts() -> pd.DataFrame:
    """Two places with reports to well past four weeks after the cut-off."""
    rows = [
        (place, onset, onset + pd.Timedelta(days=delay), 1)
        for place in ("A", "B")
        for onset in pd.date_range("2026-08-01", "2026-11-30")
        for delay in (0, 1, 2)
    ]
    return pd.DataFrame(
        rows, columns=["location", "reference_date", "report_date", "count"]
    )


@pytest.mark.parametrize("source", ["daily", "weekly", "3day"])
@pytest.mark.parametrize("cut", ["2026-10-07", "2026-10-10"])
def test_training_blocks_and_their_loss_run_to_day_28(source, cut):
    days = CONFIG["finetune"]["loss_horizon_days"]
    places = (NATIONAL, "A", "B")
    block = training_block(
        _counts(), source, places, ["2026-09-30", cut], truth_delay=2
    )
    assert block is not None
    step = ft.DAYS_PER_STEP[source]
    padded = ft._pad(block, ft.CONTEXT, days, step)
    ahead = padded["context"][: block["n_targets"], ft.CONTEXT :]
    # Every step that ends within 28 days after the cut-off has a target.
    within = [
        i
        for i in range(ahead.shape[1])
        if (i - block["nowcast"] + 1) * step <= FORECAST_DAYS
    ]
    assert len(within) == block["nowcast"] + FORECAST_DAYS // step
    assert np.isfinite(ahead[:, within]).all()


def _steps(pairs) -> list[int]:
    """Steps past the context with a target, per block."""
    return [
        int(np.isfinite(b["context"][: b["n_targets"], ft.CONTEXT :]).sum())
        for _, b in pairs
    ]


@pytest.fixture
def sims(tmp_path):
    from sim_rounds import sim_dir

    return tmp_path, sim_dir(tmp_path)


def test_held_out_blocks_match_training_blocks_on_the_whole_horizon(
    sims, monkeypatch
):
    from nowcastfoundation.finetune.stream import cut, cut_in_workers

    path, ids = sims
    days = CONFIG["finetune"]["loss_horizon_days"]
    assert days is None
    monkeypatch.setattr(ft, "LOSS_HORIZON_DAYS", days)
    train = cut(path, ids, 1, 6)
    # The held-out set is cut by the trainer's workers.
    held, _ = cut_in_workers(None, path, ids, 1, 6, parts=3)
    assert _steps(held) == _steps(train)


def test_the_whole_horizon_scores_more_steps_than_a_week(sims, monkeypatch):
    from nowcastfoundation.finetune.stream import cut

    path, ids = sims
    monkeypatch.setattr(
        ft, "LOSS_HORIZON_DAYS", CONFIG["finetune"]["loss_horizon_days"]
    )
    whole = _steps(cut(path, ids, 1, 6))
    monkeypatch.setattr(ft, "LOSS_HORIZON_DAYS", 7)
    week = _steps(cut(path, ids, 1, 6))
    longer = [a - b for a, b in zip(whole, week, strict=True)]
    assert all(d >= 0 for d in longer)
    assert any(d > 0 for d in longer)
