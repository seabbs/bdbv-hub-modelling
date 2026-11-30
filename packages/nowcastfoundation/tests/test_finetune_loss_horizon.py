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
    # Targets past the context are the loss's: it is taken where they are
    # observed. The nowcast steps end at the cut-off's step; the steps of
    # the 28 days after it follow, all but a last binned step that is not
    # complete by the end of the fourth week after the cut-off's week.
    ahead = padded["context"][: block["n_targets"], ft.CONTEXT :]
    last = block["nowcast"] + -(-(FORECAST_DAYS - step + 1) // step)
    assert padded["prediction_length"] >= last
    assert np.isfinite(ahead[:, :last]).all()
