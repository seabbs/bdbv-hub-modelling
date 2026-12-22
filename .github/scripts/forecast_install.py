"""Forecast with the published tiny model from a pip install.

Run by an environment holding only `nowcastfoundation`, its base
dependencies and Chronos-3 (the `forecast-install` CI job makes one, on
Python 3.12). Downloads the checkpoint from the Hugging Face Hub, nowcasts
a made-up triangle and stops if the quantiles are not usable.

Usage: python -I .github/scripts/forecast_install.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

os.environ.setdefault("DEVICE", "cpu")

import numpy as np
import pandas as pd

from nowcastfoundation import checkpoints, forecaster

REPO = "seabbs/chronos-3-tiny-nowcast"
REVISION = "99245f72b2b815aef16c2ebcd01323e6e0655065"
"""The published tiny model, at one commit."""

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
AHEAD = 7


def triangle(rows: int = 90, delays: int = 21) -> pd.DataFrame:
    """Return steady daily counts reported over `delays` days."""
    share = 0.8 ** np.arange(delays)
    counts = np.round(200 * share / share.sum())
    cells = np.tile(counts, (rows, 1))
    late = np.add.outer(np.arange(rows), np.arange(delays)) > rows - 1
    cells[late] = np.nan
    return pd.DataFrame(
        cells, index=pd.date_range("2026-01-01", periods=rows, name="day")
    )


def main() -> int:
    """Forecast, check the quantiles and print the median."""
    absent = ("nowcastrenewal", "nowcasteval", "pyrenew", "numpyro")
    for name in absent:
        assert importlib.util.find_spec(name) is None, name
    checkpoint = forecaster.hub_checkpoint(REPO, REVISION)
    model = checkpoints.FineTunedChronos(
        checkpoint, forecaster.finetuned_adapter(checkpoint)
    )
    cases = triangle()
    out = checkpoints.forecast_triangle(cases, AHEAD, model, LEVELS)
    table = out.pivot(index="step", columns="quantile_level", values="value")
    assert table.index.max() == AHEAD
    assert np.isfinite(table.to_numpy()).all()
    assert (table.to_numpy() >= 0).all()
    assert (np.diff(table.to_numpy(), axis=1) >= 0).all()
    print(sys.version.split()[0], checkpoint.hash)
    print(table.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
