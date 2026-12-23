# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The baseline chain's delay at a release, for the renewal delay figure.

`baseline_share` gives the share of the final count each age has reported
under `randomwalknowcast`'s chain ladder
(`nowcastbaselines.baselinenowcast.nowcast`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from nowcastbaselines.baselinenowcast.delays import Settings
from nowcastbaselines.baselinenowcast.nowcast import build_origin
from nowcastutils.snapshots import snapshot_arrays

__all__ = ["baseline_share"]


def baseline_share(
    daily: pd.DataFrame, vintage: str, locations: Sequence[str]
) -> pd.DataFrame:
    """Return randomwalknowcast's share reported by age at one release.

    The share is one over the chain's growth to final.

    Parameters
    ----------
    daily : pandas.DataFrame
        Daily onsets by release, as for `make_tasks`.
    vintage : str
        The release.
    locations : sequence of str
        Places.

    Returns
    -------
    pandas.DataFrame
        Columns `location`, `age` (days since onset) and `share`.
    """
    snap = snapshot_arrays(daily, vintage, tuple(locations))
    origin = build_origin(snap, Settings(), errors=False)
    age = int(snap.cut[origin.o]) - np.arange(snap.week.size)
    seen = (age >= 0) & (age < origin.settings.max_delay)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "location": loc,
                    "age": age[seen],
                    "share": 1 / origin.growth[j, seen],
                }
            ).sort_values("age")
            for j, loc in enumerate(snap.locations)
        ],
        ignore_index=True,
    )
