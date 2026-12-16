# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The foundation models the forecasts run on.

`chronos3` loads Chronos-3 and `runtime` runs it on groups of series in
packed passes; `nowcastfoundation.forecaster` lays the hub target's
releases out as groups and reads the forecasts back.
"""

from collections.abc import Mapping
from typing import Any

__all__ = ["Series"]

Series = Mapping[str, Any]
"""One group for the model: `target` `[V, S]`, and optionally
`past_covariates` (name to `[S]`) and `future_covariates` (name to
`[H]`, NaN where unknown)."""
