"""Load the synthetic study from the synthetic runner's outputs.

The runner forecasts the simulated outbreaks of a set of seeds
and writes, beside its forecasts `<stem>.csv.gz` in the paper's schema,
`<stem>-observations.csv` (every weekly release and the final count) and
`<stem>-factors.csv` (each location's grid cell and `delay_q98`, its
outbreak's 98% reporting delay in days). A location is
`<seed>-<simulation>-<draw>_<stratum>`, so it carries its seed.

`missing` says which outputs are absent, and `load` returns the
observations and the per-location table of the run's seeds, with D the
98% delay. `write` writes the runner's outputs, and `gather` joins the
outputs of runs over shards of the outbreaks into one run's.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from paperpipe.config import seed_of

__all__ = ["gather", "load", "missing", "outputs", "timings_file", "write"]


def outputs(forecasts: str | Path) -> tuple[Path, Path, Path]:
    """Return the runner's forecasts, observations and factors files."""
    forecasts = Path(forecasts)
    stem = forecasts.name.removesuffix(".gz").removesuffix(".csv")
    folder = forecasts.parent
    return (
        forecasts,
        folder / f"{stem}-observations.csv",
        folder / f"{stem}-factors.csv",
    )


def timings_file(forecasts: str | Path) -> Path:
    """Return the runner's timings file: each model's seconds an outbreak."""
    _, _, factors = outputs(forecasts)
    return factors.with_name(factors.name.replace("-factors", "-timings"))


def write(
    forecasts: str | Path,
    table: pd.DataFrame,
    observations: pd.DataFrame,
    factors: pd.DataFrame,
    timings: pd.DataFrame,
) -> None:
    """Write the runner's forecasts and the files beside them."""
    forecasts = Path(forecasts)
    forecasts.parent.mkdir(parents=True, exist_ok=True)
    _, observations_file, factors_file = outputs(forecasts)
    table.to_csv(forecasts, index=False)
    observations.to_csv(observations_file, index=False)
    factors.to_csv(factors_file, index=False)
    timings.to_csv(timings_file(forecasts), index=False)


def _read(path: Path) -> pd.DataFrame:
    """Return a runner file as written; a file of no columns is empty."""
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _joined(frames: list[pd.DataFrame], key: str) -> pd.DataFrame:
    """Return the frames joined, in their outbreaks' order.

    Each frame's rows keep their order within an outbreak. `key` is
    `outbreak`, or `location`, whose outbreak is before its first `_`.
    """
    rows = [f for f in frames if not f.empty]
    if not rows:
        return next((f for f in frames if len(f.columns)), frames[0])
    out = pd.concat(rows, ignore_index=True)
    outbreak = out[key].astype(str)
    if key == "location":
        outbreak = outbreak.str.split("_", n=1).str[0]
    order = np.argsort(outbreak.to_numpy(), kind="stable")
    return out.iloc[order].reset_index(drop=True)


def gather(shards: Sequence[str | Path], out: str | Path) -> None:
    """Join the runner's outputs over shards of the outbreaks into `out`.

    The runner forecasts each outbreak on its own and writes them in
    order, so the joined rows, ordered by outbreak, are a whole run's,
    and so are the files beside them.

    Parameters
    ----------
    shards : sequence of path
        Each shard's forecasts (`--shard`), with its files beside it.
    out : path
        The joined forecasts; its files go beside it (`outputs`).
    """
    files = [[*outputs(s), timings_file(s)] for s in shards]
    keys = ("location", "location", "location", "outbreak")
    joined = [
        _joined([_read(f[i]) for f in files], key) for i, key in enumerate(keys)
    ]
    write(out, *joined)


def missing(forecasts: str | Path) -> str | None:
    """Return which of the runner's outputs are absent, or None."""
    absent = [str(p) for p in outputs(forecasts) if not p.exists()]
    return (
        f"no synthetic runner output ({', '.join(absent)})" if absent else None
    )


def _of_seeds(df: pd.DataFrame, seeds: Sequence[int]) -> pd.DataFrame:
    keep = df["location"].map(seed_of).isin(set(seeds))
    return df.loc[keep].reset_index(drop=True)


def load(
    forecasts: str | Path, seeds: Sequence[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the observations and per-location table of `seeds`.

    Parameters
    ----------
    forecasts : str or pathlib.Path
        The runner's forecasts file; its observations and factors sit
        beside it.
    seeds : sequence of int
        Simulation seeds to keep.

    Returns
    -------
    tuple of pandas.DataFrame
        Observations in the schema, and `location`, `delay_days` and the
        grid cell of each location.
    """
    _, obs_file, factors_file = outputs(forecasts)
    obs = pd.read_csv(obs_file, parse_dates=["target_date", "as_of_date"])
    factors = pd.read_csv(factors_file)
    locations = _of_seeds(factors, seeds)
    locations.insert(1, "delay_days", locations["delay_q98"].astype(int))
    return _of_seeds(obs, seeds), locations
