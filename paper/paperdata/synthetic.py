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

import csv
import gzip
import heapq
from collections.abc import Iterator, Sequence
from operator import itemgetter
from pathlib import Path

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


def _write_frames(
    frames: Sequence[pd.DataFrame], path: Path, columns: Sequence[str]
) -> None:
    """Write the frames one after another under one header.

    Each frame is written as it is, so a row's text never depends on the
    frames beside it, and the outputs of runs over shards of the
    outbreaks join into a whole run's as text (`gather`). With no rows,
    the header is `columns`.
    """
    rows = [f for f in frames if not f.empty]
    header = list(rows[0].columns) if rows else list(columns)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as f:
        if not rows:
            pd.DataFrame(columns=header).to_csv(f, index=False)
        for k, frame in enumerate(rows):
            frame.reindex(columns=header).to_csv(f, index=False, header=k == 0)


def write(
    forecasts: str | Path,
    tables: Sequence[pd.DataFrame],
    observations: Sequence[pd.DataFrame],
    factors: Sequence[pd.DataFrame],
    timings: pd.DataFrame,
    columns: tuple[Sequence[str], Sequence[str]] = ((), ()),
) -> None:
    """Write the runner's forecasts and the files beside them.

    `tables`, `observations` and `factors` are each outbreak's, in order;
    `columns` the forecasts' and observations' header when they have no
    rows.
    """
    forecasts = Path(forecasts)
    forecasts.parent.mkdir(parents=True, exist_ok=True)
    _, observations_file, factors_file = outputs(forecasts)
    _write_frames(tables, forecasts, columns[0])
    _write_frames(observations, observations_file, columns[1])
    _write_frames(factors, factors_file, ())
    timings.to_csv(timings_file(forecasts), index=False)


def _rows(path: Path) -> Iterator[list[str]]:
    """Yield a runner file's rows as written, its header first."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as f:
        yield from csv.reader(f)


def _keyed(
    rows: Iterator[list[str]], at: int, location: bool
) -> Iterator[tuple[str, list[str]]]:
    """Yield each row with its outbreak, column `at` (of a `location`)."""
    for row in rows:
        yield (row[at].split("_", 1)[0] if location else row[at]), row


def _merge(files: Sequence[Path], key: str, out: Path) -> None:
    """Write the files' rows to `out` in their outbreaks' order.

    Each file holds its outbreaks in order, and an outbreak in one file
    alone, so merging them by outbreak gives each outbreak's rows as its
    file has them. The rows are copied as text: the runner writes each
    outbreak's rows the same whatever rows are beside them (`write`). `key` is
    `outbreak`, or `location`, whose outbreak is before its first `_`.
    A file of no columns (a shard of no outbreaks) adds nothing.
    """
    streams, header = [], None
    for path in files:
        rows = _rows(path)
        head = next(rows, [""])
        if head in ([], [""]):
            continue
        if header is not None and head != header:
            raise ValueError(f"{path} has columns {head}, not {header}.")
        header = head
        streams.append(_keyed(rows, head.index(key), key == "location"))
    opener = gzip.open if out.suffix == ".gz" else open
    with opener(out, "wt", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if header is not None:
            writer.writerow(header)
        for _, row in heapq.merge(*streams, key=itemgetter(0)):
            writer.writerow(row)


def gather(shards: Sequence[str | Path], out: str | Path) -> None:
    """Join the runner's outputs over shards of the outbreaks into `out`.

    The runner forecasts each outbreak on its own and writes them in
    order, so the shards' rows, merged by outbreak, are a whole run's,
    and so are the files beside them.

    Parameters
    ----------
    shards : sequence of path
        Each shard's forecasts (`--shard`), with its files beside it.
    out : path
        The joined forecasts; its files go beside it (`outputs`).
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    files = [[*outputs(s), timings_file(s)] for s in shards]
    targets = [*outputs(out), timings_file(out)]
    keys = ("location", "location", "location", "outbreak")
    for i, (key, target) in enumerate(zip(keys, targets, strict=True)):
        _merge([f[i] for f in files], key, target)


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
