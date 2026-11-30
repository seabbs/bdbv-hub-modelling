"""Load the German nowcast benchmark (Wolffram et al. 2023) for the paper.

`nowcastgermany backtest`, `nowcastgermany teams` and `nowcastgermany paper`
write our models' and the hub teams' nowcasts as the paper's long table,
`paper-forecasts.csv.gz` (`nowcastgermany.evaluation`).
`forecasts` reads one or more of them. `observations` gives the 7-day sums
as each day's data gave them, from the hub's reporting triangle, with
age groups as strata of Germany as in the forecasts.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from nowcastgermany.data import GERMANY, STATES, hub_triangle
from nowcastgermany.evaluation import asof_sums, paper_forecasts

__all__ = ["extra_table", "forecasts", "observations"]


def forecasts(paths: Sequence[str | Path]) -> pd.DataFrame:
    """Read paper tables of the benchmark, with `truth` left empty.

    The workflow attaches the truth from the observations.
    """
    parts = [pd.read_csv(p, dtype={"stratum": str}) for p in paths]
    out = pd.concat(parts, ignore_index=True)
    for col in ("origin_date", "target_date"):
        out[col] = pd.to_datetime(out[col])
    return out.assign(truth=float("nan"))


def extra_table(
    path: str | Path,
    models: str | None = None,
    suffix: str = "",
    backtest: bool = False,
) -> pd.DataFrame:
    """Return further forecasts of the benchmark as a paper table.

    Parameters
    ----------
    path : str or pathlib.Path
        A paper table, or with `backtest` a `nowcastgermany backtest` forecast
        table.
    models : str, optional
        A regular expression the kept models match.
    suffix : str
        Added to every model name, to tell runs of one model apart.
    backtest : bool
        Whether `path` is a `nowcastgermany backtest` table.

    Returns
    -------
    pandas.DataFrame
        The paper table.
    """
    if backtest:
        raw = pd.read_csv(path, dtype={"origin": str, "target_end_date": str})
        table = paper_forecasts(raw)
    else:
        table = pd.read_csv(path, dtype={"stratum": str})
    if models:
        table = table.loc[table["model"].str.match(models)]
    return table.assign(model=table["model"] + suffix).reset_index(drop=True)


def observations(
    triangle: str | Path, first: pd.Timestamp, last: pd.Timestamp
) -> pd.DataFrame:
    """Return the 7-day sums and daily counts as each day's data gave them.

    Each row's `target` is `7day` or `daily`, the hub's two views
    (`nowcastgermany.evaluation.TARGETS`).

    Parameters
    ----------
    triangle : str or pathlib.Path
        The hub's reporting triangle file.
    first, last : pandas.Timestamp
        The first and last data dates (`as_of_date`) to keep.

    Returns
    -------
    pandas.DataFrame
        Observations in the paper's schema, for sums up to eight weeks
        before each data date.
    """
    dates = list(pd.date_range(first, last, freq="D").strftime("%Y-%m-%d"))
    tri = hub_triangle(triangle)
    sums = pd.concat(
        [
            asof_sums(tri, dates, days=days).assign(target=target)
            for target, days in (("7day", 7), ("daily", 1))
        ],
        ignore_index=True,
    )
    ages = ~sums["location"].isin({GERMANY, *STATES})
    return pd.DataFrame(
        {
            "study": "germany",
            "location": sums["location"].where(~ages, GERMANY),
            "stratum": sums["location"].where(ages, "all"),
            "target": sums["target"],
            "target_date": pd.to_datetime(sums["target_end_date"]),
            "as_of_date": pd.to_datetime(sums["origin"]),
            "value": sums["total"].astype(float),
        }
    ).reset_index(drop=True)
