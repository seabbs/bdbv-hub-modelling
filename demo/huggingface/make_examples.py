"""Make the demo's example triangles, `examples/*.csv`.

    python make_examples.py SIMULATIONS GERMAN_CSV

The Space does not run this. SIMULATIONS is the folder of one batch of
the package's simulator at `SEED`, made with

    python -m nowcastfoundation.simulator GRID 20 900100 SIMULATIONS

where GRID is packages/nowcastfoundation/config/finetune/grid.yaml.
Round r of the grid takes its seeds from 30,000 + 100 r, so `SEED` is
past every round used to train, validate or test. GERMAN_CSV is
the hub's COVID-19_hospitalizations.csv, which `nowcastgermany fetch`
downloads (Robert Koch Institute, CC BY 4.0).

Each simulated example stops on the first date (weekly, the first
Saturday) by which half its outbreak's cases have a reference date. The
two outbreaks were picked for their size and reporting, not for how well
they are forecast. The German example stops at a nowcast
date in the benchmark's development half.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SEED = 900100
"""The simulated batch's seed."""

DAILY = f"{SEED}-0014-1"
"""One place, reported daily, with reports over about three weeks."""

WEEKLY = f"{SEED}-0013-1"
"""One place, reported weekly over about six weeks, its days summed here."""

GERMAN_AGES = ("35-59", "60-79", "80+")
GERMAN_DATES = ("2021-08-02", "2021-12-01")
"""The first reference date and the last report date."""

SPLIT_DATE = "2022-02-10"
"""The German benchmark's held-out half starts here
(packages/nowcastgermany/config/germany.toml)."""

DATES = ["reference_date", "report_date"]
OUT = Path(__file__).parent / "examples"


def simulated(folder: Path, outbreak: str, weekly: bool) -> pd.DataFrame:
    """Return one simulated outbreak, stopped at half its cases."""
    rows = pd.read_csv(folder / f"counts-{SEED}.csv.gz", parse_dates=DATES)
    rows = rows[rows["outbreak"] == outbreak]
    if weekly:
        for column in DATES:
            # The Saturday the week ends on.
            days = (5 - rows[column].dt.day_of_week) % 7
            rows[column] = rows[column] + pd.to_timedelta(days, unit="D")
    rows = rows.groupby(DATES, as_index=False)["count"].sum()
    cases = rows.groupby("reference_date")["count"].sum().cumsum()
    stop = cases.index[cases >= cases.iloc[-1] / 2][0]
    return rows[rows["report_date"] <= stop]


def german(path: Path) -> pd.DataFrame:
    """Return German COVID-19 hospitalisations by age, as at one date."""
    first, last = (pd.Timestamp(d) for d in GERMAN_DATES)
    if last >= pd.Timestamp(SPLIT_DATE):
        raise ValueError("The example would use the held-out half.")
    wide = pd.read_csv(path, parse_dates=["date"])
    wide = wide[
        (wide["location"] == "DE")
        & wide["age_group"].isin(GERMAN_AGES)
        & wide["date"].between(first, last)
    ]
    # The last column, past 80 days, has no single report date.
    delays = {f"value_{d}d": d for d in range(81)}
    rows = wide.melt(
        ["date", "age_group"], list(delays), "delay", "count"
    ).dropna(subset="count")
    delay = pd.to_timedelta(rows["delay"].map(delays).astype(int), unit="D")
    rows["report_date"] = rows["date"] + delay
    rows = rows[rows["report_date"] <= last]
    rows = rows.rename(
        columns={"date": "reference_date", "age_group": "location"}
    )
    rows["location"] = "Age " + rows["location"]
    order = ["location", *DATES]
    return rows.sort_values(order)[[*DATES, "count", "location"]]


def main(simulations: Path, german_csv: Path) -> None:
    """Write the three examples."""
    OUT.mkdir(exist_ok=True)
    made = {
        "simulated-daily": simulated(simulations, DAILY, weekly=False),
        "simulated-weekly": simulated(simulations, WEEKLY, weekly=True),
        "german-hospitalisations": german(german_csv),
    }
    for name, rows in made.items():
        rows = rows[rows["count"] != 0].astype({"count": int})
        rows.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
