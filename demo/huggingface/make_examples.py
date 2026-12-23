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

Each example goes on past the dates the page opens at (`app.OPENING`), so the
final counts are there to check against. The simulated outbreaks were
picked for their size and reporting, not for how well they are forecast.
The German examples end on the last day of the benchmark's development
half.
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

PLACES = f"{SEED}-0019-1"
"""Six places, reported daily, of about the size of the other two."""

GERMAN_DATES = ("2021-08-02", "2022-02-09")
"""The first reference date and the last report date."""

STATES_FROM = "2021-08-09"
"""The states' first reference date: Bavaria's total for the day before
goes below zero in the source."""

STATES = {
    "DE-BB": "Brandenburg",
    "DE-BE": "Berlin",
    "DE-BW": "Baden-Württemberg",
    "DE-BY": "Bavaria",
    "DE-HB": "Bremen",
    "DE-HE": "Hesse",
    "DE-HH": "Hamburg",
    "DE-MV": "Mecklenburg-Vorpommern",
    "DE-NI": "Lower Saxony",
    "DE-NW": "North Rhine-Westphalia",
    "DE-RP": "Rhineland-Palatinate",
    "DE-SH": "Schleswig-Holstein",
    "DE-SL": "Saarland",
    "DE-SN": "Saxony",
    "DE-ST": "Saxony-Anhalt",
    "DE-TH": "Thuringia",
}

SPLIT_DATE = "2022-02-10"
"""The German benchmark's held-out half starts here
(packages/nowcastgermany/config/germany.toml)."""

DATES = ["reference_date", "report_date"]
OUT = Path(__file__).parent / "examples"


def simulated(folder: Path, outbreak: str, weekly: bool) -> pd.DataFrame:
    """Return one simulated outbreak, all its reports."""
    rows = pd.read_csv(folder / f"counts-{SEED}.csv.gz", parse_dates=DATES)
    rows = rows[rows["outbreak"] == outbreak]
    if weekly:
        for column in DATES:
            # The Saturday the week ends on.
            days = (5 - rows[column].dt.day_of_week) % 7
            rows[column] = rows[column] + pd.to_timedelta(days, unit="D")
    if len(rows["location"].unique()) == 1:
        return rows.groupby(DATES, as_index=False)["count"].sum()
    codes = sorted(rows["location"].unique())
    names = {code: f"Place {i + 1}" for i, code in enumerate(codes)}
    rows["location"] = rows["location"].map(names)
    order = ["location", *DATES]
    rows = rows.groupby(order, as_index=False)["count"].sum()
    return rows[[*DATES, "count", "location"]]


def german(path: Path, by_state: bool) -> pd.DataFrame:
    """Return German COVID-19 hospitalisations, as at one date.

    By state for all ages, or by age for all states.
    """
    first, last = (pd.Timestamp(d) for d in GERMAN_DATES)
    if last >= pd.Timestamp(SPLIT_DATE):
        raise ValueError("The example would use the held-out half.")
    wide = pd.read_csv(path, parse_dates=["date"])
    if by_state:
        first = pd.Timestamp(STATES_FROM)
        wide = wide[(wide["location"] != "DE") & (wide["age_group"] == "00+")]
        wide["place"] = wide["location"].map(STATES)
    else:
        wide = wide[wide["location"] == "DE"]
        ages = "Age " + wide["age_group"]
        wide["place"] = ages.replace("Age 00+", "All ages")
    wide = wide[wide["date"].between(first, last)]
    # The last column, past 80 days, has no single report date.
    delays = {f"value_{d}d": d for d in range(81)}
    rows = wide.melt(["date", "place"], list(delays), "delay", "count").dropna(
        subset="count"
    )
    delay = pd.to_timedelta(rows["delay"].map(delays).astype(int), unit="D")
    rows["report_date"] = rows["date"] + delay
    rows = rows[rows["report_date"] <= last]
    rows = rows.rename(columns={"date": "reference_date", "place": "location"})
    order = ["location", *DATES]
    return rows.sort_values(order)[[*DATES, "count", "location"]]


def main(simulations: Path, german_csv: Path) -> None:
    """Write every example."""
    OUT.mkdir(exist_ok=True)
    made = {
        "simulated-daily": simulated(simulations, DAILY, weekly=False),
        "simulated-weekly": simulated(simulations, WEEKLY, weekly=True),
        "simulated-places": simulated(simulations, PLACES, weekly=False),
        "german-hospitalisations": german(german_csv, by_state=False),
        "german-states": german(german_csv, by_state=True),
    }
    for name, rows in made.items():
        rows = rows[rows["count"] != 0].astype({"count": int})
        rows.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
