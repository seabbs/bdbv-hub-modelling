"""Read a reporting triangle from CSV text and check it.

Nothing here writes to disk or logs. `InputError` messages are shown to
the person who gave the data and nowhere else.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd

COLUMNS = ("reference_date", "report_date", "count")

MAX_CHARACTERS = 2_000_000
"""Longest CSV text read."""

MAX_ROWS = 40_000
"""Most data rows read."""

MAX_STEPS = 365
"""Most days or weeks, about the 364 steps of context trained on."""

MIN_STEPS = 10
"""Fewest days or weeks to forecast from."""

MAX_PLACES = 10
"""Most locations."""

FEW_FALLS, MANY_FALLS = 0.1, 0.3
"""Shares of changes in count that are falls. Totals so far fall only when
they are revised down, and new reports fall about as often as they rise."""

MIN_CHANGES = 20
"""Fewest changes in count to tell totals from new reports by."""

ONE_PLACE = "All"
"""The location's name when the file has no location column."""


class InputError(ValueError):
    """The data cannot be used; the message says what to fix."""


@dataclass(frozen=True)
class Triangle:
    """A reporting triangle, up to its last report date.

    Attributes
    ----------
    step : str
        `day` or `week`, the time between reference dates.
    places : list of str
        The locations, sorted.
    dates : pandas.DatetimeIndex
        Every reference date, to the last report date.
    reported : numpy.ndarray
        Each date's count at the last report date, `[place, date]`.
    partial : numpy.ndarray
        Each date's count as reported d steps after it, NaN where nothing
        was reported that day or week, `[place, date, d]`.
    notes : list of str
        What the reader should know about how the data were read.
    """

    step: str
    places: list[str]
    dates: pd.DatetimeIndex
    reported: np.ndarray
    partial: np.ndarray
    notes: list[str]


def _first(bad: pd.Series) -> int:
    """Return the file's row number of the first bad row (the header is 1)."""
    return int(np.flatnonzero(bad.to_numpy())[0]) + 2


def _table(text: str) -> pd.DataFrame:
    """Return the CSV's rows as text, with the columns checked."""
    if len(text) > MAX_CHARACTERS:
        raise InputError(
            f"The data are too long: at most {MAX_CHARACTERS:,} characters."
        )
    if not text.strip():
        raise InputError("The data are empty. Choose a CSV file or paste one.")
    try:
        table = pd.read_csv(
            io.StringIO(text.lstrip("\ufeff")),
            dtype=str,
            keep_default_na=False,
            index_col=False,
            nrows=MAX_ROWS + 1,
            skip_blank_lines=False,
        )
    except (ValueError, pd.errors.ParserError) as err:
        raise InputError(
            "The data could not be read as a CSV. Check that every row has "
            "the same number of commas and that quotes are closed."
        ) from err
    table.columns = [str(c).strip().lower() for c in table.columns]
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise InputError(
            f"Missing column: {', '.join(missing)}. The columns are "
            "reference_date, report_date, count and, if there are several "
            "places, location."
        )
    if len(table) > MAX_ROWS:
        raise InputError(f"Too much data: at most {MAX_ROWS:,} rows.")
    table = table.apply(lambda c: c.str.strip())
    blank = (table == "").all(axis=1)
    # Blank lines at the end of a file are common and harmless.
    table = table.loc[: blank[~blank].index[-1]] if (~blank).any() else None
    if table is None:
        raise InputError("The data have a header but no rows.")
    return table


def _dates(table: pd.DataFrame, column: str) -> pd.Series:
    """Return a column's dates."""
    out = pd.to_datetime(table[column], format="%Y-%m-%d", errors="coerce")
    if out.isna().any():
        raise InputError(
            f"The {column} in row {_first(out.isna())} is not a date. "
            "Write dates as YYYY-MM-DD."
        )
    return out


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return the rows with their dates, whole counts and locations."""
    reference = _dates(table, "reference_date")
    report = _dates(table, "report_date")
    count = pd.to_numeric(table["count"], errors="coerce").astype(float)
    bad = ~np.isfinite(count) | (count != count.round()) | (count.abs() > 1e9)
    if bad.any():
        raise InputError(
            f"The count in row {_first(bad)} is not a whole number."
        )
    early = report < reference
    if early.any():
        raise InputError(
            f"The report_date in row {_first(early)} is before its "
            "reference_date."
        )
    place = pd.Series(ONE_PLACE, index=table.index)
    if "location" in table.columns:
        place = table["location"]
        if (place == "").any():
            raise InputError(
                f"The location in row {_first(place == '')} is blank."
            )
    if place.nunique() > MAX_PLACES:
        raise InputError(
            f"There are {place.nunique()} locations. The demo takes at most "
            f"{MAX_PLACES} locations."
        )
    return pd.DataFrame(
        {
            "place": place,
            "reference": reference,
            "report": report,
            "count": count,
        }
    )


def read(text: str, cumulative: bool = False) -> Triangle:
    """Read a reporting triangle from CSV text.

    The steps are weeks when every reference date is on one weekday, else
    days. Report dates within a week belong to the reference date's
    weekday on or before them.

    Parameters
    ----------
    text : str
        A CSV with `reference_date`, `report_date`, `count` and,
        optionally, `location`.
    cumulative : bool
        Whether `count` is the total reported by the report date, not the
        new reports on it.

    Returns
    -------
    Triangle

    Raises
    ------
    InputError
        If the data are not a reporting triangle or are over a limit.
    """
    rows = _rows(_table(text))
    notes = []
    first = rows["reference"].min()
    days = (rows["reference"] - first).dt.days
    weekly = bool((days > 0).any()) and not (days % 7).any()
    width, step = (7, "week") if weekly else (1, "day")
    rows["t"] = days // width
    rows["r"] = (rows["report"] - first).dt.days // width
    last = int(rows["r"].max())
    n = last + 1
    if n > MAX_STEPS:
        raise InputError(
            f"The dates span {n:,} {step}s. The demo takes at most "
            f"{MAX_STEPS} {step}s, so leave out the oldest."
        )
    if n < MIN_STEPS:
        raise InputError(
            f"The dates span {n} {step}{'s' if n > 1 else ''}. The model "
            f"needs at least {MIN_STEPS}."
        )
    key = ["place", "reference", "report"]
    if rows.duplicated(key).any():
        if cumulative:
            raise InputError(
                "Row "
                f"{_first(rows.duplicated(key))} repeats an earlier row's "
                "dates and location. Give one total for each."
            )
        notes.append(
            "Rows with the same dates and location were added together."
        )
    if weekly and ((rows["report"] - first).dt.days % 7).any():
        notes.append("Report dates were grouped into weeks.")
    falls = _falls(rows)
    if cumulative and falls is not None and falls > MANY_FALLS:
        notes.append(
            "The counts often fall from one report date to the next, so they "
            "look like new reports, not totals. If they are, change what the "
            "counts are and run again."
        )
    if not cumulative and falls is not None and falls < FEW_FALLS:
        notes.append(
            "The counts of each reference date hardly ever fall from one "
            "report date to the next, so they look like totals. If they are, "
            "change what the counts are and run again."
        )
    if cumulative:
        rows = rows.sort_values(key)
        before = rows.groupby(["place", "reference"])["count"].shift()
        rows["count"] = rows["count"] - before.fillna(0)
    places = sorted(rows["place"].unique())
    place = rows["place"].map({p: i for i, p in enumerate(places)})
    new = np.zeros((len(places), n, n))
    np.add.at(new, (place, rows["t"], rows["r"] - rows["t"]), rows["count"])
    total = new.cumsum(axis=2)
    t, d = np.indices((n, n))
    if (total < 0).any():
        i, at, _ = np.argwhere(total < 0)[0]
        date = (first + pd.Timedelta(days=int(at) * width)).date()
        where = "" if places == [ONE_PLACE] else f" in {places[i]}"
        raise InputError(
            f"The total reported for {date}{where} goes below zero. "
            + (
                "If the counts are new reports, not totals, change what the "
                "counts are and run again."
                if cumulative
                else "Negative counts are read as corrections of earlier "
                "reports."
            )
        )
    reported = total[:, :, -1]
    if not reported.any():
        raise InputError("There are no cases in the data.")
    # A release is a day or week with any row; others hold no report.
    released = np.zeros(2 * n, dtype=bool)
    released[rows["r"].unique()] = True
    partial = np.where(released[t + d] & (t + d <= last), total, np.nan)
    dates = pd.date_range(first, periods=n, freq=f"{width}D")
    return Triangle(step, places, dates, reported, partial, notes)


def _falls(rows: pd.DataFrame) -> float | None:
    """Return the share of a date's changes in count that are falls.

    None with fewer than `MIN_CHANGES` changes, too few to tell.
    """
    ordered = rows.sort_values(["place", "reference", "report"])
    change = ordered.groupby(["place", "reference"])["count"].diff()
    change = change[change.notna() & (change != 0)]
    return float((change < 0).mean()) if len(change) >= MIN_CHANGES else None
