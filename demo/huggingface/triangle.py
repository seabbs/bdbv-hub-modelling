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


class SettingError(InputError):
    """A setting cannot be used; the message says which values can."""


@dataclass(frozen=True)
class Triangle:
    """A reporting triangle, as it stood on a nowcast date.

    Attributes
    ----------
    step : str
        `day` or `week`, the time between reference dates.
    places : list of str
        The locations, sorted.
    dates : pandas.DatetimeIndex
        Every reference date, to the nowcast date.
    reported : numpy.ndarray
        Each date's count as reported by `cutoff`, `[place, date]`.
    partial : numpy.ndarray
        Each date's count as reported d steps after it, NaN where nothing
        was reported that day or week, `[place, date, d]`.
    notes : list of str
        What the reader should know about how the data were read.
    cutoff : pandas.Timestamp
        The last report date used, on or before the nowcast date.
    latest : pandas.Timestamp
        The last report date in the data.
    later : pandas.DataFrame or None
        If `cutoff` is before `latest`, the count of each date (rows, to
        the last in the data) and place (columns) reported by `latest`.
        It is for showing alone and is never given to the model.
    """

    step: str
    places: list[str]
    dates: pd.DatetimeIndex
    reported: np.ndarray
    partial: np.ndarray
    notes: list[str]
    cutoff: pd.Timestamp | None = None
    latest: pd.Timestamp | None = None
    later: pd.DataFrame | None = None


def said(date: pd.Timestamp) -> str:
    """Return a date as read, such as 3 May 2026."""
    return f"{date.day} {date:%B %Y}"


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


def latest(text: str) -> str | None:
    """Return the data's last report date, None if they cannot be read."""
    try:
        return str(_rows(_table(text))["report"].max().date())
    except InputError:
        return None


def _cutoff(
    rows: pd.DataFrame, date: str | None, width: int
) -> tuple[pd.Timestamp, list[str]]:
    """Return the last report date by the nowcast date, and any note."""
    end = rows["report"].max()
    if not date:
        return end, []
    asked = pd.to_datetime(date, format="%Y-%m-%d", errors="coerce")
    if pd.isna(asked):
        raise SettingError(
            "The nowcast date is not a date. Write it as YYYY-MM-DD."
        )
    start = rows["reference"].min() + pd.Timedelta(days=width * (MIN_STEPS - 1))
    # Data too short for any date are refused for that, once laid out.
    if not start <= asked <= end and start <= end:
        raise SettingError(
            f"The nowcast date can be from {said(start)} to {said(end)}. The "
            f"first leaves the {MIN_STEPS} {'weeks' if width == 7 else 'days'} "
            "the model needs, and the last is the latest report date."
        )
    reports = rows.loc[rows["report"] <= asked, "report"]
    if reports.empty:
        raise SettingError(
            f"Nothing had been reported by {said(asked)}. The first report "
            f"date is {said(rows['report'].min())}."
        )
    cutoff = reports.max()
    if cutoff == asked:
        return cutoff, []
    return cutoff, [
        f"There are no reports on {said(asked)}, so the nowcast is from the "
        f"latest report date before it, {said(cutoff)}."
    ]


def _checked(rows: pd.DataFrame, cumulative: bool) -> list[str]:
    """Check the counts fit what they are said to be; return any notes."""
    notes = []
    repeated = rows.duplicated(["place", "reference", "report"])
    if repeated.any():
        if cumulative:
            raise InputError(
                f"Row {_first(repeated)} repeats an earlier row's dates and "
                "location. Give one total for each."
            )
        notes.append(
            "Rows with the same dates and location were added together."
        )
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
    return notes


def _check_totals(rows: pd.DataFrame, cumulative: bool) -> None:
    """Refuse new reports that add up to less than none by any step."""
    steps = rows.groupby(["place", "reference", "r"])["count"].sum()
    total = steps.groupby(level=["place", "reference"]).cumsum()
    below = total.index[total < 0]
    if below.empty:
        return
    place, reference, _ = below[0]
    where = "" if place == ONE_PLACE else f" in {place}"
    raise InputError(
        f"The total reported for {reference.date()}{where} goes below zero. "
        + (
            "If the counts are new reports, not totals, change what the "
            "counts are and run again."
            if cumulative
            else "Negative counts are read as corrections of earlier reports."
        )
    )


def read(
    text: str, cumulative: bool = False, date: str | None = None
) -> Triangle:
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
    date : str, optional
        The nowcast date, as YYYY-MM-DD: the triangle holds only what had
        been reported by then. The last report date by default.

    Returns
    -------
    Triangle

    Raises
    ------
    SettingError
        If there is no triangle at `date`.
    InputError
        If the data are not a reporting triangle or are over a limit.
    """
    rows = _rows(_table(text))
    days = (rows["reference"] - rows["reference"].min()).dt.days
    weekly = bool((days > 0).any()) and not (days % 7).any()
    width, step = (7, "week") if weekly else (1, "day")
    cutoff, notes = _cutoff(rows, date, width)
    notes += _checked(rows, cumulative)
    if weekly and ((rows["report"] - rows["reference"]).dt.days % 7).any():
        notes.append("Report dates were grouped into weeks.")
    if cumulative:
        key = ["place", "reference", "report"]
        rows = rows.sort_values(key)
        before = rows.groupby(["place", "reference"])["count"].shift()
        rows["count"] = rows["count"] - before.fillna(0)
    end = rows["report"].max()
    known = rows["report"] <= cutoff
    first = rows.loc[known, "reference"].min()
    rows["t"] = (rows["reference"] - first).dt.days // width
    rows["r"] = (rows["report"] - first).dt.days // width
    _check_totals(rows, cumulative)
    everything, rows = rows, rows[known.reindex(rows.index)]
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
    places = sorted(rows["place"].unique())
    absent = sorted(set(everything["place"]) - set(places))
    if absent:
        notes.append(
            f"Nothing had been reported by {said(cutoff)} in "
            f"{', '.join(absent)}, so there is no nowcast there."
        )
    place = rows["place"].map({p: i for i, p in enumerate(places)})
    new = np.zeros((len(places), n, n))
    np.add.at(new, (place, rows["t"], rows["r"] - rows["t"]), rows["count"])
    total = new.cumsum(axis=2)
    t, d = np.indices((n, n))
    reported = total[:, :, -1]
    if not reported.any():
        raise InputError(
            "There are no cases in the data."
            if cutoff == end
            else f"No cases had been reported by {said(cutoff)}. Choose a "
            "later nowcast date."
        )
    # A release is a day or week with any row; others hold no report.
    released = np.zeros(2 * n, dtype=bool)
    released[rows["r"].unique()] = True
    partial = np.where(released[t + d] & (t + d <= last), total, np.nan)
    dates = pd.date_range(first, periods=n, freq=f"{width}D")
    later = None
    if cutoff < end:
        later = _later(everything, places, first, width)
    return Triangle(
        step, places, dates, reported, partial, notes, cutoff, end, later
    )


def _later(
    rows: pd.DataFrame, places: list[str], first: pd.Timestamp, width: int
) -> pd.DataFrame:
    """Return each date's count by the data's last report, by place."""
    # The model forecasts weeks, not years, so later dates need no room.
    steps = min(int(rows["r"].max()) + 1, 2 * MAX_STEPS)
    wide = rows.pivot_table(
        index="t", columns="place", values="count", aggfunc="sum"
    ).reindex(index=range(steps), columns=places, fill_value=0.0)
    wide.index = pd.date_range(first, periods=steps, freq=f"{width}D")
    return wide.fillna(0.0)


def _falls(rows: pd.DataFrame) -> float | None:
    """Return the share of a date's changes in count that are falls.

    None with fewer than `MIN_CHANGES` changes, too few to tell.
    """
    ordered = rows.sort_values(["place", "reference", "report"])
    change = ordered.groupby(["place", "reference"])["count"].diff()
    change = change[change.notna() & (change != 0)]
    return float((change < 0).mean()) if len(change) >= MIN_CHANGES else None
