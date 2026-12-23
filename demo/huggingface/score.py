"""Compare a run with the final counts, in words."""

from __future__ import annotations

import pandas as pd

from triangle import Triangle, said


def _number(value: float) -> str:
    return f"{value:,.1f}" if value < 100 else f"{value:,.0f}"


def _kind(both: pd.DataFrame, kind: str) -> str:
    """Return the line on the nowcast or the forecast."""
    name = f"- **{kind.capitalize()}.** "
    part = both[both["type"] == kind]
    n = len(part)
    if not n:
        return f"{name}None of its final counts are known yet."

    def inside(low: float, high: float) -> str:
        held = int(part["final"].between(part[low], part[high]).sum())
        return f"{held} ({held / n:.0%}) inside the {high - low:.0%}"

    error = (part[0.5] - part["final"]).abs().mean()
    line = (
        f"{name}Of {n} final count{'s' if n > 1 else ''}, "
        f"{inside(0.05, 0.95)} interval and {inside(0.25, 0.75)}. "
        f"The median was off by {_number(error)} on average"
    )
    if kind == "forecast":
        return line + "."
    so_far = (part["reported"] - part["final"]).abs().mean()
    return line + f", against {_number(so_far)} for the counts reported so far."


def verdict(tri: Triangle, table: pd.DataFrame) -> str:
    """Say how the nowcast and forecast did against the final counts.

    Parameters
    ----------
    tri : Triangle
        The triangle, with any final counts.
    table : pandas.DataFrame
        `model.forecast`'s output for the triangle's places.
    """
    head = "**Against the final counts.** "
    if tri.latest is not None and tri.cutoff == tri.latest:
        return (
            f"{head}They are not known yet, as the nowcast date is the last "
            "report date. Choose an earlier nowcast date to check the model "
            "against what was reported later."
        )
    if tri.settles is None:
        return (
            f"{head}They are not known yet, as the data are too short to "
            "show how long reports take to come in."
        )
    wide = table.pivot(
        index=["reference_date", "location", "type"],
        columns="quantile_level",
        values="value",
    ).reset_index()
    at = pd.MultiIndex.from_frame(wide[["location", "reference_date"]])
    final = pd.DataFrame() if tri.final is None else tri.final
    wide["final"] = (
        final.unstack().reindex(at).to_numpy() if len(final) else None
    )
    reported = pd.DataFrame(
        tri.reported.T, index=tri.dates, columns=tri.places
    ).unstack()
    wide["reported"] = reported.reindex(at).to_numpy()
    both = wide.dropna(subset="final")
    if both.empty:
        return (
            f"{head}They are not known yet, as reports take {tri.settles} "
            f"days to settle and the last is on {said(tri.latest)}. Choose "
            "an earlier nowcast date to check the model."
        )
    both = both.astype({"final": float})
    return "\n".join(
        [
            head.strip(),
            "",
            _kind(both, "nowcast"),
            _kind(both, "forecast"),
            "",
            f"A final count is the one reported within {tri.settles} days of "
            "its date, the delay by which 98% of cases are reported in these "
            "data and the count the model was trained to forecast. "
            "Dates that have not settled are left out. "
            "One example is not an overall measure of quality.",
        ]
    )
