"""Score runs against the final counts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from triangle import Triangle, said

LEVELS = np.array((0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95))
KINDS = ("nowcast", "forecast")

ENOUGH = 10
"""Fewest counts for a share to be given as a percentage."""

Pairs = Sequence["pd.DataFrame | None"]
"""One table of `pair` for each nowcast date, None where a model has none."""


PARTS = ("low", "width", "high")


def wis_parts(final: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Return the weighted interval score of log(1 + count), in its parts.

    Parameters
    ----------
    final : numpy.ndarray
        The final counts, `[N]`.
    quantiles : numpy.ndarray
        The quantiles at `LEVELS`, `[N, 7]`.

    Returns
    -------
    numpy.ndarray
        `[N, 3]`, in the order of `PARTS`: what is added for forecasts too
        low, for the width of the intervals and for forecasts too high.
        They sum to the score.
    """
    y = np.log1p(np.maximum(final, 0))[:, None]
    q = np.log1p(np.maximum(quantiles, 0))
    half = len(LEVELS) // 2
    lower, middle = q[:, :half], q[:, half : half + 1]
    upper = q[:, :half:-1]
    low = np.maximum(y - upper, 0).sum(axis=1)
    high = np.maximum(lower - y, 0).sum(axis=1)
    low += 0.5 * np.maximum(y - middle, 0)[:, 0]
    high += 0.5 * np.maximum(middle - y, 0)[:, 0]
    width = ((upper - lower) * LEVELS[:half]).sum(axis=1)
    return np.stack([low, width, high], axis=1) / (half + 0.5)


def pair(tri: Triangle, table: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return a run's quantiles beside the final counts and its scores.

    Only dates still filling in on the nowcast date, and settled since,
    are kept.

    Parameters
    ----------
    tri : triangle.Triangle
        The triangle at the nowcast date, with any final counts.
    table : pandas.DataFrame or None
        A forecast of it, as `model.forecast` gives.
    """
    if table is None:
        return None
    wide = table.pivot(
        index=["location", "reference_date", "type"],
        columns="quantile_level",
        values="value",
    ).reset_index()
    wide.columns.name = None
    wide["nowcast_date"] = tri.cutoff
    if tri.final is None or tri.settles is None:
        return wide.iloc[:0].assign(
            final=0.0, reported=0.0, wis=0.0, **dict.fromkeys(PARTS, 0.0)
        )
    at = pd.MultiIndex.from_frame(wide[["location", "reference_date"]])
    wide["final"] = tri.final.unstack().reindex(at).to_numpy(dtype=float)
    counts = pd.DataFrame(tri.reported.T, tri.dates, tri.places)
    wide["reported"] = counts.unstack().reindex(at).to_numpy(dtype=float)
    settled = wide["reference_date"] + pd.Timedelta(days=tri.settles)
    wide = wide[(settled > tri.cutoff) & wide["final"].notna()]
    wide = wide.reset_index(drop=True)
    parts = wis_parts(wide["final"].to_numpy(), wide[list(LEVELS)].to_numpy())
    wide[list(PARTS)] = parts
    return wide.assign(wis=parts.sum(axis=1))


@dataclass(frozen=True)
class Result:
    """Counts scored, those in each interval, and mean absolute errors."""

    n: int
    in50: int
    in90: int
    error: float
    reported_error: float


@dataclass(frozen=True)
class Relative:
    """Total score over another model's, its counts and dates left out."""

    value: float | None
    n: int
    left_out: int


def results(pairs: Pairs) -> dict[str, Result]:
    """Return coverage and error over every date and place, by kind."""
    made = [p for p in pairs if p is not None]
    if not made:
        return {kind: Result(0, 0, 0, np.nan, np.nan) for kind in KINDS}
    both = pd.concat(made)
    out = {}
    for kind in KINDS:
        part = both[both["type"] == kind]
        final = part["final"]
        out[kind] = Result(
            len(part),
            int(final.between(part[0.25], part[0.75]).sum()),
            int(final.between(part[0.05], part[0.95]).sum()),
            float((part[0.5] - final).abs().mean()),
            float((part["reported"] - final).abs().mean()),
        )
    return out


KEY = ["nowcast_date", "location", "reference_date", "type"]


def _matched(ours: Pairs, other: Pairs) -> tuple[pd.DataFrame, int]:
    """Return both models' scores of the counts both forecast."""
    found, left_out = [], 0
    for mine, theirs in zip(ours, other, strict=True):
        if mine is None or theirs is None:
            left_out += 1
            continue
        found.append(
            mine[[*KEY, "wis"]].merge(
                theirs[[*KEY, "wis"]], on=KEY, suffixes=("", "_other")
            )
        )
    empty = pd.DataFrame(columns=[*KEY, "wis", "wis_other"])
    return pd.concat(found) if found else empty, left_out


def relative(ours: Pairs, other: Pairs) -> dict[str, Relative]:
    """Return our total score over the other model's, by kind.

    A date the other model cannot forecast is left out of both.
    """
    both, left_out = _matched(ours, other)
    out = {}
    for kind in KINDS:
        part = both[both["type"] == kind]
        total = float(part["wis_other"].sum())
        value = float(part["wis"].sum()) / total if total > 0 else None
        out[kind] = Relative(value, len(part), left_out)
    return out


def breakdown(models: Mapping[str, Pairs]) -> dict[str, dict]:
    """Return each model's mean score in its `PARTS`, by kind.

    They are over the counts that every model given has forecast.
    """
    made = {
        name: pd.concat([p for p in pairs if p is not None]).set_index(KEY)
        for name, pairs in models.items()
    }
    shared = None
    for rows in made.values():
        shared = (
            rows.index if shared is None else shared.intersection(rows.index)
        )
    out: dict[str, dict] = {kind: {} for kind in KINDS}
    for name, rows in made.items():
        same = rows.loc[rows.index.isin(shared), list(PARTS)]
        for kind, mean in same.groupby(level="type").mean().iterrows():
            out[str(kind)][name] = {p: float(mean[p]) for p in PARTS}
    return out


def share(held: int, n: int) -> str:
    """Return a share of the counts, as a percentage if there are enough."""
    if n < ENOUGH:
        return f"{held} of {n}"
    return f"{held / n:.0%} ({held} of {n})"


SIMPLE = "a random walk nowcast"
NAMES = {
    "complete": "Chronos-3, complete data only",
    "base": "Chronos-3, with reporting delays",
    "ours": "Fine-tuned, with reporting delays",
}
"""Each model's name by its input, in the order they are shown."""


def scored(tris: Sequence[Triangle], tables: Pairs) -> int:
    """Return how many forecasts have a final count to check against."""
    return sum(
        len(pair(tri, table))
        for tri, table in zip(tris, tables, strict=True)
        if table is not None
    )


def unknown(tris: Sequence[Triangle]) -> str:
    """Say why there are no final counts to check against."""
    tri = tris[-1]
    if tri.settles is None:
        return (
            "The final counts are not in the data, which are too short to "
            "show how long reports take to come in."
        )
    return (
        "The final counts are not in the data: reports take "
        f"{tri.settles} days to settle, and the last is on "
        f"{said(tri.latest)}. Choose an earlier nowcast date to check the "
        "model against what was reported later."
    )


def table(
    ours: Pairs,
    simple: Pairs | None = None,
    base: Pairs | None = None,
    complete: Pairs | None = None,
) -> pd.DataFrame:
    """Return the scores overall, by nowcast date and by location too."""

    def part(pairs: Pairs | None, date: object, place: object) -> list:
        return [
            None
            if p is None
            else p[
                ((date is None) | (p["nowcast_date"] == date))
                & ((place is None) | (p["location"] == place))
            ]
            for p in pairs or []
        ]

    both = pd.concat([p for p in ours if p is not None])
    dates = list(both["nowcast_date"].unique())
    places = list(both["location"].unique())
    scopes: list[tuple[object, object]] = []
    if len(dates) > 1:
        scopes.append((None, None))
    if len(places) > 1:
        scopes += [(d, None) for d in dates]
    scopes += [(d, p) for d in dates for p in places]
    rows = []
    for date, place in scopes:
        mine = part(ours, date, place)
        got = results(mine)
        against = {
            name: relative(mine, part(other, date, place))
            for name, other in (
                (SIMPLE, simple),
                (NAMES["complete"], complete),
                (NAMES["base"], base),
            )
            if other is not None
        }
        for kind in KINDS:
            r = got[kind]
            if not r.n:
                continue
            row = {
                "Nowcast date": "All"
                if date is None
                else said(pd.Timestamp(date), short=True),
                "Location": "All" if place is None else place,
                "Type": kind.capitalize(),
                "Final counts": r.n,
                "In 90% interval": r.in90,
                "In 50% interval": r.in50,
                "Median off by": round(r.error, 1),
            }
            for name, found in against.items():
                value = found[kind].value
                row[f"Score relative to {name}"] = (
                    None if value is None else round(value, 2)
                )
            rows.append(row)
    return pd.DataFrame(rows)


UNTUNED = {
    "complete": "given the counts to the last complete date.",
    "base": "given the same counts so far as our model.",
}
"""What Chronos-3 as published is given."""


def details(
    tris: Sequence[Triangle],
    ours: Pairs,
    simple: Pairs | None = None,
    base: Pairs | None = None,
    complete: Pairs | None = None,
    main: str = "ours",
) -> str:
    """Explain the strip, and give the errors behind it."""
    got = results(ours)
    now, ahead = got["nowcast"], got["forecast"]
    lines = [
        "**These dates.** The nowcast's median was off by "
        f"{now.error:,.1f} on average, against {now.reported_error:,.1f} for "
        "the counts reported so far."
        if now.n
        else "",
        f"The forecast's median was off by {ahead.error:,.1f} on average."
        if ahead.n
        else "",
        "\n\n**Final counts.** A final count is the one reported within "
        f"{tris[-1].settles} days of its date, the delay by which 98% of "
        "cases are reported in these data and the count our model was "
        "trained to forecast. Dates that have not settled, or had by the "
        "nowcast date, are left out.",
        "\n\n**Score.** The mean weighted interval score on the log scale, "
        "over the counts every model shown has forecast. It adds up the width "
        "of the intervals and how far final counts fall above them (forecasts "
        "too low) or below them (too high).",
        "\n\n**Is that good?** About 90% and 50% of final counts should be "
        "in the two intervals. A few dates from one outbreak are a small "
        "check, not an overall measure of the model.",
    ]
    names = []
    if simple is not None:
        names.append(
            "The random walk nowcast scales up recent counts by the "
            "reporting delays so far, then carries them on with growing "
            "uncertainty."
        )
    given = {"complete": complete, "base": base, main: ours}
    for model, told in UNTUNED.items():
        if given.get(model) is None:
            continue
        found = results(given[model])
        names.append(
            f"**{NAMES[model]}** is Amazon's own model of the same size, at "
            f"its own settings, {told} "
            + " ".join(
                f"Its 90% interval held {share(found[k].in90, found[k].n)} "
                f"of the {k}'s final counts, and its 50% "
                f"{share(found[k].in50, found[k].n)}."
                for k in KINDS
                if found[k].n
            )
        )
    if names:
        lines.append(
            "\n\n**Relative score.** The model's total weighted interval "
            "score, on the log scale, over the other model's for the same "
            "counts. Below 1 is better than the other model. " + " ".join(names)
        )
    left = [
        relative(ours, o)["nowcast"].left_out
        for o in (simple, base, complete)
        if o is not None
    ]
    if any(left):
        lines.append(
            f"It could not run for {max(left)} of the {len(tris)} dates, "
            "which are left out of both models' totals."
        )
    return " ".join(line for line in lines if line)
