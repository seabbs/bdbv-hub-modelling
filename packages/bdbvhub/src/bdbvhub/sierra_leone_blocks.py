# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Sierra Leone Ebola real-data training blocks, for the real-only checkpoint.

The line list of Fang et al. (2016, PNAS, doi:10.1073/pnas.1518587113),
committed in data/sierra-leone-ebola/ with its licence and checked
against the SHA-256 of `[realdata_sierra_leone]` in
packages/nowcastfoundation/config/finetune.toml. The sample test date is
the report date. Its strata are laid out as the simulation grid lays out
a simulated system (`SYSTEMS`), and its blocks are cut as the simulated
blocks are (`finetune.training_block`): at every day with daily releases
and at every seventh day with weekly releases (`cuts`), each block's
layout drawn at the grid's shares (`LAYOUTS`). The blocks of the last
`validation_weeks` weeks of nowcast dates validate; earlier blocks whose
targets reach them are dropped (`assign_roles`).

    python -m bdbvhub.sierra_leone_blocks blocks LINELIST OUT
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import tomllib
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import (
    AHEAD_WEEKS,
    blockstore,
    release_days,
    training_block,
)
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realtasks as rt
from nowcastgermany.finetune_blocks import cut_dates as german_cut_dates
from nowcastutils.base import NATIONAL
from nowcastutils.dates import epiweek_end

FINETUNE_CONFIG = ft.ROOT / "packages/nowcastfoundation/config/finetune.toml"
"""The fine-tuning settings, with the line list's source and cut
`[realdata_sierra_leone]`."""

COLUMNS = {
    "date_of_symptom_onset": "onset_date",
    "date_of_sample_tested": "report_date",
    "district": "district",
    "chiefdom": "chiefdom",
    "age": "age",
    "sex": "sex",
}
"""The committed file's columns read (epidist's names), by their names
here."""

SEX_CODES = {"Female": "F", "Male": "M"}
"""The committed file's sexes, by their codes here (`SEXES`)."""

AGE_BANDS = (0, 15, 30, 45, 60)
"""The age groups' lower bounds in years: `A0` is 0 to 14 and `A4` 60 and
over; `A5` is an unknown age."""

SEXES = ("F", "M")
"""The sexes, `S0` and `S1`; `S2` is an unknown sex."""

SYSTEMS = ("chiefdoms", "ages", "sexes")
"""The strata systems, laid out as the grid's: the chiefdoms nested in
their districts (`<district>-<NN>`), as places in regions; the districts
by age group (`<district>-A<k>`), as places by ages, with each district's
and each age group's total; and the sexes, flat, as flat places. The
country is every system's total."""

LAYOUTS = {
    source: share
    for source, share in ft.SOURCE_SHARES.items()
    if source not in ("3day",)
}
"""Each block's layout and its share: the grid's (`SOURCE_SHARES`) but its
3-day steps, whose releases are every third day, renormalised by the
cadences each takes (`layouts_for`)."""


@dataclass(frozen=True)
class RealdataSierraLeone:
    """The line list and the cut the real-data checkpoint trains on.

    Attributes
    ----------
    path : Path
        The committed line list.
    sha256 : str
        The file's SHA-256.
    truth_delay : int
        $T$, the days after a step its truth count is read.
    validation_weeks : int
        The last weeks of nowcast dates, kept for validation to choose the
        checkpoint.
    """

    path: Path
    sha256: str
    truth_delay: int
    validation_weeks: int


def realdata_sierra_leone(
    path: Path | str = FINETUNE_CONFIG,
) -> RealdataSierraLeone:
    """Return the line list and its cut (`[realdata_sierra_leone]`).

    The line list's `path` is relative to the repository root.
    """
    raw = tomllib.loads(Path(path).read_text())["realdata_sierra_leone"]
    return RealdataSierraLeone(
        path=ft.ROOT / str(raw["path"]),
        sha256=str(raw["sha256"]),
        truth_delay=int(raw["truth_delay"]),
        validation_weeks=int(raw["validation_weeks"]),
    )


def check_sha256(data: bytes, expected: str) -> None:
    """Raise if `data`'s SHA-256 is not `expected`."""
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f"the line list's sha256 is {got}, not {expected}")


def read_linelist(path: Path | str) -> pd.DataFrame:
    """Read the line list as committed (epidist's columns, ISO dates).

    Returns
    -------
    pandas.DataFrame
        One row per case with an onset and a test date, the test on or
        after the onset: `onset_date` and `report_date` (the sample test
        date) as ISO strings, `district`, `chiefdom`, `age` (NaN where
        unknown) and `sex` ("" where unknown).
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    for col in ("onset_date", "report_date"):
        day = pd.to_datetime(out[col], format="%Y-%m-%d")
        out[col] = day.dt.strftime("%Y-%m-%d")
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["sex"] = out["sex"].map(SEX_CODES).fillna("")
    dated = out["onset_date"].notna() & out["report_date"].notna()
    out = out.loc[dated & (out["report_date"] >= out["onset_date"])]
    return out.reset_index(drop=True)


def load_linelist(
    path: Path | str | None = None, sha256: str | None = None
) -> pd.DataFrame:
    """Read the line list after checking its SHA-256.

    Both default to `[realdata_sierra_leone]`'s: the committed file.
    """
    if path is None or sha256 is None:
        cfg = realdata_sierra_leone()
        path = cfg.path if path is None else path
        sha256 = cfg.sha256 if sha256 is None else sha256
    check_sha256(Path(path).read_bytes(), sha256)
    return read_linelist(path)


def _code(name: str) -> str:
    """Return a district's code: its name's letters and digits."""
    return re.sub(r"[^0-9A-Za-z]", "", name)


def strata(lines: pd.DataFrame, system: str) -> pd.Series:
    """Return each case's leaf in strata system `system` (`SYSTEMS`).

    `<district>-<NN>` for `chiefdoms` (numbered from 01 in name order
    within the district), `<district>-A<k>` for `ages` and `S<k>` for
    `sexes`. An unknown age or sex is a stratum of its own.
    """
    district = lines["district"].map(_code)
    if system == "chiefdoms":
        names = lines[["district", "chiefdom"]].drop_duplicates()
        names = names.sort_values(["district", "chiefdom"])
        number = names.groupby("district").cumcount() + 1
        codes = {
            (d, c): f"{_code(d)}-{n:02d}"
            for d, c, n in zip(
                names["district"], names["chiefdom"], number, strict=True
            )
        }
        return pd.Series(
            [
                codes[(d, c)]
                for d, c in zip(
                    lines["district"], lines["chiefdom"], strict=True
                )
            ],
            index=lines.index,
        )
    if system == "ages":
        band = np.searchsorted(AGE_BANDS, lines["age"], side="right") - 1
        band = np.where(lines["age"].isna(), len(AGE_BANDS), band)
        return district + pd.Series([f"-A{b}" for b in band], index=lines.index)
    if system == "sexes":
        index = {s: i for i, s in enumerate(SEXES)}
        return pd.Series(
            [f"S{index.get(s, len(SEXES))}" for s in lines["sex"]],
            index=lines.index,
        )
    raise ValueError(f"no strata system {system!r}; one of {SYSTEMS}")


def counts(lines: pd.DataFrame, system: str) -> pd.DataFrame:
    """Return the reporting triangle of a system's leaves.

    Cases by leaf, onset day and test day, as a simulated outbreak's
    counts (`finetune.releases` sums the totals and the country).

    Returns
    -------
    pandas.DataFrame
        `location`, `reference_date` (onset), `report_date` (test) and
        `count`.
    """
    frame = pd.DataFrame(
        {
            "location": strata(lines, system),
            "reference_date": lines["onset_date"],
            "report_date": lines["report_date"],
        }
    )
    keys = ["location", "reference_date", "report_date"]
    out = frame.groupby(keys).size().rename("count").reset_index()
    return out.astype({"count": "int64"})


def window(lines: pd.DataFrame, truth_delay: int) -> tuple[str, str]:
    """Return the last test day and the last onset day with truth.

    The line list's last test day, and the day `truth_delay` days before
    it: the last onset day whose count is known `truth_delay` days on.
    """
    as_of = str(lines["report_date"].max())
    truth = dt.date.fromisoformat(as_of) - dt.timedelta(days=truth_delay)
    return as_of, truth.isoformat()


def cut_dates(lines: pd.DataFrame, truth_until: str) -> list[str]:
    """Return every day from the first test as a nowcast date.

    To the last whose `AHEAD_WEEKS` weeks ahead end by `truth_until`, as
    the German nowcast dates (`nowcastgermany.finetune_blocks.cut_dates`).
    """
    return german_cut_dates(str(lines["report_date"].min()), truth_until)


def cuts(lines: pd.DataFrame, truth_until: str) -> list[tuple[str, str]]:
    """Return each nowcast date with its release cadence.

    Every day (`cut_dates`) with daily releases, as the German data's, and
    every seventh day back from the last with weekly releases, as the BDBV
    hub's, in date order.
    """
    days = cut_dates(lines, truth_until)
    weekly = days[::-7][::-1]
    out = [(d, "daily") for d in days] + [(d, "weekly") for d in weekly]
    return sorted(out)


def layouts_for(cadence: str) -> dict[str, float]:
    """Return the layouts a release cadence takes and their shares.

    The grid's layouts whose step's release cadences include it
    (`finetune.chronos.CADENCES`), at their shares, renormalised.
    """
    fits = {
        s: w
        for s, w in LAYOUTS.items()
        if cadence in ft.CADENCES[ft.native_cadence(s)]
    }
    total = sum(fits.values())
    return {s: w / total for s, w in fits.items()}


def last_target_day(cut: str) -> str:
    """Return the last day the targets of any block cut at `cut` depend on.

    The end of the week `AHEAD_WEEKS` weeks after the cut's
    (`training_block`).
    """
    return (epiweek_end(cut) + dt.timedelta(weeks=AHEAD_WEEKS)).isoformat()


def target_days(source: str, cut: str, horizon: int) -> tuple[str, str]:
    """Return the first and last day a block's targets depend on.

    Its last is the cut's (`last_target_day`), the first target step
    `horizon` steps before the last's end.
    """
    last = last_target_day(cut)
    back = dt.timedelta(days=horizon * ft.DAYS_PER_STEP[source] - 1)
    return (dt.date.fromisoformat(last) - back).isoformat(), last


def validation_start(dates: list[str], weeks: int) -> str:
    """Return the first nowcast date of the last `weeks` weeks of `dates`."""
    return dates[-7 * weeks]


def assign_roles(
    blocks: list[dict[str, Any]], first: str, span: str | None = None
) -> list[dict[str, Any] | None]:
    """Return each block with its role, or None where it is dropped.

    Blocks cut on or after `first` validate. An earlier block trains if
    its targets end before the first day a validation target depends on
    (`target_days`), so no training target is a validation target or
    feeds one; else it is dropped. That day is `span`, or the first of
    the validation blocks in `blocks`.
    """
    if span is None:
        held = [b for b in blocks if b["cut"] >= first]
        span = min((b["target_days"][0] for b in held), default=None)
    out: list[dict[str, Any] | None] = []
    for b in blocks:
        if b["cut"] >= first:
            out.append(b | {"role": "validation"})
        elif span is None or b["target_days"][1] < span:
            out.append(b | {"role": "train"})
        else:
            out.append(None)
    return out


def _views(
    tri: pd.DataFrame,
    source: str,
    places: tuple[str, ...],
    days: list[str],
    truth_delay: int,
    block_limit: int,
) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    """Return a system's block, or its views over the block limit.

    As a simulated system's (`finetune.chronos.outbreak_blocks`): the
    whole system, or over `block_limit` series its top and subtrees
    (`system_views`), fewer places a view until each fits.
    """
    totals = any("-" in p for p in places)

    def one(view: tuple[str, ...]) -> dict[str, Any] | None:
        block = training_block(
            tri, source, view, days, totals=totals, truth_delay=truth_delay
        )
        return None if block is None or block["start"] < 2 else block

    whole = one(places)
    if whole is None:
        return []
    series = int(whole["context"].shape[0])
    if series <= block_limit:
        return [(places, whole)]
    cap = max(1, block_limit * len(places) // series)
    while True:
        views = []
        for _, view, _ in ft.system_views(places, cap):
            block = one(view)
            if block is not None:
                views.append((view, block))
        if cap == 1 or all(
            b["context"].shape[0] <= block_limit for _, b in views
        ):
            return views
        cap -= 1


def system_places(tri: pd.DataFrame) -> tuple[str, ...]:
    """Return a system's places: the country, its totals and its leaves.

    As the grid's whole system (`finetune.chronos.whole_system`): each
    group's total and, for strata by age, each age group's total.
    """
    leaves = sorted(set(tri["location"]))
    if not any("-" in p for p in leaves):
        return (NATIONAL, *leaves)
    groups = sorted({p.split("-")[0] for p in leaves})
    ages = sorted(
        {
            p.split("-")[1]
            for p in leaves
            if re.fullmatch(r"A\d+", p.split("-")[1])
        }
    )
    return (NATIONAL, *groups, *ages, *leaves)


def cut_blocks(
    tris: dict[str, pd.DataFrame],
    cut: str,
    cadence: str,
    truth_delay: int,
    block_limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Return a nowcast date's blocks: one per system, in views.

    Each system's releases up to `cut` at its `cadence` (`release_days`),
    its layout drawn at `layouts_for` the cadence, from a generator
    seeded by the date, cadence and `seed`.
    """
    rng = np.random.default_rng(
        [seed, dt.date.fromisoformat(cut).toordinal(), cadence == "weekly"]
    )
    shares = layouts_for(cadence)
    out = []
    for system in SYSTEMS:
        tri = tris[system]
        tri = tri.loc[tri["report_date"] <= cut]
        if tri.empty:
            continue
        source = str(rng.choice(list(shares), p=list(shares.values())))
        first = str(tri["report_date"].min())
        days = release_days(first, cut, cadence, rng)
        places = system_places(tri)
        whole = tris[system]
        for view, block in _views(
            whole, source, places, days, truth_delay, block_limit
        ):
            padded = ft._pad(
                block,
                ft.CONTEXT,
                ft.LOSS_HORIZON_DAYS,
                ft.DAYS_PER_STEP[source],
            )
            levels = ft.target_levels(view)
            padded |= {
                "levels": tuple(levels[k] for k in block["target_places"]),
                "places": view,
                "target_places": list(block["target_places"]),
                "parent": "exact",
                "data": "sierra_leone",
                "mix": "sierra_leone",
                "system": system,
                "source": source,
                "cadence": cadence,
                "cut": cut,
                "lag": int(block["n_covariates"]) // max(1, len(view)),
                "truth_delay": truth_delay,
                "target_days": target_days(source, cut, block["horizon"]),
            }
            out.append(padded)
    return out


Job = tuple[str, str, int, int, int]
"""A nowcast date's cut: `cut_blocks`' arguments after its triangles."""

_TRIS: dict[str, pd.DataFrame] = {}
"""A cutting worker's triangles, by system (`_init_worker`)."""


def _init_worker(tris: dict[str, pd.DataFrame]) -> None:
    """Give a cutting worker the triangles once, not with every job."""
    _TRIS.update(tris)


def _cut(job: Job) -> list[dict[str, Any]]:
    return cut_blocks(_TRIS, *job)


def _first_target_days(job: Job) -> list[str]:
    return [b["target_days"][0] for b in _cut(job)]


def _in_order[T](
    func: Callable[[Job], T],
    jobs: list[Job],
    tris: dict[str, pd.DataFrame],
    workers: int,
) -> Iterator[T]:
    """Yield `func` of each job in order, as they are taken.

    At most two jobs a worker are started ahead of the one taken, so few
    results wait in memory (`Executor.map` starts every job at once).
    """
    if workers <= 1:
        _init_worker(tris)
        yield from map(func, jobs)
        return
    with ProcessPoolExecutor(
        workers, initializer=_init_worker, initargs=(tris,)
    ) as pool:
        left = iter(jobs)
        ahead = deque(pool.submit(func, j) for j in islice(left, 2 * workers))
        while ahead:
            yield ahead.popleft().result()
            ahead.extend(pool.submit(func, j) for j in islice(left, 1))


def realdata_blocks(
    lines: pd.DataFrame,
    truth_delay: int,
    validation_weeks: int,
    dates: list[tuple[str, str]],
    block_limit: int = rt.BLOCK_LIMIT,
    seed: int = 1,
    workers: int = 1,
) -> Iterator[dict[str, Any]]:
    """Yield the blocks of every nowcast date in `dates`, with roles.

    Each date and cadence's blocks (`cut_blocks`), each step's target its
    count as reported `truth_delay` days later, the last
    `validation_weeks` weeks of the line list's nowcast dates validating
    (`assign_roles`). In the order of `dates`, each cut as it is taken.

    The validation dates are cut twice: first for the first day their
    targets depend on, which an earlier block's role needs, their blocks
    not kept. The earlier dates whose targets reach it are not cut.
    """
    _, truth_until = window(lines, truth_delay)
    first = validation_start(cut_dates(lines, truth_until), validation_weeks)
    tris = {system: counts(lines, system) for system in SYSTEMS}
    jobs = [
        (cut, cadence, truth_delay, block_limit, seed) for cut, cadence in dates
    ]
    held = [job for job in jobs if job[0] >= first]
    days = _in_order(_first_target_days, held, tris, workers)
    span = min((day for part in days for day in part), default=None)
    kept = [
        job
        for job in jobs
        if job[0] >= first or span is None or last_target_day(job[0]) < span
    ]
    for part in _in_order(_cut, kept, tris, workers):
        for block in assign_roles(part, first, span):
            if block is not None:
                yield block


def make_blocks(
    linelist: Path,
    out: Path,
    cfg: RealdataSierraLeone,
    block_limit: int = rt.BLOCK_LIMIT,
    workers: int = 1,
) -> int:
    """Cut the Sierra Leone blocks and pickle them, in date order.

    Written through gzip as they are cut (`blockstore.dump_list`), so few
    are ever in memory; `finetune.stream.load_blocks` reads them.
    """
    lines = load_linelist(linelist, cfg.sha256)
    as_of, truth_until = window(lines, cfg.truth_delay)
    dates = cuts(lines, truth_until)
    roles: Counter[str] = Counter()

    def counted() -> Iterator[dict[str, Any]]:
        for block in realdata_blocks(
            lines,
            cfg.truth_delay,
            cfg.validation_weeks,
            dates,
            block_limit,
            workers=workers,
        ):
            roles[block["role"]] += 1
            yield block

    blockstore.dump_list(counted(), out)
    print(
        f"{roles.total()} Sierra Leone blocks ({roles['validation']} "
        f"validation) of {len(dates)} nowcast dates {dates[0][0]} to "
        f"{dates[-1][0]}, "
        f"tests to {as_of}, truth to {truth_until}: {out}",
        flush=True,
    )
    return roles.total()


def main() -> None:  # pragma: no cover - command line
    """Cut the line list's blocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    blocks = sub.add_parser("blocks", help="Cut the training blocks.")
    blocks.add_argument("linelist", type=Path)
    blocks.add_argument("out", type=Path)
    # Most series in a block (the run's `finetune.block_limit`).
    blocks.add_argument(
        "--block-limit", type=rt.block_limit, default=rt.BLOCK_LIMIT
    )
    blocks.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cfg = realdata_sierra_leone()
    make_blocks(args.linelist, args.out, cfg, args.block_limit, args.workers)


if __name__ == "__main__":
    main()
