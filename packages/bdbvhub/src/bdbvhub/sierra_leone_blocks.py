# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Sierra Leone Ebola real-data training blocks, for the real-only checkpoint.

The line list of Fang et al. (2016, PNAS, doi:10.1073/pnas.1518587113),
at the commit and checksum of `[realdata_sierra_leone]` in
packages/nowcastfoundation/config/finetune.toml. The sample test date is
the report date. Its strata are laid out as the simulation grid lays out
a simulated system (`SYSTEMS`), and its blocks are cut as the simulated
blocks are (`finetune.training_block`): at every day with daily releases
and at every seventh day with weekly releases (`cuts`), each block's
layout drawn at the grid's shares (`LAYOUTS`). The blocks of the last
`validation_weeks` weeks of nowcast dates validate; earlier blocks whose
targets reach them are dropped (`assign_roles`).

    python -m bdbvhub.sierra_leone_blocks fetch DEST
    python -m bdbvhub.sierra_leone_blocks blocks LINELIST OUT
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import pickle
import re
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import (
    AHEAD_WEEKS,
    MIXED,
    ROLLING,
    release_days,
    training_block,
)
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realtasks as rt
from nowcastgermany.finetune_blocks import cut_dates as german_cut_dates
from nowcastutils.base import NATIONAL
from nowcastutils.dates import epiweek_end
from nowcastutils.web import download

FINETUNE_CONFIG = ft.ROOT / "packages/nowcastfoundation/config/finetune.toml"
"""The fine-tuning settings, with the line list's source and cut
`[realdata_sierra_leone]`."""

COLUMNS = {
    "Date of symptom onset": "onset_date",
    "Date of sample tested": "report_date",
    "District": "district",
    "Chiefdom": "chiefdom",
    "Age": "age",
    "Sex": "sex",
}
"""The published columns read, by their names here."""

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

WINDOW_DAYS = {
    **ROLLING,
    **{s: 7 if p == "weekly" else 3 for s, p in MIXED.items()},
}
"""Days a layout's aggregate row sums, by layout: a target on its day
also depends on the days before it in its window."""


@dataclass(frozen=True)
class RealdataSierraLeone:
    """The line list's source and the cut the real-data checkpoint trains on.

    Attributes
    ----------
    repo, commit, path : str
        The GitHub repository, commit and file of the line list.
    sha256 : str
        The file's SHA-256.
    truth_delay : int
        $T$, the days after a step its truth count is read.
    validation_weeks : int
        The last weeks of nowcast dates, held out to choose the
        checkpoint.
    """

    repo: str
    commit: str
    path: str
    sha256: str
    truth_delay: int
    validation_weeks: int


def realdata_sierra_leone(
    path: Path | str = FINETUNE_CONFIG,
) -> RealdataSierraLeone:
    """Return the line list's source and cut (`[realdata_sierra_leone]`)."""
    raw = tomllib.loads(Path(path).read_text())["realdata_sierra_leone"]
    return RealdataSierraLeone(
        repo=str(raw["repo"]),
        commit=str(raw["commit"]),
        path=str(raw["path"]),
        sha256=str(raw["sha256"]),
        truth_delay=int(raw["truth_delay"]),
        validation_weeks=int(raw["validation_weeks"]),
    )


def check_sha256(data: bytes, expected: str) -> None:
    """Raise if `data`'s SHA-256 is not `expected`."""
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f"the line list's sha256 is {got}, not {expected}")


def contents_bytes(body: dict[str, Any]) -> bytes:
    """Return the file a GitHub contents API reply holds.

    Raises
    ------
    ValueError
        If the reply has no base64 body, as for a file over 1 MB.
    """
    if body.get("encoding") != "base64" or not body.get("content"):
        raise ValueError(
            "the contents API gave no file body (files over 1 MB have "
            "none): fetch the raw file instead"
        )
    return base64.b64decode(body["content"])


def fetch_linelist(  # pragma: no cover - network
    cfg: RealdataSierraLeone, dest: Path | str
) -> Path:
    """Download the line list at its commit into `dest` and check it.

    Through the GitHub contents API, with `GH_TOKEN` or `GITHUB_TOKEN`
    when set. The file goes to `dest` by its base name, with
    `sources.json`.
    """
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    url = (
        f"https://api.github.com/repos/{cfg.repo}/contents/{cfg.path}"
        f"?ref={cfg.commit}"
    )
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    data = contents_bytes(json.loads(download(url, token)))
    check_sha256(data, cfg.sha256)
    file = out / Path(cfg.path).name
    file.write_bytes(data)
    sources = {
        "repo": cfg.repo,
        "commit": cfg.commit,
        "path": cfg.path,
        "sha256": cfg.sha256,
        "accessed": dt.date.today().isoformat(),
    }
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return file


def read_linelist(path: Path | str) -> pd.DataFrame:
    """Read the line list as published.

    Returns
    -------
    pandas.DataFrame
        One row per case with an onset and a test date, the test on or
        after the onset: `onset_date` and `report_date` (the sample test
        date) as ISO strings, `district`, `chiefdom`, `age` (NaN where
        unknown) and `sex` ("" where unknown).
    """
    raw = pd.read_csv(
        path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    raw.columns = raw.columns.str.strip()
    out = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    for col in ("onset_date", "report_date"):
        day = pd.to_datetime(out[col].str.strip(), format="%d-%b-%y")
        out[col] = day.dt.strftime("%Y-%m-%d")
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["sex"] = out["sex"].str.strip()
    dated = out["onset_date"].notna() & out["report_date"].notna()
    out = out.loc[dated & (out["report_date"] >= out["onset_date"])]
    return out.reset_index(drop=True)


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


def target_days(source: str, cut: str, horizon: int) -> tuple[str, str]:
    """Return the first and last day a block's targets depend on.

    Its steps end `AHEAD_WEEKS` weeks after the cut's week
    (`training_block`), the first target step `horizon` steps before
    the last's end; a step's sum (`WINDOW_DAYS`) also depends on the days
    before it in its window.
    """
    last = epiweek_end(cut) + dt.timedelta(weeks=AHEAD_WEEKS)
    back = horizon * ft.DAYS_PER_STEP[source] - 1
    back += WINDOW_DAYS.get(source, 1) - 1
    return (last - dt.timedelta(days=back)).isoformat(), last.isoformat()


def validation_start(dates: list[str], weeks: int) -> str:
    """Return the first nowcast date of the last `weeks` weeks of `dates`."""
    return dates[-7 * weeks]


def assign_roles(
    blocks: list[dict[str, Any]], first: str
) -> list[dict[str, Any] | None]:
    """Return each block with its role, or None where it is dropped.

    Blocks cut on or after `first` validate. An earlier block trains if
    its targets end before the first day a validation target depends on
    (`target_days`), so no training target is a validation target or
    feeds one; else it is dropped.
    """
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


def _cut(args: tuple[Any, ...]) -> list[dict[str, Any]]:
    return cut_blocks(*args)


def realdata_blocks(
    lines: pd.DataFrame,
    truth_delay: int,
    validation_weeks: int,
    dates: list[tuple[str, str]],
    block_limit: int = rt.BLOCK_LIMIT,
    seed: int = 1,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Return the blocks of every nowcast date in `dates`, with roles.

    Each date and cadence's blocks (`cut_blocks`), each step's target its
    count as reported `truth_delay` days later or at the cut-off where
    that is later (`finetune.at_cutoff`), the last
    `validation_weeks` weeks of the line list's nowcast dates validating
    (`assign_roles`). In date order.
    """
    _, truth_until = window(lines, truth_delay)
    first = validation_start(cut_dates(lines, truth_until), validation_weeks)
    tris = {system: counts(lines, system) for system in SYSTEMS}
    jobs = [
        (tris, cut, cadence, truth_delay, block_limit, seed)
        for cut, cadence in dates
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_cut, jobs))
    else:
        parts = [_cut(job) for job in jobs]
    every = [b for part in parts for b in part]
    return [b for b in assign_roles(every, first) if b is not None]


def make_blocks(
    linelist: Path,
    out: Path,
    cfg: RealdataSierraLeone,
    block_limit: int = rt.BLOCK_LIMIT,
    workers: int = 4,
) -> int:
    """Cut the Sierra Leone blocks and pickle them, in date order."""
    # Checked again here for a line list placed by hand, not fetched.
    check_sha256(linelist.read_bytes(), cfg.sha256)
    lines = read_linelist(linelist)
    as_of, truth_until = window(lines, cfg.truth_delay)
    dates = cuts(lines, truth_until)
    blocks = realdata_blocks(
        lines,
        cfg.truth_delay,
        cfg.validation_weeks,
        dates,
        block_limit,
        workers=workers,
    )
    with out.open("wb") as f:
        pickle.dump(blocks, f)
    held = sum(b["role"] == "validation" for b in blocks)
    print(
        f"{len(blocks)} Sierra Leone blocks ({held} validation) of "
        f"{len(dates)} nowcast dates {dates[0][0]} to {dates[-1][0]}, "
        f"tests to {as_of}, truth to {truth_until}: {out}",
        flush=True,
    )
    return len(blocks)


def main() -> None:  # pragma: no cover - command line
    """Fetch the line list, or cut its blocks."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fetch = sub.add_parser("fetch", help="Download the line list.")
    fetch.add_argument("dest", type=Path)
    blocks = sub.add_parser("blocks", help="Cut the training blocks.")
    blocks.add_argument("linelist", type=Path)
    blocks.add_argument("out", type=Path)
    # Most series in a block (the run's `finetune.block_limit`).
    blocks.add_argument("--block-limit", type=int, default=rt.BLOCK_LIMIT)
    blocks.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = realdata_sierra_leone()
    if args.command == "fetch":
        fetch_linelist(cfg, args.dest)
        return
    make_blocks(args.linelist, args.out, cfg, args.block_limit, args.workers)


if __name__ == "__main__":
    main()
