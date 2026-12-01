# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Sierra Leone Ebola real-data training blocks, for the real-only checkpoint.

The line list of Fang et al. (2016, PNAS, doi:10.1073/pnas.1518587113):
8,358 confirmed Ebola virus disease cases in Sierra Leone from May 2014 to
September 2015, each with its symptom onset date, the date its sample was
tested, its district and chiefdom, and its age and sex. The copy read is
the one the primarycensored paper uses, at the commit and checksum of the
table `[realdata_sierra_leone]` of
packages/nowcastfoundation/config/finetune.toml.

The sample test date is the report date: a case is in day $r$'s release
once its sample was tested by $r$. Every day's release is rebuilt from
the one line list (`releases`), with the reporting triangle by onset and
test date (`triangle`). Each nowcast date, every `cut_every` days, gives
three tasks with Sierra Leone as the country (`cut_tasks`): its districts
with their chiefdoms as zones, as the BDBV country, provinces and health
zones; its age groups; and its sexes. An unknown age or sex is a stratum
of its own, so each grouping sums to the country. The tasks are laid out
as the fine-tuned model forecasts them (`finetune.realtasks.task_blocks`)
at lags 0 to `max_delay` days. Each day's target is its count as reported
`truth_delay` days later, to the last onset day with that truth in the
data. Every block trains: none validates.

    python -m bdbvhub.sierra_leone_blocks fetch DEST
    python -m bdbvhub.sierra_leone_blocks blocks LINELIST OUT

The workflow's rules sierra_leone_linelist and
realdata_blocks_sierra_leone run them.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nowcastfoundation.finetune import AHEAD_WEEKS
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realtasks as rt
from nowcastutils.base import NATIONAL, ForecastTask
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
"""The age groups' lower bounds in years: `CD-A0` is 0 to 14 and `CD-A4`
60 and over; `CD-A5` is an unknown age."""

SEXES = ("F", "M")
"""The sexes, `CD-S0` and `CD-S1`; `CD-S2` is an unknown sex."""

GROUPINGS = ("places", "ages", "sexes")
"""Each nowcast date's tasks: the districts with their chiefdoms, the age
groups and the sexes."""

_DAILY = ["vintage", "location", "onset_date", "observed", "imputed", "cutoff"]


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
        $T$, the days after an onset day its truth count is read.
    max_delay : int
        $D$, the blocks' longest lag in days.
    cut_every : int
        Days between nowcast dates.
    """

    repo: str
    commit: str
    path: str
    sha256: str
    truth_delay: int
    max_delay: int
    cut_every: int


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
        max_delay=int(raw["max_delay"]),
        cut_every=int(raw["cut_every"]),
    )


def check_sha256(data: bytes, expected: str) -> None:
    """Raise if `data`'s SHA-256 is not `expected`."""
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f"the line list's sha256 is {got}, not {expected}")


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
    data = base64.b64decode(json.loads(download(url, token))["content"])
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
    """Return a district's code: `CD-` and its name's letters and digits."""
    return f"{NATIONAL}-{re.sub(r'[^0-9A-Za-z]', '', name)}"


def strata(lines: pd.DataFrame, by: str) -> pd.Series:
    """Return each case's leaf place in grouping `by` (`GROUPINGS`).

    A chiefdom for `places` (`CD-<district>-<NN>`, numbered from 01 in
    name order within its district), `CD-A<i>` for `ages` and `CD-S<i>`
    for `sexes`.
    """
    if by == "places":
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
    if by == "ages":
        band = np.searchsorted(AGE_BANDS, lines["age"], side="right") - 1
        band = np.where(lines["age"].isna(), len(AGE_BANDS), band)
        return pd.Series([f"{NATIONAL}-A{b}" for b in band], index=lines.index)
    if by == "sexes":
        index = {s: i for i, s in enumerate(SEXES)}
        return pd.Series(
            [f"{NATIONAL}-S{index.get(s, len(SEXES))}" for s in lines["sex"]],
            index=lines.index,
        )
    raise ValueError(f"no grouping {by!r}; one of {GROUPINGS}")


def triangle(lines: pd.DataFrame, by: str) -> pd.DataFrame:
    """Return the reporting triangle of grouping `by`, with the country.

    Cases by place, onset day and test day: the country, and for
    `places` each district and chiefdom, else each stratum.

    Returns
    -------
    pandas.DataFrame
        `location`, `reference_date` (onset), `report_date` (test) and
        `count`.
    """
    leaf = strata(lines, by)
    levels = [pd.Series(NATIONAL, index=lines.index), leaf]
    if by == "places":
        levels.insert(1, lines["district"].map(_code))
    parts = [
        pd.DataFrame(
            {
                "location": loc,
                "reference_date": lines["onset_date"],
                "report_date": lines["report_date"],
            }
        )
        for loc in levels
    ]
    keys = ["location", "reference_date", "report_date"]
    out = pd.concat(parts).groupby(keys).size().rename("count")
    return out.reset_index().astype({"count": "int64"})


def releases(tri: pd.DataFrame, last: str) -> pd.DataFrame:
    """Return every day's release rebuilt from the triangle, to `last`.

    Each day from the first test day to `last` is a release, holding each
    place's cases by onset day tested by then, as the daily releases of
    a hub task (`ForecastTask.daily_history`). The cut-off is the release
    day.
    """
    keys = ["location", "reference_date"]
    rows = tri.loc[tri["report_date"] <= last]
    rows = rows.sort_values([*keys, "report_date"]).reset_index(drop=True)
    observed = rows.groupby(keys)["count"].cumsum()
    start = pd.to_datetime(rows["report_date"])
    after = pd.to_datetime(rows.groupby(keys)["report_date"].shift(-1))
    end = after.fillna(pd.Timestamp(last) + pd.Timedelta(days=1))
    days = (end - start).dt.days.to_numpy()
    at = np.repeat(np.arange(len(rows)), days)
    step = np.arange(len(at)) - np.repeat(np.cumsum(days) - days, days)
    vintage = (
        (start.to_numpy()[at] + step.astype("timedelta64[D]"))
        .astype("datetime64[D]")
        .astype(str)
    )
    return pd.DataFrame(
        {
            "vintage": vintage,
            "location": rows["location"].to_numpy()[at],
            "onset_date": rows["reference_date"].to_numpy()[at],
            "observed": observed.to_numpy()[at],
            "imputed": 0,
            "cutoff": vintage,
        }
    )[_DAILY]


def _task(history: pd.DataFrame, cut: str, max_delay: int) -> ForecastTask:
    """Return a grouping's task at nowcast date `cut`.

    Its daily releases to `cut` (`releases`), forecast to `AHEAD_WEEKS`
    weeks after it. Its places with a parent in it are its zones, as the
    chiefdoms of the districts; the rest are its locations. The blocks
    read the daily releases only, so the weekly target is empty.
    """
    own = history.loc[history["vintage"] <= cut]
    places = sorted(set(own["location"]) - {NATIONAL})
    zones = tuple(p for p in places if p.count("-") >= 2)
    locations = tuple(p for p in places if p not in zones)
    day = dt.date.fromisoformat(cut)
    days = tuple(
        (day + dt.timedelta(days=h)).isoformat()
        for h in range(1, 7 * AHEAD_WEEKS + 1)
    )
    top = own["location"].isin({NATIONAL, *locations})
    return ForecastTask(
        vintage=cut,
        reference_date=day,
        kind="real",
        cutoff=cut,
        target=pd.DataFrame(),
        delays=None,
        locations=locations,
        target_end_dates=days,
        n_samples=1,
        daily_history=own.loc[top].reset_index(drop=True),
        zone_daily_history=(
            own.loc[~top].reset_index(drop=True) if zones else None
        ),
        zone_codes=zones,
        max_delay=max_delay,
    )


def cut_tasks(
    lines: pd.DataFrame, cut: str, max_delay: int
) -> list[ForecastTask]:
    """Return the tasks of nowcast date `cut`, one per grouping."""
    return [
        _task(releases(triangle(lines, by), cut), cut, max_delay)
        for by in GROUPINGS
    ]


def window(lines: pd.DataFrame, truth_delay: int) -> tuple[str, str]:
    """Return the last test day and the last onset day with truth.

    The line list's last test day, and the day `truth_delay` days before
    it: the last onset day whose count is known `truth_delay` days on.
    """
    as_of = str(lines["report_date"].max())
    truth = dt.date.fromisoformat(as_of) - dt.timedelta(days=truth_delay)
    return as_of, truth.isoformat()


def cut_dates(lines: pd.DataFrame, truth_until: str, every: int) -> list[str]:
    """Return the nowcast dates, every `every` days from the first test.

    To the last whose `AHEAD_WEEKS` weeks ahead end by `truth_until`.
    """
    first = dt.date.fromisoformat(str(lines["report_date"].min()))
    last = dt.date.fromisoformat(truth_until) - dt.timedelta(weeks=AHEAD_WEEKS)
    out = []
    while first <= last:
        out.append(first.isoformat())
        first += dt.timedelta(days=every)
    return out


def realdata_blocks(
    lines: pd.DataFrame,
    truth_delay: int,
    max_delay: int,
    cuts: list[str],
    block_limit: int = rt.BLOCK_LIMIT,
    seed: int = 1,
) -> list[dict[str, Any]]:
    """Return the blocks of every nowcast date in `cuts`, in date order.

    Each date's tasks (`cut_tasks`) laid out as the fine-tuned model
    forecasts them, at lags 0 to `max_delay` days, each day's target its
    count as reported `truth_delay` days later in the line list's
    releases, to the last onset day with that truth (`window`).
    """
    as_of, truth_until = window(lines, truth_delay)
    model = rt.real_model(block_limit)
    rng = np.random.default_rng(seed)
    histories = {by: releases(triangle(lines, by), as_of) for by in GROUPINGS}
    truths = {
        by: rt.truth_of(
            model,
            _task(histories[by], as_of, max_delay),
            truth_until,
            truth_delay,
        )
        for by in GROUPINGS
    }
    out = []
    for cut in cuts:
        for by in GROUPINGS:
            out += rt.task_blocks(
                model,
                _task(histories[by], cut, max_delay),
                truths[by],
                rng,
                max_delay,
                data="sierra_leone",
                mix="sierra_leone",
                cut=cut,
            )
    return out


def make_blocks(
    linelist: Path,
    out: Path,
    cfg: RealdataSierraLeone,
    block_limit: int = rt.BLOCK_LIMIT,
) -> int:
    """Cut the Sierra Leone blocks and pickle them, in date order."""
    check_sha256(linelist.read_bytes(), cfg.sha256)
    lines = read_linelist(linelist)
    as_of, truth_until = window(lines, cfg.truth_delay)
    cuts = cut_dates(lines, truth_until, cfg.cut_every)
    blocks = realdata_blocks(
        lines, cfg.truth_delay, cfg.max_delay, cuts, block_limit
    )
    with out.open("wb") as f:
        pickle.dump(blocks, f)
    print(
        f"{len(blocks)} Sierra Leone blocks of {len(cuts)} nowcast dates "
        f"{cuts[0]} to {cuts[-1]}, tests to {as_of}, truth to "
        f"{truth_until}: {out}",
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
    args = parser.parse_args()
    cfg = realdata_sierra_leone()
    if args.command == "fetch":
        fetch_linelist(cfg, args.dest)
        return
    make_blocks(args.linelist, args.out, cfg, args.block_limit)


if __name__ == "__main__":
    main()
