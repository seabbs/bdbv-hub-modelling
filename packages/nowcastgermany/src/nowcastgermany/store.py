# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Our German forecasts, from the fine-tuning workflow's units.

The workflow's German units (`score_germany`, `score_run_germany`,
`nowcastgermany.checkpoint`) already nowcast every development date: the
reference unit (randomwalknowcast and zero-shot Chronos-2) and each
checkpoint's unit (the fine-tuned models). `nowcastgermany units` stacks
the reference and the paper's reported checkpoint's unit as the German
development table (`units_forecasts`), which the paper's
`germany_development` rule scores. `release_paper_germany` publishes it
in the `paper-germany-<hash>` release (`UNITS`, with its note `NOTE`),
and Site results loads the one the paper reads (`nowcastgermany
stored-load`, `load_units`), so the site and the paper show the same
forecasts and neither runs a backtest of the development half.

Only development dates, nowcast dates before the split date, at the
hub's nowcast horizons are ever stacked or loaded (`development_rows`).

A checkpoint staged locally (`checkpoint-<spec>`) is never released
under that name: `holding_release` finds the release that holds it, the
main fine-tuning run's `checkpoint-<run>`, read over plain HTTPS
(`release_file`).
"""

from __future__ import annotations

import json
import urllib.error
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd

__all__ = [
    "NOTE",
    "UNITS",
    "UNITS_NOTE",
    "checkpoint_of",
    "development_rows",
    "holding_release",
    "load_units",
    "read_unit",
    "release_file",
    "units_forecasts",
]

UNITS: Final = "germany-units.csv.gz"
"""Our development forecasts' file in the `paper-germany` release."""

NOTE: Final = "units.json"
"""The note naming the checkpoint (and, on the site, the release) shown."""

UNITS_NOTE: Final = "germany-units.json"
"""`NOTE` of the units, as the `paper-germany` release holds it."""

_DTYPE: Final = {"origin": str, "truth_vintage": str, "target_end_date": str}


def read_unit(
    root: Path | str, targets: Sequence[str] = ("7day",)
) -> pd.DataFrame:
    """Stack a German unit's date files as the page scores them.

    The 7-day sums at the hub's nowcast horizons (0 days back or
    earlier), without the `target` column. With further `targets`, such
    as the paper's daily counts (`evaluation.TARGETS`), their rows too,
    with the `target` column.

    Parameters
    ----------
    root : pathlib.Path or str
        The unit's folder, with `<date>.csv.gz` (`<SCORE_CACHE>/
        germany-days/reference` or `<run>/scores/germany-days/n<N>`).
    targets : sequence of str
        The views kept.

    Returns
    -------
    pandas.DataFrame
        The rows.

    Raises
    ------
    ValueError
        If the unit has no files.
    """
    root = Path(root)
    files = sorted(root.glob("20*.csv.gz"))
    if not files:
        raise ValueError(f"No German unit files in {root}.")
    rows = pd.concat(
        [pd.read_csv(f, dtype=_DTYPE) for f in files], ignore_index=True
    )
    if "target" in rows:
        rows = rows.loc[rows["target"].isin(set(targets))]
        if tuple(targets) == ("7day",):
            rows = rows.drop(columns="target")
    return rows.loc[rows["horizon"] <= 0].reset_index(drop=True)


def development_rows(
    forecasts: pd.DataFrame, split_date: str, models: Sequence[str]
) -> pd.DataFrame:
    """Return the models' forecasts, refusing any held-out date.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `germany_forecasts` output with truth (`with_truth`).
    split_date : str
        The first held-out nowcast date (`GermanyConfig.split_date`).
    models : sequence of str
        The models kept (the German config's `models`).

    Returns
    -------
    pandas.DataFrame
        The models' rows, sorted.

    Raises
    ------
    ValueError
        If a kept row has a nowcast date or a target end date on or after
        the split date, or there are none.
    """
    rows = forecasts.loc[forecasts["model"].isin(models)].copy()
    for col in ("origin", "target_end_date", "truth_vintage"):
        rows[col] = rows[col].astype(str)
    late = (rows["origin"] >= split_date) | (
        rows["target_end_date"] >= split_date
    )
    if late.any():
        first = rows.loc[late, "origin"].min()
        raise ValueError(
            f"{int(late.sum())} rows are held-out (on or after "
            f"{split_date}, from {first}); only development dates may be "
            "stored or shown."
        )
    if rows.empty:
        raise ValueError(f"No forecasts of {', '.join(models)}.")
    keys = [
        "model",
        *(["target"] if "target" in rows else []),
        "origin",
        "location",
        "target_end_date",
        "horizon",
        "quantile",
    ]
    return rows.sort_values(keys, kind="stable").reset_index(drop=True)


def units_forecasts(
    units: Iterable[Path | str],
    split_date: str,
    models: Sequence[str],
    targets: Sequence[str] = ("7day",),
) -> pd.DataFrame:
    """Stack the units' development forecasts of the config's models.

    Parameters
    ----------
    units : iterable of pathlib.Path or str
        The units' folders (`read_unit`).
    split_date : str
        The first held-out nowcast date.
    models : sequence of str
        The models kept.
    targets : sequence of str
        The views kept (`read_unit`).

    Returns
    -------
    pandas.DataFrame
        `nowcastgermany backtest`'s forecast columns.
    """
    rows = pd.concat([read_unit(u, targets) for u in units], ignore_index=True)
    return development_rows(rows, split_date, models)


def release_file(tag: str, name: str) -> Any:
    """Return JSON asset `name` of release `tag`, None if it has none.

    Over plain HTTPS: the repository is public, so neither gh nor a login
    is needed. None too when the output source is local only
    (`nowcastutils.endpoints`), which reads no release.

    Raises
    ------
    urllib.error.URLError
        If GitHub cannot be reached.
    """
    from nowcastfoundation.forecaster import FINETUNED_URL
    from nowcastutils import endpoints, web

    if endpoints.source() == "local":
        return None
    try:
        return web.fetch_json(f"{FINETUNED_URL}/{tag}/{name}")
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return None
        raise


def holding_release(
    name: str, read: Callable[[str, str], Any] | None = None
) -> str | None:
    """Return the release that holds checkpoint `name`, if one does.

    `name` itself when it names a release, a run's `checkpoint-<run>` or
    a hub round's `foundation-hub-submission-<date>`; for a spec
    (`slots-<hash>` or a settings hash), the main run's release
    (`nowcastfoundation.forecaster.latest_release`) when its settings
    give that spec; else None, as for a checkpoint only staged locally.

    Parameters
    ----------
    name : str
        A release or a checkpoint's spec.
    read : callable, optional
        Reads a release's JSON asset, `(tag, name) -> object or None`
        (`release_file`).
    """
    from nowcastfoundation.forecaster import (
        HUB_RELEASE_PREFIX,
        RUN_RELEASE_PREFIX,
        checkpoint_spec,
        latest_release,
    )

    if name.startswith((HUB_RELEASE_PREFIX, RUN_RELEASE_PREFIX)):
        return name
    main = latest_release()
    settings = (read or release_file)(main, "settings.json")
    if settings is not None and checkpoint_spec(settings) == name:
        return main
    return None


def checkpoint_of(record: Path | str | None) -> str | None:
    """Return the release that holds a checkpoint, from its record.

    Parameters
    ----------
    record : pathlib.Path or str or None
        The checkpoint's `published.json` (rule publish_checkpoint), whose
        `tag` is its staged copy, `checkpoint-<spec>`, or the
        `settings.json` of one not released, as a development build's
        newest saved checkpoint.

    Returns
    -------
    str or None
        The release that holds it (`holding_release`), or None with no
        record, no tag or no release that holds it.
    """
    from nowcastfoundation.forecaster import SLOTS_PREFIX, staged_name

    if not record:
        return None
    found = json.loads(Path(record).read_text())
    tag = found.get("tag")
    if not tag:
        return None
    key = str(found.get("hash", ""))
    for spec in (key, SLOTS_PREFIX + key) if key else ():
        if tag == staged_name(spec):
            return holding_release(spec)
    return holding_release(str(tag))


def load_units(
    store: Path | str, split_date: str, models: Sequence[str]
) -> pd.DataFrame:
    """Read the published development forecasts, refusing any held-out date.

    Parameters
    ----------
    store : pathlib.Path or str
        The unpacked `paper-germany` release (`paperpipe.stored fetch`).
    split_date : str
        The first held-out nowcast date.
    models : sequence of str
        The models kept.

    Returns
    -------
    pandas.DataFrame
        `nowcastgermany backtest`'s forecast columns.
    """
    frame = pd.read_csv(Path(store) / UNITS, dtype=_DTYPE)
    return development_rows(frame, split_date, models)
