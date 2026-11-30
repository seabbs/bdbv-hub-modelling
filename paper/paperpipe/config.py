"""Run settings of the workflow, and the guard that keeps held-out data out.

The workflow config (`workflow/config.yaml`) names the held-out sets in its
`heldout` block: the German nowcast dates from `germany_from` on, the
Ebola rounds from `ebola_from` on (the fine-tuned model's first hub
submission, unset until then), and the synthetic outbreaks of
`synthetic_seeds`. `run_settings` turns the config into the settings of
one run. A `development` run gets the development seeds, only the
German dates before `germany_from` and the Ebola rounds before
`ebola_from` (every round while it is unset).
A `paper` run gets the held-out seeds and every date, split at
`germany_from` and `ebola_from`; `check_ebola_start` refuses its Ebola
study while `ebola_from` is unset.
`check_no_heldout` fails if a development forecast table holds held-out
rows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pandas as pd

__all__ = [
    "MODES",
    "RunSettings",
    "check_ebola_start",
    "check_no_heldout",
    "check_no_heldout_releases",
    "checkpoint_note",
    "keep_finetuned",
    "last_release",
    "run_settings",
    "run_studies",
    "seed_of",
    "synthetic_location",
]

MODES: Final = ("development", "paper")
"""Run modes: `development` leaves out the held-out sets, `paper` uses them."""

_SEED: Final = re.compile(r"^s?(\d+)-")


@dataclass(frozen=True)
class RunSettings:
    """Data one run may use.

    Attributes
    ----------
    mode : str
        One of `MODES`.
    synthetic_seeds : tuple of int
        Seeds of the synthetic outbreaks to evaluate.
    germany_before : pandas.Timestamp or None
        German nowcast dates and target dates are kept before this date.
        None keeps every date.
    germany_split : pandas.Timestamp or None
        First held-out German nowcast date, to split scores by half.
        None when the run has only the development half.
    heldout_seeds : tuple of int
        Seeds a development run must not use.
    heldout_from : pandas.Timestamp
        First held-out German nowcast date.
    ebola_before : pandas.Timestamp or None
        Ebola rounds and release-backtest origins are kept before this
        date. None keeps every round.
    ebola_split : pandas.Timestamp or None
        First Ebola test round, to split scores into the retrospective
        development rounds before it and the prospective rounds from it.
        None when the run has only the development part, or the start is
        unset.
    ebola_from : pandas.Timestamp or None
        First Ebola test round, the fine-tuned model's first hub
        submission. None until it is set.
    """

    mode: str
    synthetic_seeds: tuple[int, ...]
    germany_before: pd.Timestamp | None
    germany_split: pd.Timestamp | None
    heldout_seeds: tuple[int, ...]
    heldout_from: pd.Timestamp
    ebola_before: pd.Timestamp | None
    ebola_split: pd.Timestamp | None
    ebola_from: pd.Timestamp | None


def _entry(block: Mapping[str, Any], name: str, key: str) -> Any:
    if key not in block:
        raise ValueError(f"The config's `{name}` block needs `{key}`.")
    return block[key]


def run_settings(config: Mapping[str, Any], mode: str) -> RunSettings:
    """Return the settings of a run in `mode`.

    Parameters
    ----------
    config : mapping
        The workflow config, with `development` and `heldout` blocks.
    mode : str
        One of `MODES`.

    Returns
    -------
    RunSettings
        The data the run may use.

    Raises
    ------
    ValueError
        If the mode is unknown, an entry is missing, a seed list is empty,
        or a development seed is also held out.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; use one of {MODES}.")
    held = config.get("heldout", {})
    dev = config.get("development", {})
    held_seeds = tuple(
        int(s) for s in _entry(held, "heldout", "synthetic_seeds")
    )
    held_from = pd.Timestamp(_entry(held, "heldout", "germany_from"))
    start = _entry(held, "heldout", "ebola_from")
    ebola_from = None if start is None else pd.Timestamp(start)
    dev_seeds = tuple(
        int(s) for s in _entry(dev, "development", "synthetic_seeds")
    )
    if not dev_seeds or not held_seeds:
        raise ValueError("Each run needs at least one synthetic seed.")
    shared = sorted(set(dev_seeds) & set(held_seeds))
    if shared:
        seeds = ", ".join(str(s) for s in shared)
        raise ValueError(f"Seeds both development and held out: {seeds}.")
    if mode == "development":
        return RunSettings(
            mode,
            dev_seeds,
            held_from,
            None,
            held_seeds,
            held_from,
            ebola_from,
            None,
            ebola_from,
        )
    return RunSettings(
        mode,
        held_seeds,
        None,
        held_from,
        held_seeds,
        held_from,
        None,
        ebola_from,
        ebola_from,
    )


def run_studies(studies: Sequence[str], mode: str) -> tuple[str, ...]:
    """Return the studies a run in `mode` has, in the given order.

    Every run has every study: each has a development part.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; use one of {MODES}.")
    return tuple(studies)


def check_ebola_start(settings: RunSettings) -> None:
    """Raise if a paper run's Ebola study has no test start.

    The Ebola test part starts with the fine-tuned model's first hub
    submission, `heldout.ebola_from`, which is unset until then.
    """
    if settings.mode == "paper" and settings.ebola_from is None:
        raise ValueError(
            "The paper run needs `heldout.ebola_from`, the fine-tuned "
            "model's first Ebola hub submission, to score the Ebola test "
            "part; it is unset."
        )


def synthetic_location(seed: int, name: str) -> str:
    """Return a synthetic location code that carries its simulation seed."""
    return f"s{seed}-{name}"


def seed_of(location: str) -> int | None:
    """Return the seed of a synthetic location code, or None.

    Dummy codes are `s<seed>-<name>`, and the synthetic runner's
    `<seed>-<simulation>-<draw>_<stratum>`.
    """
    m = _SEED.match(location)
    return int(m.group(1)) if m else None


def last_release(split: pd.Timestamp, delay_days: int) -> pd.Timestamp:
    """Return the last release a development run reads.

    The truth of the last development target date, the day before `split`,
    is its count as reported `delay_days` later.
    """
    return (
        pd.Timestamp(split)
        - pd.Timedelta(days=1)
        + pd.Timedelta(days=delay_days)
    )


def check_no_heldout_releases(
    observations: pd.DataFrame, settings: RunSettings, delay_days: int
) -> None:
    """Fail if a development run's German data go past `last_release`.

    Parameters
    ----------
    observations : pandas.DataFrame
        Observations with `study`, `target_date` and `as_of_date`.
    settings : RunSettings
        The run's settings. Paper runs pass unchecked.
    delay_days : int
        D for Germany.

    Raises
    ------
    ValueError
        If a German target date is held out or a release is later than
        the development truth needs.
    """
    if settings.mode != "development":
        return
    germany = observations.loc[observations["study"] == "germany"]
    last = last_release(settings.heldout_from, delay_days)
    late = (pd.to_datetime(germany["as_of_date"]) > last) | (
        pd.to_datetime(germany["target_date"]) >= settings.heldout_from
    )
    if late.any():
        raise ValueError(
            f"{int(late.sum())} German observations are held out: target "
            f"dates from {settings.heldout_from:%Y-%m-%d} or releases after "
            f"{last:%Y-%m-%d}."
        )


def check_no_heldout(forecasts: pd.DataFrame, settings: RunSettings) -> None:
    """Fail if a development run's forecasts hold held-out rows.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Forecasts with `study`, `location` and `origin_date`.
    settings : RunSettings
        The run's settings. Paper runs pass unchecked.

    Raises
    ------
    ValueError
        If a German or Ebola origin is on or after its held-out date, or
        a synthetic location comes from a held-out seed.
    """
    if settings.mode != "development":
        return
    germany = forecasts.loc[forecasts["study"] == "germany"]
    late = germany.loc[
        pd.to_datetime(germany["origin_date"]) >= settings.heldout_from
    ]
    if not late.empty:
        raise ValueError(
            f"{len(late)} German rows are from held-out dates "
            f"(from {settings.heldout_from:%Y-%m-%d})."
        )
    if settings.ebola_from is not None:
        ebola = forecasts.loc[forecasts["study"] == "ebola"]
        late = ebola.loc[
            pd.to_datetime(ebola["origin_date"]) >= settings.ebola_from
        ]
        if not late.empty:
            raise ValueError(
                f"{len(late)} Ebola rows are from held-out rounds "
                f"(from {settings.ebola_from:%Y-%m-%d})."
            )
    synthetic = forecasts.loc[forecasts["study"] == "synthetic"]
    seeds = synthetic["location"].map(seed_of)
    bad = sorted(set(seeds.dropna().astype(int)) & set(settings.heldout_seeds))
    if bad:
        raise ValueError(f"Synthetic rows from held-out seeds: {bad}.")


_FINETUNED = re.compile(
    r"^foundation(?:_complete|_baselinenowcast)?(?:_n\d+)?$"
)
"""The models fine-tuned on simulations (`nowcasteval.labels.FINETUNED`),
also at a checkpoint size (`_n<outbreaks>`)."""


def checkpoint_note(config: Mapping[str, Any]) -> str:
    """Return a figure note naming the fine-tuned model's checkpoint.

    From `finetuned_record`, a checkpoint's release record
    (`<run>/train/n<outbreaks>/published.json`) or its folder, with its
    held-out loss where the folder has a `held-out.json`. Empty while the
    fine-tuned models are pending.
    """
    record = config.get("finetuned_record")
    if not record:
        return ""
    folder = Path(record)
    if folder.suffix == ".json":
        folder = folder.parent
    run = folder.parent.parent.name
    note = f"Fine-tuned model: checkpoint {folder.name} of run {run}"
    held = folder / "held-out.json"
    if held.exists():
        loss = json.loads(held.read_text())["held_out_loss"]
        note += f" (held-out loss {loss:.3f})"
    return note + "."


def check_finetuned(config: Mapping[str, Any], mode: str) -> None:
    """Raise if a paper run would leave the fine-tuned models out.

    With a final run but no reported checkpoint yet (no
    `finetuned_record`, as before the workflow's `select_checkpoint`), a
    development run loads the run's newest saved checkpoint
    (`paperpipe.flow`); a paper run fails, as it does with that or a
    development pin (`finetuned_pin`).
    """
    if mode == "paper" and config.get("finetuned_pin"):
        raise ValueError(
            "A paper run never loads a development pin (`finetuned_pin`)."
        )
    record = config.get("finetuned_record")
    # A development build's newest saved checkpoint is not the selection.
    unselected = record and Path(record).name != "published.json"
    waiting = config.get("final_run") and (not record or unselected)
    if mode == "paper" and waiting:
        raise ValueError(
            f"The paper run needs {config['final_run']}'s reported "
            "checkpoint; run the workflow's select_checkpoint rule."
        )


def keep_finetuned(
    forecasts: pd.DataFrame, config: Mapping[str, Any]
) -> pd.DataFrame:
    """Leave out the fine-tuned models until their checkpoint is chosen.

    The paper's fine-tuned models load the final run's reported
    checkpoint, whose release record is `finetuned_record` in the
    config. With no final run, or before its selection, their rows are
    pending.
    """
    if config.get("finetuned_record"):
        return forecasts
    fine = forecasts["model"].astype(str).str.contains(_FINETUNED)
    return forecasts.loc[~fine].reset_index(drop=True)
