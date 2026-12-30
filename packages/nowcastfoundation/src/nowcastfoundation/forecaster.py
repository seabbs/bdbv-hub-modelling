# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""The Chronos-3 foundation model on the hub target's releases.

See the Foundation models methods page for the model.
One registered model per method the paper compares, each reading its
cadence from the task (`FROM_DATA`: the daily releases when there are any,
so one pass gives the daily counts and the 7-day hub target):
`foundation` (fine-tuned on simulated outbreaks, ragged layout, the hub's
model; `finetuned_checkpoint`), `foundation_zeroshot` (pretrained
weights), `foundation_zeroshot_complete` (complete layout), and
`foundation_baselinenowcast` and `foundation_zeroshot_baselinenowcast`
(complete layout on the median of
baselinenowcast's nowcast draws, with `randomwalknowcast`'s 7-day nowcast to
the cut-off).
For the SI,
`foundation_real` is the ragged model with the checkpoint fine-tuned on real
data alone (the German development half and the public BDBV data to date,
`scripts/finetune_realdata.py`), pinned in
`packages/nowcastfoundation/config/finetune.toml` and
released as `checkpoint-realdata`, which the latest lookup never takes.
`hub_triangle` lays out the hub target by place, time and release lag,
`FoundationModel` gives it to Chronos-3 as one group of series, its
aggregation head giving the 7-day totals past the context, and
`chronos_sampler` draws trajectories from the model's quantiles.
Chronos-3 is an optional dependency group (`uv sync --group chronos`).
Without it, or without the fine-tuned checkpoint's release, a fit raises
and the fit store stores it as failed.
"""

from __future__ import annotations

import calendar
import contextlib
import datetime as dt
import hashlib
import http.client
import json
import logging
import math
import os
import shutil
import tempfile
import time
import tomllib
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import cache, partial
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar, Final

import numpy as np
import pandas as pd

from nowcastbaselines.baselinenowcast.nowcast import start_weeks
from nowcastbaselines.randomwalk import HUB_WEEKDAY, RandomWalk
from nowcastfoundation.backends import Series, served
from nowcastfoundation.backends import chronos2 as backend2
from nowcastfoundation.backends import chronos3 as backend3
from nowcastfoundation.backends.runtime import (
    CHRONOS_KEYS,
    OUTPUT_PATCH,
    _predict,
)
from nowcastutils import endpoints
from nowcastutils.base import (
    NATIONAL,
    SAMPLE_COLUMNS,
    ForecastTask,
    ModelUnavailableError,
    register_model,
)
from nowcastutils.dates import as_date, epiweek_end
from nowcastutils.hierarchy import is_zone, parent, province_of
from nowcastutils.trajectories import (
    couple,
    coupling_releases,
    fit_coupling,
    pit_scores,
)

__all__ = [
    "ADAPTER_FILES",
    "BASELINENOWCAST_CACHE_ENV",
    "FINETUNED_CACHE",
    "FINETUNED_CONFIG",
    "FINETUNED_ENV",
    "FINETUNED_URL",
    "HUB_RELEASE_PREFIX",
    "LAG_GUARD",
    "LAG_QUANTILE",
    "LAYOUTS",
    "LOW_MEMORY",
    "MAX_LAG",
    "QUANTILE_CACHE_ENV",
    "REALDATA_ENV",
    "RUN_RELEASE_PREFIX",
    "SIZE_RUN_SUFFIX",
    "SLOTS_PREFIX",
    "SOURCES",
    "STAGED_PREFIX",
    "SUMS_FILE",
    "Checkpoint",
    "FoundationModel",
    "HubTriangle",
    "KeptQuantiles",
    "Known",
    "LagPattern",
    "Sampler",
    "cached_nowcast",
    "cached_quantiles",
    "checkpoint_block_limit",
    "checkpoint_spec",
    "chronos_sampler",
    "clear_nowcasts",
    "clear_quantiles",
    "finetuned_adapter",
    "finetuned_checkpoint",
    "finetuned_label",
    "fit_copula",
    "group_key",
    "hub_release_tag",
    "hub_triangle",
    "lag_count",
    "latest_release",
    "latest_spec",
    "layout_block",
    "local_checkpoint",
    "low_memory_pattern",
    "main_run",
    "native_sampler",
    "nowcast_key",
    "prefetch",
    "realdata_available",
    "realdata_checkpoint",
    "realdata_pinned",
    "realdata_spec",
    "recorded_checkpoint",
    "register_realdata_models",
    "resolve_checkpoint",
    "round_checkpoint",
    "staged_name",
    "step_days",
    "stop_lags",
]

SOURCES: Final = ("weekly", "daily", "3day")
"""The hub target's releases by onset week (`target.csv`) or onset day
(`daily.csv`), or the daily releases in 3-day steps, as the training
blocks bin them (`finetune.BINNED`, `finetune.aggregate_triangle`)."""

log = logging.getLogger(__name__)

FROM_DATA: Final = "data"
"""The source of a model that reads its cadence from each task
(`FoundationModel.for_task`): the daily releases when the task has them,
else the weekly ones. Every registered model reads it so."""

LAYOUTS: Final = ("complete", "ragged")
"""The ways the releases are given to Chronos-3."""

MAX_LAG: Final = {"weekly": 4, "daily": 28}
"""A fixed release lag $D$ in the source's steps, 4 weeks or 28 days: the
cap the SI compares the estimated lag count (`lag_count`) with, and the
triangle's default width."""

LAG_QUANTILE: Final = 0.98
"""`lag_count`'s share of a step's latest count at which it settles, and
its percentile of the settling lags."""

LAG_GUARD: Final = 1.5
"""`lag_count` reads a step once the releases have seen it for at least
this many times $D$ lags (right truncation)."""

ROOT: Final = Path(__file__).resolve().parents[4]
"""The repository root: this module is
`packages/nowcastfoundation/src/nowcastfoundation/` under it in the
workspace's editable install. The configs below are found from it, so a
run from any folder (the paper's, say) reads the same ones."""

FINETUNED_CONFIG: Final = (
    ROOT / "packages/nowcastfoundation/config/finetune.toml"
)
"""Which fine-tuned checkpoint the fine-tuned models load: `hash`, `"latest"`
or a settings hash."""

COMPARED_CONFIG: Final = (
    ROOT / "packages/nowcastfoundation/config/compared.toml"
)
"""The fine-tuned models the paper compares with the main one, by the
release each loads (`compared_checkpoints`)."""

FINETUNED_URL: Final = (
    "https://github.com/seabbs/bdbv-hub-modelling/releases/download"
)
"""Where the fine-tuned checkpoints' releases are downloaded from."""

FINETUNED_ENV: Final = "BDBV_CHRONOS_FT"
"""Environment variable with the settings hash a run resolved once, which
then overrides `FINETUNED_CONFIG`, so its jobs never list the releases."""

REALDATA_ENV: Final = "BDBV_CHRONOS_REAL"
"""Environment variable with the real-data checkpoint a run resolved once,
a segment folder or a settings hash, which then overrides `realdata` in
`FINETUNED_CONFIG` (`realdata_checkpoint`), as `FINETUNED_ENV` does for
the simulation-trained checkpoint."""

SUMS_FILE: Final = "sha256sums.txt"
"""A checkpoint release's asset with the SHA-256 of its other assets."""

RETRY_SECONDS: Final = (2, 10, 30)
"""Waits before each retry of a GitHub request that failed in passing."""

ADAPTER_FILES: Final = ("adapter_config.json", "adapter_model.safetensors")
"""The LoRA adapter's files. A checkpoint's release holds them and its
`settings.json`."""

FINETUNED_CACHE: Final = "~/.cache/bdbv-hub-modelling"
"""Directory each downloaded checkpoint is kept in, under its release's
tag."""

SLOTS_PREFIX: Final = "slots-"
"""Prefix of the spec of a checkpoint with the series bias
(`nowcastfoundation.series_bias`), `slots-<hash>`."""

STAGED_PREFIX: Final = "checkpoint-"
"""Name prefix of a checkpoint staged under the local root,
`checkpoint-<spec>` (`staged_name`). A spec is a settings hash, never a
run's name, so a staged checkpoint never shares its name with a run's
release."""

RUN_RELEASE_PREFIX: Final = "checkpoint-"
"""Tag prefix of each fine-tuning run's one release, `checkpoint-<run>`,
which holds the run's final checkpoint and is replaced in place when the
run is released again (`finetune.stream.release_run`). `"latest"` is the
main run's (`latest_release`), and a spec may name one
(`resolve_checkpoint`)."""

SIZE_RUN_SUFFIX: Final = "-finetuned"
"""Suffix of the run of a size other than base, `<size>-finetuned`
(`main_run`), released as `checkpoint-<size>-finetuned`."""

HUB_RELEASE_PREFIX: Final = "foundation-hub-submission-"
"""Tag prefix of each hub round's release of the checkpoint its
foundation submission loads, `foundation-hub-submission-<reference
date>` (`hub_release_tag`, `nowcastfoundation.hub_release`)."""

FINETUNED_SOURCES: Final = ("huggingface", "github", "local")
"""Where the fine-tuned models' checkpoint is read from (`source` in
`FINETUNED_CONFIG`, `finetuned_checkpoint`): a Hugging Face Hub repository
at a pinned revision, a GitHub release, or a training segment's folder."""


def staged_name(spec: str) -> str:
    """Return the name a checkpoint is staged under the local root as.

    `checkpoint-<spec>`: `checkpoint-slots-<hash>` for a checkpoint with
    the series bias, else `checkpoint-<hash>`. It is never released under
    this name, so readers take it from the local root only
    (`resolve_checkpoint`).
    """
    return f"{STAGED_PREFIX}{spec}"


def main_run(path: Path | str = FINETUNED_CONFIG) -> str:
    """Return the main fine-tuning run, whose release `"latest"` loads.

    `run` in `path`, the workflow's run name (the paper's `live_run`),
    or, with a size set other than base (`backends.chronos3.size_setting`,
    as CI sets `tiny`), the run of that size, `<size>-finetuned`.

    Raises
    ------
    ValueError
        If `path` names no run.
    """
    size = backend3.size_setting()
    if size != backend3.SIZE:
        return f"{size}{SIZE_RUN_SUFFIX}"
    run = str(tomllib.loads(Path(path).read_text()).get("run", ""))
    if not run:
        raise ValueError(f"No main fine-tuning run (`run`) in {path}.")
    return run


def latest_release(path: Path | str = FINETUNED_CONFIG) -> str:
    """Return the release `"latest"` loads, the main run's `checkpoint-<run>`.

    Raises
    ------
    ValueError
        If `path` names no run (`main_run`).
    """
    return f"{RUN_RELEASE_PREFIX}{main_run(path)}"


def hub_release_tag(round_date: str | dt.date) -> str:
    """Return the release of a hub round's fine-tuned checkpoint.

    `foundation-hub-submission-<reference date>`, the round's reference
    date a Saturday as the hub's are.

    Raises
    ------
    ValueError
        If `round_date` is not an ISO date on the hub's weekday.
    """
    try:
        day = dt.date.fromisoformat(str(round_date))
    except ValueError as err:
        raise ValueError(
            f"{round_date!r} is not a hub reference date (YYYY-MM-DD)."
        ) from err
    if day.weekday() != HUB_WEEKDAY:
        raise ValueError(
            f"{day} is not a hub reference date: those are "
            f"{calendar.day_name[HUB_WEEKDAY]}s."
        )
    return f"{HUB_RELEASE_PREFIX}{day.isoformat()}"


@dataclass(frozen=True)
class Checkpoint:
    """A fine-tuned checkpoint of Chronos-3, from its release.

    Attributes
    ----------
    hash : str
        The checkpoint's spec: `slots-<hash>` or a settings hash from
        `nowcastfoundation.finetune.stream`.
    sha256 : tuple of (str, str)
        SHA-256 of each of `ADAPTER_FILES`, by file name.
    path : str or None
        A run's own adapter folder (`local_checkpoint`), read in place
        instead of the release. Left out of the repr and of equality, so
        it is the same checkpoint as its release.
    hub : tuple of (str, str) or None
        The Hugging Face Hub repository and pinned revision the adapter is
        read from instead of the release (`hub_checkpoint`). Left out of
        the repr and of equality, as `path` is.
    release : str or None
        The release the checkpoint is read from: a run's
        `checkpoint-<run>` or a hub round's
        `foundation-hub-submission-<date>`. Left out of the repr and of
        equality, as `path` is.
    """

    hash: str
    sha256: tuple[tuple[str, str], ...]
    path: str | None = field(default=None, repr=False, compare=False)
    hub: tuple[str, str] | None = field(default=None, repr=False, compare=False)
    release: str | None = field(default=None, repr=False, compare=False)

    @property
    def tag(self) -> str:
        """The checkpoint's name: `release` when set, else `staged_name`."""
        if self.release is not None:
            return self.release
        return staged_name(self.hash)


def active_zone_rule(
    path: Path | str = FINETUNED_CONFIG,
) -> tuple[int | None, int, int]:
    """Return the fine-tuned models' active-zone rule (`active_places`).

    `active_zone_cases` missing gives None: every zone in one block.
    `active_zone_weeks` is 8 and `active_zone_recent_weeks` 4 when
    missing.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file, `packages/nowcastfoundation/config/finetune.toml`.

    Returns
    -------
    tuple
        The cases, the weeks and the recent weeks.
    """
    conf = tomllib.loads(Path(path).read_text())
    cases = conf.get("active_zone_cases")
    weeks = int(conf.get("active_zone_weeks", 8))
    recent = int(conf.get("active_zone_recent_weeks", 4))
    return (None if cases is None else int(cases)), weeks, recent


def _passing(err: BaseException) -> bool:
    """Whether a failed request may succeed if tried again."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code >= 500 or err.code == 429
    if isinstance(err, urllib.error.URLError):
        return not isinstance(err.reason, FileNotFoundError)
    return isinstance(err, (OSError, http.client.HTTPException))


def _missing(err: BaseException) -> bool:
    """Whether a failed request means the file is not there (a 404)."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code == 404
    reason = getattr(err, "reason", None)
    return isinstance(err, FileNotFoundError) or isinstance(
        reason, FileNotFoundError
    )


def _unreachable(url: str, err: BaseException) -> ConnectionError:
    """Return the error for a request refused or dropped, not missing."""
    return ConnectionError(
        f"Cannot read {url}: {err!r}. If GitHub is rate limiting, set "
        "GH_TOKEN or GITHUB_TOKEN to a GitHub token."
    )


def _get(url: str) -> bytes:
    """Read a URL, with a GitHub token from the environment if there is one.

    A server error or a dropped connection is tried again after each of
    `RETRY_SECONDS`.
    """
    request = urllib.request.Request(url)
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token and url.startswith("https://api.github.com/"):
        request.add_header("Authorization", f"Bearer {token}")
    for wait in (*RETRY_SECONDS, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return bytes(response.read())
        except (OSError, http.client.HTTPException) as err:
            if wait is None or not _passing(err):
                raise
            time.sleep(wait)
    raise AssertionError("unreachable")


def _release_settings(tag: str) -> dict[str, Any]:
    """Return the `settings.json` of release `tag`.

    Raises
    ------
    FileNotFoundError
        If the release has no `settings.json`, or the output source is
        local only (`nowcastutils.endpoints`).
    ConnectionError
        If GitHub cannot be reached.
    """
    if endpoints.source() == "local":
        raise FileNotFoundError(
            f"{tag} is a release, and the output source is local only "
            f"({endpoints.SOURCE_ENV})."
        )
    url = f"{FINETUNED_URL}/{tag}/settings.json"
    try:
        settings: dict[str, Any] = json.loads(_get(url))
    except (OSError, http.client.HTTPException) as err:
        if _missing(err):
            raise FileNotFoundError(
                f"The release {tag} has no settings.json ({url})."
            ) from err
        raise _unreachable(url, err) from err
    return settings


def _latest_settings() -> dict[str, Any]:
    """Return the settings of the main run's released checkpoint.

    Raises
    ------
    LookupError
        If the main run's release (`latest_release`) is missing.
    ConnectionError
        If GitHub cannot be reached.
    """
    tag = latest_release()
    try:
        return _release_settings(tag)
    except FileNotFoundError as err:
        raise LookupError(
            f"No checkpoint of the main fine-tuning run is released: {err} "
            f"Release one with `task workflow:release-checkpoint "
            f"RUN={main_run()}`; no other run's checkpoint is taken."
        ) from err


def realdata_spec(path: Path | str = FINETUNED_CONFIG) -> str:
    """Return the settings hash `foundation_real` load.

    No environment variable overrides it, so a run that pins the
    simulation-trained checkpoint leaves it as it is.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file with `realdata`.

    Returns
    -------
    str

    Raises
    ------
    ValueError
        If the pin is pending (empty) until the release is published.
    """
    spec = str(tomllib.loads(Path(path).read_text())["realdata"])
    if not spec:
        raise ValueError(
            f"No real-data checkpoint is pinned yet: set `realdata` in "
            f"{path} to its run's release, checkpoint-realdata, or the "
            "settings hash of one staged locally."
        )
    return spec


def _staged(spec: str, realdata: bool) -> Checkpoint | None:
    """Return checkpoint `spec` staged under the local root, if it is.

    As `staged_name(spec)`. As the output source says
    (`nowcastutils.endpoints`): never in `release` mode, and in `local`
    mode a checkpoint not staged fails. A real-data checkpoint keeps its
    settings hash as its spec (`realdata_checkpoint`).

    Raises
    ------
    FileNotFoundError
        In `local` mode, if the checkpoint is not staged.
    """
    tag = staged_name(spec)
    staged = endpoints.local_dir(tag)
    if not endpoints.reads_local(
        (staged / "settings.json").is_file(),
        f"The checkpoint {tag} is not staged under the local root "
        f"{endpoints.local_root()}",
    ):
        return None
    local = local_checkpoint(staged)
    if not realdata:
        return local
    settings = json.loads((staged / "settings.json").read_text())
    return Checkpoint(str(settings["hash"]), local.sha256, path=local.path)


def _latest_of(spec: str) -> str | None:
    """Return the main run's release if it holds checkpoint `spec`.

    None when it holds another checkpoint or is not released.
    """
    try:
        settings = _latest_settings()
    except LookupError:
        return None
    if checkpoint_spec(settings) != spec:
        return None
    return latest_release()


@cache
def resolve_checkpoint(spec: str, realdata: bool = False) -> Checkpoint:
    """Return a fine-tuned checkpoint, staged locally or from its release.

    `"latest"` is the main fine-tuning run's release, `checkpoint-<run>`
    (`latest_release`); another run's, such as an ablation's, or a
    real-data checkpoint, is never taken. A checkpoint staged under the
    local root (`finetune.stream.stage`) is read in place first, as the
    output source says (`nowcastutils.endpoints`); else the release's
    `SUMS_FILE` gives the SHA-256 of its adapter files. The release is
    one given as the spec, a run's `checkpoint-<run>` or a hub round's
    `foundation-hub-submission-<date>` (`hub_release_tag`), whose
    settings give the hash, or the main run's release when it holds the
    checkpoint. No release is derived from a settings hash. A hub round's
    release is always read from the release itself, so the checkpoint
    records it. Each process resolves once.

    Parameters
    ----------
    spec : str
        `"latest"`, a settings hash, `checkpoint-<run>` or
        `foundation-hub-submission-<date>`.
    realdata : bool
        Whether it is a real-data checkpoint, whose spec is its settings
        hash. Never `"latest"`.

    Returns
    -------
    Checkpoint

    Raises
    ------
    ConnectionError
        If GitHub cannot be reached. No cached checkpoint is used instead.
    LookupError
        If the main run's release is missing for `"latest"`, or a hub
        round's release is missing.
    FileNotFoundError
        If the release has no `SUMS_FILE`, a settings hash is neither
        staged nor held by the main run's release, or in `local` mode the
        checkpoint is not staged.
    ValueError
        If `SUMS_FILE` lacks an adapter file, or `"latest"` is asked of a
        real-data checkpoint.
    """
    latest = spec == "latest"
    if latest and realdata:
        raise ValueError("A real-data checkpoint never resolves latest.")
    if latest:
        spec = latest_release()
    checkpoint = spec
    release = None
    hub = spec.startswith(HUB_RELEASE_PREFIX)
    if hub or spec.startswith(RUN_RELEASE_PREFIX):
        release = spec
        if latest:
            settings = _latest_settings()
        else:
            try:
                settings = _release_settings(spec)
            except FileNotFoundError as err:
                if not hub or endpoints.source() == "local":
                    raise
                round_date = spec.removeprefix(HUB_RELEASE_PREFIX)
                raise LookupError(
                    f"No fine-tuned checkpoint is released for the "
                    f"{round_date} round: {err} Release one with `task "
                    f"workflow:release-hub-checkpoint ROUND={round_date}`; "
                    "no other checkpoint is taken in its place."
                ) from err
        checkpoint = (
            str(settings["hash"]) if realdata else checkpoint_spec(settings)
        )
    staged = None if hub else _staged(checkpoint, realdata)
    if staged is not None:
        return staged
    if release is None and not realdata:
        # A `latest` a run resolved and pinned as its settings hash.
        release = _latest_of(checkpoint)
    if release is None:
        raise FileNotFoundError(
            f"The checkpoint {checkpoint} is not staged under the local "
            f"root {endpoints.local_root()}, and no release names it: pin "
            "its run's release, checkpoint-<run>, or a hub round's, "
            f"{HUB_RELEASE_PREFIX}<date>."
        )
    url = f"{FINETUNED_URL}/{release}/{SUMS_FILE}"
    try:
        text = _get(url).decode()
    except (OSError, http.client.HTTPException) as err:
        if not _missing(err):
            raise _unreachable(url, err) from err
        raise FileNotFoundError(
            f"The release {release} has no {SUMS_FILE} ({url})."
        ) from err
    return Checkpoint(
        checkpoint,
        _adapter_sums(text, f"the release {release}"),
        release=release,
    )


def round_checkpoint(round_date: str | dt.date) -> Checkpoint:
    """Return the checkpoint a hub round's foundation submission loads.

    The one in the round's own release, `hub_release_tag(round_date)`,
    which `nowcastfoundation.hub_release` publishes by hand each round.
    No other checkpoint is taken when it is missing.

    Parameters
    ----------
    round_date : str or datetime.date
        The round's reference date.

    Returns
    -------
    Checkpoint
        With `tag` the round's release.

    Raises
    ------
    ValueError
        If `round_date` is not a hub reference date.
    LookupError
        If the round's release is missing.
    ConnectionError
        If GitHub cannot be reached.
    """
    return resolve_checkpoint(hub_release_tag(round_date))


def recorded_checkpoint(tag: str) -> Checkpoint:
    """Return the checkpoint of the release a round's record names.

    A round's record (`checkpoint.json` in its PR body and ledger) names
    the release its submission loaded: a hub round's
    `foundation-hub-submission-<date>` or a run's `checkpoint-<run>`.

    Parameters
    ----------
    tag : str
        The recorded release.

    Returns
    -------
    Checkpoint
        With `tag` the recorded release.

    Raises
    ------
    ValueError
        If `tag` is not a checkpoint release.
    """
    if tag.startswith((HUB_RELEASE_PREFIX, RUN_RELEASE_PREFIX)):
        return resolve_checkpoint(tag)
    raise ValueError(f"{tag!r} is not a checkpoint release.")


def _adapter_sums(text: str, where: str) -> tuple[tuple[str, str], ...]:
    """Return the SHA-256 of each of `ADAPTER_FILES` from a `SUMS_FILE`.

    Raises `ValueError` if the file lacks one; `where` names its source.
    """
    sums = {}
    for line in text.splitlines():
        parts = line.split(maxsplit=1)
        # A line that is not `<sha> <name>` is left to the check below.
        if len(parts) == 2:
            sums[parts[1].lstrip("*").strip()] = parts[0]
    missing = [f for f in ADAPTER_FILES if f not in sums]
    if missing:
        raise ValueError(
            f"{SUMS_FILE} of {where} has no SHA-256 of {', '.join(missing)}."
        )
    return tuple((f, sums[f]) for f in ADAPTER_FILES)


def _hub_file(repo: str, revision: str, name: str) -> Path:
    """Return one file of a Hub repository at a revision, cached locally.

    `huggingface_hub` downloads it once into its own cache.

    Raises
    ------
    FileNotFoundError
        If the repository has no such file at the revision.
    LookupError
        If there is no such repository or revision.
    ConnectionError
        If the Hub cannot be reached.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    where = f"{repo}@{revision}"
    try:
        return Path(
            hf_hub_download(repo_id=repo, filename=name, revision=revision)
        )
    except LocalEntryNotFoundError as err:
        # The Hub could not be reached and the file is not cached.
        raise ConnectionError(
            f"Cannot read {name} of {where} from the Hugging Face Hub, and "
            "it is not cached."
        ) from err
    except EntryNotFoundError as err:
        raise FileNotFoundError(f"{where} has no {name}.") from err
    except (RepositoryNotFoundError, RevisionNotFoundError) as err:
        raise LookupError(
            f"No Hugging Face repository and revision {where}."
        ) from err
    except OSError as err:
        raise ConnectionError(
            f"Cannot read {name} of {where} from the Hugging Face Hub: {err!r}."
        ) from err


@cache
def hub_checkpoint(repo: str, revision: str) -> Checkpoint:
    """Return a fine-tuned checkpoint from the Hugging Face Hub.

    The repository holds, at `revision`, the files a release holds:
    `ADAPTER_FILES`, `settings.json` and `SUMS_FILE`. The checkpoint is
    the one its release would give (`checkpoint_spec`, the SHA-256 of
    `ADAPTER_FILES` in `SUMS_FILE`), read from the Hub. Each process
    resolves once.

    Parameters
    ----------
    repo : str
        The repository id, `<owner>/<name>`.
    revision : str
        The pinned revision: a tag or a commit hash.

    Returns
    -------
    Checkpoint

    Raises
    ------
    FileNotFoundError, LookupError, ConnectionError
        As `_hub_file`.
    ValueError
        If `SUMS_FILE` lacks an adapter file.
    """
    where = f"{repo}@{revision}"
    sums = _adapter_sums(
        _hub_file(repo, revision, SUMS_FILE).read_text(), where
    )
    settings = json.loads(
        _hub_file(repo, revision, "settings.json").read_text()
    )
    return Checkpoint(checkpoint_spec(settings), sums, hub=(repo, revision))


def finetuned_checkpoint(path: Path | str = FINETUNED_CONFIG) -> Checkpoint:
    """Return the checkpoint the fine-tuned models load, from its source.

    `source` in `path` is one of `FINETUNED_SOURCES`: `huggingface`
    reads the `repo` of the size forecasts run at
    (`[huggingface.<size>]`, `backends.chronos3.size_setting`) at its
    `revision` (`hub_checkpoint`) and checks its settings hash against the
    `hash` pinned there, `github` the release `hash` names
    (`resolve_checkpoint`), `local` the training segment folder `local`
    (`local_checkpoint`). `FINETUNED_ENV`, when set, overrides the file
    with a segment folder or a settings hash, as a run pins the checkpoint
    it resolved once; a hash is read from the Hub when the configured Hub
    revision holds it, else from its release. Every source is checked
    against the adapter's SHA-256.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file, `packages/nowcastfoundation/config/finetune.toml`.

    Returns
    -------
    Checkpoint

    Raises
    ------
    ValueError
        For an unknown source, a source without its settings, or a Hub
        revision holding another checkpoint than the pinned hash.
    """
    pinned = os.environ.get(FINETUNED_ENV, "")
    if pinned and Path(pinned).is_dir():
        return local_checkpoint(pinned)
    conf = tomllib.loads(Path(path).read_text())
    source = str(conf.get("source", "github"))
    if source == "huggingface":
        size = backend3.size_setting()
        hub = conf.get("huggingface", {}).get(size, {})
        for key in ("repo", "revision", "hash"):
            if not hub.get(key):
                raise ValueError(
                    f"source is huggingface, but [huggingface.{size}] {key} "
                    f"in {path} is empty."
                )
        checkpoint = hub_checkpoint(str(hub["repo"]), str(hub["revision"]))
        want = str(hub["hash"]).removeprefix(SLOTS_PREFIX)
        if checkpoint.hash.removeprefix(SLOTS_PREFIX) != want:
            raise ValueError(
                f"{hub['repo']}@{hub['revision']} holds the checkpoint "
                f"{checkpoint.hash}, not the pinned {hub['hash']} "
                f"([huggingface.{size}] hash in {path})."
            )
        if not pinned or pinned == checkpoint.hash:
            return checkpoint
    if pinned:
        return resolve_checkpoint(pinned)
    if source == "github":
        return resolve_checkpoint(str(conf["hash"]))
    if source == "local":
        if not conf.get("local"):
            raise ValueError(f"source is local, but local in {path} is empty.")
        return local_checkpoint(str(conf["local"]))
    raise ValueError(
        f"Unknown checkpoint source {source!r} in {path}: one of "
        f"{FINETUNED_SOURCES}."
    )


def latest_spec() -> str:
    """Return the spec of the main fine-tuning run's released checkpoint.

    The checkpoint its release holds (`latest_release`): `slots-<hash>` or
    a settings hash. Never the newest release of any run.

    Raises
    ------
    ConnectionError
        If GitHub cannot be reached.
    LookupError
        If no checkpoint of the main run is released.
    """
    return checkpoint_spec(_latest_settings())


def finetuned_label(path: Path | str = FINETUNED_CONFIG) -> str:
    """Return the spec of the checkpoint `finetuned_checkpoint` loads.

    Its name only (`slots-<hash>` or a settings hash), with `"latest"`
    resolved from the main run's release (`latest_spec`), no checksum
    read; a Hub or local source is resolved as `finetuned_checkpoint`
    does.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file, `packages/nowcastfoundation/config/finetune.toml`.

    Returns
    -------
    str
    """
    pinned = os.environ.get(FINETUNED_ENV, "")
    conf = tomllib.loads(Path(path).read_text())
    if conf.get("source", "github") != "github" or (
        pinned and Path(pinned).is_dir()
    ):
        return finetuned_checkpoint(path).hash
    spec = pinned or str(conf["hash"])
    return latest_spec() if spec == "latest" else spec


def checkpoint_spec(settings: Mapping[str, Any]) -> str:
    """Return a checkpoint's spec from its training settings.

    `slots-<hash>` for a checkpoint with the series bias, else the hash.
    """
    key = str(settings["hash"])
    return f"{SLOTS_PREFIX}{key}" if settings.get("series_bias") else key


def local_checkpoint(segment: Path | str) -> Checkpoint:
    """Return a training segment's checkpoint, read from its folder.

    The segment folder holds `settings.json` and its adapter in
    `finetuned-ckpt/`. The checkpoint is the one its release would give
    (`checkpoint_spec`, the SHA-256 of `ADAPTER_FILES`), so a run scores
    its segments before, or without, publishing them.

    Parameters
    ----------
    segment : pathlib.Path or str
        The segment folder, `<run>/train/n<N>`.

    Returns
    -------
    Checkpoint
    """
    segment = Path(segment)
    settings = json.loads((segment / "settings.json").read_text())
    adapter = segment / "finetuned-ckpt"
    sums = tuple(
        (name, hashlib.sha256((adapter / name).read_bytes()).hexdigest())
        for name in ADAPTER_FILES
    )
    return Checkpoint(checkpoint_spec(settings), sums, path=str(adapter))


def _zeroshot(
    name: str,
    layout: str = "ragged",
    baselinenowcast: bool = False,
    checkpoint: Checkpoint | None = None,
) -> FoundationModel:
    """Build a model with the pretrained weights, or with `checkpoint`.

    It reads the cadence from each task (`FROM_DATA`) and cuts its blocks
    by the active-zone rule (`active_zone_rule`).
    """
    cases, weeks, recent = active_zone_rule()
    return FoundationModel(
        name,
        FROM_DATA,
        layout,
        checkpoint,
        baselinenowcast=baselinenowcast,
        active_zone_cases=cases,
        active_zone_weeks=weeks,
        active_zone_recent_weeks=recent,
    )


def _finetuned(
    name: str,
    layout: str = "ragged",
    baselinenowcast: bool = False,
) -> FoundationModel:
    """Build a fine-tuned model with the checkpoint `finetuned_checkpoint`.

    It builds the block its zero-shot model of `layout` builds
    (`_zeroshot`); only the weights differ.
    """
    return _zeroshot(name, layout, baselinenowcast, finetuned_checkpoint())


def realdata_checkpoint() -> Checkpoint:
    """Return the real-data checkpoint `foundation_real` loads.

    `REALDATA_ENV`, when set, is a segment folder, read in place, a
    settings hash, staged locally, or a run's release; else the one
    `realdata` in `FINETUNED_CONFIG` pins (`realdata_spec`).

    Returns
    -------
    Checkpoint
    """
    pinned = os.environ.get(REALDATA_ENV, "")
    if pinned and Path(pinned).is_dir():
        local = local_checkpoint(pinned)
        settings = json.loads((Path(pinned) / "settings.json").read_text())
        return Checkpoint(str(settings["hash"]), local.sha256, path=local.path)
    return resolve_checkpoint(pinned or realdata_spec(), realdata=True)


def _real_data(name: str) -> FoundationModel:
    """Build a model with the real-data checkpoint `realdata_checkpoint`."""
    return _zeroshot(name, "ragged", checkpoint=realdata_checkpoint())


Sampler = Callable[[Sequence[Series], int, int, int], list[np.ndarray]]
"""Draws trajectories: `(groups, horizon, n, seed)` to one
`[n, V, horizon]` array per group."""


@dataclass(frozen=True)
class HubTriangle:
    """The hub target by place, time step and release lag.

    Attributes
    ----------
    times : list of str
        Consecutive weeks (ISO Saturdays) or days.
    final : numpy.ndarray
        The count of each place and step at the latest release, `[L, T]`.
    partial : numpy.ndarray
        The count of each place and step at release lag $d < D$, from the
        release whose cut-off is $d$ steps after it, NaN where no release
        is, `[L, T, D]`.
    last : int
        Index of the step holding the latest release's cut-off.
    """

    times: list[str]
    final: np.ndarray
    partial: np.ndarray
    last: int

    @property
    def n_context(self) -> int:
        """Steps whose count at the latest release is at lag $D$ or more."""
        return self.last - int(self.partial.shape[2]) + 1


def _step(source: str, day: str) -> dt.date:
    """Return the step holding a day: its week's Saturday, or the day."""
    return epiweek_end(day) if source == "weekly" else as_date(day)


def step_days(source: str) -> int:
    """Return the days in one step of a source."""
    from nowcastfoundation.finetune import BINNED

    return 7 if source == "weekly" else BINNED.get(source, 1)


def hub_triangle(
    rows: pd.DataFrame,
    source: str,
    places: Sequence[str],
    last_time: str,
    max_lag: int | None = None,
    *,
    all_lags: bool = False,
) -> HubTriangle:
    """Lay out the hub target of every release by place, step and lag.

    Parameters
    ----------
    rows : pandas.DataFrame
        The releases. The latest gives the final counts. Weekly rows have
        `target_end_date` and `total`; daily rows have `onset_date`,
        `observed` and `imputed`. Both have `vintage`, `location` and
        `cutoff`.
    source : str
        One of `SOURCES`.
    places : sequence of str
        Places, in the order of the output.
    last_time : str
        Last step of the grid.
    max_lag : int, optional
        Release lag $D$, `MAX_LAG` of the source by default.
    all_lags : bool
        Every lag the grid holds, its whole release history, in place of
        `max_lag` (what `lag_count` reads).

    Returns
    -------
    HubTriangle
        Steps from the first in `rows` to `last_time`.
    """
    width = 7 if source == "weekly" else 1
    time_col = "target_end_date" if source == "weekly" else "onset_date"
    rows = rows.loc[rows["location"].isin(places)]
    if rows.empty:
        raise ValueError(f"no release rows for {list(places)}")
    value = (
        rows["total"]
        if source == "weekly"
        else rows["observed"] + rows["imputed"]
    ).to_numpy()
    first = _step(source, str(rows[time_col].min()))
    n_times = (as_date(last_time) - first).days // width + 1
    times = [
        (first + dt.timedelta(days=width * i)).isoformat()
        for i in range(n_times)
    ]
    index_of = {c: i for i, c in enumerate(places)}
    codes, unique = pd.factorize(rows["location"])
    place = np.array([index_of[c] for c in unique], dtype=int)[codes]
    # Each distinct date and release is parsed once; the rows of a release
    # are found by sorting, not by comparing every row to it.
    codes, unique = pd.factorize(rows[time_col])
    step = (pd.to_datetime(unique) - pd.Timestamp(first)).days.to_numpy()[
        codes
    ] // width
    release_of, releases = pd.factorize(rows["vintage"], sort=True)
    order = np.argsort(release_of, kind="stable")
    bounds = np.searchsorted(release_of[order], np.arange(len(releases) + 1))
    cutoffs = rows["cutoff"].to_numpy()
    lags = (
        n_times if all_lags else MAX_LAG[source] if max_lag is None else max_lag
    )
    partial = np.full((len(places), n_times, lags), np.nan)
    final = np.zeros((len(places), n_times))
    last = 0
    for r in range(len(releases)):
        mine = order[bounds[r] : bounds[r + 1]]
        cutoff = str(cutoffs[mine[0]])
        at = (_step(source, cutoff) - first).days // width
        counts = np.zeros((len(places), n_times))
        keep = mine[(step[mine] >= 0) & (step[mine] < n_times)]
        np.add.at(counts, (place[keep], step[keep]), value[keep])
        d = np.arange(lags)
        d = d[(at - d >= 0) & (at - d < n_times)]
        partial[:, at - d, d] = counts[:, at - d]
        # Sorted, so the last release's counts and cut-off are the latest.
        final, last = counts, at
    return HubTriangle(times, final, partial, last)


def lag_count(
    tri: HubTriangle, source: str, quantile: float = LAG_QUANTILE
) -> int:
    """Return the block's lag count $D$ from the data's reporting delay.

    Looking back from the cut-off over every release, each step first
    published after releases began (not backfilled by the first release)
    settles at the first lag at which its reported count reaches
    `quantile` of its latest count. $D - 1$ is the `quantile` (98th
    percentile, `LAG_QUANTILE`) of the settling lags over steps and
    places with a count, using only steps old enough to have settled
    within the release history: seen for at least `LAG_GUARD` (1.5)
    times $D$ lags, so their latest count stands for their final one and
    recent steps, which have not yet seen their long delays, do not bias
    it short (right truncation). $D$ is the
    smallest count that meets this. A lag no release fell on carries the
    count of the lag before (weekly releases of daily data). Steps before
    the first release are not evidence: a first release that backfills
    earlier onsets (BDBV's daily releases begin months after its first
    onsets) measures when releases began, not a delay. With no such
    step, the block takes its release history, every step from the
    first release to the cut-off. $D$ is capped only by the history: two
    steps of context before the longest lag, and the lags `tri` holds.
    Training blocks (`nowcastfoundation.finetune.training_block`) and
    forecasts (`FoundationModel`) use this one rule.

    Parameters
    ----------
    tri : HubTriangle
        The triangle, with every lag of its history (`hub_triangle` with
        `all_lags`).
    source : str
        One of `SOURCES`; the rule is the same in either's steps.
    quantile : float
        The share of its latest count at which a step settles, and the
        percentile of the settling lags, in (0, 1].

    Returns
    -------
    int
        $D$, at least 1.

    Raises
    ------
    ValueError
        If `quantile` is not in (0, 1].
    """
    if not 0 < quantile <= 1:
        raise ValueError(f"lag quantile {quantile} is not in (0, 1]")
    del source
    width = int(tri.partial.shape[2])
    most = int(max(1, min(width, tri.last - 1)))
    # The first release: the earliest step any cell was released on.
    _, t, d = np.nonzero(~np.isnan(tri.partial))
    if t.size == 0:
        return most
    released = int((t + d).min())
    history = int(max(1, min(most, tri.last - released + 1)))
    # Steps on the grid: a grid of targets before the cut-off ends early.
    steps = np.arange(released, min(tri.last, tri.final.shape[1] - 1) + 1)
    if steps.size == 0:
        return history
    final = tri.final[:, steps]
    seen = np.nan_to_num(
        pd.DataFrame(tri.partial[:, steps, :width].reshape(-1, width))
        .ffill(axis=1)
        .to_numpy()
    ).reshape(final.shape[0], len(steps), width)
    # Each step's settling lag: the first at which it reaches `quantile`
    # of its latest count (its age, past the lags it was seen at, if not).
    age = tri.last - steps
    settled = seen >= quantile * final[:, :, None] - 1e-9
    first = np.where(settled.any(axis=2), settled.argmax(axis=2), width)
    first = np.minimum(first, age[None, :])
    counted = final > 0
    for lags in range(1, history + 1):
        use = counted & (age >= LAG_GUARD * lags)[None, :]
        if not use.any():
            break
        if np.quantile(first[use], quantile, method="higher") + 1 <= lags:
            return lags
    return history


def stop_lags(tri: HubTriangle, truth_delay: int, days: int) -> HubTriangle:
    """Return `tri` with its lags past the truth delay $T$ held at $T$.

    A step's count at a lag past $T$ is its count as reported $T$ days
    after it ends, the rolling target (`finetune.rolling_counts`): the
    latest release at a lag up to $T$, so a lag no release fell on takes
    the count of the lag before. The lag rows then carry nothing past
    the target. A step of $k$ days (`days`) is at lag $d$ in a release at
    most $kd$ days after its last day, so its stop is the last lag
    reported by $T$ days on, $T / k$ rounded down. A cell no release fell
    on stays missing, and so does every lag past the stop of a step with
    no release by its stop. Lags up to the stop are kept.

    Parameters
    ----------
    tri : HubTriangle
        The triangle.
    truth_delay : int
        $T$, in days.
    days : int
        Days per step of `tri` (`step_days`).

    Returns
    -------
    HubTriangle
        `tri` itself when it has no lag past the stop.
    """
    stop = int(truth_delay) // int(days)
    if stop + 1 >= tri.partial.shape[2]:
        return tri
    partial = tri.partial.copy()
    held = partial[:, :, 0].copy()
    for d in range(1, stop + 1):
        held = np.where(np.isnan(partial[:, :, d]), held, partial[:, :, d])
    past = partial[:, :, stop + 1 :]
    partial[:, :, stop + 1 :] = np.where(
        np.isnan(past), np.nan, held[:, :, None]
    )
    return replace(tri, partial=partial)


def finetuned_adapter(checkpoint: Checkpoint) -> Path:
    """Return a fine-tuned checkpoint's LoRA adapter, downloading it once.

    The release `<prefix>-<hash>` at `FINETUNED_URL` holds
    `ADAPTER_FILES` and `settings.json`. They are kept in
    `FINETUNED_CACHE` only once all are downloaded, the settings hash
    matches and each adapter file has its SHA-256. A cached copy is
    checked against the settings hash and the SHA-256 again on each use,
    as a run's release (`checkpoint-<run>`) is replaced in place. A run's own
    checkpoint (`local_checkpoint`) is its folder, checked the same way.
    Every fine-tuned adapter a forecast loads is found here, and it must
    be a Chronos-3 adapter (`backends.chronos3.check_adapter_base`),
    checked before any weight loads.

    Parameters
    ----------
    checkpoint : Checkpoint
        The checkpoint.

    Returns
    -------
    pathlib.Path
        The adapter directory.

    Raises
    ------
    FileNotFoundError
        If the release has no such asset.
    ConnectionError
        If GitHub refuses the request or the connection fails.
    ValueError
        If the release's settings hash or an adapter file's SHA-256 is not
        the checkpoint's, or the adapter is not a Chronos-3 adapter.
    """
    adapter = _adapter_folder(checkpoint)
    if checkpoint.hub is not None:
        where = "{}@{}".format(*checkpoint.hub)
    elif checkpoint.path is not None:
        where = str(checkpoint.path)
    else:
        where = f"the release {checkpoint.tag}"
    backend3.check_adapter_base(adapter, where)
    return adapter


def _adapter_folder(checkpoint: Checkpoint) -> Path:
    """Return the adapter folder of `finetuned_adapter`, unchecked."""
    if checkpoint.hub is not None:
        return _hub_adapter(checkpoint)
    if checkpoint.path is not None:
        local = Path(checkpoint.path)
        for name, expected in checkpoint.sha256:
            sha = hashlib.sha256((local / name).read_bytes()).hexdigest()
            if sha != expected:
                raise ValueError(
                    f"{name} in {local} has SHA-256 {sha}, not {expected}."
                )
        return local
    tag = checkpoint.tag
    cache = Path(FINETUNED_CACHE).expanduser()
    out = cache / tag
    if out.is_dir():
        if _settings_hash(out) == checkpoint.hash.removeprefix(
            SLOTS_PREFIX
        ) and all(
            (out / name).is_file()
            and hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
            for name, sha in checkpoint.sha256
        ):
            return out
        # A cached copy that has changed is downloaded again.
        shutil.rmtree(out)
    cache.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=cache, prefix=f".{tag}-"))
    try:
        for name in (*ADAPTER_FILES, "settings.json"):
            url = f"{FINETUNED_URL}/{tag}/{name}"
            try:
                (tmp / name).write_bytes(_get(url))
            except (OSError, http.client.HTTPException) as err:
                if _missing(err):
                    raise FileNotFoundError(
                        f"The release {tag} has no {name} ({url})."
                    ) from err
                raise _unreachable(url, err) from err
        found = json.loads((tmp / "settings.json").read_text()).get("hash")
        if found != checkpoint.hash.removeprefix(SLOTS_PREFIX):
            raise ValueError(
                f"The release {tag} holds the checkpoint with settings "
                f"hash {found}."
            )
        for name, expected in checkpoint.sha256:
            sha = hashlib.sha256((tmp / name).read_bytes()).hexdigest()
            if sha != expected:
                raise ValueError(
                    f"{name} of the release {tag} has SHA-256 {sha}, not "
                    f"{expected}."
                )
        try:
            tmp.rename(out)
        except OSError:
            # Another process cached it first.
            if not out.is_dir():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


@cache
def checkpoint_block_limit(checkpoint: Checkpoint) -> int | None:
    """Return the block limit a checkpoint trained at, from its settings.

    A run's own checkpoint reads the `settings.json` beside its adapter,
    a Hub checkpoint its revision's, and a release's its release's, which
    must hold the checkpoint's settings hash. None if it recorded no
    limit.

    Raises
    ------
    ValueError
        If the release's settings are another checkpoint's.
    """
    if checkpoint.path is not None:
        settings = json.loads(
            (Path(checkpoint.path).parent / "settings.json").read_text()
        )
    elif checkpoint.hub is not None:
        settings = json.loads(
            _hub_file(*checkpoint.hub, "settings.json").read_text()
        )
    else:
        url = f"{FINETUNED_URL}/{checkpoint.tag}/settings.json"
        settings = json.loads(_get(url))
        found = settings.get("hash")
        if found != checkpoint.hash.removeprefix(SLOTS_PREFIX):
            raise ValueError(
                f"The release {checkpoint.tag} holds the checkpoint with "
                f"settings hash {found}."
            )
    limit = settings.get("block_limit")
    return None if limit is None else int(limit)


def _settings_hash(where: Path) -> str | None:
    """Return the settings hash in `where`/settings.json, None if unread."""
    try:
        found = json.loads((where / "settings.json").read_text()).get("hash")
    except (OSError, ValueError, AttributeError):
        return None
    return None if found is None else str(found)


def _hub_adapter(checkpoint: Checkpoint) -> Path:
    """Return a Hub checkpoint's adapter folder, checked as a release is.

    `huggingface_hub` keeps the files of one revision in one folder.
    """
    assert checkpoint.hub is not None
    repo, revision = checkpoint.hub
    where = f"{repo}@{revision}"
    files = {
        name: _hub_file(repo, revision, name)
        for name in (*ADAPTER_FILES, "settings.json")
    }
    found = json.loads(files["settings.json"].read_text()).get("hash")
    if found != checkpoint.hash.removeprefix(SLOTS_PREFIX):
        raise ValueError(
            f"{where} holds the checkpoint with settings hash {found}."
        )
    for name, expected in checkpoint.sha256:
        sha = hashlib.sha256(files[name].read_bytes()).hexdigest()
        if sha != expected:
            raise ValueError(
                f"{name} of {where} has SHA-256 {sha}, not {expected}."
            )
    (folder,) = {p.parent for p in files.values()}
    return folder


@cache
def _chronos(
    checkpoint: Checkpoint | backend2.Chronos2Weights | None = None,
) -> Any:
    """Return the pipeline of `checkpoint`, or of the pretrained model.

    A fine-tuned checkpoint's adapter loads at the size and options its
    training settings record (`backends.chronos3.weights_of`); without
    one, the pretrained model forecasts with upstream's options. Chronos-2
    and Mantis 2 weights load by `backends.chronos2`. A worker
    of a model server holds none: its pipeline's model calls run in the
    server (`backends.served`).
    """
    server = served.client()
    if server is not None:
        return served.Pipeline(checkpoint, server)
    if isinstance(checkpoint, backend2.Chronos2Weights):
        return backend2.load(checkpoint)
    adapter = None if checkpoint is None else finetuned_adapter(checkpoint)
    pipeline = backend3.load(
        backend3.weights_of(None if adapter is None else str(adapter))
    )
    if checkpoint is not None:
        # The checkpoint, not where its adapter was read from.
        pipeline.cache_identity = (
            f"{checkpoint!r}#{backend3.code_digest()[:16]}"
        )
    return pipeline


Known = Mapping[str, np.ndarray]
"""the model's native quantiles of groups, `[V, horizon, Q]`, by
`group_key`, predicted ahead (`prefetch`)."""

BlockViews = tuple[
    Sequence[tuple[tuple[str, ...], tuple[str, ...]]], Sequence[str]
]
"""A block cut into views: the views (`block_views`) and the block's
places (`_owned`)."""


def group_key(
    group: Series,
    horizon: int,
    levels: Sequence[float] | np.ndarray | None = None,
) -> str:
    """Return a key of what Chronos-3 sees of a group, and the horizon.

    The rows' places are in it too: with the series bias, the same numbers
    at other places forecast differently. Quantiles at `levels` other than
    the model's own are keyed apart, and so are steps longer than a day,
    as the delay layer reads them (`delay_layer`).
    """
    h = hashlib.sha256(str(horizon).encode())
    if levels is not None:
        h.update(f"levels={[float(x) for x in levels]!r}".encode())
    if group.get("step_days", 1) != 1:
        h.update(f"step_days={group['step_days']}".encode())
    for name in ("places", "target_places"):
        h.update(f"{name}={list(group.get(name) or [])!r}".encode())
    for name in CHRONOS_KEYS:
        part = group.get(name)
        if part is None:
            continue
        h.update(name.encode())
        if isinstance(part, Mapping):
            for k in sorted(part):
                h.update(k.encode())
                h.update(np.ascontiguousarray(part[k], dtype=float).tobytes())
        else:
            h.update(np.ascontiguousarray(part, dtype=float).tobytes())
    return h.hexdigest()


QUANTILE_CACHE_ENV: Final = "CHRONOS_QUANTILE_CACHE"
"""The environment variable naming the folder the model's quantiles of
groups are kept in (`cached_quantiles`), shared by processes, shards and
reruns; unset, they are kept in memory only."""

QUANTILE_MEMORY: Final = 256 * 2**20
"""Most bytes of quantiles a process holds in memory (`cached_quantiles`):
a forecast's earlier blocks, so the next release's coupling reads them."""

_QUANTILES: dict[tuple[str, str], np.ndarray] = {}
"""The quantiles held in memory by weights and group key, oldest used
first."""


def clear_quantiles() -> None:
    """Forget the quantiles held in memory (`cached_quantiles`)."""
    _QUANTILES.clear()


@cache
def _quantile_code() -> str:
    """Return what a group's quantiles depend on past the group, weights.

    The code that loads Chronos-3 and predicts (the `chronos-quantiles`
    stage's key, `nowcastutils.stages`), the torch, Chronos, transformers
    and peft versions, the device, its precision and the machine type.
    Not the batch or the threads: a group's quantiles are the same, bit
    for bit, whatever it is predicted with, on any thread count. A model
    server's worker takes its server's precision and card
    (`backends.served`).
    """
    import importlib.metadata
    import platform

    from nowcastfoundation.backends.runtime import (
        inference_precision,
        torch_device,
    )
    from nowcastutils import stages

    device = torch_device()
    parts = [
        stages.stage_key("chronos-quantiles"),
        device,
        inference_precision(device),
        platform.machine(),
    ]
    for dist in ("torch", "chronos-forecasting", "transformers", "peft"):
        try:
            parts.append(f"{dist}={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{dist}=none")
    if device.startswith("cuda"):
        parts.append(served.device_name(device))
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def _remember_quantiles(key: tuple[str, str], q: np.ndarray) -> None:
    """Hold a group's quantiles in memory, dropping the least recently used."""
    _QUANTILES.pop(key, None)
    _QUANTILES[key] = q
    held = sum(a.nbytes for a in _QUANTILES.values())
    while held > QUANTILE_MEMORY and len(_QUANTILES) > 1:
        held -= _QUANTILES.pop(next(iter(_QUANTILES))).nbytes


def _read_quantiles(path: Path) -> np.ndarray | None:
    """Return kept quantiles, or None where there are none to read."""
    try:
        return np.asarray(np.load(path, allow_pickle=False))
    except (OSError, ValueError, EOFError):
        return None


def _write_quantiles(path: Path, q: np.ndarray) -> None:
    """Keep quantiles in `path`, atomically; where it cannot, keep none.

    Written beside it and moved into place, so a reader sees the whole
    entry or none; two processes keeping one group write the same bytes.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            np.save(f, q, allow_pickle=False)
        tmp.replace(path)
    except OSError as err:
        log.warning("Chronos-3: quantiles not kept in %s: %s", path.parent, err)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class KeptQuantiles:
    """the model's quantiles of groups predicted with one set of weights.

    Held in memory for the process (`QUANTILE_MEMORY`) and, with a
    folder, kept there for every process: one file a group, named by its
    `group_key` (the group, the horizon and the levels), under the
    quantile code (`_quantile_code`) and the weights.

    Attributes
    ----------
    identity : str
        The weights: the checkpoint's repr, which holds its settings hash
        and adapter files' SHA-256, or `None` for the pretrained model.
    folder : pathlib.Path or None
        Where the weights' quantiles are kept, or None for memory only.
    """

    identity: str
    folder: Path | None = None

    def get(self, key: str) -> np.ndarray | None:
        """Return a group's quantiles, or None if not kept."""
        q = _QUANTILES.get((self.identity, key))
        if q is None and self.folder is not None:
            q = _read_quantiles(self.folder / key[:2] / f"{key}.npy")
        if q is not None:
            _remember_quantiles((self.identity, key), q)
        return q

    def put(self, key: str, q: np.ndarray) -> None:
        """Keep a group's quantiles."""
        _remember_quantiles((self.identity, key), q)
        if self.folder is not None:
            _write_quantiles(self.folder / key[:2] / f"{key}.npy", q)


def cached_quantiles(identity: str) -> KeptQuantiles:
    """Return the quantiles kept of Chronos-3 with weights `identity`.

    In the folder `QUANTILE_CACHE_ENV` names, if set, else in memory
    only. Every forecast reads them (`_native`): a release's own block
    and the same block as a later release's coupling reads it
    (`FoundationModel._past_blocks`) are one entry, so each is predicted
    once across forecasts, shards, runs and reruns. A kept group's
    quantiles are those predicting it gives, bit for bit.
    """
    root = os.environ.get(QUANTILE_CACHE_ENV)
    if not root:
        return KeptQuantiles(identity)
    weights = hashlib.sha256(identity.encode()).hexdigest()[:16]
    return KeptQuantiles(identity, Path(root) / _quantile_code() / weights)


def _whole_patches(pipeline: Any, horizon: int) -> int:
    """Return the steps of the output patches Chronos-3 predicts `horizon` in.

    The model predicts whole patches of `output_patch_size` steps and
    keeps the first `horizon`, so a group's quantiles at any horizon in
    the same patches are those at the whole patches' steps, cut, bit for
    bit.
    """
    config = getattr(getattr(pipeline, "model", None), "chronos_config", None)
    patch = int(getattr(config, "output_patch_size", OUTPUT_PATCH))
    return patch * -(-horizon // patch)


def _widened(group: Series, steps: int) -> Series:
    """Return the group with its known-future covariates to `steps` steps.

    Padded with NaN, as Chronos-3 pads them to its output patches itself.
    """
    future = group.get("future_covariates")
    if not future:
        return group
    wide = {}
    for name, values in future.items():
        values = np.asarray(values, dtype=float)
        pad = steps - values.shape[-1]
        wide[name] = (
            np.concatenate([values, np.full(pad, np.nan)])
            if pad > 0
            else values
        )
    return {**group, "future_covariates": wide}


def _native(
    pipeline: Any,
    groups: Sequence[Series],
    horizon: int,
    known: Known | None = None,
    levels: Sequence[float] | np.ndarray | None = None,
    report: Callable[[int, int], None] | None = None,
) -> list[np.ndarray]:
    """Return each group's quantiles, `[V, horizon, Q]`.

    At the model's own levels by default, or at `levels`, which the
    pipeline interpolates between its own (`predict_quantiles`). Groups in
    `known` are read from it. The rest are predicted to the end of their
    output patches (`_whole_patches`) and cut to `horizon`, which gives
    the same quantiles, so a block another forecast asks for at another
    horizon in the same patches is the same entry. Groups the pipeline's
    weights have predicted before are read from the quantiles kept
    (`cached_quantiles`); the rest are predicted together, each distinct
    group once, and kept. A model server's worker has them predicted in
    its server (`backends.served.Pipeline`).
    """
    at = np.asarray(
        pipeline.quantiles if levels is None else levels, dtype=float
    )
    out: list[np.ndarray | None] = [
        None if known is None else known.get(group_key(g, horizon, levels))
        for g in groups
    ]
    steps = _whole_patches(pipeline, horizon)
    wide = {
        i: _widened(g, steps) for i, g in enumerate(groups) if out[i] is None
    }
    keys = {i: group_key(g, steps, levels) for i, g in wide.items()}
    identity = getattr(pipeline, "cache_identity", None)
    kept = None if identity is None else cached_quantiles(identity)
    if kept is not None:
        for i, k in keys.items():
            out[i] = kept.get(k)
    # The first place of each group still wanted, and every place of it.
    todo: dict[str, list[int]] = {}
    for i, k in keys.items():
        if out[i] is None:
            todo.setdefault(k, []).append(i)
    if todo:
        first = [wide[where[0]] for where in todo.values()]
        if isinstance(pipeline, served.Pipeline):
            got = pipeline.predict(first, steps, at)
        else:
            got = _predict(pipeline, first, steps, at, report)
        for (key, where), q in zip(todo.items(), got, strict=True):
            value = q.float().cpu().numpy()
            if kept is not None:
                kept.put(key, value)
            for i in where:
                out[i] = value
    if len(todo) < len(groups):
        log.info(
            "Chronos-3: %d of %d groups predicted, the rest kept or repeated",
            len(todo),
            len(groups),
        )
    return [np.array(np.asarray(q)[:, :horizon]) for q in out]


def _passes_logged(what: str) -> Callable[[int, int], None]:
    """Return a `_predict` report logging about five of its passes.

    A call of one pass logs nothing; the time is from this call.
    """
    start = time.monotonic()

    def report(k: int, n: int) -> None:
        if n > 1 and (k % math.ceil(n / 5) == 0 or k == n):
            log.info(
                "%s: pass %d of %d done, %.0f s",
                what,
                k,
                n,
                time.monotonic() - start,
            )

    return report


def chronos_sampler(
    groups: Sequence[Series],
    horizon: int,
    n_samples: int,
    seed: int,
    checkpoint: Checkpoint | None = None,
    known: Known | None = None,
    coupling: Mapping[str, Any] | None = None,
    views: BlockViews | None = None,
) -> list[np.ndarray]:
    """Draw trajectories from the model's quantiles.

    Each cell follows its quantiles, and the Gaussian copula of
    `coupling` (a `nowcastutils.trajectories.fit_coupling` record) joins
    the cells (`couple`); with none, every cell draws its own level. With
    `views`, the groups are a block's views: each place's quantiles are
    taken from the view that forecasts it (`_owned`) and the block is
    coupled once, so one fit joins every place. Runs on a CUDA or Apple
    GPU when torch sees one.

    Parameters
    ----------
    groups : sequence of Series
        The groups of series.
    horizon : int
        Steps to draw.
    n_samples : int
        Trajectories.
    seed : int
        Seed for the uniform draws.
    checkpoint : Checkpoint, optional
        The fine-tuned checkpoint (`finetuned_adapter`) to load into
        Chronos-3. The pretrained model by default.
    known : mapping, optional
        Quantiles predicted ahead (`prefetch`), used where they hold a
        group.
    coupling : mapping, optional
        The copula's fit, `rho` and `s`; none (independence) by default.
    views : BlockViews, optional
        The block's views and its places, when `groups` are the views of
        one block.

    Returns
    -------
    list of numpy.ndarray
        Draws, `[n_samples, V, horizon]` per group, or the block's one
        with `views`.

    Raises
    ------
    ImportError
        If Chronos-3 is not installed (`uv sync --group chronos`).
    FileNotFoundError
        If the checkpoint's release has no such asset.
    ConnectionError
        If GitHub cannot be reached.
    ValueError
        If the release holds another checkpoint or adapter.
    """
    start = time.monotonic()
    pipeline = _chronos(checkpoint)
    levels = np.asarray(pipeline.quantiles, dtype=float)
    fit = dict(coupling) if coupling else fit_coupling(np.empty((0, 0, 2)))
    rng = np.random.default_rng(seed)
    native = _native(
        pipeline, groups, horizon, known, report=_passes_logged("Chronos-3")
    )  # [V, horizon, Q]
    if views is not None:
        parts = [np.moveaxis(q, -1, 0) for q in native]  # [Q, V, horizon]
        native = [np.moveaxis(_owned(parts, *views), 0, -1)]
    out = []
    for q in native:
        own = int(rng.integers(0, 2**31 - 1))
        out.append(couple(q, levels, fit, n_samples, own))
    log.info(
        "Chronos-3: %d views, draws done in %.1f s",
        len(groups),
        time.monotonic() - start,
    )
    return out


@dataclass(frozen=True)
class LagPattern:
    """Groups of lags, each given to Chronos-3 as one series.

    A group's series is each step's latest count within the group, so
    every step keeps its latest count whatever days the releases fall on.

    Attributes
    ----------
    starts : tuple of int
        The first lag of each group, from 0 and increasing. The last group
        runs to the last lag.
    """

    starts: tuple[int, ...]

    def __post_init__(self) -> None:
        """Check the groups."""
        if self.starts[:1] != (0,) or any(
            b <= a for a, b in pairwise(self.starts)
        ):
            raise ValueError(
                f"lag pattern: starts {self.starts} must increase from 0"
            )

    def bands(self, lags: int) -> list[tuple[int, int]]:
        """Return each series' first and last lag, of `lags` lags."""
        starts = [d for d in self.starts if d < lags]
        return [(a, b - 1) for a, b in pairwise([*starts, lags])]

    def series(self, partial: np.ndarray) -> np.ndarray:
        """Return the series of lags `[L, T, D]`, `[L, T, bands]`."""
        out = []
        for first, last in self.bands(partial.shape[2]):
            row = partial[:, :, first]
            for d in range(first + 1, last + 1):
                cell = partial[:, :, d]
                row = np.where(np.isnan(cell), row, cell)
            out.append(row)
        return np.stack(out, axis=2)


LOW_MEMORY: Final = ("widening", "equal", "tail")
"""The low memory options (`low_memory_pattern`). Training groups the lags
of some of its blocks by them (`finetune.chronos.draw_lag_pattern`)."""


TAIL_SHARE: Final = 0.5
"""The share of lags the `tail` option keeps a series each by default."""


def low_memory_pattern(option: str, lags: int) -> LagPattern:
    """Return the groups a low memory option makes of `lags` lags.

    `widening` doubles each group's width (1, 2, 4, ...), so short lags
    keep the most detail. `equal` has groups of one width, about the square
    root of the lags: a week at 43 daily lags. `tail` keeps the first half
    of the lags a series each and groups the rest as one; `tail:0.25`
    keeps the first quarter, and so on for any share between 0 and 1. At
    43 lags the three give 6, 7 and 23 series. Training draws the share
    `tail` keeps (`lag_patterns` in the release layer).

    Raises
    ------
    ValueError
        For any other option or share.
    """
    name, given, share = option.partition(":")
    if given and name == "tail":
        try:
            kept_share = float(share)
        except ValueError:
            kept_share = 0.0
        if not 0 < kept_share < 1:
            raise ValueError(
                f"low_memory option {option!r}: the share of lags kept must "
                "be between 0 and 1"
            )
    else:
        kept_share = TAIL_SHARE
    if option == "widening":
        starts = [2**k - 1 for k in range(lags.bit_length())]
        if lags == 2:
            starts = [0]
    elif option == "equal":
        starts = list(range(0, lags, max(min(2, lags), round(lags**0.5))))
    elif name == "tail":
        kept = max(0, min(math.ceil(lags * kept_share), lags - 2))
        starts = list(range(kept + 1))
    else:
        raise ValueError(
            f"no low_memory option {option!r}: {', '.join(LOW_MEMORY)}"
        )
    return LagPattern(tuple(d for d in starts if d < lags))


def _pattern(
    low_memory: str | LagPattern | None, lags: int
) -> LagPattern | None:
    """Return the groups `low_memory` makes of `lags` lags, None for none."""
    if isinstance(low_memory, str):
        return low_memory_pattern(low_memory, lags)
    return low_memory


def layout_block(
    tri: HubTriangle,
    layout: str,
    places: Sequence[str],
    start: int,
    low_memory: str | LagPattern | None = None,
) -> Series:
    """Return the one block of every place's series, split at `start`.

    Parameters
    ----------
    tri : HubTriangle
        The hub target by place, step and lag.
    layout : str
        One of `LAYOUTS`.
    places : sequence of str
        Places, in the order of `tri`.
    start : int
        Steps of context, the first `start` steps of `tri`.
    low_memory : str or LagPattern, optional
        One of `LOW_MEMORY`, or groups of lags, for fewer lag series in the
        ragged layout; every lag by default. Each series is named by its
        group's first lag.

    Returns
    -------
    Series
        The targets' context, the places (`places`), the place of each
        target row (`target_places`, indices into `places`), and for
        `ragged` each place's lag series as past and future covariates.
    """
    target = tri.final[:, :start]
    target_places = list(range(len(places)))
    if layout == "complete":
        return {
            "target": target,
            "places": list(places),
            "target_places": target_places,
        }
    n_lags = tri.partial.shape[2]
    pattern = _pattern(low_memory, n_lags)
    lags = (
        list(range(n_lags))
        if pattern is None
        else [first for first, _ in pattern.bands(n_lags)]
    )
    names = [f"{p}_lag_{d}" for p in places for d in lags]
    cells = tri.partial if pattern is None else pattern.series(tri.partial)
    cells = cells.transpose(0, 2, 1).reshape(len(names), -1)
    return {
        "target": target,
        "past_covariates": dict(zip(names, cells[:, :start], strict=True)),
        "future_covariates": dict(zip(names, cells[:, start:], strict=True)),
        "places": list(places),
        "target_places": target_places,
    }


BLOCK_LIMIT_ENV: Final = "CHRONOS_BLOCK_LIMIT"
"""The environment variable that sets the forecasts' block limit in place
of the workflow's `forecast.block_limit` (`forecast_block_limit`)."""


def forecast_block_limit() -> int | None:
    """Return the block limit forecasts use, None for none.

    `CHRONOS_BLOCK_LIMIT` when set, else the workflow's
    `forecast.block_limit` (workflow/config.yaml), `none` by default:
    forecasts hold every series in one block, as memory allows, whatever
    training's `finetune.block_limit`. A number cuts a block over it into
    training's views (`block_views`). None too with no workflow
    configuration to read, as in an installed package.
    """
    env = os.environ.get(BLOCK_LIMIT_ENV)
    if env:
        return None if env.lower() == "none" else int(env)
    from nowcastfoundation.finetune import chronos as ft

    path = ft.ROOT / "workflow" / "config.yaml"
    if not path.is_file():
        return None
    import yaml

    value = (yaml.safe_load(path.read_text()).get("forecast") or {}).get(
        "block_limit"
    )
    if value is None or str(value).lower() == "none":
        return None
    return int(value)


def _zones(places: Sequence[str]) -> list[str]:
    """Return the places that are zones of a province in `places`."""
    return [p for p in places if p.count("-") >= 2 and province_of(p) in places]


def block_views(
    places: Sequence[str], cap: int
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return the views of a block's places, at most `cap` places each.

    Each view is its places and the places it forecasts; every place is
    forecast by exactly one view. Within `cap`, the whole block. Over it,
    training's `finetune.chronos.system_views`: the top is the country
    with its provinces, or the country alone if they do not fit, and
    forecasts its places; each province with as many of its zones as fit
    forecasts those zones, and its first view forecasts the province when
    the top does not hold it. A block with no zones is the country alone
    and the country with as many places as fit. Every place is its own
    series of the task; nothing is summed. `cap` is at least 2.
    """
    places = tuple(places)
    if len(places) <= cap:
        return [(places, places)]
    zones = _zones(places)
    tops = [p for p in places if p not in zones]
    country = tops[0]
    if zones:
        top = tuple(tops) if len(tops) <= cap else (country,)
        trees = [
            (p, [z for z in zones if province_of(z) == p]) for p in tops[1:]
        ]
    else:
        top = (country,)
        trees = [(country, tops[1:])]
    out: list[tuple[tuple[str, ...], tuple[str, ...]]] = [(top, top)]
    step = cap - 1
    for total, members in trees:
        if not members and total not in top:
            out.append(((total,), (total,)))
        for i in range(0, len(members), step):
            chunk = tuple(members[i : i + step])
            first = i == 0 and total not in top
            out.append(((total, *chunk), (total, *chunk) if first else chunk))
    return out


def _sub(
    tri: HubTriangle, places: Sequence[str], view: Sequence[str]
) -> HubTriangle:
    """Return `tri`'s rows of the places of `view`."""
    at = [list(places).index(p) for p in view]
    return replace(tri, final=tri.final[at], partial=tri.partial[at])


def _owned(
    parts: Sequence[np.ndarray],
    views: Sequence[tuple[tuple[str, ...], tuple[str, ...]]],
    places: Sequence[str],
) -> np.ndarray:
    """Return each place's draws from the view that forecasts it.

    Rows as one block of `places`, its count rows.
    """
    n, _, h = parts[0].shape
    out = np.zeros((n, len(places), h))
    for (view, mine), draws in zip(views, parts, strict=True):
        for p in mine:
            out[:, list(places).index(p)] = draws[:, view.index(p)]
    return out


def active_places(
    places: Sequence[str],
    tri: HubTriangle,
    cases: int,
    weeks: int,
    recent_weeks: int,
    source: str,
    most: int | None = None,
) -> set[str]:
    """Return the active zones.

    A zone is active with at least `cases` cases in the last `weeks`
    weeks and at least one in the last `recent_weeks` weeks (0: no such
    rule), as reported at the latest release, over the steps that end
    with its cut-off. With `most`, only the `most` zones with the most
    cases in the last `weeks` weeks (the first in `places` on a tie).
    """
    days = step_days(source)
    end = tri.last + 1

    def total(n_weeks: int) -> np.ndarray:
        start = max(0, end - -(-n_weeks * 7 // days))
        return np.nansum(tri.final[:, start:end], axis=1)

    window = total(weeks)
    lately = total(recent_weeks) if recent_weeks else np.ones(len(places))
    at = {p: i for i, p in enumerate(places)}
    active = [
        z
        for z in _zones(places)
        if window[at[z]] >= cases and lately[at[z]] >= 1
    ]
    if most is not None:
        active = sorted(active, key=lambda z: -window[at[z]])[:most]
    return set(active)


def active_views(
    places: Sequence[str], active: Collection[str], cap: int | None
) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Return the views of a block whose joint block holds active zones.

    The joint block is the country, every province and the `active`
    zones (cut into `block_views` over `cap`). Each province has a block
    of itself and all its zones (cut into chunks of zones under the
    province over `cap`, as training cuts), which forecasts its zones not
    in the joint block. Every place is forecast by exactly one view.
    """
    places = tuple(places)
    zones = _zones(places)
    rest = [z for z in zones if z not in active]
    if not rest:
        return block_views(places, cap) if cap else [(places, places)]
    main = tuple(p for p in places if p not in rest)
    out = block_views(main, cap) if cap else [(main, main)]
    step = max(1, cap - 1) if cap else len(zones)
    for province in dict.fromkeys(province_of(z) for z in zones):
        own = [z for z in zones if province_of(z) == province]
        for i in range(0, len(own), step):
            chunk = tuple(own[i : i + step])
            mine = tuple(z for z in chunk if z in rest)
            if mine:
                out.append(((province, *chunk), mine))
    return out


BASELINENOWCAST_DELAY: Final = 40
"""The daily port's longest delay $D$ in days, capped by the history,
where a zone is nowcast by it (`ZONE_NOWCAST`)."""

ZONE_NOWCASTS: Final = ("baselinenowcast",)
"""The ways a zone's days to the cut-off may be nowcast for the
baselinenowcast models (`ZONE_NOWCAST`)."""

ZONE_NOWCAST: Final = "baselinenowcast"
"""How a zone's days to the cut-off are nowcast for the baselinenowcast
models (`baselinenowcast_draws`): `baselinenowcast`, the daily port of
baselinenowcast on the zone's own releases. `randomwalknowcast` walks
the task's places, which holds no zone."""


def _walked(task: ForecastTask, places: Sequence[str]) -> ForecastTask:
    """Return the task `randomwalknowcast` nowcasts for `places`.

    The country, where not a task place, is the sum of its provinces by
    sample (`_by_place`), unless the provinces are more than one
    breakdown of it (`_breakdowns`): then it is walked as its own series.
    """
    own = NATIONAL in places and NATIONAL not in task.locations
    if own and _breakdowns(task):
        return replace(task, locations=(NATIONAL, *task.locations))
    return task


def _by_place(
    x: np.ndarray, task: ForecastTask, places: Sequence[str]
) -> np.ndarray:
    """Return the walk's draws `[S, L, D]` of `task` by `places`.

    The country, not walked, is the sum of its provinces by sample; any
    other place not walked, a zone, has none (NaN).
    """
    out = np.full((x.shape[0], len(places), x.shape[2]), np.nan)
    for j, loc in enumerate(task.locations):
        if loc in places:
            out[:, list(places).index(loc)] = x[:, j]
    kids = [
        j for j, loc in enumerate(task.locations) if parent(loc) == NATIONAL
    ]
    if NATIONAL in places and NATIONAL not in task.locations and kids:
        out[:, list(places).index(NATIONAL)] = x[:, kids].sum(axis=1)
    return out


def _zone_draws(
    tri: HubTriangle,
    zones: Sequence[tuple[int, str]],
    task: ForecastTask,
    stream: str,
    draws: np.ndarray,
    final: np.ndarray,
) -> None:
    """Nowcast each zone's days to the cut-off with the daily port.

    Each zone's daily triangle at the cut-off (`round(3 * D)` days,
    $D$ = `BASELINENOWCAST_DELAY` capped by the history) is nowcast from
    its own releases by `task.n_samples` of baselinenowcast's draws,
    keyed from the task's `stream`, into `draws` and their median into
    `final`. A zone too sparse to fill the chain ladder keeps its
    reported counts.
    """
    import jax

    from nowcastbaselines.baselinenowcast import baselinenowcast
    from nowcastbaselines.baselinenowcast.triangle import daily_triangle

    history = _rows(task.daily_history, task.zone_daily_history)
    assert history is not None
    cutoff = as_date(str(task.cutoff)[:10])
    at = tri.times.index(cutoff.isoformat())
    have = (cutoff - as_date(str(history["onset_date"].min()))).days + 1
    delay = min(BASELINENOWCAST_DELAY, have // 3)
    if delay < 3:
        raise ModelUnavailableError(f"{have} days of releases are too few")
    rows = min(3 * delay, at + 1)
    key = jax.random.key(
        int(task.rng(stream, "baselinenowcast").integers(0, 2**31 - 1))
    )
    for i, place in zones:
        cells, mask = daily_triangle(history, place, cutoff, rows, delay)
        try:
            nowcast = baselinenowcast(
                cells,
                mask,
                key=jax.random.fold_in(key, i),
                draws=task.n_samples,
            )
        except ValueError:
            # Too sparse to fill the chain ladder (only 0s reported
            # recently): the zone keeps its reported counts.
            continue
        drawn = np.asarray(nowcast, np.float64)
        draws[:, i, at - rows + 1 : at + 1] = drawn
        final[i, at - rows + 1 : at + 1] = np.median(drawn, axis=0)


def baselinenowcast_draws(
    tri: HubTriangle, places: Sequence[str], task: ForecastTask, stream: str
) -> tuple[HubTriangle, np.ndarray]:
    """Return `tri` with each place's days to the cut-off nowcast, and draws.

    Each place's days to the cut-off are `task.n_samples` of
    `randomwalknowcast`'s draws of blocks of one day
    (`RandomWalkNowcast.daily_nowcast`), from the first day a draw
    differs from the reported count; the country, where not a task
    place, is the sum of its provinces by sample (`_walked`). A zone is
    nowcast as `ZONE_NOWCAST` says, from the task's `stream`
    (`_zone_draws`). The draws, `[S, L, T]`, are the counts with those
    days replaced by the draws, and `tri`'s counts on those days are
    their median, the context Chronos-3 forecasts on; the 7-day targets
    to the cut-off are the walk's 7-day draws (`seven_day_nowcast`).
    """
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    if task.daily_history is None or task.daily_history.empty:
        raise ModelUnavailableError(
            "the baselinenowcast model needs daily releases"
        )
    final = tri.final.copy()
    draws = np.broadcast_to(final, (task.n_samples, *final.shape)).copy()
    walked = _walked(task, places)
    days, got = RandomWalkNowcast().daily_nowcast(walked)
    x = _by_place(got, walked, places)
    have = [k for k, d in enumerate(days) if d in tri.times]
    at = np.array([tri.times.index(days[k]) for k in have], dtype=int)
    x = x[:, :, have]
    for i, place in enumerate(places):
        if is_zone(place) or np.isnan(x[:, i]).all():
            continue
        # The days nowcast: from the first a draw differs from the
        # count reported.
        moved = (x[:, i] != tri.final[i, at][None, :]).any(axis=0)
        if not moved.any():
            continue
        t = at[int(np.argmax(moved)) :]
        drawn = x[:, i, int(np.argmax(moved)) :]
        draws[:, i, t] = drawn
        final[i, t] = np.median(drawn, axis=0)
    zones = [(i, p) for i, p in enumerate(places) if is_zone(p)]
    if zones:
        assert ZONE_NOWCAST in ZONE_NOWCASTS
        _zone_draws(tri, zones, task, stream, draws, final)
    return replace(tri, final=final), draws


BREAKDOWN_MARGIN: Final = 1.05
"""How many times the country's count its provinces' must exceed to be
more than one breakdown of it (`_breakdowns`). A tree's provinces sum to
at most the country, which may hold cases with no province; two
breakdowns sum to about twice it."""


def _breakdowns(task: ForecastTask) -> bool:
    """Return whether the task's provinces count the country more than once.

    So they are not a tree: Germany's joint task holds its states and its
    age groups, each summing to it. Read from the latest release, where
    the provinces' counts sum to more than the country's own by over
    `BREAKDOWN_MARGIN`.
    """
    daily = task.daily_history
    if daily is None or daily.empty:
        return False
    last = daily.loc[daily["vintage"] == daily["vintage"].max()]
    counts = last.groupby("location")["observed"].sum()
    country = float(counts.get(NATIONAL, 0))
    kids = [loc for loc in task.locations if parent(loc) == NATIONAL]
    return (
        country > 0
        and float(counts.reindex(kids).sum()) > BREAKDOWN_MARGIN * country
    )


def seven_day_nowcast(
    task: ForecastTask, places: Sequence[str], tri: HubTriangle
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return `randomwalknowcast`'s 7-day nowcast to the cut-off.

    The 7-day sums ending on each day are its blocks of 7 days ending on
    each weekday, each with its own observation model
    (`RandomWalkNowcast.rolling_nowcast`). The targets are its draws, as
    it gives them: of those sums, or of hub weeks
    (`RandomWalkNowcast.weekly_nowcast`) where every target is a hub
    week. The country, where not a task place, is the sum of its
    provinces by sample, unless the provinces are more than one
    breakdown of it (`_breakdowns`): then it is walked as its own
    series. A zone has none (NaN).

    Returns
    -------
    tuple
        The median 7-day sum ending on each day of `tri`, `[L, T]`, NaN
        where there is none, and the draws of each of the task's targets
        to the cut-off, `[S, L]`, rounded as `randomwalknowcast`'s.
    """
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    task = _walked(task, places)
    walk = RandomWalkNowcast()
    days, draws = walk.rolling_nowcast(task)
    ends = pd.to_datetime(list(task.target_end_dates))
    labels, values = days, draws
    if (ends.day_of_week == HUB_WEEKDAY).all():
        labels, values = walk.weekly_nowcast(task)

    def own(x: np.ndarray) -> np.ndarray:
        return _by_place(x, task, places)

    context = np.full(tri.final.shape, np.nan)
    median = np.median(own(draws), axis=0)
    for k, day in enumerate(days):
        if day in tri.times:
            context[:, tri.times.index(day)] = median[:, k]
    targets = own(np.maximum(np.round(values), 0.0))
    cutoff = str(task.cutoff)[:10]
    wanted = set(task.target_end_dates)
    return context, {
        w: targets[:, :, i]
        for i, w in enumerate(labels)
        if w <= cutoff and w in wanted
    }


BASELINENOWCAST_CACHE_ENV: Final = "BASELINENOWCAST_CACHE"
"""The environment variable naming the folder the baselinenowcast models'
nowcasts are kept in (`cached_nowcast`), shared by processes and
checkpoints; unset, they are kept in memory only."""

NOWCAST_MEMORY: Final = 256 * 2**20
"""Most bytes of nowcasts a process holds in memory (`cached_nowcast`):
enough for the tasks of a German chunk of dates (`GERMANY_CHUNK`), so its
prefetch and its forecasts share them."""

_NOWCASTS: dict[str, dict[str, np.ndarray]] = {}
"""The nowcasts held in memory by key, oldest used first."""


def clear_nowcasts() -> None:
    """Forget the nowcasts held in memory (`cached_nowcast`)."""
    _NOWCASTS.clear()


def _hash_value(h: Any, value: Any) -> None:
    """Add `value` to the hash `h` by its contents."""
    if isinstance(value, pd.DataFrame):
        h.update(
            repr((list(value.columns), list(map(str, value.dtypes)))).encode()
        )
        try:
            rows = pd.util.hash_pandas_object(value, index=True).to_numpy()
            h.update(rows.tobytes())
        except TypeError:
            h.update(value.to_csv().encode())
    elif isinstance(value, np.ndarray):
        h.update(repr((value.dtype.str, value.shape)).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, Mapping):
        h.update(repr(sorted(value.items())).encode())
    else:
        h.update(repr(value).encode())


@cache
def _nowcast_code() -> str:
    """Return what the nowcast depends on past its inputs: code, versions.

    The source of the nowcast's functions here, the repository's modules
    they call (`nowcastutils.codekey`), the numpy and JAX versions, JAX's
    backend and random-number settings, and the machine type.
    """
    import inspect
    import platform

    import jax

    from nowcastutils import codekey

    files = codekey.module_files(
        [
            "nowcastbaselines.baselinenowcast",
            "nowcastbaselines.randomwalk",
            "nowcastutils.hierarchy",
            "nowcastutils.dates",
        ]
    )
    h = hashlib.sha256(codekey.digest(files).encode())
    for f in (
        baselinenowcast_draws,
        _zone_draws,
        _walked,
        _by_place,
        seven_day_nowcast,
        _pack,
        _unpack,
    ):
        h.update(inspect.getsource(f).encode())
    flags = [
        getattr(jax.config, k, None)
        for k in (
            "jax_default_prng_impl",
            "jax_enable_x64",
            "jax_threefry_partitionable",
        )
    ]
    h.update(
        repr(
            (
                np.__version__,
                jax.__version__,
                jax.default_backend(),
                flags,
                platform.machine(),
            )
        ).encode()
    )
    return h.hexdigest()


def nowcast_key(
    tri: HubTriangle, places: Sequence[str], task: ForecastTask, stream: str
) -> str:
    """Return the key of a baselinenowcast model's nowcast (`cached_nowcast`).

    A digest of all it depends on: the triangle, the places in order,
    every field of the task (its releases, cut-off, draws and seed among
    them), the stream and the seed drawn from it, how and over what
    delay zones are nowcast (`ZONE_NOWCAST`, `BASELINENOWCAST_DELAY`),
    `randomwalknowcast`'s settings, and the code (`_nowcast_code`).
    """
    from nowcastbaselines.randomwalk import RandomWalkNowcast

    h = hashlib.sha256(_nowcast_code().encode())
    for value in (tri.times, tri.final, tri.partial, tri.last, tuple(places)):
        _hash_value(h, value)
    for f in fields(task):
        h.update(f.name.encode())
        _hash_value(h, getattr(task, f.name))
    seed = int(task.rng(stream, "baselinenowcast").integers(0, 2**31 - 1))
    _hash_value(
        h,
        (
            stream,
            seed,
            ZONE_NOWCAST,
            BASELINENOWCAST_DELAY,
            repr(RandomWalkNowcast()),
        ),
    )
    return h.hexdigest()[:32]


def _pack(
    final: np.ndarray,
    draws: np.ndarray,
    seven: tuple[np.ndarray, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Return the nowcast as arrays, the draws by their nowcast days only.

    Elsewhere every draw is `final`'s count, bit for bit.
    """
    bits = np.dtype(f"u{draws.dtype.itemsize}")
    base = np.ascontiguousarray(final, dtype=draws.dtype)
    days = np.flatnonzero(
        (np.ascontiguousarray(draws).view(bits) != base.view(bits)).any(
            axis=(0, 1)
        )
    )
    labels = list(seven[1])
    shape = (draws.shape[0], final.shape[0], 0)
    return {
        "final": final,
        "days": days,
        "drawn": draws[:, :, days],
        "context": seven[0],
        "labels": np.array(labels, dtype=str),
        "targets": np.stack([seven[1][w] for w in labels], axis=-1)
        if labels
        else np.zeros(shape),
    }


def _unpack(
    packed: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Return `_pack`'s nowcast as new arrays: final, draws, 7-day."""
    final = np.array(packed["final"])
    drawn = packed["drawn"]
    draws = np.broadcast_to(final, (drawn.shape[0], *final.shape)).copy()
    draws[:, :, packed["days"]] = drawn
    targets = packed["targets"]
    seven = {
        str(w): np.array(targets[:, :, i])
        for i, w in enumerate(packed["labels"])
    }
    return final, draws, (np.array(packed["context"]), seven)


def _remember(key: str, packed: dict[str, np.ndarray]) -> None:
    """Hold a nowcast in memory, dropping the least recently used."""
    _NOWCASTS.pop(key, None)
    _NOWCASTS[key] = packed
    held = sum(a.nbytes for p in _NOWCASTS.values() for a in p.values())
    while held > NOWCAST_MEMORY and len(_NOWCASTS) > 1:
        oldest = next(iter(_NOWCASTS))
        held -= sum(a.nbytes for a in _NOWCASTS.pop(oldest).values())


def _read_nowcast(path: Path) -> dict[str, np.ndarray] | None:
    """Return a kept nowcast, or None where there is none to read."""
    try:
        with np.load(path, allow_pickle=False) as got:
            return {k: got[k] for k in got.files}
    except (OSError, ValueError, KeyError):
        return None


def _write_nowcast(path: Path, packed: Mapping[str, Any]) -> None:
    """Keep a nowcast in `path`, atomically; where it cannot, keep none."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("wb") as f:
            np.savez(f, **packed)
        tmp.replace(path)
    except OSError as err:
        log.warning("baselinenowcast: not kept in %s: %s", path.parent, err)
        tmp.unlink(missing_ok=True)


UNAVAILABLE: Final = ".unavailable"
"""The suffix of a cache folder's marker of a nowcast that cannot be made
(`cached_nowcast`), holding the `ModelUnavailableError`'s message."""


def _unavailable(path: Path | None) -> None:
    """Raise the error a kept marker records, if `path` has one."""
    if path is None:
        return
    try:
        message = path.with_suffix(UNAVAILABLE).read_text()
    except OSError:
        return
    raise ModelUnavailableError(message)


def _keep_unavailable(path: Path, err: ModelUnavailableError) -> None:
    """Keep the marker of a nowcast that cannot be made, atomically."""
    marker = path.with_suffix(UNAVAILABLE)
    tmp = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(str(err))
        tmp.replace(marker)
    except OSError as failed:
        log.warning("baselinenowcast: not kept in %s: %s", path.parent, failed)
        tmp.unlink(missing_ok=True)


def cached_nowcast(
    tri: HubTriangle,
    places: Sequence[str],
    task: ForecastTask,
    stream: str,
    prime: bool = False,
) -> tuple[HubTriangle, np.ndarray, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Return `baselinenowcast_draws` and `seven_day_nowcast` of a task.

    Neither depends on the model's weights, so each task and stream is
    nowcast once (`nowcast_key`): held in memory for the process's
    later calls (`NOWCAST_MEMORY`), and kept in the folder
    `BASELINENOWCAST_CACHE_ENV` names, if set, for other processes and
    checkpoints. Every call gets new arrays, the same, bit for bit, as
    nowcasting again. A nowcast the folder lacks is logged as a warning,
    as the workflow fits them before forecasting (`prime_nowcast`),
    unless `prime` says this call is that fit. One that cannot be made
    is kept in the folder as a marker (`UNAVAILABLE`), so later calls
    raise its `ModelUnavailableError` with no fit.

    Returns
    -------
    tuple
        `tri` with each place's days to the cut-off nowcast, the draws
        `[S, L, T]` (`baselinenowcast_draws`), and the 7-day nowcast
        (`seven_day_nowcast`).
    """
    key = nowcast_key(tri, places, task, stream)
    folder = os.environ.get(BASELINENOWCAST_CACHE_ENV)
    path = Path(folder) / f"{key}.npz" if folder else None
    packed = _NOWCASTS.get(key)
    if packed is None and path is not None:
        packed = _read_nowcast(path)
        if packed is None:
            _unavailable(path)
    if packed is None:
        if path is not None and not prime:
            log.warning(
                "baselinenowcast: %s of %s not in the cache, fitted here",
                stream,
                str(task.cutoff)[:10],
            )
        try:
            nowcast_tri, draws = baselinenowcast_draws(
                tri, places, task, stream
            )
            seven = seven_day_nowcast(task, places, nowcast_tri)
        except ModelUnavailableError as err:
            if path is not None:
                _keep_unavailable(path, err)
            raise
        packed = _pack(nowcast_tri.final, draws, seven)
        if path is not None:
            _write_nowcast(path, packed)
    _remember(key, packed)
    final, draws, seven = _unpack(packed)
    return replace(tri, final=final), draws, seven


def _walk_start(task: ForecastTask) -> str:
    """Return the earliest week `randomwalk` starts its walk from.

    It is read from the delay alone, so it exists where the walk has no
    spread.
    """
    walk = RandomWalk()
    snap = walk.snapshots(task)
    starts = start_weeks(snap, walk.settings)
    if starts.size == 0:
        # A sparse simulation can leave no place to walk from.
        raise ModelUnavailableError(
            f"randomwalk has no week to start from for {task.vintage}"
        )
    return str(snap.week_ends[int(starts.min())])


DAILY_COLUMNS: Final = ("location", "date", "sample", "value")
"""Columns of the daily trajectories (`FoundationModel.forecast_both`)."""


def _daily_frame(
    drawn: np.ndarray,
    tri: HubTriangle,
    start: int,
    places: Sequence[str],
    weeks: Sequence[str],
    base: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return each day of the target weeks from the daily count rows.

    A day past the context takes its count row's draw; an earlier day the
    count reported, or its draw in `base` (`[S, L, T]`) when given.
    `drawn` is `[S, V, horizon]`, the count rows first.
    """
    first = as_date(weeks[0]) - dt.timedelta(days=6)
    days = [t for t in tri.times if first <= as_date(t) <= as_date(weeks[-1])]
    n, n_loc = drawn.shape[0], len(places)
    cols = []
    for day in days:
        t = tri.times.index(day)
        final = (
            np.broadcast_to(tri.final[:, t], (n, n_loc))
            if base is None
            else base[:, :, t]
        )
        cols.append(drawn[:, :n_loc, t - start] if t >= start else final)
    values = np.stack(cols, axis=2)  # [S, L, D]
    return pd.DataFrame(
        {
            "location": np.repeat(list(places), n * len(days)),
            "date": np.tile(days, n * n_loc),
            "sample": np.tile(np.repeat(np.arange(1, n + 1), len(days)), n_loc),
            "value": values.transpose(1, 0, 2).reshape(-1),
        }
    )[list(DAILY_COLUMNS)]


def _rows(*tables: pd.DataFrame | None) -> pd.DataFrame | None:
    """Stack the tables that are there, None if none is."""
    there = [t for t in tables if t is not None and not t.empty]
    return pd.concat(there, ignore_index=True) if there else None


@dataclass
class FoundationModel:
    """Chronos-3 on one source and layout of the hub target's releases.

    Attributes
    ----------
    name : str
        Model name.
    source : str
        One of `SOURCES`, or `FROM_DATA` to read it from each task
        (`for_task`).
    layout : str
        One of `LAYOUTS`.
    checkpoint : Checkpoint or None
        The fine-tuned checkpoint Chronos-3 loads, or None for the
        pretrained model.
    sample : Sampler or None
        Draws the trajectories, Chronos-3 with `checkpoint` by default.
    stream : str or None
        The task's random stream the draws are seeded from, the model's
        name by default. Models given one stream draw the same random
        numbers (`nowcasteval.marginals.forecast_quantiles`).
    known : mapping or None
        the model's quantiles of tasks predicted ahead in few batched
        passes (`prefetch`); others are predicted when forecast.
    lags : int or None
        A fixed lag count $D$; None estimates it from each task's data
        (`lag_count`).
    coupling : bool
        Whether the model's cells are joined into trajectories by the
        Gaussian copula fitted per task from the model's own forecasts of
        the same block at the task's earlier releases (`_coupling_fit`),
        the default. False draws every cell on its own and forecasts no
        earlier release, as quantiles (`prefetch` with levels) need.
    copula_fit : dict or None
        The copula the latest forecast drew by (`_coupling_fit`'s
        record), or None before one; the submission writes it beside the
        forecast.
    copula : mapping or None
        A copula fit to draw by (a `fit_coupling` record, as `fit_copula`
        gives and the fit store keeps), in place of fitting it from the
        earlier releases: none of them is then forecast. Not part of the
        model's identity. None (the default) fits it per task.
    collect : list or None
        Private to `prefetch`: the groups a forecast would predict are
        added to it, and the forecast stops.
    baselinenowcast : bool
        The baselinenowcast model (a sensitivity analysis): each place's
        daily counts to the cut-off are first replaced by the median of
        baselinenowcast's nowcast draws (`baselinenowcast_draws`), and
        Chronos-3 forecasts from the day after the cut-off on those corrected
        counts. Each sample's
        nowcast days are a baselinenowcast draw. The 7-day sums to the
        cut-off are `randomwalknowcast`'s 7-day nowcast
        (`seven_day_nowcast`): its draws are the targets to the cut-off,
        and their median is the model's context of the 7-day sums, which
        it forecasts after the cut-off. Complete layout, daily source
        only.
    block_limit : int or None
        Most series in one block Chronos-3 predicts. None (the default)
        takes `forecast_block_limit`, by default none: every block is
        whole, whatever training's block limit. With a limit, a block
        over it is cut into training's views (`block_views`).
    active_zone_cases : int or None
        With a value, the task is two forecasts: a joint block of the
        country, every province and the active zones (at least this many
        cases in the last `active_zone_weeks` weeks and one in the last
        `active_zone_recent_weeks`, `active_places`), and a block per
        province of the province and all its zones, from which every
        other zone takes its forecast (`active_views`). With a block
        limit, the active zones are capped so the joint block fits it.
        None (the default): one block of every place.
    active_zone_weeks : int
        The weeks to the cut-off `active_zone_cases` counts over.
    active_zone_recent_weeks : int
        The weeks to the cut-off an active zone has a case in.
    window_days : int
        Days each target of the daily source sums: the days ending on its
        target end date, those past the context totalled by the
        aggregation head (`_head_windows`). 7 (the default) gives weekly
        totals and 7-day rolling sums, 3 gives 3-day totals or 3-day
        rolling sums, as the task's target end dates fall. Other lengths
        need the daily source and are not taken by baselinenowcast.
    truth_delay : int or None
        The study's truth delay $T$ in days, where known, as for the
        synthetic outbreaks. Lag series past it repeat each step's count
        $T$ days on (`stop_lags`), as the training blocks lay them out.
        None (the default) keeps every lag. Not in the repr, so the
        stored fits of models without it keep their keys.
    low_memory : str, LagPattern or None
        Give each place fewer lag series, to use less memory: one of
        `LOW_MEMORY` (`low_memory_pattern`), `tail` with the share of
        lags it keeps (`tail:0.25`), or groups of lags. The lag
        count and the last complete step do not depend on it. None (the
        default) gives every lag, and is then not in the repr, so the
        stored fits of models without it keep their keys.
    """

    name: str
    source: str
    layout: str
    checkpoint: Checkpoint | None = None
    sample: Sampler | None = field(default=None, repr=False)
    stream: str | None = field(default=None, repr=False)
    known: Known | None = field(default=None, repr=False, compare=False)
    lags: int | None = None
    coupling: bool = True
    copula_fit: dict[str, Any] | None = field(
        default=None, repr=False, compare=False
    )
    copula: Mapping[str, Any] | None = field(
        default=None, repr=False, compare=False
    )
    fit_only: bool = field(default=False, repr=False, compare=False)
    collect: list[tuple[Series, int]] | None = field(
        default=None, repr=False, compare=False
    )
    block_limit: int | None = None
    baselinenowcast: bool = False
    active_zone_cases: int | None = None
    active_zone_weeks: int = 8
    active_zone_recent_weeks: int = 4
    window_days: int = 7
    size: str = field(default_factory=backend3.size_setting)
    truth_delay: int | None = field(default=None, repr=False)
    low_memory: str | LagPattern | None = field(default=None, repr=False)
    reads_zones: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Check the settings; read the block limit from the environment."""
        _pattern(self.low_memory, 1)
        if self.baselinenowcast and (
            self.layout != "complete" or self.source not in ("daily", FROM_DATA)
        ):
            raise ValueError("baselinenowcast needs the complete layout, daily")
        if self.window_days < 1:
            raise ValueError(f"window_days of {self.window_days}, not >= 1")
        if self.window_days != 7 and (
            self.baselinenowcast or self.source not in ("daily", FROM_DATA)
        ):
            raise ValueError(
                f"window_days of {self.window_days} needs the daily source, "
                "without baselinenowcast"
            )

    def __repr__(self) -> str:
        """Return the dataclass's repr, with `low_memory` when it is set."""
        given = [f.name for f in fields(self) if f.repr]
        if self.low_memory is not None:
            given.append("low_memory")
        told = ", ".join(f"{name}={getattr(self, name)!r}" for name in given)
        return f"{type(self).__qualname__}({told})"

    def series_limit(self) -> int | None:
        """Return the most series in one block this model predicts.

        As `resolved_block_limit`: the checkpoint's training limit
        (`checkpoint_block_limit`) does not apply to forecasts.
        """
        return self.resolved_block_limit()

    def _head_windows(
        self,
        values: np.ndarray,
        steps: np.ndarray,
        times: Sequence[str],
        ends: Sequence[str],
        start: int,
        block: tuple[Any, Any, Sequence[str], bool],
        levels: np.ndarray | None,
        seed: int,
    ) -> None:
        """Put each target's total in `values` (`[S, L, W]`), in place.

        A target is the `window_days` days ending on its date in `ends`.
        Its total is its days to the context, as `steps` holds them
        (`[S, L, T]` on the days `times`), plus the aggregation head's
        total of its days past the context, every target a window of one
        pass (`backends.chronos3.window_quantiles`). The totals are drawn
        as the per-step forecasts are, by the copula (`couple`, the
        task's fit, `copula_fit`), or with `levels`, path `k` is the
        total's quantile at `levels[k]`.
        """
        groups, views, places, whole = block
        horizon = steps.shape[2] - start
        day = np.array([as_date(t).toordinal() for t in times])
        end = np.array([as_date(w).toordinal() for w in ends])
        within = (day[None, :] <= end[:, None]) & (
            day[None, :] > end[:, None] - self.window_days
        )  # [W, T]
        for w in range(len(ends)):
            values[:, :, w] = steps[:, :, :start][:, :, within[w, :start]].sum(
                axis=2
            )
        masks = within[:, start:]
        ahead = np.flatnonzero(masks.any(1))
        if not len(ahead):
            return
        pipeline = _chronos(self.checkpoint)
        at = np.asarray(
            pipeline.quantiles if levels is None else levels, dtype=float
        )
        parts = [
            np.moveaxis(np.asarray(q, dtype=float), -1, 0)  # [Q, V, K]
            for q in backend3.window_quantiles(
                pipeline, groups, horizon, masks[ahead], at
            )
        ]
        q = parts[0] if whole else _owned(parts, views, places)
        q = np.sort(np.maximum(q[:, : len(places)], 0.0), axis=0)
        if levels is None:
            fit = self.copula_fit or fit_coupling(np.empty((0, 0, 2)))
            n = values.shape[0]
            totals = couple(np.moveaxis(q, 0, -1), at, fit, n, seed)
        else:
            totals = q  # [K, L, W]: one path per level
        for j, w in enumerate(ahead.tolist()):
            values[:, :, w] += totals[:, :, j]

    def for_task(self, task: ForecastTask) -> FoundationModel:
        """Return the model with its source and lags for `task`.

        With `FROM_DATA`, the daily releases when the task has them, so one
        pass gives the daily counts and the 7-day target from its 7-day
        rows, else the weekly releases; a model with other than 7-day
        windows (`window_days`) needs the daily ones. A fixed source is
        kept. A task with a study `max_delay` $D$ (days) gives lags 0 to
        $D$, in the source's steps (weeks rounded up), unless the model
        fixes `lags`.
        """
        run = self
        if self.source == FROM_DATA:
            daily = (
                task.daily_history is not None and not task.daily_history.empty
            )
            if not daily and self.window_days != 7:
                raise ModelUnavailableError(
                    f"{self.name} sums {self.window_days}-day windows of "
                    f"daily releases, and the task for {task.vintage} has "
                    "none."
                )
            run = replace(self, source="daily" if daily else "weekly")
        if task.max_delay is not None and not run.lags:
            steps = -(-int(task.max_delay) // step_days(run.source))
            run = replace(run, lags=steps + 1)
        return run

    def prime_nowcast(self, task: ForecastTask) -> None:
        """Fit `task`'s baselinenowcast nowcast into the cache, if not kept.

        The nowcast `forecast_both` reads (`cached_nowcast`), made without
        Chronos-3's weights. Nothing for a model without baselinenowcast.
        """
        run = self.for_task(task)
        if not run.baselinenowcast:
            return
        rows, places, weeks = run._rows(task)
        tri = run._triangle(rows, places, weeks[-1])
        cached_nowcast(tri, places, task, run.stream or run.name, prime=True)

    @property
    def needs_snapshots(self) -> bool:
        """Whether the model reads release snapshots: `complete` does."""
        return self.layout == "complete"

    def forecast_both(
        self, task: ForecastTask
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the weekly and the daily trajectories of one draw.

        The weekly ones are `forecast`'s. The daily ones are the daily
        source's count rows, each day of the target weeks; empty for the
        weekly source.

        Parameters
        ----------
        task : ForecastTask
            The data and weeks to forecast. Its `target_history` and
            `zone_history` hold the weekly releases, its `daily_history`
            and `zone_daily_history` the daily ones, and its `zone_codes`
            the zones.

        Returns
        -------
        tuple of pandas.DataFrame
            The weekly trajectories, columns `location`, `target_end_date`,
            `sample`, `value`, for the country, the provinces and their
            zones, each its own series of the block, nothing summed or
            split; and the daily
            ones, columns `location`, `date`, `sample`, `value`.

        Raises
        ------
        ModelUnavailableError
            If the task has no releases of the source or fewer than two
            steps of context, or, for `complete`, no week `randomwalk`
            can start from.
        ImportError
            If Chronos-3 is not installed.
        FileNotFoundError
            If the fine-tuned checkpoint's release has no such asset.
        ConnectionError
            If GitHub cannot be reached.
        ValueError
            If the release holds another checkpoint or adapter.
        """
        return self._forecast_both(task)

    def _forecast_both(
        self, task: ForecastTask, levels: np.ndarray | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return `forecast_both`'s trajectories, or one path per level.

        With `levels`, path `k` is each target's quantile at `levels[k]`
        (`quantiles`): the sampler must give the model's native quantiles
        (`native_sampler`), and a baselinenowcast model's targets to the
        cut-off are the sample quantiles of all `task.n_samples` of its
        nowcast draws, whose median is also the model's context.
        """
        run = self.for_task(task)
        if run is not self:
            out = run._forecast_both(task, levels)
            self.copula_fit = run.copula_fit
            return out
        rows, places, weeks = self._rows(task)
        tri = self._triangle(rows, places, weeks[-1])
        start = tri.n_context
        nowcast = None
        seven = None
        if self.baselinenowcast:
            # Chronos-3 forecasts from the day after the cut-off, on the
            # median of baselinenowcast's nowcast draws; the samples'
            # nowcast days are the draws themselves.
            # Neither depends on the weights: made once a task and stream.
            tri, nowcast, seven = cached_nowcast(
                tri, places, task, self.stream or self.name
            )
            start = tri.times.index(str(task.cutoff)[:10]) + 1
            if levels is not None:
                # Quantiles, not draws: each target to the cut-off is the
                # sample quantile of every draw, not one draw per level.
                nowcast = np.quantile(nowcast, levels, axis=0)
                seven = (
                    seven[0],
                    {
                        w: np.quantile(v, levels, axis=0)
                        for w, v in seven[1].items()
                    },
                )
        elif self.layout == "complete":
            walk = _walk_start(task)
            if not tri.times[0] <= walk <= tri.times[-1]:
                raise ModelUnavailableError(
                    f"{self.name} starts from the randomwalk week {walk}, "
                    f"which the task for {task.vintage} has no "
                    f"{self.source} release of."
                )
            # The count of steps ending on or before the walk's week.
            start = int(np.searchsorted(tri.times, walk, side="right"))
        if start < 2:
            raise ModelUnavailableError(
                f"{self.name} needs two steps of context, and the task for "
                f"{task.vintage} has {max(start, 0)}."
            )
        if levels is not None:
            # One path per level from here on.
            task = replace(task, n_samples=len(levels))
        horizon = len(tri.times) - start
        seed = int(task.rng(self.stream or self.name).integers(0, 2**31 - 1))
        if horizon <= 0:
            # Every step of the target weeks is complete at the latest
            # release (the target ends at least the lag count before the
            # cut-off): the counts reported, with no forecast.
            start = len(tri.times)
            drawn = np.zeros((task.n_samples, len(places), 0))
            groups, views, whole = [], [], True
        else:
            # Zero-shot and fine-tuned models build the same block, the
            # zero-case places' lag rows included; only the weights differ.
            # A block over the block limit is cut into views.
            views = self._views(places, tri)
            laid = self._stopped(tri)
            groups = [
                {
                    **layout_block(
                        _sub(laid, places, view),
                        self.layout,
                        view,
                        start,
                        self.low_memory,
                    ),
                    "step_days": step_days(self.source),
                }
                for view, _ in views
            ]
            whole = len(views) == 1
            log.info(
                "%s: %d places, %d views, %d series, %d steps ahead, "
                "%d samples",
                self.name,
                len(places),
                len(views),
                sum(
                    len(g["target"]) + len(g.get("past_covariates") or {})
                    for g in groups
                ),
                horizon,
                task.n_samples,
            )
            sample = self.sample
            if sample is None:
                past = (
                    self._past_blocks(rows, places, tri, start, horizon, views)
                    if self.coupling and self.copula is None
                    else []
                )
                if self.collect is not None:
                    self.collect.extend(
                        (g, horizon)
                        for g in [*groups, *(b for p in past for b in p[0])]
                    )
                    raise _CollectedError
                coupling = self._coupling_fit(
                    past, horizon, seed, (views, places)
                )
                if self.fit_only:
                    raise _CollectedError
                sample = partial(
                    chronos_sampler,
                    checkpoint=self.checkpoint,
                    known=self.known,
                    views=None if whole else (views, places),
                    coupling=coupling,
                )
            parts = sample(groups, horizon, task.n_samples, seed)
            # the model's sampler puts the views back together itself, so
            # it returns one part; any sampler that returns one part per
            # view has them put together here.
            draws = (
                parts[0] if len(parts) == 1 else _owned(parts, views, places)
            )
            # Counts are not negative; the model's output is otherwise kept
            # as it is, not rounded.
            drawn = np.maximum(draws, 0.0)
        final = tri.final
        steps = (
            np.broadcast_to(final, (task.n_samples, *final.shape)).copy()
            if nowcast is None
            else nowcast.copy()
        )
        steps[:, :, start:] = drawn[:, : len(places)]
        week_of = np.array(
            tri.times
            if step_days(self.source) == 3
            else [_step("weekly", t).isoformat() for t in tri.times]
        )
        values = np.stack(
            [steps[:, :, week_of == w].sum(axis=2) for w in weeks], axis=2
        )
        if step_days(self.source) == 1:
            self._head_windows(
                values,
                steps,
                tri.times,
                weeks,
                start,
                (groups, views, places, whole),
                levels,
                seed,
            )
        if seven is not None:
            # A target to the cut-off is the 7-day nowcast's draw.
            for w, week in enumerate(weeks):
                got = seven[1].get(week)
                if got is not None:
                    have = ~np.isnan(got[0])
                    values[:, have, w] = got[:, have]
        n, n_loc = task.n_samples, len(places)
        weekly_out = pd.DataFrame(
            {
                "location": np.repeat(list(places), n * len(weeks)),
                "target_end_date": np.tile(weeks, n * n_loc),
                "sample": np.tile(
                    np.repeat(np.arange(1, n + 1), len(weeks)), n_loc
                ),
                "value": values.transpose(1, 0, 2).reshape(-1),
            }
        )[list(SAMPLE_COLUMNS)]
        if self.source != "daily":
            return weekly_out, pd.DataFrame(columns=list(DAILY_COLUMNS))
        return weekly_out, _daily_frame(
            drawn, tri, start, places, weeks, nowcast
        )

    def _rows(
        self, task: ForecastTask
    ) -> tuple[pd.DataFrame, tuple[str, ...], list[str]]:
        """Return the task's releases of the source, its places and weeks.

        Raises `ModelUnavailableError` with no releases of the source.
        """
        weekly = self.source == "weekly"
        base = task.target_history if weekly else task.daily_history
        zone = task.zone_history if weekly else task.zone_daily_history
        if base is None or base.empty:
            raise ModelUnavailableError(
                f"{self.name} needs the {self.source} releases, and the task "
                f"for {task.vintage} has none."
            )
        # Only the releases of the country and provinces, so a release
        # gives every place's lag cells or none.
        if zone is not None:
            zone = zone.loc[zone["vintage"].isin(set(base["vintage"]))]
        has_zones = zone is not None and task.zone_daily_history is not None
        zones = tuple(
            z
            for z in task.zone_codes
            if has_zones and province_of(z) in task.locations
        )
        rows = _rows(base, zone if zones else None)
        assert rows is not None
        places = (NATIONAL, *task.locations, *zones)
        weeks = list(task.target_end_dates)
        return rows, places, weeks

    def _triangle(
        self, rows: pd.DataFrame, places: Sequence[str], last_time: str
    ) -> HubTriangle:
        """Return the task's triangle, `lags` or `lag_count` lags wide.

        A binned source's lag count is the daily one in whole steps,
        capped by its history, as its training blocks take it.
        """
        k = step_days(self.source)
        daily = k == 3
        source = "daily" if daily else self.source
        full = hub_triangle(rows, source, places, last_time, all_lags=True)
        if not daily:
            # A fixed count is still no more than the history allows.
            lags = (
                min(self.lags, max(1, full.last - 1))
                if self.lags
                else lag_count(full, self.source)
            )
            return replace(full, partial=full.partial[:, :, :lags])
        # Two bins of context, as `lag_count` caps it in days.
        most = max(1, (full.last + 1) // k - 2)
        lags = min(
            self.lags if self.lags else -(-lag_count(full, source) // k), most
        )
        return self._binned(full, max(1, lags))

    def _binned(self, daily: HubTriangle, lags: int) -> HubTriangle:
        """Return a daily triangle in the source's steps, `lags` wide."""
        from nowcastfoundation.finetune import aggregate_triangle

        k = step_days(self.source)
        if daily.last < k - 1:
            raise ModelUnavailableError(
                f"{self.name} needs a whole {k}-day step to the cut-off"
            )
        cut = replace(daily, partial=daily.partial[:, :, : k * lags])
        return aggregate_triangle(cut, k, lags)

    def _grid(
        self,
        rows: pd.DataFrame,
        places: Sequence[str],
        last_time: str,
        lags: int,
    ) -> HubTriangle:
        """Return the source's triangle of `rows`, `lags` steps wide."""
        k = step_days(self.source)
        if k != 3:
            return hub_triangle(rows, self.source, places, last_time, lags)
        daily = hub_triangle(rows, "daily", places, last_time, k * lags)
        return self._binned(daily, lags)

    def _stopped(self, tri: HubTriangle) -> HubTriangle:
        """Return `tri` with its lags past `truth_delay` held, if known."""
        if self.truth_delay is None:
            return tri
        return stop_lags(tri, self.truth_delay, step_days(self.source))

    def _views(
        self, places: Sequence[str], tri: HubTriangle
    ) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
        """Return the block's views.

        With an active-zone rule, the joint and province blocks
        (`active_views`); else one block. With a block limit
        (`resolved_block_limit`), a block over it is cut into training's
        views and the joint block holds the most active zones that fit.
        A place's series are its count row and, for `ragged`, its lag
        series.
        """
        per = 1 + self._lag_series(tri)
        limit = self.resolved_block_limit()
        cap = None if limit is None else max(2, limit // per)
        if self.active_zone_cases is not None:
            tops = len(places) - len(_zones(places))
            active = active_places(
                places,
                tri,
                self.active_zone_cases,
                self.active_zone_weeks,
                self.active_zone_recent_weeks,
                self.source,
                most=None if cap is None else max(0, cap - tops),
            )
            return active_views(places, active, cap)
        if cap is None or len(places) <= cap:
            return [(tuple(places), tuple(places))]
        return block_views(places, cap)

    def _lag_series(self, tri: HubTriangle) -> int:
        """Return the lag series each place is given."""
        if self.layout != "ragged":
            return 0
        lags = int(tri.partial.shape[2])
        pattern = _pattern(self.low_memory, lags)
        return lags if pattern is None else len(pattern.bands(lags))

    def resolved_block_limit(self) -> int | None:
        """Return the block limit the model forecasts with, None for none.

        `block_limit` when set, else `forecast_block_limit`. Training's
        block limit, which a checkpoint's settings record, does not apply.
        """
        if self.block_limit is not None:
            return self.block_limit
        return forecast_block_limit()

    def lag_count(self, task: ForecastTask) -> int:
        """Return the lag count the model gives `task`'s block."""
        if (run := self.for_task(task)) is not self:
            return run.lag_count(task)
        rows, places, weeks = self._rows(task)
        return int(self._triangle(rows, places, weeks[-1]).partial.shape[2])

    def block_sizes(self, task: ForecastTask) -> pd.DataFrame:
        """Return the size of each view the model predicts for `task`.

        Parameters
        ----------
        task : ForecastTask
            The task.

        Returns
        -------
        pandas.DataFrame
            One row per view: `view` (its index), `part` (`joint` for the
            views forecasting the country or a province, else `zones`),
            `places`, `forecasts` (the places it forecasts),
            `target_rows` (count rows), `lag_series` (for `ragged`) and
            `series`.
        """
        if (run := self.for_task(task)) is not self:
            return run.block_sizes(task)
        rows, places, weeks = self._rows(task)
        tri = self._triangle(rows, places, weeks[-1])
        lags = self._lag_series(tri)
        per = 1
        joint = {p for p in places if p.count("-") < 2}
        out = []
        for i, (view, mine) in enumerate(self._views(places, tri)):
            target_rows = per * len(view)
            out.append(
                {
                    "view": i,
                    "part": "joint" if set(mine) & joint else "zones",
                    "places": len(view),
                    "forecasts": len(mine),
                    "target_rows": target_rows,
                    "lag_series": lags * len(view),
                    "series": target_rows + lags * len(view),
                }
            )
        return pd.DataFrame(out)

    def _past_blocks(
        self,
        rows: pd.DataFrame,
        places: Sequence[str],
        tri: HubTriangle,
        start: int,
        horizon: int,
        views: Sequence[tuple[tuple[str, ...], tuple[str, ...]]],
    ) -> list[tuple[list[Series], np.ndarray]]:
        """Return the block at each earlier release, with what matured.

        Each block (at `coupling_releases`) is built as the task's is,
        from releases up to its own, and cut into the task's `views`.
        It comes with its targets' values at the task's release, NaN
        where not yet final (`n_context`).
        """
        offset = tri.last - start
        lags = int(tri.partial.shape[2])
        now = tri.final
        index = {t: i for i, t in enumerate(tri.times)}
        width = step_days(self.source)
        ahead = start + horizon - 1 - tri.last
        out = []
        for v in coupling_releases(rows["vintage"]):
            sub = rows.loc[rows["vintage"].astype(str).str[:10] <= v]
            cut = _step(self.source, str(sub["cutoff"].max()))
            end = cut + dt.timedelta(days=width * max(ahead, 0))
            # A release before any of the places reported has no block.
            if not sub["location"].isin(places).any():
                continue
            if width == 3:
                # A release before a whole 3-day step has no block.
                mine = sub.loc[sub["location"].isin(places), "onset_date"]
                if (cut - as_date(str(mine.min()))).days < width - 1:
                    continue
            earlier = self._stopped(
                self._grid(sub, places, end.isoformat(), lags)
            )
            first = earlier.last - offset
            if first < 2 or first + horizon != len(earlier.times):
                continue
            at = index.get(earlier.times[first])
            if at is None:
                continue
            steps = at + np.arange(horizon)
            ok = steps < tri.n_context
            if not ok.any():
                continue
            seen = np.full((now.shape[0], horizon), np.nan)
            seen[:, ok] = now[:, steps[ok]]
            blocks: list[Series] = [
                {
                    **layout_block(
                        _sub(earlier, places, view),
                        self.layout,
                        view,
                        first,
                        self.low_memory,
                    ),
                    "step_days": step_days(self.source),
                }
                for view, _ in views
            ]
            out.append((blocks, seen))
        return out

    def _coupling_fit(
        self,
        past: Sequence[tuple[Sequence[Series], np.ndarray]],
        horizon: int,
        seed: int,
        views: BlockViews,
    ) -> dict[str, Any]:
        """Return the copula's fit for one task, and keep its record.

        `fit_coupling` fits the Gaussian copula from normal scores
        (`pit_scores`) of the model's quantiles of the earlier blocks
        (`past`), each put back together from its `views` as the task's
        draws are (`_owned`), against what matured of them, with the
        scores' uniforms seeded from the task's own seed. Without
        `coupling`, or with no earlier block, the fit is independence.
        The record is kept as `copula_fit`.
        """
        if self.coupling and self.copula is not None:
            fit = dict(self.copula)
            log.info(
                "%s copula: rho %.2f, s %.2f from %d earlier releases, stored",
                self.name,
                fit["rho"],
                fit["s"],
                fit["n_origins"],
            )
            self.copula_fit = fit
            return fit
        if not self.coupling or not past:
            fit = fit_coupling(np.empty((0, 0, 2)))
            self.copula_fit = fit
            return fit
        start = time.monotonic()
        pipeline = _chronos(self.checkpoint)
        levels = np.asarray(pipeline.quantiles, dtype=float)
        flat = [b for p in past for b in p[0]]
        log.info(
            "%s copula: forecasting %d earlier releases (%d blocks)",
            self.name,
            len(past),
            len(flat),
        )
        native = _native(
            pipeline,
            flat,
            horizon,
            self.known,
            report=_passes_logged(f"{self.name} copula"),
        )
        log.info(
            "%s copula: earlier releases forecast in %.1f s",
            self.name,
            time.monotonic() - start,
        )
        n_views = len(views[0])
        quantiles = []
        for k in range(len(past)):
            # [Q, rows, horizon] per view, put together as one block.
            parts = [
                np.moveaxis(q, -1, 0)
                for q in native[k * n_views : (k + 1) * n_views]
            ]
            quantiles.append(np.moveaxis(_owned(parts, *views), 0, -1))
        observed = np.stack([seen for _, seen in past])
        rng = np.random.default_rng([seed, 1])
        fit = fit_coupling(
            pit_scores(np.stack(quantiles), levels, observed, rng)
        )
        log.info(
            "%s copula: rho %.2f, s %.2f from %d earlier releases, "
            "%.1f s in all",
            self.name,
            fit["rho"],
            fit["s"],
            fit["n_origins"],
            time.monotonic() - start,
        )
        self.copula_fit = fit
        return fit

    def forecast(self, task: ForecastTask) -> pd.DataFrame:
        """Return trajectories of every hub target in the task.

        The weekly part of `forecast_both`, which says what is raised.
        """
        return self.forecast_both(task)[0]

    def quantiles(
        self, task: ForecastTask, levels: Sequence[float]
    ) -> pd.DataFrame:
        """Return the model's own quantiles where each target is one step.

        Each week of the weekly source is one of the model's steps, so its
        quantiles are the model's own at `levels`, which its pipeline
        interpolates between its training levels (`native_sampler`).
        They pass through `forecast` as one trajectory per level; the only
        step after the draws, the floor at zero, is monotone, so
        trajectory `k` is the quantile at level `k`.
        A week of the daily source past the context is one window of the
        aggregation head, so it has a native quantile too. A
        baselinenowcast model's weeks to the cut-off are no model
        step: they are the sample quantiles of all `task.n_samples` of
        the walk's 7-day draws, as `randomwalknowcast`'s are, and
        the model's context is the median of those draws.

        Parameters
        ----------
        task : ForecastTask
            The data and weeks to forecast.
        levels : sequence of float
            Increasing quantile levels.

        Returns
        -------
        pandas.DataFrame
            Columns `location`, `target_end_date`, `quantile` and `value`.
        """
        at = np.asarray(levels, dtype=float)
        run = replace(
            self, sample=native_sampler(at, self.checkpoint, self.known)
        )
        out, _ = run._forecast_both(task, at)
        out["quantile"] = at[out["sample"].to_numpy() - 1]
        return out[["location", "target_end_date", "quantile", "value"]]

    def daily_quantiles(
        self, task: ForecastTask, levels: Sequence[float]
    ) -> pd.DataFrame | None:
        """Return the model's own quantiles of each day's count.

        The daily source's count rows: each day is one step, so it has a
        native quantile, from the same prediction (`known`) as the 7-day
        sums. A baselinenowcast model's days to the cut-off are the
        sample quantiles of all `task.n_samples` of baselinenowcast's
        draws.

        Parameters
        ----------
        task : ForecastTask
            The data and weeks to forecast.
        levels : sequence of float
            Increasing quantile levels.

        Returns
        -------
        pandas.DataFrame or None
            Columns `location`, `date`, `quantile` and `value`, or None
            for the weekly source, which has no daily counts.
        """
        if self.for_task(task).source != "daily":
            return None
        at = np.asarray(levels, dtype=float)
        run = replace(
            self, sample=native_sampler(at, self.checkpoint, self.known)
        )
        _, out = run._forecast_both(task, at)
        out["quantile"] = at[out["sample"].to_numpy() - 1]
        return out[["location", "date", "quantile", "value"]]


def native_sampler(
    levels: np.ndarray,
    checkpoint: Checkpoint | None = None,
    known: Known | None = None,
) -> Sampler:
    """Return a sampler giving the model's quantiles at `levels` as paths.

    Parameters
    ----------
    levels : numpy.ndarray
        Increasing quantile levels, `[K]`.
    checkpoint : Checkpoint, optional
        The fine-tuned checkpoint, the pretrained model by default.
    known : mapping, optional
        Quantiles predicted ahead (`prefetch`).

    Returns
    -------
    Sampler
        Gives `[K, V, horizon]` per group: path `k` is each series and
        step's quantile at `levels[k]`, as the model's pipeline gives it
        (interpolated between its own levels). It draws no random numbers.
    """

    def sample(
        groups: Sequence[Series],
        horizon: int,
        n: int,  # noqa: ARG001
        seed: int,  # noqa: ARG001
    ) -> list[np.ndarray]:
        pipeline = _chronos(checkpoint)
        out = []
        for q in _native(pipeline, groups, horizon, known, levels):
            q = np.sort(q, axis=-1)  # [V, H, K], monotone in the level
            out.append(np.moveaxis(q, -1, 0))  # [K, V, H]
        return out

    return sample


class _CollectedError(Exception):
    """Raised by `prefetch`'s probe once a task's groups are collected."""


def fit_copula(model: FoundationModel, task: ForecastTask) -> dict[str, Any]:
    """Return the copula `model` fits for `task`, drawing nothing.

    The fit a forecast of the task draws by (`_coupling_fit`), from
    the model's forecasts of the task's block at its earlier releases,
    read from the quantiles kept (`cached_quantiles`) where they are.
    Given back as `copula`, a forecast of the task draws as fitting it
    does. The task's own block is not forecast.

    Parameters
    ----------
    model : FoundationModel
        The model, with `coupling`.
    task : ForecastTask
        The task.

    Returns
    -------
    dict
        The `fit_coupling` record.
    """
    probe = replace(model, fit_only=True, copula=None, collect=None).for_task(
        task
    )
    with contextlib.suppress(_CollectedError):
        probe.forecast_both(task)
    if probe.copula_fit is None:
        raise ModelUnavailableError(f"{model.name}: no copula to fit")
    return probe.copula_fit


def prefetch(
    model: FoundationModel,
    tasks: Sequence[ForecastTask],
    levels: Sequence[float] | None = None,
) -> FoundationModel:
    """Return the model with the model's quantiles of `tasks` predicted.

    Each task's groups are built as `forecast_both` builds them, then all
    groups of one horizon are predicted together, in passes of up to
    `chronos_batch()` rows (`_predict`), instead of one pass a task. The
    model's draws and own quantiles of those tasks then read them, so they
    are what forecasting each task alone gives. A model with its own
    sampler, or a task it cannot forecast, is left as it is.

    Parameters
    ----------
    model : FoundationModel
        The model.
    tasks : sequence of ForecastTask
        The tasks it will forecast, with their `n_samples` and seeds.
    levels : sequence of float, optional
        Quantile levels its own quantiles will be read at
        (`FoundationModel.quantiles`); the model's own, for draws, by
        default.

    Returns
    -------
    FoundationModel
        The model with `known` holding the tasks' quantiles.
    """
    if model.sample is not None:
        return model
    seen: list[tuple[Series, int]] = []
    # Each task's block and, for coupled draws, its earlier releases'
    # blocks; quantiles at `levels` are not coupled.
    probe = replace(
        model, collect=seen, coupling=model.coupling and levels is None
    )
    for task in tasks:
        try:
            probe.forecast_both(task)
        except (_CollectedError, ModelUnavailableError):
            continue
    known = dict(model.known or {})
    pipeline = _chronos(model.checkpoint)
    for horizon in sorted({h for _, h in seen}):
        groups = [g for g, h in seen if h == horizon]
        quantiles = _native(pipeline, groups, horizon, known, levels)
        for g, q in zip(groups, quantiles, strict=True):
            known[group_key(g, horizon, levels)] = q
    return replace(model, known=known, collect=None)


# One model per method the paper compares, each reading its cadence from
# the task (`FROM_DATA`), so one run gives the daily counts and the 7-day
# hub target. `foundation` is the hub's model, the only one the Fit store
# and the submission run; the others are paper-only (`paper_only`).
register_model(
    "foundation_zeroshot",
    partial(_zeroshot, "foundation_zeroshot", "ragged"),
    "Chronos-3 zero-shot on the hub target's releases, ragged layout, in "
    "the fine-tuned model's blocks.",
    fitted=True,
    paper_only=True,
)
register_model(
    "foundation",
    partial(_finetuned, "foundation", "ragged"),
    "Chronos-3 fine-tuned on simulated outbreaks, on the hub target's "
    "releases, ragged layout.",
    fitted=True,
)
register_model(
    "foundation_zeroshot_complete",
    partial(_zeroshot, "foundation_zeroshot_complete", "complete"),
    "Chronos-3 zero-shot on the hub target's releases, complete layout.",
    fitted=True,
    paper_only=True,
)
# The baselinenowcast sensitivity analysis: baselinenowcast's nowcast and
# randomwalknowcast's 7-day nowcast, then the model's complete layout,
# zero-shot and fine-tuned.
register_model(
    "foundation_zeroshot_baselinenowcast",
    partial(
        _zeroshot,
        "foundation_zeroshot_baselinenowcast",
        "complete",
        baselinenowcast=True,
    ),
    "baselinenowcast's nowcast, then Chronos-3 on the corrected "
    "daily counts, complete layout.",
    fitted=True,
    paper_only=True,
)
register_model(
    "foundation_baselinenowcast",
    partial(
        _finetuned,
        "foundation_baselinenowcast",
        "complete",
        baselinenowcast=True,
    ),
    "baselinenowcast's nowcast, then the fine-tuned Chronos-3 on the "
    "corrected daily counts, complete layout.",
    fitted=True,
    paper_only=True,
)

BASELINENOWCAST_MODELS: Final = (
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
)
"""The models forecasting on baselinenowcast's nowcast."""


def nowcast_model(name: str) -> FoundationModel:
    """Return the baselinenowcast model `name` with no Chronos-3 weights.

    Its nowcasts (`FoundationModel.prime_nowcast`) are the registered
    model's, zero-shot or fine-tuned alike: neither depends on weights.
    """
    if name not in BASELINENOWCAST_MODELS:
        raise KeyError(f"{name} is not a baselinenowcast model")
    return _zeroshot(name, "complete", baselinenowcast=True)


def compared_checkpoints(
    path: Path | str = COMPARED_CONFIG,
) -> dict[str, str]:
    """Return the fine-tuned models the paper compares, by their release.

    Each model's name in `path` and the release of the run it loads
    (`resolve_checkpoint`), such as `checkpoint-mini-finetuned` for the
    mini size beside the main model.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file, `packages/nowcastfoundation/config/compared.toml`.

    Returns
    -------
    dict
        The release spec by model name.
    """
    conf = tomllib.loads(Path(path).read_text())
    return {str(k): str(v) for k, v in conf.items()}


def _compared(name: str, spec: str) -> FoundationModel:
    """Build a compared fine-tuned model with the checkpoint `spec`."""
    return _zeroshot(name, "ragged", checkpoint=resolve_checkpoint(spec))


if Path(COMPARED_CONFIG).exists():
    for _name, _spec in compared_checkpoints().items():
        register_model(
            _name,
            partial(_compared, _name, _spec),
            f"Fine-tuned on simulated outbreaks, read from {_spec}, on the "
            "hub target's releases, ragged layout (SI only).",
            fitted=True,
            paper_only=True,
        )


def realdata_pinned(path: Path | str = FINETUNED_CONFIG) -> bool:
    """Whether `path` pins the real-data checkpoint.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file with `realdata`.

    Returns
    -------
    bool
    """
    return bool(tomllib.loads(Path(path).read_text()).get("realdata"))


def realdata_available(path: Path | str = FINETUNED_CONFIG) -> bool:
    """Whether a real-data checkpoint is pinned, by `REALDATA_ENV` or `path`.

    Parameters
    ----------
    path : pathlib.Path or str
        A TOML file with `realdata`.

    Returns
    -------
    bool
    """
    return bool(os.environ.get(REALDATA_ENV)) or realdata_pinned(path)


def register_realdata_models() -> None:
    """Register `foundation_real`, fine-tuned on real data alone.

    The module registers them only once `realdata_available`, so while
    no checkpoint is pinned no store plan or backtest resolves theirs.
    """
    register_model(
        "foundation_real",
        partial(_real_data, "foundation_real"),
        "Chronos-3 fine-tuned on real data (German and BDBV), on the hub "
        "target's releases, ragged layout (SI only).",
        fitted=True,
        paper_only=True,
        replace=True,
    )


if Path(FINETUNED_CONFIG).exists() and realdata_available():
    register_realdata_models()
