# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Use our fine-tuned Chronos-3 on your own reporting triangle.

`load` downloads a checkpoint, a size's from the Hugging Face Hub
(`PUBLISHED`) or a release of seabbs/bdbv-hub-modelling, and checks each
adapter file against its `sha256sums.txt`. `forecast_triangle` gives a
reporting triangle to Chronos-3 as the `foundation` model does and
returns quantiles of each row's settled count, the count it was trained
on (as reported by its 98% reporting delay), for the rows still being
reported and for rows ahead.
Both work from a pip install, with no checkout of the repository.
See the "Using the fine-tuned Chronos-3" docs page.
Needs the Chronos-3 dependency group (`uv sync --group chronos`).

Nothing in the backtest or the fit store imports this module, so it does
not change any stored fit's key.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from nowcastfoundation import forecaster as foundation
from nowcastfoundation.backends import chronos3
from nowcastfoundation.backends.runtime import _predict
from nowcastfoundation.forecaster import Checkpoint, HubTriangle
from nowcastutils import codekey

__all__ = [
    "PUBLISHED",
    "FineTunedChronos",
    "Published",
    "forecast_triangle",
    "load",
]

COLUMNS = ("place", "reference", "step", "quantile_level", "value")
"""Columns of `forecast_triangle`'s output."""

MAIN_RELEASE: Final = "checkpoint-finetuned"
"""The main fine-tuning run's release, `"latest"` in a pip install, which
has no configuration to name the run."""


@dataclass(frozen=True)
class Published:
    """A fine-tuned adapter on the Hugging Face Hub, pinned.

    Attributes
    ----------
    repo : str
        The repository id, `<owner>/<name>`.
    revision : str
        The commit read.
    hash : str
        The checkpoint that commit holds, `slots-<settings hash>`.
    """

    repo: str
    revision: str
    hash: str


PUBLISHED: Final[Mapping[str, Published]] = {
    "tiny": Published(
        "seabbs/chronos-3-tiny-nowcast",
        "99245f72b2b815aef16c2ebcd01323e6e0655065",
        "slots-e6100d40e726",
    ),
    "mini": Published(
        "seabbs/chronos-3-mini-nowcast",
        "96dd57f581f6ba73b2c6ad3db7902dfb0fe9b4fc",
        "slots-7a2ba4b6d801",
    ),
    "base": Published(
        "seabbs/chronos-3-base-nowcast",
        "b8e7281c0749e9f05fc056b0b6f5cbe54ce615fc",
        "slots-248e22d5f971",
    ),
}
"""Each Chronos-3 size's published adapter, which `load` takes by size."""

DEFAULT: Final = "base"
"""The size `load` takes by default, the largest in `PUBLISHED`."""


@dataclass(frozen=True)
class FineTunedChronos:
    """A fine-tuned checkpoint, downloaded and checked.

    Attributes
    ----------
    checkpoint : Checkpoint
        Its settings hash and the SHA-256 of each adapter file.
    adapter : pathlib.Path
        The LoRA adapter's directory in the local cache, for inspection.
        `forecast_triangle` loads it from there by its checkpoint, checking
        its SHA-256 again.
    """

    checkpoint: Checkpoint
    adapter: Path


def load(spec: str = DEFAULT) -> FineTunedChronos:
    """Download a fine-tuned checkpoint and check its SHA-256.

    Parameters
    ----------
    spec : str
        A Chronos-3 size of `PUBLISHED`, such as `"tiny"`, read from the
        Hugging Face Hub at its pinned commit, `DEFAULT` unless given;
        `"latest"`, the main fine-tuning run's released checkpoint (its
        release `checkpoint-<run>`); a run's release such as
        `"checkpoint-finetuned"`; or a settings hash, staged on this
        machine or held by the main run's release.

    Returns
    -------
    FineTunedChronos

    Notes
    -----
    A process resolves each spec once, so `"latest"` keeps the release it
    first found until the process restarts.

    Raises
    ------
    LookupError
        If the size has no published adapter, or no checkpoint of the
        main fine-tuning run is released.
    FileNotFoundError
        If the release or repository lacks a file.
    ValueError
        If an adapter file's SHA-256 is not the one in its
        `sha256sums.txt`, or it is of another checkpoint than the one
        pinned.
    ConnectionError
        If GitHub or the Hub cannot be reached. Set `GH_TOKEN` or
        `GITHUB_TOKEN` to avoid GitHub's anonymous rate limit.
    """
    if spec in PUBLISHED:
        checkpoint = _published(PUBLISHED[spec])
    elif spec in chronos3.SIZES:
        raise LookupError(
            f"no fine-tuned adapter of size {spec} is published; the sizes "
            f"published are {', '.join(PUBLISHED)}."
        )
    else:
        if spec == "latest" and not _checkout():
            spec = MAIN_RELEASE
        checkpoint = foundation.resolve_checkpoint(spec)
    return FineTunedChronos(
        checkpoint, foundation.finetuned_adapter(checkpoint)
    )


def _published(pin: Published) -> Checkpoint:
    """Return a published checkpoint, once it is the one pinned."""
    checkpoint = foundation.hub_checkpoint(pin.repo, pin.revision)
    if checkpoint.hash != pin.hash:
        raise ValueError(
            f"{pin.repo}@{pin.revision} holds the checkpoint "
            f"{checkpoint.hash}, not {pin.hash}."
        )
    return checkpoint


def _checkout() -> bool:
    """Return whether the package runs from a checkout of the repository."""
    return (codekey.PACKAGES / "nowcastfoundation" / "src").is_dir()


def _installed_code() -> str:
    """Name the installed code by the package's version."""
    return f"nowcastfoundation-{metadata.version('nowcastfoundation')}"


@contextlib.contextmanager
def _settings(device: str | None) -> Iterator[None]:
    """Run on `device`, with or without a checkout.

    The device is `device`, else `DEVICE`, else the CPU. A pipeline is
    named by a digest of the code it runs, read from the checkout's
    source (`chronos3.code_digest`). A pip install has none, so there it
    is named by the package's version.
    """
    held = os.environ.get("DEVICE")
    digest = chronos3.code_digest
    os.environ["DEVICE"] = device or held or "cpu"
    if not _checkout():
        chronos3.code_digest = _installed_code
    try:
        yield
    finally:
        chronos3.code_digest = digest
        if held is None:
            del os.environ["DEVICE"]
        else:
            os.environ["DEVICE"] = held


def _pipeline(checkpoint: Checkpoint | None) -> Any:
    """Return Chronos-3, with the checkpoint's adapter merged in if any."""
    return foundation._chronos(checkpoint)


def _as_triangle(
    triangles: Mapping[str, pd.DataFrame], horizon: int
) -> tuple[HubTriangle, pd.Index]:
    """Lay out reporting triangles as the hub target is laid out.

    Row t is reported up to delay T - 1 - t, so the latest cut-off is the
    last row, and the count at lag d is the sum of delays 0 to d.
    """
    if not triangles:
        raise ValueError("The triangle mapping has no places.")
    first = next(iter(triangles.values()))
    index, delays = first.index, first.columns
    if not (index.is_monotonic_increasing and index.is_unique):
        raise ValueError(
            "The triangle's rows must be in increasing order of reference time."
        )
    try:
        widths = set(index[1:] - index[:-1])
    except TypeError:
        widths = set()  # Labels with no differences, such as strings.
    if len(widths) > 1:
        raise ValueError("The triangle's rows must be equally spaced.")
    if not delays.equals(pd.RangeIndex(len(delays))):
        raise ValueError(
            "The triangle's columns must be the delays 0, 1, ..., "
            f"{len(delays) - 1} in order; they are {list(delays)}."
        )
    for place, tri in triangles.items():
        if not (tri.index.equals(index) and tri.columns.equals(delays)):
            raise ValueError(
                f"The triangle of {place} has other rows or delays than the "
                "first triangle's."
            )
    counts = np.stack(
        [t.to_numpy(dtype=float) for t in triangles.values()]
    )  # [L, T, D]
    n_places, n_rows, n_delays = counts.shape
    if n_delays < 2:
        raise ValueError("The triangle needs at least two delays.")
    if n_rows - n_delays + 1 < 2:
        raise ValueError(
            f"The triangle needs at least two rows reported at every delay; "
            f"it has {max(n_rows - n_delays + 1, 0)} ({n_rows} rows, "
            f"{n_delays} delays)."
        )
    rows, lags = np.indices((n_rows, n_delays))
    known = rows + lags <= n_rows - 1
    gaps = np.isnan(counts) & known
    if gaps.any():
        place, row, delay = np.argwhere(gaps)[0]
        raise ValueError(
            f"The triangle of {list(triangles)[place]} is missing the count "
            f"of row {index[row]} at delay {delays[delay]}, which the last "
            "row's cut-off has reported. Give 0 for no reports."
        )
    # The last delay's count is final, so the lags below it are the
    # covariates, as `MAX_LAG` is the hub's last delay.
    cumulative = np.where(known, np.nancumsum(counts, axis=2), np.nan)
    n_times = n_rows + horizon
    partial = np.full((n_places, n_times, n_delays - 1), np.nan)
    partial[:, :n_rows] = cumulative[:, :, :-1]
    final = np.zeros((n_places, n_times))
    final[:, :n_rows] = np.nansum(np.where(known, counts, 0.0), axis=2)
    times = [str(i) for i in range(n_times)]
    return HubTriangle(times, final, partial, n_rows - 1), index


def _references(index: pd.Index, horizon: int) -> list[Any]:
    """Return the triangle's row labels and `horizon` more, if spaced."""
    labels = list(index)
    try:
        width = index[-1] - index[-2]
        labels += [index[-1] + width * (k + 1) for k in range(horizon)]
    except TypeError:
        labels += [None] * horizon
    return labels


def forecast_triangle(
    triangle: pd.DataFrame | Mapping[str, pd.DataFrame],
    horizon: int = 0,
    model: str | FineTunedChronos | None = DEFAULT,
    quantile_levels: Sequence[float] | None = None,
    device: str | None = None,
    low_memory: str | None = None,
) -> pd.DataFrame:
    """Nowcast and forecast a reporting triangle with Chronos-3.

    The rows reported at every delay are the context. Each place's count
    at every delay is a covariate, known up to the last row's cut-off, as
    in the ragged layout of the `foundation` model; the
    last delay is taken as final. Our checkpoints were fine-tuned with
    last delays of 2 to 7 weeks or 14 to 49 days, so triangles whose last
    delay is in those ranges match their training best.

    Parameters
    ----------
    triangle : pandas.DataFrame or mapping of str to pandas.DataFrame
        One row per reference time, consecutive and equally spaced, and
        one column per delay from 0, holding the counts first reported at
        that delay. Row t of T is reported up to delay T - 1 - t; later
        cells are ignored and may be NaN. A checkpoint with the delay
        layer needs the rows labelled by date. A mapping gives several places,
        each the same rows and delays, forecast as one group. A place
        named with another's name and a "-" before its own (`N-1` in `N`)
        is read as part of it.
    horizon : int
        Rows to forecast past the last.
    model : str, FineTunedChronos or None
        A checkpoint (`load`), a spec for `load`, or None for the
        pretrained Chronos-3.
    quantile_levels : sequence of float, optional
        Levels to return, Chronos-3's own by default.
    device : str, optional
        `cpu`, `cuda` or `mps`; by default the environment variable
        `DEVICE`, else `cpu`.
    low_memory : str, optional
        Group the delays into fewer covariates, to use less memory with
        many places or delays: `widening`, `equal` or `tail`, or `tail`
        with the share of delays it keeps on their own, such as
        `tail:0.25` (`forecaster.low_memory_pattern`). Every row keeps its
        latest count. By default each delay is its own covariate.

    Returns
    -------
    pandas.DataFrame
        `place`, `reference` (the row label, extended past the last row
        when the labels are dates or numbers), `step` (rows after the
        last; 0 is the last, below 0 the rows still being reported),
        `quantile_level` and `value`, the quantile of the row's final
        count.

    Raises
    ------
    ValueError
        If the rows are not in increasing, equally spaced order, the
        columns are not the delays 0, 1, ..., a reported cell is NaN,
        places differ in rows or delays, fewer than two rows are reported
        at every delay, there are no places, `horizon` is not a whole
        number from 0, or there is no such `low_memory` option.
    ImportError
        If Chronos-3 is not installed (`uv sync --group chronos`).
    """
    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, int | np.integer)
        or horizon < 0
    ):
        raise ValueError(
            f"horizon must be a whole number of rows from 0, not {horizon!r}."
        )
    triangles = (
        {"series": triangle}
        if isinstance(triangle, pd.DataFrame)
        else dict(triangle)
    )
    tri, index = _as_triangle(triangles, horizon)
    places = list(triangles)
    start = tri.n_context
    group = foundation.layout_block(tri, "ragged", places, start, low_memory)
    if isinstance(index, pd.DatetimeIndex):
        group = {**group, "step_days": (index[-1] - index[-2]).days}
    if isinstance(model, str):
        model = load(model)
    checkpoint = (
        model.checkpoint if isinstance(model, FineTunedChronos) else model
    )
    length = len(tri.times) - start
    with _settings(device):
        pipeline = _pipeline(checkpoint)
        # Sorted, so the quantiles (sorted below) keep their levels.
        levels = sorted(
            pipeline.quantiles if quantile_levels is None else quantile_levels
        )
        # Not the pipeline alone: the group attention and the adapter's
        # biases need each row's place, which `_predict` gives them.
        (q,) = _predict(pipeline, [group], length, np.asarray(levels))
    q = q.float().cpu().numpy() if hasattr(q, "cpu") else np.asarray(q)
    q = np.sort(q, axis=-1)
    n_rows = len(index)
    refs = _references(index, horizon)[start:]
    steps = np.arange(start, len(tri.times)) - (n_rows - 1)
    n_q = len(levels)
    out = pd.DataFrame(
        {
            "place": np.repeat(places, length * n_q),
            "reference": np.tile(
                np.repeat(np.array(refs, dtype=object), n_q), len(places)
            ),
            "step": np.tile(np.repeat(steps, n_q), len(places)),
            "quantile_level": np.tile(levels, len(places) * length),
            "value": q.reshape(-1),
        }
    )
    if isinstance(index, pd.DatetimeIndex):
        out["reference"] = pd.to_datetime(out["reference"])
    out.attrs["checkpoint"] = None if checkpoint is None else checkpoint.hash
    return out[list(COLUMNS)]
