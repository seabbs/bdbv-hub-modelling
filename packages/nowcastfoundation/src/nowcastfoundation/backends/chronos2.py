# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Chronos-2 and Mantis 2, run on the blocks Chronos-3 is given.

Mantis 2 (Dudley et al. 2026, arXiv:2611.16935) is Chronos-2 with all its
weights trained further, on simulated outbreaks and on surveillance data.
Both load here as `chronos.chronos2.Chronos2Model`, so they differ only in
their weights and in how each one's inputs are prepared:

- `mantis2` follows Mantis 2's own inference code (`mantis.v2.inference`,
  v2.0.1): counts go in as $\operatorname{asinh}(y)$, with two rows for the
  time of year from the history's first week (`start_week`, as the
  authors' R package takes it; week 1 by default, as their Python code
  fixes it), and its quantiles come back
  through $\sinh$. It takes 8 to 512 weeks of history and forecasts up to
  16. Its weights are read from the authors' release, not copied here.
- `chronos2` is the pretrained model it started from, on the counts.

A block is split into one group of series per place: the place's counts
and, on the reporting triangle, its lag series, whose known values after
the context are known-future covariates. Mantis 2 was trained on groups of
one to six series, so it is given no block of many places. A weekly
triangle at a delay of 42 days is eight series, more than it was trained
on, and nothing in its training marks a series as a report lag.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Final

import numpy as np

from nowcastutils.base import ModelUnavailableError

__all__ = [
    "CHRONOS2",
    "MANTIS2",
    "PATCH",
    "Chronos2Weights",
    "PlacePipeline",
    "calendar_rows",
    "fetch",
    "load",
    "place_groups",
]

log = logging.getLogger(__name__)

PATCH: Final = 16
"""Steps in one of Chronos-2's output patches."""

MANTIS_URL: Final = (
    "https://github.com/carsondudley1/Mantis/releases/download/mantis-v2.0.0"
)
"""The authors' release of the Mantis 2 weights."""

MANTIS_FILES: Final = {
    "config.json": (
        "90267d124e25366b2de0c68928fdd8ed21dd04f40c6068fdb3b4cfae7e8bf99f"
    ),
    "model.safetensors": (
        "fc0f826ea8884ba4d689add76e97e44d0547f56f787f42910bd2f94c8df82502"
    ),
}
"""The SHA-256 of each file of the release."""

MANTIS_CONTEXT: Final = 512
"""Most weeks of history Mantis 2 reads."""

MANTIS_MIN_CONTEXT: Final = 8
"""Fewest weeks of history Mantis 2 takes."""

BATCH_ROWS: Final = 512
"""Rows of a forward pass."""


@dataclass(frozen=True)
class Chronos2Weights:
    """Weights of a Chronos-2 model, given as a `FoundationModel` checkpoint.

    Attributes
    ----------
    name : str
        `chronos2` or `mantis2`, which sets how the inputs are prepared.
    revision : str
        The Hugging Face commit, or the SHA-256 of the released weights.
    start_week : int
        The week of the first week of history, 1 to 52, which Mantis 2
        reads the time of year from. Give an ISO week 53 as 52.
    """

    name: str
    revision: str
    start_week: int = 1

    def __post_init__(self) -> None:
        """Check the name and the week."""
        if not 1 <= self.start_week <= 52:
            raise ValueError(f"{self.start_week} is not a week of 1 to 52")
        if self.name not in ("chronos2", "mantis2"):
            raise ValueError(f"{self.name!r} is not chronos2 or mantis2")


CHRONOS2: Final = Chronos2Weights(
    "chronos2", "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
)
"""Pretrained Chronos-2, which Mantis 2 was trained from."""

MANTIS2: Final = Chronos2Weights("mantis2", MANTIS_FILES["model.safetensors"])
"""Mantis 2, release `mantis-v2.0.0`."""


def _sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _mantis_folder(root: Path | str = "~/.cache/bdbv-hub-modelling") -> Path:
    """Return the folder of the Mantis 2 weights, downloading them once.

    Raises
    ------
    ValueError
        If a file is not the one pinned in `MANTIS_FILES`.
    """
    folder = Path(root).expanduser() / "mantis-v2.0.0"
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in MANTIS_FILES.items():
        path = folder / name
        if path.is_file() and _sha256(path) == digest:
            continue
        log.info("Downloading Mantis 2's %s", name)
        fd, part = tempfile.mkstemp(dir=folder)
        try:
            with (
                os.fdopen(fd, "wb") as file,
                urllib.request.urlopen(f"{MANTIS_URL}/{name}") as got,
            ):
                shutil.copyfileobj(got, file)
            found = _sha256(Path(part))
            if found != digest:
                raise ValueError(f"{name} of Mantis 2 is {found}, not {digest}")
            Path(part).replace(path)
        finally:
            Path(part).unlink(missing_ok=True)
    return folder


def fetch() -> dict[str, str]:
    """Download both models' weights, for jobs that run offline.

    Returns
    -------
    dict
        Each model's revision (`Chronos2Weights.revision`).
    """
    from huggingface_hub import snapshot_download

    _mantis_folder()
    snapshot_download("amazon/chronos-2", revision=CHRONOS2.revision)
    return {w.name: w.revision for w in (MANTIS2, CHRONOS2)}


def calendar_rows(first: int, steps: int, start_week: int = 1) -> np.ndarray:
    """Return Mantis 2's two rows for the time of year, `[2, steps]`.

    The sine and cosine of the week, counted on from `start_week` in
    years of 52 weeks. Mantis 2's Python code always starts at week 1.

    Parameters
    ----------
    first : int
        Weeks from the start of the history to the first step.
    steps : int
        Steps.
    start_week : int
        The week the history starts in, 1 to 52.
    """
    # Week 1 of the year their code counts from, which has 52 weeks.
    start = dt.date(2000, 1, 3) + dt.timedelta(weeks=start_week - 1)
    weeks = np.array(
        [
            (start + dt.timedelta(weeks=first + i)).isocalendar()[1]
            for i in range(steps)
        ]
    )
    angle = 2 * np.pi * weeks / 52.18
    return np.stack([np.sin(angle), np.cos(angle)]).astype(np.float32)


def place_groups(
    block: Mapping[str, Any], steps: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a block into each place's rows, its counts row first.

    Parameters
    ----------
    block : mapping
        A block as `nowcastfoundation.forecaster.layout_block` gives it:
        `target` `[V, S]`, and on the reporting triangle each place's lag
        series, in the places' order, as past and future covariates.
    steps : int
        Steps of the future rows, padded with NaN.

    Returns
    -------
    list of tuple of numpy.ndarray
        Each place's context `[rows, S]` and future `[rows, steps]`.

    Raises
    ------
    ValueError
        If the lag series do not divide evenly over the places.
    """
    target = np.atleast_2d(np.asarray(block["target"], dtype=np.float32))
    past = block.get("past_covariates") or {}
    future = block.get("future_covariates") or {}
    n = len(target)
    if len(past) % n:
        raise ValueError(f"{len(past)} lag series for {n} places")
    names = list(past)
    per = len(names) // n
    out = []
    for v in range(n):
        mine = names[v * per : (v + 1) * per]
        context = np.stack(
            [target[v], *(np.asarray(past[k], dtype=np.float32) for k in mine)]
        )
        ahead = np.full((1 + per, steps), np.nan, dtype=np.float32)
        for i, name in enumerate(mine, start=1):
            values = np.asarray(future.get(name, ()), dtype=np.float32)[:steps]
            ahead[i, : len(values)] = values
        out.append((context, ahead))
    return out


class PlacePipeline:
    """A Chronos-2 model behind the calls `forecaster._native` makes."""

    def __init__(self, network: Any, weights: Chronos2Weights) -> None:
        self.network = network
        self.weights = weights
        self.quantiles = [float(q) for q in network.chronos_config.quantiles]
        code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
        self.cache_identity = f"{weights!r}#{code}"

    def _prepared(
        self, context: np.ndarray, ahead: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return a place's rows as the model's inputs."""
        if self.weights.name == "chronos2":
            return context, ahead
        weeks = context.shape[1]
        if weeks < MANTIS_MIN_CONTEXT:
            raise ModelUnavailableError(
                f"Mantis 2 takes at least {MANTIS_MIN_CONTEXT} weeks of "
                f"history, not {weeks}."
            )
        if ahead.shape[1] > PATCH:
            raise ModelUnavailableError(
                f"Mantis 2 forecasts at most {PATCH} weeks."
            )
        start = max(0, weeks - MANTIS_CONTEXT)
        season = calendar_rows(
            start, weeks - start + ahead.shape[1], self.weights.start_week
        )
        split = weeks - start
        return (
            np.concatenate([np.arcsinh(context[:, start:]), season[:, :split]]),
            np.concatenate([np.arcsinh(ahead), season[:, split:]]),
        )

    def predict_quantiles(
        self,
        inputs: Sequence[Mapping[str, Any]],
        *,
        prediction_length: int,
        quantile_levels: Sequence[float],
        batch_size: int = BATCH_ROWS,  # noqa: ARG002
    ) -> tuple[list[Any], None]:
        """Return each block's quantiles, `[V, prediction_length, Q]`.

        Levels between the model's own are interpolated; those outside
        them take its outermost.
        """
        import torch

        patches = -(-prediction_length // PATCH)
        rows = [
            self._prepared(*group)
            for block in inputs
            for group in place_groups(block, patches * PATCH)
        ]
        got: list[np.ndarray] = []
        batch: list[tuple[np.ndarray, np.ndarray]] = []
        for i, group in enumerate(rows):
            batch.append(group)
            used = sum(len(c) for c, _ in batch)
            if i + 1 == len(rows) or used + len(rows[i + 1][0]) > BATCH_ROWS:
                got.extend(self._pass(batch, patches))
                batch = []
        own = np.asarray(self.quantiles)
        out, at = [], 0
        for block in inputs:
            n = len(np.atleast_2d(block["target"]))
            q = np.stack(got[at : at + n])[:, :, :prediction_length]
            at += n
            q = np.sort(q, axis=1)  # [V, own levels, steps]
            wanted = np.apply_along_axis(
                lambda x: np.interp(quantile_levels, own, x), 1, q
            )
            out.append(torch.from_numpy(np.moveaxis(wanted, 1, -1)))
        return out, None

    def _pass(
        self, batch: Sequence[tuple[np.ndarray, np.ndarray]], patches: int
    ) -> list[np.ndarray]:
        """Return each group's first row's quantiles, `[levels, steps]`."""
        import torch

        width = max(c.shape[1] for c, _ in batch)
        # Shorter histories are padded on the left, as both models are run.
        context = np.concatenate(
            [
                np.pad(
                    c,
                    ((0, 0), (width - c.shape[1], 0)),
                    constant_values=np.nan,
                )
                for c, _ in batch
            ]
        )
        sizes = [len(c) for c, _ in batch]
        device = self.network.device
        with torch.inference_mode():
            preds = self.network(
                context=torch.from_numpy(context).to(device),
                future_covariates=torch.from_numpy(
                    np.concatenate([f for _, f in batch])
                ).to(device),
                group_ids=torch.from_numpy(
                    np.repeat(np.arange(len(batch)), sizes)
                ).to(device),
                num_output_patches=patches,
            ).quantile_preds
        first = np.cumsum([0, *sizes[:-1]])
        out = preds[torch.from_numpy(first).to(device)].float().cpu().numpy()
        if self.weights.name == "mantis2":
            # At most the largest single-precision value, which a series
            # that restarts from zero can pass, so every score is finite.
            top = np.arcsinh(np.finfo(np.float32).max / 2)
            out = np.sinh(np.clip(out.astype(np.float64), -top, top))
        return list(out)


@cache
def _network(name: str, revision: str, device: str | None) -> Any:
    """Return a model on the torch device, loaded once a process.

    Weights that differ only in `start_week` share it, so a comparison
    over many dates holds one copy of each model.
    """
    from chronos.chronos2 import Chronos2Model

    from nowcastfoundation.backends.runtime import apply_threads, torch_device

    apply_threads()
    if name == "mantis2":
        network = Chronos2Model.from_pretrained(
            str(_mantis_folder()), local_files_only=True
        )
    else:
        network = Chronos2Model.from_pretrained(
            "amazon/chronos-2", revision=revision
        )
    return network.to(torch_device(device)).eval()


def load(weights: Chronos2Weights, device: str | None = None) -> PlacePipeline:
    """Return the pipeline of Chronos-2 or Mantis 2 on the torch device."""
    network = _network(weights.name, weights.revision, device)
    return PlacePipeline(network, weights)
