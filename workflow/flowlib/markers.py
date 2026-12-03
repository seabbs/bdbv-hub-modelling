"""Incomplete markers on files that exist, checked before each tick.

Snakemake marks each output of a running job and removes the mark when
the job is recorded. A hard stop leaves the marks, and Snakemake 9 then
refuses to plan while a marked output exists. A tick checks them first
(workflow/scripts/tick.py). A simulation batch whose files all read in
full, with a counts file naming only the sims its settings list, and a
checkpoint saved with its state are whole: their metadata is cleaned up.
Any other marked file stops the run for a human to look at. Standard
library only.
"""

from __future__ import annotations

import gzip
import json
import re
import zlib
from collections.abc import Iterable
from pathlib import Path

from flowlib.updaterun import marked

BATCH = re.compile(
    r"^(?P<sims>.*/sims)/(counts|settings|latent)-(?P<seed>\d+)\.csv(\.gz)?$"
)
"""A simulation batch's files (rule `simulate_batch`)."""

CHECKPOINT = re.compile(r"^(?P<where>.*/train/n(?P<n>\d+))/")
"""A saved checkpoint's files (rule `train_segment`)."""


def stale(incomplete: Path | str, root: Path | str) -> list[str]:
    """Return the marked paths that exist, relative paths under `root`."""
    out = []
    for path in sorted(marked(incomplete)):
        if Path(root, path).exists():
            out.append(path)
    return out


def _ids(path: Path, opener=open) -> set[str]:
    with opener(path, "rt") as f:
        next(f, None)
        return {line.split(",", 1)[0] for line in f if line.strip()}


def batch_problem(sims: Path, seed: str) -> str | None:
    """Return why a batch is not whole, or None if it is."""
    counts = sims / f"counts-{seed}.csv.gz"
    settings = sims / f"settings-{seed}.csv"
    latent = sims / f"latent-{seed}.csv.gz"
    for f in (counts, settings, latent):
        if not f.is_file():
            return f"batch {seed}: {f.name} is missing"
    try:
        drawn = _ids(counts, gzip.open)
        _ids(latent, gzip.open)
    except (OSError, EOFError, zlib.error, UnicodeDecodeError) as err:
        return f"batch {seed}: a file does not read in full ({err})"
    listed = _ids(settings)
    if not listed:
        return f"batch {seed}: {settings.name} lists no simulation"
    sims_drawn = {o.rsplit("-", 1)[0] for o in drawn}
    if not drawn or not sims_drawn <= listed:
        return f"batch {seed}: its counts do not match its settings"
    return None


def checkpoint_problem(where: Path, n: str) -> str | None:
    """Return why a checkpoint is not saved in full, or None if it is."""
    settings = where / "settings.json"
    adapter = where / "finetuned-ckpt" / "adapter_model.safetensors"
    state = where / "state" / "state.json"
    try:
        if "hash" not in json.loads(settings.read_text()):
            return f"checkpoint n{n}: settings.json has no hash"
        done = int(json.loads(state.read_text())["done"])
    except (OSError, ValueError, KeyError) as err:
        return f"checkpoint n{n} ({where}): not saved with its state ({err})"
    if not adapter.is_file():
        return f"checkpoint n{n} ({where}): the adapter is missing"
    if done != int(n):
        return f"checkpoint n{n} ({where}): its state is at {done}"
    return None


def triage(
    paths: Iterable[str], root: Path | str = "."
) -> tuple[list[str], list[str]]:
    """Return the marked files that are whole, and why the rest are not."""
    clean: list[str] = []
    bad: list[str] = []
    for path in paths:
        full = str(Path(root, path))
        batch = BATCH.match(full)
        checkpoint = CHECKPOINT.match(full)
        if batch:
            why = batch_problem(Path(batch["sims"]), batch["seed"])
        elif checkpoint:
            why = checkpoint_problem(Path(checkpoint["where"]), checkpoint["n"])
        else:
            why = f"{path}: no check for this rule's files"
        if why:
            bad.append(why)
        else:
            clean.append(path)
    return clean, sorted(set(bad))
