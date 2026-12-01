# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Release the fine-tuned checkpoint a hub round submits with.

Each hub round's foundation submission loads the release
`foundation-hub-submission-<reference date>`
(`forecaster.hub_release_tag`, `forecaster.round_checkpoint`), and fails
when it is missing. `release_round` publishes one by hand, by default
with the main fine-tuning run's newest saved checkpoint (`choose`). The
release holds the LoRA adapter, its `settings.json`, a manifest
(`MANIFEST`) of the run, checkpoint, settings hash, adapter SHA-256 and
code commit, and `SUMS_FILE`. A round's release is never replaced unless
asked (`replace`). Nothing calls this but
`workflow/scripts/release_hub_checkpoint.py`
(`task workflow:release-hub-checkpoint`).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Final

from nowcastfoundation.forecaster import (
    ADAPTER_FILES,
    SUMS_FILE,
    checkpoint_spec,
    hub_release_tag,
)
from nowcastutils import endpoints

__all__ = ["MANIFEST", "choose", "manifest", "release_round", "title"]

REPO: Final = "seabbs/bdbv-hub-modelling"
"""Repository of the round releases."""

MANIFEST: Final = "manifest.json"
"""A round's release's record of the checkpoint it holds."""

ADAPTER_DIR: Final = "finetuned-ckpt"
"""A saved checkpoint's adapter folder, inside its `n<N>` folder."""


def _saved(train: Path) -> dict[int, Path]:
    """Return each saved checkpoint of a run's training folder by n.

    Saved: `n<N>/settings.json` and each of `ADAPTER_FILES` written, as
    the trainer leaves a finished checkpoint.
    """
    found = {}
    for where in train.glob("n*"):
        if not re.fullmatch(r"n\d+", where.name):
            continue
        files = [where / "settings.json"]
        files += [where / ADAPTER_DIR / f for f in ADAPTER_FILES]
        if all(f.is_file() for f in files):
            found[int(where.name[1:])] = where
    return found


def choose(train: Path | str, checkpoint: str | None = None) -> Path:
    """Return a run's saved checkpoint folder to release.

    Parameters
    ----------
    train : pathlib.Path or str
        The run's training folder, `<ROOT>/runs/<run>/train`.
    checkpoint : str, optional
        `n<N>`, or a settings hash or spec (`slots-<hash>`). By default
        the newest saved checkpoint, the one with the most simulations.

    Returns
    -------
    pathlib.Path

    Raises
    ------
    LookupError
        If the run has no saved checkpoint, or none is `checkpoint`.
    """
    train = Path(train)
    saved = _saved(train)
    if not saved:
        raise LookupError(f"{train} has no saved checkpoint.")
    if checkpoint is None:
        return saved[max(saved)]
    if re.fullmatch(r"n\d+", checkpoint):
        n = int(checkpoint[1:])
        if n not in saved:
            raise LookupError(
                f"{checkpoint} of {train} is not saved: one of "
                f"{', '.join(f'n{k}' for k in sorted(saved))}."
            )
        return saved[n]
    for where in saved.values():
        settings = json.loads((where / "settings.json").read_text())
        if checkpoint in (str(settings["hash"]), checkpoint_spec(settings)):
            return where
    raise LookupError(f"No saved checkpoint of {train} has hash {checkpoint}.")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(
    round_date: str, where: Path, run_name: str, commit: str
) -> dict[str, Any]:
    """Return the manifest of a round's release of checkpoint `where`.

    The round, its release, the run, the checkpoint's n, spec and
    settings hash, the adapter's SHA-256 and the code commit it is
    released from.
    """
    settings = json.loads((where / "settings.json").read_text())
    adapter = where / ADAPTER_DIR / "adapter_model.safetensors"
    return {
        "round": round_date,
        "tag": hub_release_tag(round_date),
        "run": run_name,
        "n": int(where.name.removeprefix("n")),
        "spec": checkpoint_spec(settings),
        "settings_hash": str(settings["hash"]),
        "adapter_sha256": _sha256(adapter),
        "commit": commit,
    }


def title(round_date: str, run_name: str, n: int, *, main: bool) -> str:
    """Return the title of a round's release."""
    run = "main" if main else run_name
    return (
        f"Fine-tuned foundation model for the {round_date} round "
        f"({run} run, n{n})"
    )


def release_round(
    round_date: str,
    where: Path | str,
    run_name: str,
    *,
    commit: str,
    main: bool = True,
    replace: bool = False,
    dry_run: bool = False,
    repo: str = REPO,
    run: endpoints.Run = subprocess.run,
) -> str:
    """Release checkpoint `where` as hub round `round_date`'s checkpoint.

    The release `foundation-hub-submission-<round_date>` gets the adapter,
    `settings.json`, `MANIFEST` and `SUMS_FILE`, copied to a temporary
    folder so the run's own folder is left as it is. A round that already
    has a release is refused unless `replace`, which replaces every asset.
    With `dry_run` only `gh release view` runs.

    Parameters
    ----------
    round_date : str
        The round's reference date.
    where : pathlib.Path or str
        The saved checkpoint's folder, `<train>/n<N>` (`choose`).
    run_name : str
        Its fine-tuning run.
    commit : str
        The code commit it is released from.
    main : bool
        Whether the run is the main fine-tuning run, for the title.
    replace : bool
        Replace the round's release if it exists.
    dry_run : bool
        Print what would be done and upload nothing.
    repo : str
        The repository of the release.
    run : callable
        Runs `gh`, as `subprocess.run`.

    Returns
    -------
    str
        The release tag.

    Raises
    ------
    nowcastutils.endpoints.ReleaseExistsError
        If the round has a release and not `replace`.
    """
    where = Path(where)
    tag = hub_release_tag(round_date)
    try:
        have = endpoints.gh_assets(run, repo, tag)
    except FileNotFoundError:
        have = None
    if have is not None and not replace:
        message = (
            f"{tag} in {repo} already exists ({', '.join(sorted(have))}); "
            "not replacing a round's checkpoint. Run again with --replace "
            "(REPLACE=1) to replace it."
        )
        print(message, file=sys.stderr)
        raise endpoints.ReleaseExistsError(message)
    record = manifest(round_date, where, run_name, commit)
    with tempfile.TemporaryDirectory(prefix=f"{tag}-") as tmp:
        stage = Path(tmp)
        files = [where / ADAPTER_DIR / f for f in ADAPTER_FILES]
        files.append(where / "settings.json")
        for f in files:
            shutil.copyfile(f, stage / f.name)
        (stage / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
        assets = [stage / f.name for f in files] + [stage / MANIFEST]
        (stage / SUMS_FILE).write_text(
            "".join(f"{_sha256(f)}  {f.name}\n" for f in assets)
        )
        endpoints.release(
            tag,
            [*assets, stage / SUMS_FILE],
            repo=repo,
            title=title(round_date, run_name, record["n"], main=main),
            notes=(
                f"The fine-tuned Chronos-2 checkpoint the {round_date} hub "
                f"round's foundation submission loads: checkpoint "
                f"n{record['n']} of fine-tuning run {run_name}, settings "
                f"hash {record['settings_hash']}, released from commit "
                f"{commit}. {MANIFEST} records it; check the files with "
                f"{SUMS_FILE}.\n\nThis was opened by a bot. Please ping "
                "@seabbs for any questions."
            ),
            force=replace,
            dry_run=dry_run,
            exact=True,
            run=run,
        )
    return tag
