# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Publish a fine-tuned checkpoint to the Hugging Face Hub.

    publish-hf CHECKPOINT OUT [--scores CSV] [--dataset ID] [--dry-run]

CHECKPOINT is a verified checkpoint folder, a run's `n<N>/` or
`interim/s<step>/`: its `settings.json`, its adapter in
`finetuned-ckpt/` and, when there, its validation losses
(`sidecar.SIDECAR`) and 7-day check (`seven-day.json`). `build_folder`
writes what the Hub repository holds, the files a release holds
(`forecaster.ADAPTER_FILES`, `settings.json`, `forecaster.SUMS_FILE`) and
the model card (`modelcard.model_card`), so `forecaster.hub_checkpoint`
reads it as its release. `upload` uploads that folder and tags the commit
with the checkpoint's spec (`slots-<hash>`), so each published version is
a tagged revision. Each Chronos-3 size has a repository of its own
(`repository`). A checkpoint trained on real data is refused
(`refuse_real`). With `--dry-run` only the folder is written. The token
is `HF_TOKEN_ENV`'s, else the one `hf auth login` stored (`hub_token`),
and is never written out. `refresh_card` changes a published
repository's card alone. OUT records what was done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd

from .backends.chronos3 import MODELS
from .finetune.realdata import is_real
from .forecaster import (
    ADAPTER_FILES,
    FINETUNED_CONFIG,
    SUMS_FILE,
    checkpoint_spec,
)
from .modelcard import (
    CARD_FILE,
    CardEvaluation,
    base_model,
    citations,
    model_card,
)
from .sidecar import SIDECAR

__all__ = [
    "HF_TOKEN_ENV",
    "NO_TOKEN",
    "SEVEN_DAY_FILE",
    "build_folder",
    "hub_token",
    "main",
    "refresh_card",
    "refuse_real",
    "repository",
    "upload",
]

HF_TOKEN_ENV: Final = "HF_TOKEN"
"""The environment variable holding the Hub token `upload` uses."""

NO_TOKEN: Final = (
    f"no Hub token with write access: set {HF_TOKEN_ENV} or run `uv run "
    "--group chronos hf auth login`"
)
"""What a caller says when `hub_token` finds none."""

SEVEN_DAY_FILE: Final = "seven-day.json"
"""A checkpoint's 7-day check, beside its settings (rules/evaluate.smk)."""

ADAPTER_CONFIG: Final = "adapter_config.json"
"""PEFT's settings of an adapter, one of `ADAPTER_FILES`."""


ENDPOINT_FILES: Final = ("handler.py", "requirements.txt")
"""What Hugging Face Inference Endpoints needs to serve a model, from
`endpoint/`."""


def _json(path: Path) -> dict[str, Any]:
    """Return a JSON file's object, or an empty one if it is not there."""
    return json.loads(path.read_text()) if path.is_file() else {}


def hub_token() -> str:
    """Return the Hub token: `HF_TOKEN_ENV`'s, else the login's.

    The login's is the one `hf auth login` stored on this machine. Empty
    if there is neither.
    """
    held = os.environ.get(HF_TOKEN_ENV, "")
    if held:
        return held
    from huggingface_hub import get_token

    return get_token() or ""


def repository(
    settings: Mapping[str, Any], path: Path | str = FINETUNED_CONFIG
) -> str:
    """Return the Hub repository of a checkpoint's Chronos-3 size.

    Parameters
    ----------
    settings : mapping
        The checkpoint's `settings.json`, whose base model gives its size.
    path : pathlib.Path or str
        A TOML file, `packages/nowcastfoundation/config/finetune.toml`,
        with a `[huggingface.<size>]` table per size.

    Returns
    -------
    str
        `<owner>/<name>`, empty for a size with no repository.
    """
    model = base_model(settings)
    size = next((s for s, name in MODELS.items() if name == model), "")
    hub = tomllib.loads(Path(path).read_text()).get("huggingface", {})
    return str(hub.get(size, {}).get("repo", ""))


def refuse_real(settings: Mapping[str, Any]) -> None:
    """Raise if a checkpoint was trained on real data.

    The card describes a checkpoint trained on simulations, and the terms
    of the real line lists do not clearly allow one to be published.

    Raises
    ------
    ValueError
        If the checkpoint's settings say it was trained on real data.
    """
    if is_real(settings):
        raise ValueError(
            "The checkpoint was trained on real data; only checkpoints "
            "trained on simulations are published to the Hugging Face Hub."
        )


def _drop_empty_task(path: Path) -> None:
    """Drop an adapter config's `task_type` if it is null.

    PEFT writes null for a model with no task class and reads a missing
    one the same way, but the Hub warns that it must be a string.
    """
    config = _json(path)
    if "task_type" in config and config["task_type"] is None:
        del config["task_type"]
        path.write_text(json.dumps(config, indent=2, sort_keys=True))


def build_folder(
    checkpoint: Path | str,
    out: Path | str,
    scores: pd.DataFrame | None = None,
    citation: str = "",
    checkpoints_doi: str = "",
    dataset: str = "",
) -> Path:
    """Write the Hub repository's files of a checkpoint into `out`.

    Parameters
    ----------
    checkpoint : pathlib.Path or str
        The checkpoint folder: `settings.json` and `finetuned-ckpt/`.
    out : pathlib.Path or str
        The folder to write; replaced if it exists.
    scores : pandas.DataFrame, optional
        Checkpoints' scores relative to other models
        (`modelcard.SCORE_COLUMNS`). The card shows this checkpoint's, by
        its settings hash, and never another's.
    citation : str
        BibTeX for the card (`modelcard.citations`).
    checkpoints_doi : str
        The Zenodo checkpoints record's concept DOI for the card.
    dataset : str
        The Hub dataset of the simulations for the card.

    Returns
    -------
    pathlib.Path
        `out`.

    Raises
    ------
    ValueError
        If the checkpoint was trained on real data (`refuse_real`).
    """
    checkpoint, out = Path(checkpoint), Path(out)
    refuse_real(_json(checkpoint / "settings.json"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    adapter = checkpoint / "finetuned-ckpt"
    for name in ADAPTER_FILES:
        shutil.copy2(adapter / name, out / name)
    _drop_empty_task(out / ADAPTER_CONFIG)
    shutil.copy2(checkpoint / "settings.json", out / "settings.json")
    for name in ENDPOINT_FILES:
        shutil.copy2(Path(__file__).parent / "endpoint" / name, out / name)
    sums = tuple(
        (name, hashlib.sha256((out / name).read_bytes()).hexdigest())
        for name in (*ADAPTER_FILES, "settings.json")
    )
    (out / SUMS_FILE).write_text(
        "".join(f"{sha}  {name}\n" for name, sha in sums)
    )
    settings = json.loads((out / "settings.json").read_text())
    # The workflow writes the check under `seven_day`, beside the device
    # and the time it took (workflow/scripts/evaluate_offloaded.py).
    seven_day = _json(checkpoint / SEVEN_DAY_FILE).get("seven_day") or {}
    if scores is not None:
        scores = scores[scores["hash"] == settings["hash"]]
    evaluation = CardEvaluation(_json(checkpoint / SIDECAR), seven_day, scores)
    card = model_card(
        settings,
        tuple(s for s in sums if s[0] in ADAPTER_FILES),
        evaluation,
        citation,
        checkpoints_doi,
        dataset,
    )
    (out / CARD_FILE).write_text(card)
    return out


def upload(
    folder: Path | str,
    repo: str,
    tag: str,
    token: str,
    *,
    repo_type: str = "model",
) -> str:
    """Upload a built folder to a Hub repository as the revision `tag`.

    The repository is made if it is missing. The commit is tagged `tag`;
    an existing tag is an error before anything is committed, so a
    published revision, and the repository's head, never move. The commit
    holds the folder's files only: a file of an earlier version that the
    folder lacks is dropped from it.

    Parameters
    ----------
    folder : pathlib.Path or str
        The folder `build_folder` wrote.
    repo : str
        The repository id, `<owner>/<name>`.
    tag : str
        The revision tag, the checkpoint's spec.
    token : str
        A Hub token with write access.
    repo_type : str
        The Hub's kind of repository, `model` or `dataset`.

    Returns
    -------
    str
        The commit's hash.

    Raises
    ------
    ValueError
        If the repository already has the tag `tag`.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo, repo_type=repo_type, exist_ok=True)
    refs = api.list_repo_refs(repo, repo_type=repo_type)
    if tag in {t.name for t in refs.tags}:
        raise ValueError(f"{repo} already has the revision {tag}.")
    commit = api.upload_folder(
        folder_path=str(folder),
        repo_id=repo,
        repo_type=repo_type,
        commit_message=f"Publish {tag}",
        delete_patterns="*",
    )
    api.create_tag(repo, tag=tag, revision=commit.oid, repo_type=repo_type)
    return str(commit.oid)


def refresh_card(
    folder: Path | str,
    repo: str,
    tag: str,
    token: str,
    *,
    repo_type: str = "model",
) -> str:
    """Commit a built folder's card to a published repository, alone.

    The Hub shows the card of the repository's head. The tag `tag`, and
    so the revision readers pin, stays where it is, and no other file
    changes, except that a line for the card in `SUMS_FILE` is dropped,
    as it would no longer hold.

    Parameters
    ----------
    folder, repo, tag, token, repo_type
        As `upload` takes them; `tag` is the version the card describes.

    Returns
    -------
    str
        The commit's hash.

    Raises
    ------
    ValueError
        If the repository has no tag `tag`, or its head holds another
        version's files.
    """
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=token)
    refs = api.list_repo_refs(repo, repo_type=repo_type)
    if tag not in {t.name for t in refs.tags}:
        raise ValueError(f"{repo} has no revision {tag}: upload it first.")

    def sums(revision: str) -> list[str]:
        path = api.hf_hub_download(
            repo, SUMS_FILE, revision=revision, repo_type=repo_type
        )
        return Path(path).read_text().splitlines(keepends=True)

    def files(lines: list[str]) -> list[str]:
        return [x for x in lines if x.split()[1:] != [CARD_FILE]]

    head = sums("main")
    kept = files(head)
    if kept != files(sums(tag)):
        raise ValueError(
            f"{repo} holds a newer version than {tag}, so its card is not "
            "replaced."
        )
    changes = {CARD_FILE: (Path(folder) / CARD_FILE).read_bytes()}
    if kept != head:
        changes[SUMS_FILE] = "".join(kept).encode()
    commit = api.create_commit(
        repo,
        repo_type=repo_type,
        commit_message=f"Update the card of {tag}",
        operations=[
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=data)
            for name, data in changes.items()
        ],
    )
    return str(commit.oid)


def main(argv: Sequence[str] | None = None) -> int:
    """Build a checkpoint's Hub folder and, unless a dry run, upload it."""
    parser = argparse.ArgumentParser(prog="publish-hf")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path, help="JSON record of the run")
    parser.add_argument(
        "--folder",
        type=Path,
        default=None,
        help="Where the Hub folder is written; CHECKPOINT/huggingface by "
        "default.",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        default=None,
        help="CSV of checkpoints' scores relative to other models; the "
        "card shows this checkpoint's.",
    )
    parser.add_argument(
        "--checkpoints-doi",
        default="",
        help="The Zenodo checkpoints record's concept DOI, for the card.",
    )
    parser.add_argument(
        "--dataset",
        default="",
        help="The Hub dataset of the simulations, for the card.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the folder only; nothing is uploaded.",
    )
    args = parser.parse_args(argv)
    settings = json.loads((args.checkpoint / "settings.json").read_text())
    refuse_real(settings)
    repo = repository(settings)
    token = ""
    if not args.dry_run:
        if not repo:
            parser.error(
                f"no Hub repository for {base_model(settings)}: set its "
                f"size's [huggingface.<size>] repo in {FINETUNED_CONFIG}"
            )
        token = hub_token()
        if not token:
            parser.error(NO_TOKEN)
    folder = args.folder or args.checkpoint / "huggingface"
    build_folder(
        args.checkpoint,
        folder,
        pd.read_csv(args.scores) if args.scores else None,
        citations(Path()),
        args.checkpoints_doi,
        args.dataset,
    )
    tag = checkpoint_spec(settings)
    record: dict[str, Any] = {
        "folder": str(folder),
        "tag": tag,
        "repo": repo,
        "dry_run": args.dry_run,
    }
    if not args.dry_run:
        record["revision"] = upload(folder, repo, tag, token)
    args.out.write_text(json.dumps(record) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
