# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Stable releases that name each key workflow endpoint's current version.

Each version of an endpoint keeps its own release (a content-hashed or
settings-hashed tag). The endpoint's stable release `<endpoint>-main`
holds one asset, `main.json`, naming the version that machines and CI
read: its tag, hash, the commit and step that produced it, and when.
The workflow rule that produces the endpoint promotes it (`promote`):
the record is written under the local root only
(`nowcastutils.endpoints`), in `<root>/<endpoint>-main/main.json`.
Releasing it is a command of its own (`release`), from a commit on one
of the configured branches only, once the version's release exists, and
it replaces an older record only when forced. Readers take the record
(`read`), local first as the source mode says, and fail if it is
missing; they never guess the newest release of a prefix.

`promote`, `release` and `read` run `gh` (and `git`) through `run`, as
`subprocess.run`, so tests pass a stand-in.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from nowcastutils import endpoints

__all__ = [
    "ASSET",
    "SUFFIX",
    "local_record",
    "promote",
    "published_commit",
    "read",
    "release",
    "tag",
]

ASSET = "main.json"
"""Each pointer release's one asset: the current version's record."""

SUFFIX = "-main"
"""A pointer release's tag is its endpoint's name and this."""

Run = Callable[..., "subprocess.CompletedProcess[str]"]


def tag(endpoint: str) -> str:
    """Return the tag of an endpoint's pointer release."""
    return f"{endpoint}{SUFFIX}"


def published_commit(branches: Iterable[str], run: Run = subprocess.run) -> str:
    """Return HEAD's commit if it is on one of the remote `branches`.

    Each branch is fetched first (a failed fetch leaves the last one), so
    a commit pushed since still counts. A detached HEAD, as on a
    training host or in CI, counts when its commit is on such a branch.

    Raises
    ------
    RuntimeError
        If no branch is configured or HEAD is on none of them.
    """
    names = list(branches)
    if not names:
        raise RuntimeError("no branch is configured to promote from")
    head = run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    for branch in names:
        run(["git", "fetch", "-q", "origin", branch], capture_output=True)
        seen = run(
            ["git", "merge-base", "--is-ancestor", head, f"origin/{branch}"],
            capture_output=True,
        )
        if seen.returncode == 0:
            return head
    raise RuntimeError(
        f"HEAD ({head or 'unknown'}) is on none of {', '.join(names)}, "
        "so nothing is promoted; promote from a pushed commit of those."
    )


def local_record(endpoint: str, root: Path | str | None = None) -> Path:
    """Return where `endpoint`'s record is written under the local root."""
    return endpoints.local_dir(tag(endpoint), root) / ASSET


def promote(
    endpoint: str,
    target: str,
    *,
    hash: str,
    produced_by: str,
    title: str,
    extra: Mapping[str, Any] | None = None,
    root: Path | str | None = None,
    run: Run = subprocess.run,
) -> dict[str, Any]:
    """Name release `target` the current version of `endpoint`, locally.

    Writes `ASSET` under the local root (`local_record`), replacing an
    older record; nothing is uploaded (`release` does that).

    Parameters
    ----------
    endpoint : str
        The endpoint, such as `chronos` or `paper-germany`.
    target : str
        The version's own release tag.
    hash : str
        The version's hash (of its settings or contents).
    produced_by : str
        The workflow step that made the version.
    title : str
        The pointer release's title, kept for `release`.
    extra : mapping, optional
        More fields for the record.
    root : path, optional
        The configured local root (`endpoints.local_root`).
    run : callable
        Runs a command, as `subprocess.run`.

    Returns
    -------
    dict
        The record written.
    """
    commit = run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    record = {
        "endpoint": endpoint,
        "tag": target,
        "hash": hash,
        "commit": commit,
        "produced_by": produced_by,
        "promoted_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "title": title,
        **(extra or {}),
    }
    path = local_record(endpoint, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{ASSET}.tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    tmp.replace(path)
    return record


def release(
    endpoint: str,
    *,
    branches: Iterable[str],
    repo: str,
    needs: str | None = None,
    verify: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    root: Path | str | None = None,
    run: Run = subprocess.run,
) -> dict[str, Any]:
    """Upload `endpoint`'s local record to its pointer release.

    Releases only from a commit on one of `branches`
    (`published_commit`), and only once the version the record names is
    released (with its `needs` asset). With `verify`, that release's
    JSON asset of that name must hold the record's `hash`, so a release
    replaced in place since the record was written is never named. An
    existing record is replaced only with `force` (`endpoints.release`).
    The checks run on a dry run too.

    Returns
    -------
    dict
        The record released.

    Raises
    ------
    LookupError
        If the endpoint was never promoted locally.
    RuntimeError
        If HEAD is on no configured branch, the version's release (or
        its `needs` or `verify` asset) is missing, its `verify` asset
        holds another hash, or `gh` fails.
    endpoints.ReleaseExistsError
        If the pointer release holds a record and `force` is false.
    """
    path = local_record(endpoint, root)
    if not path.is_file():
        raise LookupError(
            f"{endpoint} has no record at {path}: promote it first."
        )
    record: dict[str, Any] = json.loads(path.read_text())
    target = str(record["tag"])
    commit = published_commit(branches, run)
    view = endpoints.gh_release(run, repo, "view", target, "--json", "assets")
    if view.returncode != 0:
        raise RuntimeError(f"{target} is not released, so it is not promoted")
    assets = {a["name"] for a in json.loads(view.stdout)["assets"]}
    if needs is not None and needs not in assets:
        raise RuntimeError(f"{target} has no {needs}, so it is not promoted")
    if verify is not None:
        got = endpoints.gh_release(
            run, repo, "download", target, "-p", verify, "-O", "-"
        )
        if got.returncode != 0:
            raise RuntimeError(
                f"could not read {verify} of {target}, so it is not "
                f"promoted: {got.stderr}"
            )
        held = json.loads(got.stdout).get("hash")
        if held != record["hash"]:
            raise RuntimeError(
                f"{target} holds hash {held}, not the record's "
                f"{record['hash']}, so it is not promoted: release that "
                "checkpoint again or promote the one it holds."
            )
    notes = (
        f"The current {endpoint}: {target}, made by {record['produced_by']} "
        f"at {commit[:12]}. Readers load the release {ASSET} names; each "
        "version keeps its own release. Released by hand from the "
        "configured branches only.\n\nThis was opened by a bot. "
        "Please ping @seabbs for any questions."
    )
    endpoints.release(
        tag(endpoint),
        [path],
        repo=repo,
        title=str(record.get("title") or tag(endpoint)),
        notes=notes,
        force=force,
        dry_run=dry_run,
        run=run,
    )
    return record


def read(
    endpoint: str,
    repo: str,
    run: Run = subprocess.run,
    *,
    mode: str | None = None,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Return the record of `endpoint`'s current version.

    The local record first, then the release, as the source mode says
    (`endpoints.source`).

    Raises
    ------
    LookupError
        If the record is missing where the mode looks: the endpoint was
        never promoted (or never released).
    ValueError
        If the record names no release.
    RuntimeError
        If `gh` fails otherwise.
    """
    pointer = tag(endpoint)
    local = local_record(endpoint, root)
    if endpoints.reads_local(
        local.is_file(),
        f"{endpoint} has no local record at {local}",
        mode=mode,
        error=LookupError,
    ):
        text = local.read_text()
    else:
        done = endpoints.gh_release(
            run, repo, "download", pointer, "-p", ASSET, "-O", "-"
        )
        if done.returncode != 0:
            if "not found" in done.stderr or "no assets" in done.stderr:
                raise LookupError(
                    f"{endpoint} was never promoted: the release {pointer} "
                    f"of {repo} has no {ASSET}."
                )
            raise RuntimeError(f"could not read {pointer}: {done.stderr}")
        text = done.stdout
    record: dict[str, Any] = json.loads(text)
    target = str(record.get("tag") or "")
    if not target or target == pointer:
        raise ValueError(f"{ASSET} of {pointer} names no release: {record}")
    return record
