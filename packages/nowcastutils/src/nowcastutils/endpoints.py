# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Endpoint outputs: written locally, read local first, released on purpose.

A workflow step that makes an endpoint (a checkpoint, a paper input set,
a pointer record) writes its files under the local root only
(`stage`), in `<root>/<tag>/`, the folder its release would hold. No step
uploads. Uploading is a release command of its own (`release`, the
`task workflow:release-*` tasks), which refuses to replace an asset the
release already holds unless forced, prints what it would replace, and
with a dry run changes nothing.

Readers find an endpoint's asset with `resolve`, as the source mode
says: `local` (the local root only), `release` (the release only) or
`local-then-release` (the default). The mode and the local root come
from the environment (`SOURCE_ENV`, `ROOT_ENV`), else the caller's own
value, else `endpoints` in the workflow config (`CONFIG`, found from the
working directory up, so a command run outside Snakemake takes it as
the workflow's jobs do), else the defaults. A relative local root in the
config is under the folder that holds `workflow/`.

`release` runs `gh` through `run`, as `subprocess.run`, so tests pass a
stand-in.

    python -m nowcastutils.endpoints release TAG --repo OWNER/NAME
        [--root DIR] [--title T] [--notes N] [--prerelease] [--force]
        [--dry-run] [FILE...]

releases FILEs, or every file staged in `<root>/<TAG>/`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "CONFIG",
    "DEFAULT_ROOT",
    "DEFAULT_SOURCE",
    "ROOT_ENV",
    "SOURCES",
    "SOURCE_ENV",
    "ReleaseExistsError",
    "gh_assets",
    "gh_download",
    "gh_release",
    "local_dir",
    "local_root",
    "reads_local",
    "release",
    "resolve",
    "source",
    "stage",
]

SOURCES = ("local", "release", "local-then-release")
"""Where readers take an endpoint's outputs from."""

DEFAULT_SOURCE = "local-then-release"
"""The source mode when neither the environment nor the config sets it."""

SOURCE_ENV = "BDBV_OUTPUT_SOURCE"
"""Environment variable with the source mode, over the config's."""

DEFAULT_ROOT = "output/endpoints"
"""The local root, relative to the repository root, by default."""

ROOT_ENV = "BDBV_LOCAL_ROOT"
"""Environment variable with the local root, over the config's."""

CONFIG = Path("workflow") / "config.yaml"
"""The workflow config whose `endpoints` apply, under a parent folder."""

Run = Callable[..., "subprocess.CompletedProcess[str]"]
Fetch = Callable[[str, str, Path], Path]
"""Downloads asset `name` of release `tag` into a folder; returns it."""


class ReleaseExistsError(RuntimeError):
    """A release already holds an asset and replacing it was not asked."""


def _workflow_config() -> tuple[dict[str, Any], Path | None]:
    """Return `endpoints` of the nearest `CONFIG` and the folder it is in.

    Looked for in the working directory and each parent; empty, with no
    folder, where there is none.
    """
    here = Path.cwd()
    for folder in (here, *here.parents):
        path = folder / CONFIG
        if path.is_file():
            data = yaml.safe_load(path.read_text())
            got = data.get("endpoints") if isinstance(data, dict) else None
            return (got if isinstance(got, dict) else {}), folder
    return {}, None


def source(configured: str | None = None) -> str:
    """Return the source mode, as the environment or a config says.

    `SOURCE_ENV`, else `configured`, else the workflow config's
    (`CONFIG`), else `DEFAULT_SOURCE`.

    Raises
    ------
    ValueError
        If the mode is not one of `SOURCES`.
    """
    mode = (
        os.environ.get(SOURCE_ENV)
        or configured
        or _workflow_config()[0].get("source")
        or DEFAULT_SOURCE
    )
    if mode not in SOURCES:
        raise ValueError(
            f"Unknown output source {mode!r}: one of {', '.join(SOURCES)}."
        )
    return mode


def local_root(configured: Path | str | None = None) -> Path:
    """Return the local root, as the environment or a config says.

    `ROOT_ENV`, else `configured`, else the workflow config's (`CONFIG`;
    a relative one is under the folder holding `workflow/`), else
    `DEFAULT_ROOT`.
    """
    given = os.environ.get(ROOT_ENV) or configured
    if given:
        return Path(given)
    config, folder = _workflow_config()
    if folder is not None and config.get("local_root"):
        return folder / str(config["local_root"])
    return Path(DEFAULT_ROOT)


def local_dir(tag: str, root: Path | str | None = None) -> Path:
    """Return the folder an endpoint's release `tag` is staged in."""
    return local_root(root) / tag


def reads_local(
    present: bool,
    missing: str = "There is no local copy",
    *,
    mode: str | None = None,
    error: type[Exception] = FileNotFoundError,
) -> bool:
    """Return whether a reader takes its local copy, as the source mode says.

    True when the copy is `present` and the mode is not `release`; False
    when the reader goes to the release instead.

    Parameters
    ----------
    present : bool
        Whether the local copy exists.
    missing : str
        What is missing, for the error in `local` mode.
    mode : str, optional
        The configured source mode (`source`).
    error : type
        The exception raised in `local` mode with no local copy.

    Raises
    ------
    Exception
        `error`, in `local` mode if the copy is not `present`.
    """
    mode = source(mode)
    if mode != "release" and present:
        return True
    if mode == "local":
        raise error(
            f"{missing}, and the output source is local only ({SOURCE_ENV})."
        )
    return False


def stage(
    tag: str,
    files: Iterable[Path | str],
    root: Path | str | None = None,
) -> Path:
    """Copy `files` into `<root>/<tag>/`, replacing them; return the folder.

    Nothing leaves this machine. Each file is written beside its final
    name and moved into place, so a reader never sees half a file.
    """
    where = local_dir(tag, root)
    where.mkdir(parents=True, exist_ok=True)
    for f in map(Path, files):
        tmp = where / f".{f.name}.tmp"
        shutil.copyfile(f, tmp)
        tmp.replace(where / f.name)
    return where


def resolve(
    tag: str,
    asset: str,
    fetch: Fetch,
    *,
    mode: str | None = None,
    root: Path | str | None = None,
    dest: Path | None = None,
) -> Path:
    """Return asset `asset` of endpoint `tag`, as the source mode says.

    Parameters
    ----------
    tag : str
        The endpoint's release tag, also its folder under the local root.
    asset : str
        The file's name.
    fetch : callable
        Downloads it from the release, `(tag, asset, folder) -> path`.
    mode : str, optional
        The configured source mode (`source`).
    root : path, optional
        The configured local root (`local_root`).
    dest : pathlib.Path, optional
        The folder a download goes to; a fresh folder under the local
        root's `.downloads` by default.

    Raises
    ------
    FileNotFoundError
        In `local` mode, if the local root has no copy.
    """
    local = local_dir(tag, root) / asset
    if reads_local(
        local.is_file(),
        f"{asset} of {tag} is not under the local root {local_root(root)}",
        mode=mode,
    ):
        return local
    where = dest or local_root(root) / ".downloads" / tag
    where.mkdir(parents=True, exist_ok=True)
    return fetch(tag, asset, where)


def gh_release(
    run: Run, repo: str, *command: str
) -> subprocess.CompletedProcess[str]:
    """Run `gh release COMMAND -R repo` through `run`, capturing its text."""
    done: subprocess.CompletedProcess[str] = run(
        ["gh", "release", *command, "-R", repo],
        capture_output=True,
        text=True,
    )
    return done


def _missing(done: subprocess.CompletedProcess[str]) -> bool:
    """Return whether a failed `gh release` call found no release or asset."""
    return "not found" in done.stderr or "no assets" in done.stderr


def gh_assets(run: Run, repo: str, tag: str) -> set[str]:
    """Return the names of the assets release `tag` holds.

    Raises
    ------
    FileNotFoundError
        If there is no release `tag`.
    RuntimeError
        If `gh` fails otherwise.
    """
    view = gh_release(run, repo, "view", tag, "--json", "assets")
    if view.returncode != 0:
        if _missing(view):
            raise FileNotFoundError(f"{repo} has no release {tag}")
        raise RuntimeError(f"could not view {tag} in {repo}: {view.stderr}")
    return {a["name"] for a in json.loads(view.stdout).get("assets", [])}


def gh_download(run: Run, repo: str, tag: str, asset: str, dest: Path) -> Path:
    """Download asset `asset` of release `tag` into folder `dest`.

    Returns
    -------
    pathlib.Path
        The downloaded file, `dest / asset`.

    Raises
    ------
    FileNotFoundError
        If the release or its asset is missing.
    RuntimeError
        If `gh` fails otherwise.
    """
    got = dest / asset
    done = gh_release(
        run, repo, "download", tag, "-p", asset, "-O", str(got), "--clobber"
    )
    if done.returncode != 0:
        if _missing(done):
            raise FileNotFoundError(f"{tag} of {repo} has no {asset}")
        raise RuntimeError(f"could not download {tag}/{asset}: {done.stderr}")
    return got


def release(
    tag: str,
    files: Sequence[Path | str],
    *,
    repo: str,
    title: str | None = None,
    notes: str | None = None,
    prerelease: bool = False,
    force: bool = False,
    dry_run: bool = False,
    exact: bool = False,
    run: Run = subprocess.run,
) -> list[str]:
    """Upload `files` to the release `tag`, made if missing.

    An asset the release already holds is replaced only with `force`;
    without it nothing is uploaded and `ReleaseExistsError` is raised. What
    would be created, added or replaced is printed first. With `dry_run`
    only `gh release view` runs, and a replacement without `force` is
    previewed with the warning rather than refused. With `exact` the
    release is to hold `files` only: an asset not among them is deleted,
    which also needs `force`. The title and notes of an existing release
    are replaced only when given.

    Returns
    -------
    list of str
        The planned steps, as printed.

    Raises
    ------
    ReleaseExistsError
        If an asset exists and neither `force` nor `dry_run` is set.
    RuntimeError
        If `gh` fails, including a `gh release view` that fails other
        than with "release not found".
    """
    paths = [Path(f) for f in files]
    if not paths:
        raise ValueError(f"nothing to release to {tag}")
    try:
        have, exists = gh_assets(run, repo, tag), True
    except FileNotFoundError:
        have, exists = set(), False
    clash = sorted(p.name for p in paths if p.name in have)
    names = {p.name for p in paths}
    drop = sorted(have - names) if exact else []
    plan = [] if exists else [f"create release {tag} in {repo}"]
    plan += [f"replace {tag}/{n}" for n in clash]
    plan += [f"add {tag}/{p.name}" for p in paths if p.name not in have]
    plan += [f"delete {tag}/{n}" for n in drop]
    prefix = "dry run: would " if dry_run else "will "
    for step in plan:
        print(prefix + step, flush=True)
    if (clash or drop) and not force:
        message = (
            f"{tag} in {repo} already holds {', '.join(clash + drop)}; not "
            "replacing them. Run again with FORCE=1 (--force) to replace."
        )
        print(message, file=sys.stderr)
        if not dry_run:
            raise ReleaseExistsError(message)
    if dry_run:
        return plan
    if not exists:
        command = [
            "create", tag, "--latest=false",
            "--title", title or tag, "--notes", notes or "",
            *(["--prerelease"] if prerelease else []),
            *map(str, paths),
        ]  # fmt: skip
    else:
        command = [
            "upload", tag, *map(str, paths), *(["--clobber"] if clash else []),
        ]  # fmt: skip
    done = gh_release(run, repo, *command)
    if done.returncode != 0:
        raise RuntimeError(f"could not {command[0]} {tag}: {done.stderr}")
    for name in drop:
        gone = gh_release(run, repo, "delete-asset", tag, name, "-y")
        if gone.returncode != 0:
            raise RuntimeError(f"could not delete {tag}/{name}: {gone.stderr}")
    if exists and (notes is not None or title is not None):
        fields = [
            *(["--title", title] if title is not None else []),
            *(["--notes", notes] if notes is not None else []),
        ]
        edit = gh_release(run, repo, "edit", tag, *fields)
        if edit.returncode != 0:
            raise RuntimeError(f"could not edit {tag}: {edit.stderr}")
    return plan


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    up = sub.add_parser("release", help="Upload a staged endpoint.")
    up.add_argument("tag")
    up.add_argument("files", nargs="*", type=Path)
    up.add_argument("--repo", required=True)
    up.add_argument("--root", default=None)
    up.add_argument("--title", default=None)
    up.add_argument("--notes", default=None)
    up.add_argument("--prerelease", action="store_true")
    up.add_argument("--force", action="store_true")
    up.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str]) -> int:
    """Run the command line; return the exit code."""
    args = parser().parse_args(argv)
    staged = local_dir(args.tag, args.root)
    files = list(args.files) or sorted(
        p
        for p in (staged.iterdir() if staged.is_dir() else [])
        if p.is_file() and not p.name.startswith(".")
    )
    if not files:
        print(
            f"nothing to release to {args.tag}: no files given and none "
            f"staged in {staged}",
            file=sys.stderr,
        )
        return 2
    try:
        release(
            args.tag,
            files,
            repo=args.repo,
            title=args.title,
            notes=args.notes,
            prerelease=args.prerelease,
            force=args.force,
            dry_run=args.dry_run,
            # Looked up now, not when `release` was defined, so a stand-in
            # for `subprocess.run` reaches the command line too.
            run=subprocess.run,
        )
    except ReleaseExistsError:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
