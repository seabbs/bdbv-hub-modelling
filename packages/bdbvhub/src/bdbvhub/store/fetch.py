# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Fetch the fit store: a locally made store first, else the artifact.

    python -m bdbvhub.store.fetch DIR [BUNDLE ...]

A store made on this machine (`bdbvhub fit-store fit --store
<root>/fit-store`) is the endpoint's local copy under the local root
(`nowcastutils.endpoints`). As the output source says, it replaces DIR;
else the store artifact is fetched into DIR (`bdbvhub.store.artifact`,
which CI runs directly). Nothing is uploaded.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from bdbvhub.store import artifact
from nowcastutils import endpoints

LOCAL = "fit-store"
"""The local store's folder under the local root."""


def fetch(
    where: Path,
    bundles: Sequence[str] = (),
    *,
    remote: Callable[[Path, Sequence[str]], int] = artifact.fetch,
) -> int:
    """Put the fit store in `where`; return the exit code.

    The local store, if the source mode reads local outputs and there is
    one, replaces `where`; else `remote` fetches the artifact. In `local`
    mode with no local store, fails. A `where` inside the local store, or
    holding it, fails too: replacing it would delete the store.
    """
    local = endpoints.local_dir(LOCAL)
    try:
        here_first = endpoints.reads_local(
            local.is_dir() and any(local.iterdir()), f"no fit store at {local}"
        )
    except FileNotFoundError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if here_first:
        here, there = local.resolve(), where.resolve()
        if here != there and (
            here.is_relative_to(there) or there.is_relative_to(here)
        ):
            print(
                f"ERROR: {where} is inside or holds the local fit store "
                f"{local}; not replacing it.",
                file=sys.stderr,
            )
            return 1
        if here != there:
            shutil.rmtree(where, ignore_errors=True)
            shutil.copytree(local, where)
        print(f"Read the fit store made locally, {local}.")
        return 0
    return remote(where, bundles)


def main(argv: Sequence[str]) -> int:
    """Run the command line; return the exit code."""
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    return fetch(Path(argv[0]), tuple(argv[1:]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
