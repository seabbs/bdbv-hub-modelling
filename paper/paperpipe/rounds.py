"""Our round releases, read local first.

Each hub round's release, `round-<reference date>`, holds every model's
forecast of that round in the hub's format (`hub.zip`). `round_archives`
finds each round's asset as the output source says
(`nowcastutils.endpoints.resolve`): the copy staged under the local
root first, then the release. The rounds are those staged locally and
those released, so a round staged but not released is read too. Nothing
is uploaded.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from nowcastutils import endpoints

__all__ = ["PREFIX", "round_archives"]

log = logging.getLogger(__name__)

PREFIX = "round-"
"""Every round release's tag starts with this."""


def _released(run: endpoints.Run, repo: str) -> set[str]:
    done = endpoints.gh_release(
        run, repo, "list", "-L", "1000", "--json", "tagName"
    )
    if done.returncode != 0:
        raise RuntimeError(f"could not list {repo}'s releases: {done.stderr}")
    return {r["tagName"] for r in json.loads(done.stdout)}


def round_archives(
    repo: str,
    asset: str,
    *,
    run: endpoints.Run = subprocess.run,
    root: Path | str | None = None,
    mode: str | None = None,
) -> dict[str, Path]:
    """Return each round release's `asset`, by tag, local copy first.

    Parameters
    ----------
    repo : str
        The repository the rounds are released on, `owner/name`.
    asset : str
        The asset to read, `hub.zip`.
    run : callable
        Runs `gh`, as `subprocess.run`.
    root, mode : optional
        The local root and the output source (`nowcastutils.endpoints`).

    Returns
    -------
    dict of str to pathlib.Path
        The asset of each round that has it, in tag order. A round
        without it, locally or released, is left out.
    """
    local = endpoints.local_root(root)
    tags = {p.name for p in local.glob(f"{PREFIX}*") if p.is_dir()}
    if endpoints.source(mode) != "local":
        tags |= {t for t in _released(run, repo) if t.startswith(PREFIX)}

    def fetch(tag: str, name: str, dest: Path) -> Path:
        return endpoints.gh_download(run, repo, tag, name, dest)

    found = {}
    for tag in sorted(tags):
        try:
            found[tag] = endpoints.resolve(
                tag, asset, fetch, mode=mode, root=root
            )
        except FileNotFoundError as err:
            log.warning("%s: %s; left out.", tag, err)
    return found
