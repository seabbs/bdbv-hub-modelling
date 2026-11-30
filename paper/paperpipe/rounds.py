"""Find our round releases' assets, the local copy first.

Each hub round's release, `round-<reference date>`, holds every model's
forecast of that round in the hub's format (`hub.zip`). Nothing is
uploaded.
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
    """Return each round release's `asset`, by tag.

    The tags are those staged under the local root and those released.
    The local copy wins (`nowcastutils.endpoints.resolve`, which takes
    `root` and `mode`). A round without the asset is left out.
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
