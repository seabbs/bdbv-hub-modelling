"""What the repository's releases hold.

`labels`: checkpoint labels of releases published from a cut-off, the
final run's `chronos-slots-<hash>` first as `slots-<hash>`, then
`chronos-ft-<hash>` as `<hash>`, each group oldest first. Other releases
are left out. The labels must be the ones `nowcastgermany.checkpoint`
takes.

`by_time` orders the same labels oldest first across both kinds, and
`priority` gives newer checkpoints' jobs a higher priority.

`released_seeds`: the simulation batches a `sims-r<N>` release holds.

`listing` and `release_seeds` read the releases from GitHub's API over
plain HTTPS (`nowcastutils.web.fetch`, which waits out its rate limit):
the repository is public, so neither gh nor a login is needed, and a
token (`GH_TOKEN` or `GITHUB_TOKEN`), where there is one, only lifts
GitHub's limit. A listing is one read per 100 releases.

    python3 workflow/flowlib/releases.py list OWNER/REPO   # as JSON
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

API_ENV = "BDBV_GITHUB_API"
"""The GitHub API's base, if not GitHub's own (a test's file:// folder)."""


def _api() -> str:
    return os.environ.get(API_ENV, "https://api.github.com") + "/repos"


LIMIT = 500
"""The most releases listed, as the workflow listed them with gh."""

SLEEP: Callable[[float], Any] = time.sleep
"""How a read waits for GitHub's limit (`nowcastutils.web.fetch`)."""

FT = "chronos-ft-"
SLOTS = "chronos-slots-"


def labels(
    listing: Iterable[Mapping[str, str]], published_from: str
) -> list[str]:
    """Return the checkpoint labels of release list rows (`listing`)."""
    order = {}
    for r in listing:
        tag, at = r["tagName"], r["publishedAt"]
        if at < published_from:
            continue
        if tag.startswith(SLOTS):
            order["slots-" + tag.removeprefix(SLOTS)] = (0, at)
        elif tag.startswith(FT):
            order[tag.removeprefix(FT)] = (1, at)
    return sorted(order, key=order.__getitem__)


def by_time(
    listing: Iterable[Mapping[str, str]], published_from: str
) -> list[str]:
    """Return the checkpoint labels of `labels`, oldest published first."""
    at = {r["tagName"]: r["publishedAt"] for r in listing}
    tag = {
        lb: (SLOTS + lb.removeprefix("slots-"))
        if lb.startswith("slots-")
        else FT + lb
        for lb in labels(listing, published_from)
    }
    return sorted(tag, key=lambda lb: at[tag[lb]])


def priority(order: Sequence[str], label: str, base: float) -> float:
    """Return a job's priority, newer checkpoints higher, within `base`.

    The labels of `order` (oldest first) take `base` plus their rank as
    a fraction below one, so scoring keeps its place among the rules;
    any other label (the reference) takes `base`.
    """
    if label not in order:
        return base
    return base + (list(order).index(label) + 1) / (len(order) + 1)


def released_seeds(names: Iterable[str]) -> set[int]:
    """Return the batches whose counts and settings are both assets."""
    ext = {"counts": ".csv.gz", "settings": ".csv"}
    have: dict[int, set[str]] = {}
    for name in names:
        m = re.fullmatch(r"(counts|settings)-(\d+)(\.csv(?:\.gz)?)", name)
        if m and m[3] == ext[m[1]]:
            have.setdefault(int(m[2]), set()).add(m[1])
    return {s for s, kinds in have.items() if len(kinds) == 2}


def release_seeds(
    repo: str,
    round_: int,
    token: str | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> set[int]:
    """Return the batches release `sims-r<round_>` of `repo` holds.

    None for a round not released yet, or when GitHub does not answer.
    """
    url = f"{_api()}/{repo}/releases/tags/sims-r{round_}"
    try:
        found = _get_json(url, token, opener)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError):
        return set()
    return released_seeds(a["name"] for a in found.get("assets", []))


def listing(
    repo: str,
    token: str | None = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    limit: int = LIMIT,
) -> list[dict[str, str]]:
    """Return `repo`'s releases, newest first, as `gh release list` did.

    Each row's `tagName` and `publishedAt` (empty for a draft), at most
    `limit` of them.
    """
    rows: list[dict[str, str]] = []
    page = 1
    while len(rows) < limit:
        url = f"{_api()}/{repo}/releases?per_page=100&page={page}"
        got = _get_json(url, token, opener)
        rows += [
            {
                "tagName": r["tag_name"],
                "publishedAt": r.get("published_at") or "",
            }
            for r in got
        ]
        if len(got) < 100:
            break
        page += 1
    return rows[:limit]


def _get_json(url: str, token: str | None, opener: Callable[..., Any]) -> Any:
    """Return GitHub's answer at `url`, waiting out its rate limit."""
    from nowcastutils import web

    return web.fetch_json(
        url, token or web.env_token(), opener=opener, sleep=SLEEP
    )


def _listing(path: Path | str) -> list[dict[str, Any]] | None:
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def chosen(listing: Path | str, cfg: Mapping[str, Any]) -> list[str]:
    """Return the checkpoints to score: `cfg["labels"]`, else the listed.

    `cfg` is the workflow's `score` settings; listed releases published
    from `published_from` count, less `skip`.
    """
    if cfg["labels"] is not None:
        return list(cfg["labels"])
    rows = _listing(listing) or []
    skip = set(cfg.get("skip") or ())
    found = labels(rows, cfg["published_from"])
    return [lb for lb in found if lb not in skip]


def oldest_first(listing: Path | str, cfg: Mapping[str, Any]) -> list[str]:
    """Return `cfg["labels"]`, else the listed checkpoints oldest first.

    None if the listing is not there yet: a job's priority cannot wait
    for it.
    """
    if cfg["labels"] is not None:
        return list(cfg["labels"])
    rows = _listing(listing)
    return [] if rows is None else by_time(rows, cfg["published_from"])


if __name__ == "__main__":
    if sys.argv[1:2] != ["list"] or len(sys.argv) != 3:
        raise SystemExit("usage: releases.py list OWNER/REPO")
    print(json.dumps(listing(sys.argv[2])))
