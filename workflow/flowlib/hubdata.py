"""The BDBV hub's data commit, read over plain HTTPS with no login.

The hub's repository is public, so neither `gh` nor a login is needed:
`GITHUB_TOKEN`, if set, only raises GitHub's limit of 60 unauthenticated
reads an hour. The workflow reads the commit in a local rule (`hub_head`),
where it starts, and `bdbv-hub data` the files (`hub_data`), so no job
on a node reads GitHub.

    python3 workflow/flowlib/hubdata.py head   # the data commit
    python3 workflow/flowlib/hubdata.py left   # reads left this hour
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from collections.abc import Callable
from typing import Any

REPO = "InsightNet-US/BDBV-Modeling-Hub"
HEAD_URL = (
    f"https://api.github.com/repos/{REPO}/commits"
    "?path=target-data/time-series.csv&per_page=1"
)
"""The last commit that changed the hub's target data."""
RATE_URL = "https://api.github.com/rate_limit"
"""GitHub's API limits, which reading costs nothing of."""

READS_NEEDED = 45
"""About the API reads one `bdbv-hub data` takes (one per commit that
touched the delay data, and a few more)."""

Opener = Callable[..., Any]


def get_json(
    url: str, token: str | None, opener: Opener = urllib.request.urlopen
) -> Any:
    """Return a GitHub API answer, with `token` if one is given."""
    headers = {
        "User-Agent": "bdbv-hub-modelling",
        "Accept": "application/vnd.github+json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with opener(request, timeout=60) as resp:
        return json.loads(resp.read())


def head(
    token: str | None = None, opener: Opener = urllib.request.urlopen
) -> str:
    """Return the hub's data commit: the last to change its target data."""
    return str(get_json(HEAD_URL, token, opener)[0]["sha"])


def reads_left(
    token: str | None = None, opener: Opener = urllib.request.urlopen
) -> int:
    """Return the GitHub API reads left this hour."""
    return int(
        get_json(RATE_URL, token, opener)["resources"]["core"]["remaining"]
    )


def main(argv: list[str] | None = None) -> int:
    """Print the data commit (`head`) or the reads left (`left`)."""
    args = list(sys.argv[1:] if argv is None else argv)
    token = os.environ.get("GITHUB_TOKEN") or None
    if args == ["head"]:
        print(head(token))
        return 0
    if args == ["left"]:
        print(reads_left(token))
        return 0
    print("usage: hubdata.py head|left", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
