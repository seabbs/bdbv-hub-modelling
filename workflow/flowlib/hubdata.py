"""The BDBV hub's data commit, read with no login and no GitHub API call.

The hub's repository is public, so neither `gh` nor a login is needed,
and GitHub's API, which allows 60 reads an hour without a token to
everyone behind one address (a cluster's login node), is not used: the
commit comes from a clone of the hub's commits and trees over git
(`nowcastutils.web.mirror`), and `bdbvhub data` reads the files from
their raw URLs (`nowcastbdbv.data.tidy.fetch_hub_data`). The workflow
reads the commit in a local rule (`hub_head`), where it starts, and the
files in another (`hub_data`), so no job on a node reads GitHub.

    python3 workflow/flowlib/hubdata.py head GIT_DIR   # the data commit
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = "InsightNet-US/BDBV-Modeling-Hub"
GIT_URL = f"https://github.com/{REPO}.git"
"""The hub's repository over git."""
TARGET = "target-data/time-series.csv"
"""The hub's target data, whose last commit is the data commit."""


def head(git_dir: Path | str, url: str = GIT_URL, ref: str = "main") -> str:
    """Return the hub's data commit: the last to change its target data.

    `git_dir` keeps the clone of the hub's commits and trees between
    reads, so each read fetches only what is new.
    """
    from nowcastutils import web

    clone = web.mirror(url, git_dir)
    return web.git(clone, "log", "-1", "--format=%H", ref, "--", TARGET).strip()


def reachable(url: str = GIT_URL, timeout: float = 60) -> str | None:
    """Return why GitHub does not answer over git here, or None if it does.

    Standard library only, for the doctor.
    """
    try:
        got = subprocess.run(
            ["git", "ls-remote", "--heads", url, "main"],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as err:
        return str(err)
    if got.returncode or not got.stdout.strip():
        return got.stderr.strip() or "no answer"
    return None


def main(argv: list[str] | None = None) -> int:
    """Print the data commit (`head GIT_DIR`)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 2 and args[0] == "head":
        print(head(args[1]))
        return 0
    print("usage: hubdata.py head GIT_DIR", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
