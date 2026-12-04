# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Downloads of the data the studies read (hub data, benchmark files).

`fetch` waits out GitHub's rate limits: a cluster's login node shares one
address among its users, so the 60 reads an hour GitHub's API allows
without a token run out there. `mirror` keeps a clone of a repository's
commits and trees, read over git, not the API, so a repository's
history costs no API reads.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "RateLimitError",
    "download",
    "env_token",
    "fetch",
    "fetch_json",
    "git",
    "headers",
    "mirror",
]

API = "https://api.github.com"
"""GitHub's API, the only address a token is sent to."""

TOKENS = ("GH_TOKEN", "GITHUB_TOKEN")
"""The variables a token is read from, where one is set."""

RETRY_STATUS = frozenset({500, 502, 503, 504})
"""Server errors read again after a pause."""

TRIES = 5
"""Reads of a URL before `fetch` gives up."""

MAX_WAIT = 300.0
"""The longest (seconds) `fetch` waits for a rate limit to reset."""


class RateLimitError(RuntimeError):
    """GitHub's rate limit is spent for longer than `fetch` waits."""


def download(url: str, token: str | None = None) -> bytes:
    """Return the bytes at `url`.

    Parameters
    ----------
    url : str
        The address.
    token : str, optional
        A GitHub token, sent to the GitHub API only.

    Returns
    -------
    bytes
    """
    headers = {"User-Agent": "bdbv-hub-modelling"}
    if token and url.startswith("https://api.github.com"):
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data: bytes = resp.read()
    return data


def env_token(environ: Mapping[str, str] | None = None) -> str | None:
    """Return a GitHub token from `GH_TOKEN` or `GITHUB_TOKEN`, or None.

    Never needed: a token only lifts the API's limit.
    """
    env = os.environ if environ is None else environ
    return next((env[k] for k in TOKENS if env.get(k)), None)


def headers(url: str, token: str | None = None) -> dict[str, str]:
    """Return a request's headers: the token only for GitHub's API."""
    out = {"User-Agent": "bdbv-hub-modelling"}
    if url.startswith(API):
        out["Accept"] = "application/vnd.github+json"
        if token:
            out["Authorization"] = f"Bearer {token}"
    return out


def _limited(error: urllib.error.HTTPError) -> bool:
    """Return whether `error` is GitHub refusing for its rate limit."""
    if error.code == 429:
        return True
    if error.code != 403:
        return False
    got: Any = error.headers or {}
    if got.get("X-RateLimit-Remaining") == "0" or got.get("Retry-After"):
        return True
    try:
        body = error.read().decode(errors="replace")
    except (OSError, AttributeError, ValueError):
        body = ""
    return "rate limit" in body.lower()


def _pause(
    error: urllib.error.HTTPError, attempt: int, now: float
) -> tuple[float, float]:
    """Return the seconds to wait before reading again, and until when.

    `Retry-After` if GitHub sends it, else until `X-RateLimit-Reset`,
    else 1, 2, 4, ... seconds.
    """
    got: Any = error.headers or {}
    after = got.get("Retry-After")
    if after and after.strip().isdigit():
        wait = float(int(after))
        return wait, now + wait
    reset = got.get("X-RateLimit-Reset")
    if reset and reset.strip().isdigit():
        until = float(int(reset))
        return max(0.0, until - now) + 1, until
    wait = float(2 ** (attempt - 1))
    return wait, now + wait


def fetch(
    url: str,
    token: str | None = None,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], Any] = time.sleep,
    tries: int = TRIES,
    max_wait: float = MAX_WAIT,
    now: Callable[[], float] = time.time,
) -> bytes:
    """Return the bytes at `url`, waiting out rate limits and server errors.

    A rate-limited read (429, or 403 with GitHub's limit spent) waits as
    GitHub asks (`Retry-After`, else until `X-RateLimit-Reset`) and reads
    again; a server error or a dropped connection waits 1, 2, 4, ...
    seconds. Any other error fails at once.

    Parameters
    ----------
    url : str
        The address.
    token : str, optional
        A GitHub token, sent to GitHub's API only (`headers`).
    opener, sleep, now : callable
        How the URL is opened, a wait taken and the time read.
    tries : int
        Reads before the last error is raised.
    max_wait : float
        The longest single wait (seconds): a limit that resets later
        raises `RateLimitError`, saying when it resets.

    Returns
    -------
    bytes
    """
    request = urllib.request.Request(url, headers=headers(url, token))
    for attempt in range(1, tries + 1):
        try:
            with opener(request, timeout=60) as resp:
                data: bytes = resp.read()
            return data
        except urllib.error.HTTPError as error:
            limited = _limited(error)
            if not limited and error.code not in RETRY_STATUS:
                raise
            wait, until = _pause(error, attempt, now())
            if limited and wait > max_wait:
                at = time.strftime("%H:%M", time.localtime(until))
                raise RateLimitError(
                    f"GitHub's rate limit is spent until {at} ({url}). "
                    "Run again then, or set GH_TOKEN or GITHUB_TOKEN to a "
                    "token of your own where the data is fetched (never "
                    "in a job's environment)."
                ) from error
            if attempt == tries:
                raise
        except urllib.error.URLError:
            if attempt == tries:
                raise
            wait = float(2 ** (attempt - 1))
        sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def fetch_json(url: str, token: str | None = None, **kwargs: Any) -> Any:
    """Return the JSON at `url` (`fetch`)."""
    return json.loads(fetch(url, token, **kwargs))


def _git(*args: str) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    got = subprocess.run(
        ["git", *args], capture_output=True, text=True, env=env, check=False
    )
    if got.returncode:
        raise OSError(f"git {' '.join(args)}: {got.stderr.strip()}")
    return got.stdout


def mirror(
    url: str,
    git_dir: Path | str,
    tries: int = 3,
    sleep: Callable[[float], Any] = time.sleep,
) -> Path:
    """Clone or update the commits and trees of `url` into `git_dir`.

    A bare clone without file contents (`--filter=blob:none`), its
    branches kept as the remote's: a repository's history over git, at
    no cost to GitHub's API limit. A failed read is tried again after 1,
    2, ... seconds.
    """
    where = Path(git_dir)
    for attempt in range(1, tries + 1):
        try:
            if (where / "HEAD").is_file():
                _git(
                    "--git-dir", str(where), "fetch", "--quiet", "--prune",
                    "origin", "+refs/heads/*:refs/heads/*",
                )  # fmt: skip
            else:
                where.parent.mkdir(parents=True, exist_ok=True)
                _git(
                    "clone", "--quiet", "--bare", "--filter=blob:none",
                    url, str(where),
                )  # fmt: skip
            return where
        except OSError:
            if attempt == tries:
                raise
            sleep(float(2 ** (attempt - 1)))
    raise AssertionError("unreachable")  # pragma: no cover


def git(git_dir: Path | str, *args: str) -> str:
    """Return the output of git `args` in the clone at `git_dir`."""
    return _git("--git-dir", str(git_dir), *args)
