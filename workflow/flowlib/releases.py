"""What the repository's releases and the staged checkpoints hold.

`labels`: the labels of the checkpoints to score, oldest first, from the
rows `list` writes: each checkpoint staged under the local root as
`checkpoint-<spec>` (`staged`), and the checkpoint the main fine-tuning
run's release, `checkpoint-<run>`, holds (`listing`), each labelled by
its spec (`slots-<hash>` or the settings hash). Another run's release is
scored where its checkpoint is staged, as a German unit loads a settings
hash only from there or from the main run's release
(`nowcastfoundation.forecaster.resolve_checkpoint`). A real-data
checkpoint, trained on the German development half, is left out. The
labels are the ones `nowcastgermany.checkpoint` takes.

`priority` gives newer checkpoints' jobs a higher priority.

`released_seeds`: the simulation batches a `sims-r<N>` release holds.

`listing` and `release_seeds` read the releases from GitHub's API over
plain HTTPS (`nowcastutils.web.fetch`, which waits out its rate limit):
the repository is public, so neither gh nor a login is needed, and a
token (`GH_TOKEN` or `GITHUB_TOKEN`), where there is one, only lifts
GitHub's limit. A listing is one read per 100 releases, and one of the
main run's `settings.json`, a download that is not an API read.

    python3 workflow/flowlib/releases.py list OWNER/REPO   # as JSON
"""

from __future__ import annotations

import datetime as dt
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

DOWNLOAD = "https://github.com"
"""Where release assets are downloaded from, not an API read."""

FINETUNE_CONFIG = (
    Path(__file__).parents[2]
    / "packages/nowcastfoundation/config/finetune.toml"
)
"""The fine-tuning settings, whose `run` is the main fine-tuning run."""

RUN_RELEASE = "checkpoint-"
"""The prefix of a run's release, `checkpoint-<run>`, and of a
checkpoint staged by its spec, `checkpoint-<spec>`
(`nowcastfoundation.forecaster`)."""


def main_release(path: Path | str = FINETUNE_CONFIG) -> str:
    """Return the main run's release, `checkpoint-<run>` ("latest")."""
    import tomllib

    return RUN_RELEASE + str(tomllib.loads(Path(path).read_text())["run"])


def spec(settings: Mapping[str, Any]) -> str | None:
    """Return a checkpoint's label from its settings, None for real data.

    `slots-<hash>` with the series bias, else the settings hash
    (`nowcastfoundation.forecaster.checkpoint_spec`).
    """
    if settings.get("data") == "real":
        return None
    key = str(settings["hash"])
    return f"slots-{key}" if settings.get("series_bias") else key


def labels(
    listing: Iterable[Mapping[str, str]], published_from: str
) -> list[str]:
    """Return the labelled rows' labels from a cut-off, oldest first.

    A label in two rows (staged and released) takes its earlier time.
    """
    at: dict[str, str] = {}
    for r in listing:
        label, when = r.get("label"), r["publishedAt"]
        if not label or when < published_from:
            continue
        at[label] = min(at.get(label, when), when)
    return sorted(at, key=lambda lb: (at[lb], lb))


def staged(root: Path | str) -> list[dict[str, str]]:
    """Return the checkpoints staged under `root` by their spec, as rows.

    Each folder `checkpoint-<spec>` whose settings give that spec
    (`spec`), timed by its settings' modification time. Others (a real-
    data checkpoint, a release's local copy) are left out.
    """
    rows = []
    for where in sorted(Path(root).glob(f"{RUN_RELEASE}*")):
        path = where / "settings.json"
        if not path.is_file():
            continue
        label = spec(json.loads(path.read_text()))
        if label is None or where.name != RUN_RELEASE + label:
            continue
        when = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)
        rows.append(
            {
                "staged": where.name,
                "publishedAt": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "label": label,
            }
        )
    return rows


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
    main: str | None = None,
) -> list[dict[str, str]]:
    """Return `repo`'s releases, newest first, as `gh release list` did.

    Each row's `tagName` and `publishedAt` (empty for a draft), at most
    `limit` of them. The main run's release (`main`, else
    `main_release`) also has the `label` of the checkpoint it holds, from
    its `settings.json`.
    """
    main = main or main_release()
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
    rows = rows[:limit]
    for r in rows:
        if r["tagName"] == main and r["publishedAt"]:
            url = f"{DOWNLOAD}/{repo}/releases/download/{main}/settings.json"
            label = spec(_get_json(url, token, opener))
            if label is not None:
                r["label"] = label
    return rows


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

    `cfg` is the workflow's `score` settings; listed checkpoints from
    `published_from` count, less `skip`.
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
    return [] if rows is None else labels(rows, cfg["published_from"])


if __name__ == "__main__":
    if sys.argv[1:2] != ["list"] or len(sys.argv) != 3:
        raise SystemExit("usage: releases.py list OWNER/REPO")
    from nowcastutils import endpoints

    rows = listing(sys.argv[2]) + staged(endpoints.local_root())
    print(json.dumps(rows))
