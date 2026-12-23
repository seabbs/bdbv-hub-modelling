# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Backtest scores over time, one point per deploy of the site from main.

The gh-pages branch keeps every deploy. A deploy from main is the commit
`Deploying to gh-pages from @ <repo>@<sha>`, so each one maps to the
main commit it was built from. Pull request previews are left out. Each
deploy's `figures/scoresummary-backtest-<target>.json` holds the
per-forecast scores of the backtest. This module summarises
them as the summary charts do (as `relative_skill`, over the
forecasts the baseline also made), by baseline, target week, pool and
model,
over all forecasts and over the common forecasts only (`_common`), and
writes one row per deploy and each of those.

A commit can deploy more than once: the fit store reruns the build when it
stores new fits, and every build refreshes the hub data. Scores can
therefore move without a code change. `break` is true where the origins,
releases or number of forecasts scored for a model differ from its
previous deploy, so a jump there is not a model effect. A change in the
baseline itself shows in `base_crps`. Deploys before the switch to CRPS
score WIS only, so their CRPS is missing. Deploys before 2026-11-09 have
one summary, `scoresummary-backtest.json`, scored on each later release
as reported, which is read as the `latest` target.

Usage::

    git fetch origin gh-pages
    uv run score-history [--ref origin/gh-pages]
        [--out results/score-history.csv]

With `--current`, the summaries in that figures directory are the last
point. Without the branch it says the history is unavailable and writes
nothing. It imports pandas only, not the rest of the package.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

DEPLOY = re.compile(r"^Deploying to gh-pages from @ \S+@([0-9a-f]{40})\b")
"""A deploy from main, and the main commit it was built from."""

FILES: Mapping[str, str] = {
    "figures/scoresummary-backtest-latest.json": "latest",
    "figures/scoresummary-backtest-complete.json": "complete",
    "figures/scoresummary-backtest.json": "latest",
}
"""Summary file and the target it scores."""

SKIP_MODELS = frozenset({"as reported"})
"""Rows in older summaries that are not models."""

MATCH = ("origin", "release", "place", "week")

Deploy = tuple[str, str, str, str, Mapping[str, Any]]
"""Source commit, deploy time, gh-pages commit, target and summary."""


def source_sha(message: str) -> str | None:
    """Return the main commit a deploy was built from, or None."""
    m = DEPLOY.match(message)
    return None if m is None else m.group(1)


def forecasts(summary: Mapping[str, Any]) -> pd.DataFrame:
    """Return a summary's per-forecast scores with their labels.

    Origins, releases, places and weeks are named, not indexed, so
    forecasts match across deploys.
    """
    models = [m["name"] for m in summary["models"]]
    keys = [m["key"] for m in summary["metrics"]]
    width = len(MATCH) + 1 + len(keys)
    rows = pd.DataFrame(
        [r[:width] for r in summary["rows"]],
        columns=["model", *MATCH, *keys],
    )
    names = {
        "model": models,
        "origin": summary["origins"],
        "release": summary["releases"],
        "place": [p["id"] for p in summary["places"]],
        "week": summary["weeks"],
    }
    pools = [p["pool"] for p in summary["places"]]
    rows["pool"] = [pools[i] for i in rows["place"]]
    for col, labels in names.items():
        rows[col] = [labels[i] for i in rows[col]]
    return rows.loc[~rows["model"].isin(SKIP_MODELS)]


def _pairs(
    rows: pd.DataFrame, relative: Sequence[str], baselines: Sequence[str]
) -> pd.DataFrame:
    """Pair each forecast with the baseline's same forecast, per baseline.

    As `relative_skill`, without importing the package (and JAX).
    """
    on = ["deploy", "pool", *MATCH]
    frames = []
    for baseline in baselines:
        base = rows.loc[rows["model"] == baseline, [*on, *relative]]
        frames.append(
            rows.merge(base, on=on, suffixes=("", "_b")).assign(
                baseline=baseline
            )
        )
    return pd.concat(frames, ignore_index=True)


def _common(pairs: pd.DataFrame) -> pd.Series:
    """Flag each pair in its model, baseline and target week's common set.

    The window runs back from the newest deploy and keeps the length that
    maximises common forecasts times deploys.
    """
    key = pairs["origin"] + "|" + pairs["release"] + "|" + pairs["place"]
    flag = pd.Series(False, index=pairs.index)
    for _, g in pairs.groupby(["baseline", "model", "week"], sort=False):
        sets = key[g.index].groupby(g["deploy"]).agg(set).sort_index()
        shared: set[str] | None = None
        best: tuple[int, list[int], set[str]] = (0, [], set())
        window: list[int] = []
        for deploy, keys in zip(
            reversed(sets.index.tolist()), reversed(sets.tolist()), strict=True
        ):
            shared = keys if shared is None else shared & keys
            if not shared:
                break
            window = [*window, deploy]
            if len(shared) * len(window) > best[0]:
                best = (len(shared) * len(window), window, shared)
        inside = g["deploy"].isin(best[1]) & key[g.index].isin(best[2])
        flag[g.index[inside.to_numpy()]] = True
    return flag


def _summarise(
    pairs: pd.DataFrame,
    by: Sequence[str],
    keys: Sequence[str],
    relative: Sequence[str],
) -> pd.DataFrame:
    """Mean of each metric and, for relative ones, over the baseline's."""
    grp = pairs.groupby([*by, "pool", "model"], sort=False)
    out = grp[list(keys)].mean()
    out.insert(0, "n", grp.size())
    for k in relative:
        b = grp[f"{k}_b"].mean()
        out[f"base_{k}"] = b
        out[f"rel_{k}"] = out[k] / b.where(b > 0)
    rel = [f"rel_{k}" for k in relative]
    base = [f"base_{k}" for k in relative]
    return out.reset_index()[[*by, "pool", "model", "n", *keys, *base, *rel]]


def _metrics(summaries: Iterable[Mapping[str, Any]]) -> tuple[list[str], ...]:
    keys: dict[str, bool] = {}
    for s in summaries:
        for m in s["metrics"]:
            keys[m["key"]] = keys.get(m["key"], False) or m["relative"]
    return list(keys), [k for k, r in keys.items() if r]


def history(
    deploys: Iterable[Deploy], baselines: Sequence[str] | None = None
) -> pd.DataFrame:
    """Summarise each deploy's scores, oldest first, and flag breaks.

    Parameters
    ----------
    deploys : iterable of (str, str, str, str, mapping)
        Source commit, deploy time, gh-pages commit, target and summary,
        oldest first.
    baselines : sequence of str, optional
        Models to divide by. Defaults to every model.

    Returns
    -------
    pandas.DataFrame
        One row per deploy, target, baseline, `split` (`"week <target
        week>"`), `common` (only the week's common set, see `_common`),
        pool and model: `deploy_time`, `source_sha`, `pages_sha`, `n`, the
        mean of each metric (with `base_<metric>` and `rel_<metric>` for
        relative metrics), `origins`, `releases` and `break`.
        `break` is true where `n` changes, where a model first appears
        or, over all forecasts, where the origins or releases change.
    """
    deploys = list(deploys)
    keys, relative = _metrics(d[4] for d in deploys)
    meta = pd.DataFrame(
        [
            {
                "deploy": i,
                "deploy_time": time,
                "source_sha": sha,
                "pages_sha": pages,
                "target": target,
                "origins": ";".join(summary["origins"]),
                "releases": ";".join(summary["releases"]),
            }
            for i, (sha, time, pages, target, summary) in enumerate(deploys)
        ]
    )
    rows = pd.concat(
        [forecasts(d[4]).assign(deploy=i) for i, d in enumerate(deploys)],
        ignore_index=True,
    )
    rows = rows.merge(meta[["deploy", "target"]], on="deploy")
    seen = list(dict.fromkeys(rows["model"]))
    chosen = seen if baselines is None else [b for b in baselines if b in seen]
    pairs = _pairs(rows, relative, chosen)
    pairs = pairs.assign(split="week " + pairs["week"], common=False)
    common = pd.concat(
        [
            target.loc[_common(target)].assign(common=True)
            for _, target in pairs.groupby("target", sort=False)
        ]
    )
    by = ["deploy", "baseline", "split", "common"]
    out = _summarise(pd.concat([pairs, common]), by, keys, relative)
    out = out.merge(meta, on="deploy")
    out = out.sort_values("deploy", kind="stable").reset_index(drop=True)
    series = ["target", "baseline", "split", "common", "pool", "model"]
    prev = out.groupby(series)[["origins", "releases", "n"]].shift()
    scope = (prev[["origins", "releases"]] != out[["origins", "releases"]]).any(
        axis=1
    )
    out["break"] = (prev["n"] != out["n"]) | (scope & ~out["common"])
    first = ["deploy_time", "source_sha", "pages_sha", "target"]
    rest = [c for c in out.columns if c not in {*first, "deploy"}]
    return out[[*first, *rest]]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], capture_output=True, text=True, check=True
    ).stdout


def walk(ref: str) -> list[Deploy]:
    """Return the score summaries of each deploy from main, oldest first.

    Identical summaries are read once, which keeps a partial clone
    (`git fetch --filter=blob:none`) to a few blob fetches.
    """
    log = _git("log", "--reverse", "--format=%H%x09%cI%x09%s", ref)
    found: list[tuple[str, str, str, str, str]] = []
    for line in log.splitlines():
        pages, time, message = line.split("\t", 2)
        sha = source_sha(message)
        if sha is None:
            continue
        listed = {}
        for entry in _git("ls-tree", pages, "figures/").splitlines():
            meta, path = entry.split("\t", 1)
            listed[path] = meta.split()[2]
        seen = set()
        for path, target in FILES.items():
            if path in listed and target not in seen:
                seen.add(target)
                found.append((sha, time, pages, target, listed[path]))
    blobs = {}
    for oid in dict.fromkeys(f[4] for f in found):
        try:
            blobs[oid] = json.loads(_git("cat-file", "blob", oid))
        except json.JSONDecodeError:
            continue
    return [(*f[:4], blobs[f[4]]) for f in found if f[4] in blobs]


def current_deploys(figures: Path, sha: str, time: str) -> Iterator[Deploy]:
    """Yield this build's summaries from its figures, as a deploy."""
    for target in ("latest", "complete"):
        path = figures / f"scoresummary-backtest-{target}.json"
        if path.exists():
            yield sha, time, "", target, json.loads(path.read_text())


BASELINES = ("randomwalk", "randomwalknowcast")
"""Baselines the page offers. Each one adds a set per pool, split and
forecast set to the chart data."""


def latest_per_commit(deploys: Iterable[Deploy]) -> list[Deploy]:
    """Keep each commit and target's latest deploy, in deploy order."""
    deploys = list(deploys)
    last = {(d[0], d[3]): i for i, d in enumerate(deploys)}
    return [d for i, d in enumerate(deploys) if last[(d[0], d[3])] == i]


def main(argv: Sequence[str] | None = None) -> None:
    """Write the score history."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default="origin/gh-pages")
    parser.add_argument("--out", default="results/score-history.csv")
    parser.add_argument("--current", help="This build's figures directory")
    parser.add_argument("--current-sha", default="HEAD")
    args = parser.parse_args(argv)
    try:
        deploys = walk(args.ref)
    except subprocess.CalledProcessError as err:
        print(f"Deploy history unavailable: {err.stderr}", file=sys.stderr)
        deploys = []
    if args.current:
        now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        sha = args.current_sha
        if sha == "HEAD":
            with contextlib.suppress(subprocess.CalledProcessError):
                sha = _git("rev-parse", "HEAD").strip()
        deploys += current_deploys(Path(args.current), sha, now)
    deploys = latest_per_commit(deploys)
    hist = history(deploys, BASELINES) if deploys else None
    if hist is None:
        return
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        hist.to_csv(out, index=False, float_format="%.6g")
        print(f"Wrote {len(hist)} rows to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
