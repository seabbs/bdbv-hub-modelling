"""The dashboard's public copy: checked, packed and uploaded.

The public copy is a snapshot written once (`dashboard.py --public`):
the fine-tuning page without the parts only the live dashboard shows,
with each run's newest scored checkpoints and the nowcast dates
`dashboard.publish` names, and the rounds' simulations. `problems` says
what in it may not go out: a path, an email address, a token, a log or
job name, a live-only section, the grid's test round or a held-out
nowcast date. `task workflow:dashboard-publish` copies it here, checks
it and uploads it as an asset of the `dashboard` release, and the Site
workflow checks it again and serves it at `dashboard/`, or at
`dashboard/<name>/` where the machine sets `DASHBOARD_NAME`, so people
training on different clusters each have a page (`asset`, `unpack`).

    publish.py check DIR [--forbid WORD ...] [--config FILE]
    publish.py unpack ASSETS OUT [--config FILE]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKOUT = Path(__file__).parents[3]
RELEASE = "dashboard"
"""The release whose assets are the public copies."""
ASSET = re.compile(r"^dashboard(?:-(?P<name>[a-z0-9][a-z0-9-]*))?\.tar\.gz$")
"""A packed public copy, the folder `dashboard/`, and its name if any."""
SERVES = "dashboards.yml"
"""The GitHub workflow that puts the copies on the site."""
TAKEN = ("data", "sims")
"""The unnamed copy's own folders, which no name may be."""


def asset(name: str = "") -> str:
    """Return the asset of the copy called `name`; the unnamed if empty.

    Raises
    ------
    SystemExit
        If the name is not lower-case letters, digits and hyphens, or is
        in `TAKEN`.
    """
    out = f"dashboard-{name}.tar.gz" if name else "dashboard.tar.gz"
    if not ASSET.match(out) or name in TAKEN:
        raise SystemExit(
            f"DASHBOARD_NAME: {name!r} is not lower-case letters, digits "
            f"and hyphens, or is one of {', '.join(TAKEN)}"
        )
    return out


PRIVATE = [
    (
        re.compile(
            r"(?<![\w.])/(?:home|Users|scratch|gpfs|mnt|var/folders|private)/"
        ),
        "a machine's path",
    ),
    (
        re.compile(
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
            r"\.[A-Za-z]{2,}\b"
        ),
        "an email address",
    ),
    (
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|hf_[A-Za-z0-9]{20,})"
        ),
        "a token",
    ),
    (re.compile(r"\.snakemake\.log|\bsnakemake\.log\b"), "a workflow log"),
    (
        re.compile(r"\b(?:sbatch|srun|salloc|squeue)\b|\bSLURM_\w+"),
        "a scheduler's command or setting",
    ),
    (re.compile(r"\bjob[ _-]?id\b", re.I), "a job's ID"),
]
"""What may not go out, by pattern, with what it is."""

LIVE_ONLY = re.compile(r"\bid=[\"']?(?:workflow|mailbox)\b")
"""The fine-tuning page's live-only sections (`page.LIVE_ONLY`) and the
workflow's jobs, in `index.html`."""

TEXT = {".html", ".json", ".js", ".css", ".txt", ".csv"}
"""The files read for `PRIVATE`; any other kind of file is a problem."""

DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _date_keys(value: Any) -> Iterable[str]:
    """Yield every date-named key in nested dicts (nowcast dates)."""
    if isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str) and DATE.match(k):
                yield k
            yield from _date_keys(v)
    elif isinstance(value, list):
        for v in value:
            yield from _date_keys(v)


def problems(
    folder: Path | str,
    forbid: Sequence[str] = (),
    held_out: Mapping[str, str] | None = None,
    test_seeds: Iterable[int] = (),
    test_round: int | None = None,
) -> list[str]:
    """Return what in the public copy at `folder` may not go out.

    Every file is read for `PRIVATE` and the words `forbid` (this
    machine's and the cluster's names and paths). A dataset in
    `held_out` (its key to its held-out half's first date) may name no
    nowcast date from it on (`data/<key>/`); no simulation index may be
    the test round's (`sims/index/r<test_round>.json`) or hold its seeds
    (`test_seeds`, a simulation's ID is `<seed>-<n>`).
    """
    folder = Path(folder)
    words = [w for w in forbid if w]
    seeds = {int(s) for s in test_seeds}
    out = []
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    if not (folder / "index.html").is_file():
        out.append("index.html: missing")
    for path in files:
        name = path.relative_to(folder).as_posix()
        if path.suffix not in TEXT:
            out.append(f"{name}: not a page or data file")
            continue
        text = path.read_text(errors="replace")
        for rx, what in PRIVATE:
            found = rx.search(text)
            if found:
                out.append(f"{name}: {what} ({found.group(0)[:60]})")
        out += [f"{name}: names {w!r}" for w in words if w in text]
        if name == "index.html" and (found := LIVE_ONLY.search(text)):
            out.append(f"{name}: a live-only section ({found.group(0)})")
    for key, first in (held_out or {}).items():
        for path in sorted((folder / "data" / key).rglob("*.json")):
            late = sorted(
                {
                    d
                    for d in _date_keys(json.loads(path.read_text()))
                    if d >= first
                }
            )
            if late:
                out.append(
                    f"{path.relative_to(folder).as_posix()}: "
                    "held-out nowcast dates "
                    f"({late[0]} to {late[-1]})"
                )
    index = folder / "sims" / "index"
    if test_round is not None and (index / f"r{test_round}.json").exists():
        out.append(f"sims/index/r{test_round}.json: the test round")
    if seeds:
        for path in sorted(index.glob("*.json")):
            ids = json.loads(path.read_text()).get("ids") or []
            bad = [i for i in ids if int(str(i).split("-")[0]) in seeds]
            if bad:
                out.append(
                    f"sims/index/{path.name}: {len(bad)} of the test "
                    f"round's simulations ({bad[0]})"
                )
    return out


def archive(folder: Path | str, out: Path | str) -> Path:
    """Pack the public copy at `folder` as `out`, a tar.gz of `dashboard/`."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        tar.add(folder, arcname="dashboard")
    return out


def upload(
    packed: Path,
    repo: str,
    run: Callable[..., Any] = subprocess.run,
) -> None:
    """Upload `packed` to the `dashboard` release and have it served.

    It replaces its last copy there.

    The release is made, as a pre-release, the first time.
    """
    gh = ["gh", "release"]
    found = run([*gh, "view", RELEASE, "-R", repo], capture_output=True)
    if found.returncode != 0:
        run(
            [
                *gh, "create", RELEASE, "-R", repo, "--prerelease",
                "--title", "Training dashboards",
                "--notes", "The training dashboards' public copies, served "
                "under dashboard/ on the site.",
            ],
            check=True,
        )  # fmt: skip
    run(
        [*gh, "upload", RELEASE, str(packed), "-R", repo, "--clobber"],
        check=True,
    )
    # The site takes it at its next build where this does not start.
    started = run(
        ["gh", "workflow", "run", SERVES, "-R", repo, "--ref", "main"]
    )
    if started.returncode != 0:
        print(f"{SERVES} did not start: the site's next build serves it")


def settings(
    config: Path | str = CHECKOUT / "workflow" / "config.yaml",
) -> dict:
    """Return what `problems` checks from the workflow's config.

    The German held-out half's first date (`dashboard.held_out.from`),
    and the grid's test round with its seeds (`grid_rounds.test_round`,
    `simulate.seed_base`, `simulate.batches`).
    """
    import yaml

    from nowcastgermany.evaluation import load_germany_config

    cfg = yaml.safe_load(Path(config).read_text())
    held = (cfg.get("dashboard") or {}).get("held_out") or {}
    held_out = {
        key: str(load_germany_config(CHECKOUT / path).split_date)
        for key, path in (held.get("from") or {}).items()
    }
    test = (cfg.get("grid_rounds") or {}).get("test_round")
    sim = cfg.get("simulate") or {}
    seeds: range = range(0)
    if test is not None:
        first = int(sim["seed_base"]) + 100 * int(test)
        seeds = range(first, first + int(sim["batches"]))
    return {"held_out": held_out, "test_round": test, "test_seeds": seeds}


def unpack(assets: Path | str, out: Path | str, **checks: Any) -> list[str]:
    """Unpack each copy in `assets` that passes `problems` under `out`.

    The unnamed copy goes to `out` and a named one to `out/<name>`. One
    that does not unpack or fails its check is left out, so it cannot
    hold up the others or the site. With no unnamed copy, `out` gets a
    page that lists the named ones (`listing`). Returns what was wrong,
    by asset.
    """
    out = Path(out)
    wrong = []
    named = {}
    for packed in sorted(Path(assets).glob("*.tar.gz")):
        found = ASSET.match(packed.name)
        if not found or found["name"] in TAKEN:
            wrong.append(f"{packed.name}: not a dashboard's name")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            try:
                with tarfile.open(packed) as tar:
                    tar.extractall(tmp, filter="data")
            except (tarfile.TarError, OSError) as e:
                wrong.append(f"{packed.name}: does not unpack ({e})")
                continue
            copy = Path(tmp) / "dashboard"
            if bad := problems(copy, **checks):
                wrong += [f"{packed.name}: {line}" for line in bad]
                continue
            name = found["name"] or ""
            shutil.copytree(copy, out / name, dirs_exist_ok=True)
            if name:
                made = (copy / "index.html").stat().st_mtime
                named[name] = datetime.fromtimestamp(made, UTC)
    if named and not (out / "index.html").exists():
        (out / "index.html").write_text(listing(named))
    return wrong


def listing(named: Mapping[str, datetime]) -> str:
    """Return the page that links each named copy, with when it was made."""
    rows = "\n".join(
        f'<li><a href="{name}/">{name}</a>, '
        f"updated {at:%-d %B %Y, %H:%M} UTC</li>"
        for name, at in sorted(named.items())
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Training dashboards</title>
<style>:root{{color-scheme:light dark}}
body{{font:16px system-ui,sans-serif;max-width:40rem;margin:2rem auto;
padding:0 1rem}}li{{margin:.5rem 0}}</style></head>
<body><h1>Training dashboards</h1>
<p>One for each cluster we train on.</p>
<ul>
{rows}
</ul></body></html>
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Check a public copy, or unpack the ones that pass.

    `check` returns 1, listing what may not go out, if any. `unpack`
    lists what it left out and returns 0.
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["check", "unpack"])
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("--forbid", action="append", default=[], metavar="WORD")
    p.add_argument(
        "--config", type=Path, default=CHECKOUT / "workflow" / "config.yaml"
    )
    a = p.parse_args(argv)
    if a.what == "unpack":
        if a.out is None:
            p.error("unpack needs OUT")
        for line in unpack(a.folder, a.out, **settings(a.config)):
            print(f"::error::left out {line}", file=sys.stderr)
        return 0
    found = problems(a.folder, a.forbid, **settings(a.config))
    for line in found:
        print(f"::error::{line}", file=sys.stderr)
    if not found:
        print(f"{a.folder}: nothing private, held out or live-only")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
