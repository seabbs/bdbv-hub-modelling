"""The dashboard's public copy: checked, packed and uploaded.

The public copy is a snapshot written once (`dashboard.py --public`):
the fine-tuning page without the parts only the live dashboard shows,
with each run's newest checkpoints and the nowcast dates
`dashboard.publish` names, and the rounds' simulations. `problems` says
what in it may not go out: a path, an email address, a token, a log or
job name, a live-only section, the grid's test round or a held-out
nowcast date. `task workflow:dashboard-publish` copies it here, checks
it and uploads it as the asset of the `dashboard` release, and the Site
workflow checks it again and serves it at `dashboard/`.

    publish.py check DIR [--forbid WORD ...] [--config FILE]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

CHECKOUT = Path(__file__).parents[3]
RELEASE = "dashboard"
"""The release whose asset is the public copy."""
ASSET = "dashboard.tar.gz"
"""The public copy, packed, as the folder `dashboard/`."""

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

LIVE_ONLY = re.compile(r"\bid=[\"']?(?:status|workflow|mailbox)\b")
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
        for path in sorted((folder / "data" / key).glob("*.json")):
            late = sorted(
                {
                    d
                    for d in _date_keys(json.loads(path.read_text()))
                    if d >= first
                }
            )
            if late:
                out.append(
                    f"data/{key}/{path.name}: held-out nowcast dates "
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
    """Upload `packed` as the `dashboard` release's asset, replacing it.

    The release is made, as a pre-release, the first time.
    """
    gh = ["gh", "release"]
    found = run([*gh, "view", RELEASE, "-R", repo], capture_output=True)
    if found.returncode != 0:
        run(
            [
                *gh, "create", RELEASE, "-R", repo, "--prerelease",
                "--title", "Training dashboard",
                "--notes", "The training dashboard's public copy, served "
                "at dashboard/ on the site.",
            ],
            check=True,
        )  # fmt: skip
    run(
        [*gh, "upload", RELEASE, str(packed), "-R", repo, "--clobber"],
        check=True,
    )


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


def main(argv: Sequence[str] | None = None) -> int:
    """Check a public copy; 1, listing what may not go out, if any."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["check"])
    p.add_argument("folder", type=Path)
    p.add_argument("--forbid", action="append", default=[], metavar="WORD")
    p.add_argument(
        "--config", type=Path, default=CHECKOUT / "workflow" / "config.yaml"
    )
    a = p.parse_args(argv)
    found = problems(a.folder, a.forbid, **settings(a.config))
    for line in found:
        print(f"::error::{line}", file=sys.stderr)
    if not found:
        print(f"{a.folder}: nothing private, held out or live-only")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
