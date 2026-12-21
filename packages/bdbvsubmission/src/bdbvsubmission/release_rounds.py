"""Make a GitHub release of each submitted round, for Zenodo to archive.

A round is released once its window has closed and every hub pull
request it opened is merged or closed. The tag is `round-<reference
date>`, at the commit the ledger records the round was submitted from,
and the notes list each hub model's submission. A round whose tag exists
is skipped, so the job runs on every trigger and releases each round
once. Releases are not marked latest, so the package's own releases
stay latest. Zenodo archives each release and gives it a DOI.

With `--update`, a released round whose notes differ from what the
ledger now gives, such as one that gained a model submitted outside CI
(`reconcile_ledger`), has its notes edited in place. The tag stays where
it is, and the notes' `## Results` section, which the Pages build adds,
is kept. A model with no run, so none of its files in the round's run
pack, gets its hub file from the hub at its pull request's merge commit
as an asset. Zenodo archived the release as it was published, and an
edit does not change that archive. `--round` limits the rounds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import (
    Runner,
    append_summary,
    read_json,
    set_outputs,
    subprocess_runner,
)
from .detect_new_vintage import HUB
from .reconcile_ledger import hub_file
from .window import parse_now, window_for

DONE = {"MERGED", "CLOSED"}
"""Hub pull request states that let a round be released."""
FOOTER = "This was opened by a bot. Please ping @seabbs for any questions."
RESULTS = "## Results"
"""The heading of the notes' section the Pages build writes."""

ReleaseView = Callable[[str], tuple[str, Sequence[str]]]
"""A release's notes and asset names, from its tag."""


@dataclass(frozen=True)
class Asset:
    """A model's hub file, to attach to its round's release."""

    name: str
    path: str
    pr_url: str


@dataclass(frozen=True)
class Release:
    """One round's release, to make or to update."""

    tag: str
    title: str
    target: str
    notes: str
    update: bool = False
    assets: tuple[Asset, ...] = ()


@dataclass(frozen=True)
class Plan:
    """What to do with one ledger round."""

    reference_date: str
    release: Release | None
    reason: str


def submissions(entry: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each hub model's submission in a ledger round, by hub model id."""
    return {
        mid: m
        for mid, m in sorted(entry.get("models", {}).items())
        if m.get("status") == "submitted" and m.get("pr_url")
    }


def notes(
    ref: str,
    subs: Mapping[str, Mapping[str, Any]],
    states: Mapping[str, str],
    commit: str,
) -> str:
    """Release notes: one row per hub model, then the commit."""
    rows = [
        "| Hub model id | Chosen model | Run | Hub pull request | State |",
        "|---|---|---|---|---|",
    ]
    for mid, m in subs.items():
        run = m.get("run", "")
        pr = m["pr_url"]
        shown = f"[{run.rsplit('/', 1)[-1]}]({run})" if run else "local"
        rows.append(
            f"| {mid} | {m.get('produced_by', '')} "
            f"| {shown} "
            f"| [#{pr.rsplit('/', 1)[-1]}]({pr}) "
            f"| {states[pr].lower()} |"
        )
    return "\n".join(
        [
            "Forecasts submitted to the BDBV Modeling Hub for the round "
            f"with reference date {ref}.",
            "",
            *rows,
            "",
            f"Submitted from commit {commit}.",
            "",
            FOOTER,
            "",
        ]
    )


def _split(body: str) -> tuple[str, str]:
    """Release notes before the results section, and that section."""
    lines = body.replace("\r\n", "\n").split("\n")
    if RESULTS not in lines:
        return body, ""
    cut = lines.index(RESULTS)
    return "\n".join(lines[:cut]), "\n".join(lines[cut:])


def _update(
    release: Release,
    subs: Mapping[str, Mapping[str, Any]],
    view: ReleaseView,
) -> Release | None:
    """The release's update to what the ledger gives, if it differs."""
    body, names = view(release.tag)
    head, results = _split(body)
    ref = release.tag.removeprefix("round-")
    assets = tuple(
        Asset(f"{ref}-{mid}.csv", hub_file(mid, ref), m["pr_url"])
        for mid, m in subs.items()
        if not m.get("run") and f"{ref}-{mid}.csv" not in names
    )
    if head.strip() == release.notes.strip() and not assets:
        return None
    notes = release.notes + ("\n" + results if results else "")
    return Release(
        release.tag, release.title, release.target, notes, True, assets
    )


def plan(
    state: Mapping[str, Any],
    now: dt.datetime,
    pr_state: Callable[[str], str],
    tag_exists: Callable[[str], bool],
    release_view: ReleaseView | None = None,
    rounds: Sequence[str] | None = None,
) -> list[Plan]:
    """Decide which ledger rounds to release.

    Parameters
    ----------
    state : mapping
        The ledger's `state.json`.
    now : datetime.datetime
        The current time.
    pr_state : callable
        Returns a hub pull request's state (`OPEN`, `MERGED` or
        `CLOSED`) from its URL.
    tag_exists : callable
        Whether a tag exists in this repository.
    release_view : callable, optional
        A release's notes and asset names from its tag. When given, a
        released round is updated where the ledger now differs.
    rounds : sequence of str, optional
        Only these reference dates.

    Returns
    -------
    list of Plan
        One per round, with the release to make or why there is none.
    """
    out = []
    for ref, entry in sorted(state.get("rounds", {}).items()):
        if rounds is not None and ref not in rounds:
            continue
        tag = f"round-{ref}"
        subs = submissions(entry)
        models = list(subs.values())
        commit = entry.get("code_commit") or (
            models[0].get("code_commit", "") if models else ""
        )
        if not subs:
            out.append(Plan(ref, None, "no submission"))
            continue
        exists = tag_exists(tag)
        if exists and release_view is None:
            out.append(Plan(ref, None, f"{tag} exists"))
            continue
        if now < window_for(dt.date.fromisoformat(ref)).closes:
            out.append(Plan(ref, None, "the window has not closed"))
            continue
        states = {m["pr_url"]: pr_state(m["pr_url"]) for m in models}
        still_open = [u for u, s in states.items() if s not in DONE]
        if still_open:
            out.append(Plan(ref, None, f"open: {', '.join(still_open)}"))
            continue
        if not commit:
            out.append(Plan(ref, None, "no submitted commit in the ledger"))
            continue
        release: Release | None = Release(
            tag,
            f"BDBV Hub round {ref}",
            commit,
            notes(ref, subs, states, commit),
        )
        if exists and release_view is not None and release is not None:
            release = _update(release, subs, release_view)
            reason = "update" if release else f"{tag} is up to date"
            out.append(Plan(ref, release, reason))
            continue
        out.append(Plan(ref, release, "ready"))
    return out


def gh_pr_state(runner: Runner) -> Callable[[str], str]:
    """Read a pull request's state with `gh`."""
    return lambda url: runner(
        ["gh", "pr", "view", url, "--json", "state", "-q", ".state"]
    ).stdout.strip()


def gh_tag_exists(runner: Runner, repo: str) -> Callable[[str], bool]:
    """Check for a tag with `gh api`."""
    return lambda tag: (
        runner(
            ["gh", "api", f"repos/{repo}/git/ref/tags/{tag}"], check=False
        ).returncode
        == 0
    )


def gh_release_view(runner: Runner, repo: str) -> ReleaseView:
    """Read a release's notes and asset names with `gh`."""

    def view(tag: str) -> tuple[str, list[str]]:
        out = runner(
            ["gh", "release", "view", tag, "-R", repo,
             "--json", "body,assets"]
        ).stdout  # fmt: skip
        data = json.loads(out or "{}")
        names = [a.get("name", "") for a in data.get("assets") or []]
        return str(data.get("body") or ""), names

    return view


def update(
    runner: Runner, repo: str, hub: str, release: Release, workdir: Path
) -> None:
    """Edit the release's notes and attach its assets; the tag stays."""
    runner(
        [
            "gh", "release", "edit", release.tag,
            "-R", repo,
            "--notes", release.notes,
            "--latest=false",
        ]
    )  # fmt: skip
    for asset in release.assets:
        sha = runner(
            ["gh", "pr", "view", asset.pr_url, "--json", "mergeCommit",
             "-q", ".mergeCommit.oid"]
        ).stdout.strip()  # fmt: skip
        text = runner(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw",
             f"repos/{hub}/contents/{asset.path}?ref={sha}"]
        ).stdout  # fmt: skip
        file = workdir / asset.name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
        runner(
            ["gh", "release", "upload", release.tag, str(file),
             "-R", repo, "--clobber"]
        )  # fmt: skip


def create(runner: Runner, repo: str, release: Release) -> None:
    """Make the release, tagging its target commit."""
    runner(
        [
            "gh", "release", "create", release.tag,
            "-R", repo,
            "--target", release.target,
            "--title", release.title,
            "--notes", release.notes,
            "--latest=false",
        ]
    )  # fmt: skip


def main(
    argv: Sequence[str] | None = None, runner: Runner = subprocess_runner
) -> int:
    """Release the rounds that are ready, or print them on a dry run."""
    p = argparse.ArgumentParser(prog="release-rounds")
    p.add_argument("--state", required=True, help="Ledger state.json.")
    p.add_argument("--repo", required=True, help="owner/name.")
    p.add_argument("--now", help="ISO time, for testing.")
    p.add_argument("--dry-run", action="store_true", help="Only print.")
    p.add_argument(
        "--update", action="store_true",
        help="Update released rounds whose notes the ledger now changes.",
    )  # fmt: skip
    p.add_argument(
        "--round", action="append", dest="rounds", default=None,
        help="Only this reference date; repeat for more.",
    )  # fmt: skip
    p.add_argument("--hub", default=HUB, help="The hub, for its files.")
    p.add_argument("--workdir", type=Path, default=None)
    args = p.parse_args(argv)
    plans = plan(
        read_json(args.state),
        parse_now(args.now),
        gh_pr_state(runner),
        gh_tag_exists(runner, args.repo),
        gh_release_view(runner, args.repo) if args.update else None,
        args.rounds,
    )
    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="round-release."))
    lines = ["| Round | Release | Reason |", "|---|---|---|"]
    released = 0
    for pl in plans:
        tag = pl.release.tag if pl.release else ""
        print(f"{pl.reference_date}: {tag or 'skip'} ({pl.reason})")
        if pl.release and args.dry_run:
            verb = "update" if pl.release.update else "release"
            print(f"  would {verb} {tag} at {pl.release.target}")
            for asset in pl.release.assets:
                print(f"  would attach {asset.name} from {asset.pr_url}")
            print(pl.release.notes)
        elif pl.release and pl.release.update:
            update(runner, args.repo, args.hub, pl.release, workdir)
            released += 1
        elif pl.release:
            create(runner, args.repo, pl.release)
            released += 1
        lines.append(f"| {pl.reference_date} | {tag} | {pl.reason} |")
    append_summary("### Round releases\n\n" + "\n".join(lines) + "\n")
    set_outputs({"released": released})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
