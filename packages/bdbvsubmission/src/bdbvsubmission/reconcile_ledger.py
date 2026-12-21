"""Record in the ledger the hub models whose hub pull request merged.

The ledger records what each Submit run did. A model submitted outside
CI, such as a forecast made locally with the same pipeline when the
run's own forecast ran out of time, is on the hub but may be in the
ledger as `failed`, or not at all. For each round and hub model this
finds the bot's merged hub pull request for it, by the marker its body carries
(`<!-- bdbv-submission:<model>:<round> -->`) or, for a body without
one, by the model's hub file for the round among its files. A model
with one that the ledger does not record as submitted is recorded as
submitted with that pull request (`detect_new_vintage.record_model`).
It has no run and no gate archive. Its chosen model is `--produced-by`,
the record's, or the `Model:` line of the pull request's body.

Writes `--state` in place and prints a table of what it did.
`steps/reconcile.sh` runs it on the ledger branch and pushes the result.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .build_pr_body import marker
from .common import (
    Runner,
    append_summary,
    read_json,
    subprocess_runner,
    write_json,
)
from .detect_new_vintage import HUB, record_model

AUTHOR = "seabbs-bot"
"""The account that opens our hub pull requests."""

_MODEL_LINE = re.compile(
    r"^Model: (?P<label>.+?)(?: \(`[^`]*`\))?"
    r"(?:\.$|, because |, the first model)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Change:
    """What was done for one round and hub model."""

    reference_date: str
    model_id: str
    action: str
    pr_url: str = ""


def hub_file(model_id: str, reference_date: str) -> str:
    """The model's file for the round in the hub."""
    return f"model-output/{model_id}/{reference_date}-{model_id}.csv"


def find_pr(
    prs: Iterable[Mapping[str, Any]], model_id: str, reference_date: str
) -> Mapping[str, Any] | None:
    """The latest merged pull request of the model's round, if any."""
    tag = marker(model_id, reference_date)
    path = hub_file(model_id, reference_date)
    found = [
        p
        for p in prs
        if tag in str(p.get("body") or "")
        or path in [f.get("path") for f in p.get("files") or []]
    ]
    if not found:
        return None
    return max(found, key=lambda p: str(p.get("mergedAt", "")))


def model_label(body: str) -> str:
    """The chosen model's label from a pull request body's `Model:` line."""
    m = _MODEL_LINE.search(body or "")
    return m.group("label") if m else ""


def reconcile(
    state: Mapping[str, Any],
    rounds: Sequence[str],
    model_ids: Sequence[str] | None,
    prs: Sequence[Mapping[str, Any]],
    *,
    produced_by: str = "",
) -> tuple[dict[str, Any], list[Change]]:
    """Record each merged hub submission the ledger lacks.

    Parameters
    ----------
    state : mapping
        The ledger's `state.json`.
    rounds : sequence of str
        Reference dates to reconcile.
    model_ids : sequence of str, optional
        Hub model ids to reconcile; by default those in each round.
    prs : sequence of mapping
        Merged hub pull requests, with `url`, `body`, `files` and
        `mergedAt` as `gh pr list --json` gives them.
    produced_by : str, optional
        The chosen model's label for every model recorded.

    Returns
    -------
    tuple
        The new ledger and one `Change` per round and model.
    """
    new: dict[str, Any] = json.loads(json.dumps(state))
    changes = []
    for ref in rounds:
        entry = new.get("rounds", {}).get(ref, {})
        held_models = entry.get("models", {})
        for mid in model_ids or sorted(held_models):
            held = held_models.get(mid, {})
            if held.get("status") == "submitted" and held.get("pr_url"):
                changes.append(
                    Change(ref, mid, "already submitted", held["pr_url"])
                )
                continue
            pr = find_pr(prs, mid, ref)
            if pr is None:
                changes.append(Change(ref, mid, "no merged hub PR"))
                continue
            new = record_model(
                new,
                ref,
                mid,
                status="submitted",
                archive="",
                produced_by=produced_by
                or held.get("produced_by")
                or model_label(str(pr.get("body") or "")),
                pr_url=str(pr["url"]),
                run="",
                code_commit=held.get("code_commit")
                or entry.get("code_commit", ""),
            )
            changes.append(Change(ref, mid, "recorded", str(pr["url"])))
    return new, changes


def merged_prs(
    runner: Runner, hub: str = HUB, author: str = AUTHOR
) -> list[dict[str, Any]]:
    """The author's merged pull requests on the hub."""
    out = runner(
        [
            "gh", "pr", "list",
            "-R", hub,
            "--state", "merged",
            "--author", author,
            "--limit", "1000",
            "--json", "number,url,body,files,mergedAt",
        ]
    ).stdout  # fmt: skip
    prs: list[dict[str, Any]] = json.loads(out or "[]")
    return prs


def main(
    argv: Sequence[str] | None = None, runner: Runner = subprocess_runner
) -> int:
    """Reconcile the ledger's rounds with the hub's merged pull requests."""
    p = argparse.ArgumentParser(prog="reconcile-ledger")
    p.add_argument("--state", required=True, help="Ledger state.json.")
    p.add_argument(
        "--round", action="append", required=True, dest="rounds",
        help="Reference date; repeat for more rounds.",
    )  # fmt: skip
    p.add_argument(
        "--model-id", action="append", dest="model_ids", default=None,
        help="Hub model id; repeat for more (default: the round's).",
    )  # fmt: skip
    p.add_argument("--produced-by", default="", help="The model's label.")
    p.add_argument("--hub", default=HUB)
    p.add_argument("--author", default=AUTHOR)
    args = p.parse_args(argv)
    new, changes = reconcile(
        read_json(args.state),
        args.rounds,
        args.model_ids,
        merged_prs(runner, args.hub, args.author),
        produced_by=args.produced_by,
    )
    write_json(args.state, new)
    lines = ["| Round | Hub model id | Action | Hub pull request |"]
    lines.append("|---|---|---|---|")
    lines += [
        f"| {c.reference_date} | {c.model_id} | {c.action} | {c.pr_url} |"
        for c in changes
    ]
    table = "\n".join(lines)
    print(table)
    append_summary("### Ledger reconciled with the hub\n\n" + table + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
