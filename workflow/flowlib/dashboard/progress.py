"""A Snakemake run's progress, from its log: the dashboard's Workflow panel.

Snakemake logs each run under its working directory, the checkout, in
`.snakemake/log/<start time>.snakemake.log` (a dry run logs none). The
newest is the run going on, or the last. Its job stats give each rule's
jobs to run; each job's start (`rule NAME:` then `jobid: N`, a group
job's members indented), end (`Finished jobid: N`) and error (`Error in
rule NAME:`, or a group's members under `jobs:`) give its state, the
last one logged; and `N of M steps (P%) done` the whole run's. It is the
same on one machine, an ssh pool and Slurm, so the panel is too: a
Slurm run's is in the snapshot the laptop copies. Everything here only
reads.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

PATTERN = "*.snakemake.log"
"""A Snakemake run's log in `.snakemake/log`."""

STATS = "Job stats:"
"""The line before the table of each rule's jobs to run."""

STAT_ROW = re.compile(r"^(\w+)\s+(\d+)$")
"""A rule's jobs in the job stats, or their `total`."""

START = re.compile(r"^( *)(?:local)?(?:rule|checkpoint) (\w+):$")
"""A job's start: its rule, indented in a group job; deeper (8 spaces)
it is a failed group job's member."""

ERROR = re.compile(r"^\s*Error in rule (\w+):$")
"""A failed job's rule."""

JOBID = re.compile(r"^\s*jobid: (\d+)$")
"""The job a start or error names."""

FINISHED = re.compile(r"^\s*Finished jobid: (\d+) \(Rule: (\w+)\)$")
"""A job that ended well, a group job's members one a line."""

STEPS = re.compile(r"^(\d+) of (\d+) steps \(.*\) done$")
"""The run's steps done of its total."""

STATES = ("done", "running", "queued", "failed")
"""A rule's jobs by state, in the panel's order."""

GROUP_ERROR_INDENT = 8
"""A failed group job lists its members' rules this deep."""


@dataclass
class Progress:
    """A run's steps done of its total, and each rule's jobs by state."""

    done: int = 0
    total: int = 0
    rules: dict[str, dict[str, int]] = field(default_factory=dict)


def parse(text: str) -> Progress:
    """Return a run's progress from its Snakemake log.

    Each rule has its jobs to run (`planned`, the last job stats', or as
    many as started if more) and how many are done, running, failed
    and queued (the rest). A job's state is the last logged: a failed
    job that is retried runs again.
    """
    planned: dict[str, int] = {}
    total = 0
    done: int | None = None
    jobs: dict[str, tuple[str, str]] = {}
    pending: tuple[str, str] | None = None
    in_stats = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if line == STATS:
            planned, in_stats = {}, True
            continue
        if in_stats:
            if not line:
                in_stats = not planned
                continue
            row = STAT_ROW.match(line)
            if row and row[1] == "total":
                total = int(row[2])
            elif row and row[1] != "job":
                planned[row[1]] = int(row[2])
            continue
        if m := START.match(line):
            failed = len(m[1]) >= GROUP_ERROR_INDENT
            pending = (m[2], "failed" if failed else "running")
        elif m := ERROR.match(line):
            pending = (m[1], "failed")
        elif (m := JOBID.match(line)) and pending:
            jobs[m[1]] = pending
            pending = None
        elif m := FINISHED.match(line):
            jobs[m[1]] = (m[2], "done")
        elif m := STEPS.match(line):
            done, total = int(m[1]), int(m[2])
    rules = {
        rule: {"planned": n, **dict.fromkeys(STATES, 0)}
        for rule, n in planned.items()
    }
    for rule, state in jobs.values():
        row = rules.setdefault(rule, {"planned": 0, **dict.fromkeys(STATES, 0)})
        row[state] += 1
    for row in rules.values():
        seen = row["done"] + row["running"] + row["failed"]
        row["planned"] = max(row["planned"], seen)
        row["queued"] = row["planned"] - seen
    return Progress(done=done or 0, total=total, rules=rules)


def newest(folder: Path) -> Path | None:
    """Return the newest Snakemake log in `folder`, None if none."""
    logs = list(folder.glob(PATTERN)) if folder.is_dir() else []
    return max(logs, key=lambda p: (p.stat().st_mtime, p.name), default=None)


_READ: dict[Path, tuple[tuple[int, float], Progress]] = {}
"""Each log's progress, read again only once it changes."""


def read(log: Path) -> Progress:
    """Return a log's progress, kept until the log changes."""
    st = log.stat()
    key = (st.st_size, st.st_mtime)
    kept = _READ.get(log)
    if kept and kept[0] == key:
        return kept[1]
    got = parse(log.read_text(errors="replace"))
    _READ.clear()
    _READ[log] = (key, got)
    return got


def section(folder: Path) -> str:
    """Return the Workflow panel: one line of counts, the rest folded.

    The line has the steps done and the jobs by state across rules, and
    when the log was last written; below it, the rules with jobs failed
    or running, as they need attention. Each rule's jobs are in a fold,
    closed at first, that keeps its state (page/keep.js).
    """
    log = newest(folder)
    if log is None:
        return "<p class=mut>no Snakemake run logged yet</p>"
    got = read(log)
    share = f" ({100 * got.done / got.total:.0f}%)" if got.total else ""
    when = datetime.fromtimestamp(log.stat().st_mtime)
    counts = {s: sum(n[s] for n in got.rules.values()) for s in STATES[1:]}
    states = "".join(f" · {n} {s}" for s, n in counts.items() if n)
    head = (
        f"<p><b>{got.done} of {got.total}</b> steps done{share}"
        f"<progress value={got.done} max={max(got.total, 1)}></progress>"
        f"{states} <span class=mut>· last written {when:%Y-%m-%d %H:%M:%S}"
        f" ({html.escape(log.name)})</span></p>"
    )
    if not got.rules:
        return head
    for state, style in (("failed", "bt bad"), ("running", "bt")):
        names = [
            f"{html.escape(rule)} ({n[state]})"
            for rule, n in got.rules.items()
            if n[state]
        ]
        if names:
            head += f'<p class="{style}"><b>{state}</b> {", ".join(names)}</p>'
    rows = "".join(
        f"<tr><td>{html.escape(rule)}"
        + "".join(f"<td>{n[s]}" for s in STATES)
        + f"<td>{n['planned']}"
        for rule, n in got.rules.items()
    )
    cols = "".join(f"<th>{s}" for s in STATES)
    return (
        f"{head}<details class=about data-keep=workflow-rules>"
        f"<summary class=mut>Jobs by rule ({len(got.rules)})</summary>"
        f"<div class=wrap><table class=tim><tr><th>rule{cols}<th>jobs{rows}"
        "</table></div></details>"
    )
