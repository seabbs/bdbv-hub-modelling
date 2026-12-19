"""Updating a live run to newer code (workflow/scripts/update_run.py).

Reads two dry runs, gives the reasons to refuse the candidate, and reads
Snakemake's incomplete markers. Standard library only.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRAINING_RULES = frozenset({"train_segment", "train_real"})
"""The rules that train on the GPU and write checkpoints."""

OUTWARD = re.compile(r"^(publish|release|land|promote|paper)[a-z_]*$")
"""Rules that write outside the machine or run the paper, as start
scripts refuse them."""

HEAD = re.compile(r"^(?:local)?(?:rule|checkpoint) (\w+):$")
FIELD = re.compile(r"^    (\w+): (.*)$")
RESUME = re.compile(
    r"prepare_segment\.py\s+(\S+)"
    r"(?:\s+--prev\s+(\S+)\s+--prev-n\s+(\d+))?"
    r"(?:\s+--n\s+(\d+))?"
)

Kind = Callable[..., str]
"""The candidate's `segments.resume_kind`: called with the segment's
trainer state, the state before, its prefix and, if the candidate's rule
passes it, the segment's own prefix."""


@dataclass(frozen=True)
class Job:
    """One planned job of a dry run."""

    rule: str
    outputs: tuple[str, ...] = ()
    reason: str = ""
    shell: str = ""

    @property
    def key(self) -> tuple[str, tuple[str, ...]]:
        """The job's identity across two plans: its rule and outputs."""
        return (self.rule, self.outputs)

    def label(self) -> str:
        """Return the rule and first output, for a report line."""
        return (
            f"{self.rule} {self.outputs[0] if self.outputs else '(no output)'}"
        )


def parse(text: str) -> list[Job]:
    """Return the jobs a dry run's output plans, in order."""
    jobs: list[Job] = []
    current: dict[str, str] | None = None
    shell: list[str] = []
    in_shell = False

    def close() -> None:
        if current is None:
            return
        outputs = tuple(
            p.strip() for p in current.get("output", "").split(",") if p.strip()
        )
        jobs.append(
            Job(
                rule=current["rule"],
                outputs=outputs,
                reason=current.get("reason", ""),
                shell="\n".join(shell).strip(),
            )
        )

    for line in text.splitlines():
        head = HEAD.match(line)
        if head:
            close()
            current, shell, in_shell = {"rule": head.group(1)}, [], False
            continue
        if current is None:
            continue
        if line.startswith("Shell command:"):
            in_shell = True
            shell.append(line.removeprefix("Shell command:"))
            continue
        if in_shell:
            if line.startswith("[") or line.startswith("Job stats:"):
                in_shell = False
                close()
                current, shell = None, []
            else:
                shell.append(line)
            continue
        field = FIELD.match(line)
        if field:
            current[field.group(1)] = field.group(2)
        elif line.startswith("Job stats:") or line.startswith("["):
            close()
            current, shell = None, []
    close()
    return jobs


def counts(jobs: Iterable[Job]) -> Counter[str]:
    """Return the number of planned jobs of each rule."""
    return Counter(j.rule for j in jobs)


def resume_args(
    job: Job,
) -> tuple[str, str | None, int | None, int | None] | None:
    """Return a segment's trainer folder, state before, its prefix and n.

    n is the segment's own prefix, None if the rule does not pass it.
    None for a job that is not a resumed segment (`prepare_segment.py`).
    """
    found = RESUME.search(job.shell)
    if not found:
        return None
    train, prev, prev_n, n = found.groups()
    return (
        train,
        prev,
        int(prev_n) if prev_n else None,
        int(n) if n else None,
    )


def _done(state: Path) -> int | None:
    """Return the outbreaks a trainer state has done, as the trainer reads.

    From `.old` if a save stopped between its renames.
    """
    for where in (state, state.with_suffix(".old")):
        try:
            return int(json.loads((where / "state.json").read_text())["done"])
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError):
            return None
    return None


def finished_reruns(
    jobs: Iterable[Job], exists: Callable[[str], bool] = os.path.exists
) -> list[Job]:
    """Return the training jobs planned again over a saved checkpoint."""
    return [
        j
        for j in jobs
        if j.rule in TRAINING_RULES and any(exists(p) for p in j.outputs)
    ]


def restarts(jobs: Iterable[Job], kind: Kind) -> list[tuple[Job, int, str]]:
    """Return the segments part way through that would not resume.

    A segment is part way through when its trainer folder's state has
    passed the prefix it starts from. It must resume from that state
    (`kept`); copying the state before (`copied`) or starting from the
    base model (`base`) would throw the training since away. A state at
    the segment's own prefix without its checkpoint cannot make it, so
    retraining it (`retrain`) is no refusal.
    """
    out = []
    for job in jobs:
        if job.rule not in TRAINING_RULES:
            continue
        args = resume_args(job)
        if args is None:
            continue
        train, prev, prev_n, n = args
        done = _done(Path(train) / "state")
        if done is None or done <= (prev_n or 0):
            continue
        extra = () if n is None else (n,)
        got = kind(f"{train}/state", prev, prev_n, *extra)
        if got not in ("kept", "retrain"):
            out.append((job, done, got))
    return out


def outward(jobs: Iterable[Job]) -> list[Job]:
    """Return the planned jobs that publish, release or run the paper."""
    return [j for j in jobs if OUTWARD.match(j.rule)]


def refusals(
    candidate: Sequence[Job],
    kind: Kind,
    exists: Callable[[str], bool] = os.path.exists,
) -> list[str]:
    """Return why the run must not move to the candidate (empty: it may)."""
    why = [
        f"finished training job planned again: {j.label()} ({j.reason})"
        for j in finished_reruns(candidate, exists)
    ]
    why += [
        f"segment part way through would not resume: {j.label()} is at "
        f"{done} outbreaks but its resume would be '{got}', not 'kept'"
        for j, done, got in restarts(candidate, kind)
    ]
    why += [f"outward job planned: {j.label()}" for j in outward(candidate)]
    return why


def report(
    current: Sequence[Job], candidate: Sequence[Job], limit: int = 40
) -> str:
    """Return the counts by rule and the jobs only one plan runs."""
    ours, theirs = counts(current), counts(candidate)
    lines = [f"{'rule':<34}{'current':>9}{'candidate':>11}"]
    for rule in sorted(set(ours) | set(theirs)):
        mark = "" if ours[rule] == theirs[rule] else "  *"
        lines.append(f"{rule:<34}{ours[rule]:>9}{theirs[rule]:>11}{mark}")
    keys = {j.key for j in current}
    new = [j for j in candidate if j.key not in keys]
    theirs_keys = {j.key for j in candidate}
    gone = [j for j in current if j.key not in theirs_keys]
    lines.append(f"only in the candidate: {len(new)}")
    lines += [f"  + {j.label()}: {j.reason}" for j in new[:limit]]
    if len(new) > limit:
        lines.append(f"  ... and {len(new) - limit} more")
    lines.append(f"only in the current: {len(gone)}")
    lines += [f"  - {j.label()}" for j in gone[:limit]]
    if len(gone) > limit:
        lines.append(f"  ... and {len(gone) - limit} more")
    return "\n".join(lines)


def marked(folder: Path | str) -> set[str]:
    """Return the paths with a Snakemake marker in `folder`.

    Snakemake names each marker by the path's URL-safe base64, split
    into folders of at most 254 characters, each but the last prefixed
    with `@` (`snakemake.persistence.file`).
    """
    folder = Path(folder)
    if not folder.is_dir():
        return set()
    out = set()
    for f in folder.rglob("*"):
        if not f.is_file():
            continue
        parts = f.relative_to(folder).parts
        b64 = "".join(p.removeprefix("@") for p in parts)
        try:
            out.add(base64.urlsafe_b64decode(b64).decode())
        except (ValueError, UnicodeDecodeError):
            continue
    return out


def unrecorded(incomplete: Path | str, root: Path | str) -> list[str]:
    """Return the saved checkpoints Snakemake has not recorded as done.

    A checkpoint file under `root` that exists while its incomplete
    marker is still there belongs to a training job Snakemake has not
    finished: stopping now makes the next run treat it as incomplete.
    """
    root = str(root).rstrip("/") + "/"
    checkpoint = re.compile(r"/train/n\d+/")
    return sorted(
        p
        for p in marked(incomplete)
        if p.startswith(root) and checkpoint.search(p) and Path(p).exists()
    )


def safe_point(trainers: Sequence[int], unrecorded: Sequence[str]) -> bool:
    """Whether no trainer runs and every saved checkpoint is recorded."""
    return not trainers and not unrecorded


def stopped(
    safe: bool, coordinators: Sequence[int], snakemakes: Sequence[int]
) -> bool:
    """Whether the run stopped after its safe point, so it may move."""
    return safe and not coordinators and not snakemakes


def function_source(text: str, name: str) -> str | None:
    """Return a top-level function's source in a module's text."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        funcs = ast.FunctionDef | ast.AsyncFunctionDef
        if isinstance(node, funcs) and node.name == name:
            return ast.get_source_segment(text, node)
    return None


def code_changes(
    code: Mapping[str, str] | str,
    paths: Mapping[str, str],
    changed: set[str],
    texts: Callable[[str], tuple[str, str]] | None,
    trainer: Callable[[str], tuple[Any, Mapping[str, str]]] | None = None,
) -> list[str]:
    """Return the trainer's hashed code that differs at the candidate.

    `code` is a checkpoint's `code_sha256`. Where it is the trainer's
    code key, one string, it differs if the candidate's key does:
    `trainer(side)` gives the key and parts (`nowcastutils.stages`
    stage "trainer", `stage_value` and `stage_parts`) of the "head" and
    the "candidate". The parts that differ between them are named, else
    "trainer", as the head's code already differs from the checkpoint's.

    Else it is a dict of digests, and `paths` its `code_paths` (where
    each name was). A file name differs if its path is in `changed`; a
    `<module>.<function>` name if the function's source differs between
    the two texts `texts(path)` gives of its module.
    """
    if isinstance(code, str):
        if trainer is None:
            return []
        key, new = trainer("candidate")
        if key == code:
            return []
        _, before = trainer("head")
        names = sorted(
            n for n in {*before, *new} if before.get(n) != new.get(n)
        )
        return names or ["trainer"]
    out = []
    for name in code:
        if name in paths:
            if paths[name] in changed:
                out.append(name)
            continue
        module, _, func = name.partition(".")
        path = paths.get(module)
        if not func or path is None or path not in changed or not texts:
            continue
        was, now = texts(path)
        if function_source(was, func) != function_source(now, func):
            out.append(name)
    return sorted(out)
