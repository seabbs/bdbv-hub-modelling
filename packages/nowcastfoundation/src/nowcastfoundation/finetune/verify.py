# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Check that a fine-tuned checkpoint's hash recomputes from its commit.

A checkpoint's `settings.json` holds its trainer's code key
(`code_sha256`, `nowcastutils.stages`, with its variant `code_variant`),
and the commit the trainer ran from (`code_commit`). This recomputes the
key from that commit's code (`git archive`); for a checkpoint from
before code keys, whose `code_sha256` is the sha256 of each file, each
file's from that commit (`git show`). Also the settings hash from the
hashed settings, and the sha256 of the outbreak lists. It prints any
mismatch, and exits 1 if there is one.

On a node without git (a Slurm cluster's compute node, where the
controller verifies), the code state the submit read with git and
passed to each job (`BDBV_CODE_COMMIT`, `BDBV_CODE_CHECKOUT`,
`BDBV_CODE_CLEAN`; workflow/flowlib/codestate.py) stands in, as for the
trainer's commit: a checkpoint at the commit the checkout is, with no
tracked file changed, is checked against the checkout's code, which is
that commit's (`passed_tree`). Another commit's code needs git.

    uv run finetune-verify <ROOT>/runs/finetuned/train/n800
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from nowcastutils import stages

FOUNDATION = "src/bdbvhubrenewal/forecasters/foundation.py"
"""Where the module whose functions `code_sha256` names `foundation.<name>`
was at the commits of checkpoints whose settings record no `code_paths`:
the layout before the packages split, which those commits still have."""

NOT_HASHED = (
    "hash",
    "code_commit",
    "device",
    "held_out_loss_start",
    "held_out_loss",
    "held_out_loss_nowcast",
    "held_out_loss_forecast",
    "held_out_loss_by_level",
    "held_out_loss_by_source",
    "seconds",
    "train_seconds",
    "wall_seconds",
    "checkpoint_above",
    "worst_block_check",
    "real_validation_sha256",
    "real_validation_loss",
    "real_validation_loss_nowcast",
    "real_validation_loss_forecast",
    "code_paths",
    "code_variant",
    "trainer_code",
    "batch_tuning",
    "fraction",
)
"""Settings written after the hash is taken."""


def function_source(text: str, name: str) -> str:
    """Return a top-level function's source as `inspect.getsource` does."""
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            lines = text.splitlines(keepends=True)
            return "".join(lines[first - 1 : node.end_lineno])
    raise KeyError(name)


def git_show(commit: str, path: str) -> bytes:
    """Return a file's bytes at a commit."""
    return subprocess.run(
        ["git", "show", f"{commit}:{path}"], capture_output=True, check=True
    ).stdout


@contextlib.contextmanager
def git_tree(commit: str) -> Iterator[Path]:
    """Yield a folder holding the code of `commit`, removed after.

    Its packages, workflow and paper.
    """
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "code.tar"
        subprocess.run(
            [
                "git",
                "archive",
                "-o",
                str(archive),
                commit,
                "packages",
                "workflow",
                "paper",
            ],
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(Path(tmp) / "tree", filter="data")
        yield Path(tmp) / "tree"


TreeAt = Callable[[str], contextlib.AbstractContextManager[Path]]


def checkout_root() -> Path:
    """Return the checkout this runs from.

    The repository root the trainer hashes its paths against
    (`finetune.chronos.ROOT`).
    """
    from nowcastfoundation.finetune import chronos

    return Path(chronos.ROOT).resolve()


def is_passed_commit(commit: str) -> bool:
    """Return whether the checkout is `commit`'s code.

    By the code state passed to this job: that commit, for this
    checkout, with no tracked file changed (workflow/flowlib/codestate.py).
    """
    env = os.environ
    return (
        bool(commit)
        and env.get("BDBV_CODE_COMMIT", "") == commit
        and env.get("BDBV_CODE_CHECKOUT", "") == str(checkout_root())
        and env.get("BDBV_CODE_CLEAN", "") == "1"
    )


@contextlib.contextmanager
def passed_tree(_commit: str) -> Iterator[Path]:
    """Yield the checkout, which is the commit's code (`is_passed_commit`)."""
    yield checkout_root()


def code_problems(
    settings: dict[str, Any], tree: TreeAt | None = None
) -> list[str]:
    """Return a problem if the code key does not recompute at its commit.

    The trainer's stage (`realdata-trainer` for a real-data checkpoint,
    which hashes its blocks) at the checkpoint's variant, in that
    commit's code with that commit's records: the checkout's where it is
    that commit (`is_passed_commit`), else by git (`git_tree`), looked up
    at the call so a test can stand in for it.
    """
    commit = settings.get("code_commit", "")
    stage = "realdata-trainer" if "blocks_sha256" in settings else "trainer"
    if tree is None:
        tree = passed_tree if is_passed_commit(commit) else git_tree
    try:
        with tree(commit) as root:
            got = stages.stage_value(stage, root, settings["code_variant"])
    except FileNotFoundError as error:
        if "git" not in str(error):
            raise
        return [
            f"there is no git here to read {commit[:9]}'s code, and the "
            "checkout is not that commit unchanged: verify where git is"
        ]
    if got != settings["code_sha256"]:
        return [f"the code at {commit[:9]} is not the code hashed"]
    return []


def problems(
    where: Path,
    read: Callable[[str, str], bytes] = git_show,
    tree: TreeAt | None = None,
) -> list[str]:
    """Return the ways a checkpoint does not match its recorded commit."""
    settings = json.loads((where / "settings.json").read_text())
    commit = settings.get("code_commit", "")
    if "code_variant" in settings:
        return [
            *code_problems(settings, tree),
            *settings_problems(settings),
            *list_problems(where, settings),
        ]
    # Each name's path at the commit; a name is the path where none is
    # recorded (settings written before files could move).
    paths = settings.get("code_paths", {})
    found = []
    for name, want in settings["code_sha256"].items():
        if name.startswith("foundation."):
            text = read(commit, paths.get("foundation", FOUNDATION)).decode()
            got = hashlib.sha256(
                function_source(text, name.split(".", 1)[1]).encode()
            ).hexdigest()
        else:
            got = hashlib.sha256(
                read(commit, paths.get(name, name))
            ).hexdigest()
        if got != want:
            found.append(f"{name} at {commit[:9]} is not the code hashed")
    return [
        *found,
        *settings_problems(settings),
        *list_problems(where, settings),
    ]


def list_problems(where: Path, settings: dict[str, Any]) -> list[str]:
    """Return a problem for each outbreak list that is not the one hashed."""
    found = []
    for name, key in (
        ("outbreaks.txt", "outbreaks_sha256"),
        ("consumed.txt", "consumed_sha256"),
    ):
        if key in settings:
            got = hashlib.sha256((where / name).read_bytes()).hexdigest()
            if got != settings[key]:
                found.append(f"{name} is not the list hashed")
    return found


def settings_hash(settings: dict[str, Any]) -> str:
    """Return a checkpoint's hash: its settings but `NOT_HASHED`.

    The first 12 hex digits of their SHA-256, as sorted JSON. The trainer
    and interim checkpoints take it here, so verify recomputes the same.
    """
    hashed = {k: v for k, v in settings.items() if k not in NOT_HASHED}
    text = json.dumps(hashed, sort_keys=True).encode()
    return hashlib.sha256(text).hexdigest()[:12]


def settings_problems(settings: dict[str, Any]) -> list[str]:
    """Return a problem if the hashed settings do not give the hash."""
    if settings_hash(settings) != settings["hash"]:
        return ["the settings do not give the hash"]
    return []


def main() -> None:
    """Check the checkpoint in `sys.argv[1]`."""
    found = problems(Path(sys.argv[1]))
    for line in found:
        print(line)
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
