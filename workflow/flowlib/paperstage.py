"""The paper stage of a run: the development paper, after training.

`task workflow:train` runs the targets of `DEFAULT` in turn: `finetune`
to its end, then `PAPER`, the development paper and its stored inputs. The
paper stage trains and scores nothing (`refusal`), so whatever becomes of
it the training and its scores stay as they are, and it runs again alone
with `TARGET=paper-development`. It reads no held-out data and uploads
nothing.

A compute node has no internet, so what the stage downloads is fetched
before the submit: `FETCH` on the login node, and the hub rounds'
releases (`ROUNDS`), which need gh, on the laptop, which sends them.
None of it stops a launch. Standard library only.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PAPER = "paper-development"
"""The paper stage's target, a task of workflow/Taskfile.yml."""

DEFAULT = f"finetune {PAPER}"
"""The targets a launch runs, each to its end before the next."""

FETCH = "fetch-paper"
"""The task of its downloads on the login node."""

FETCH_S = 1800
"""The seconds its downloads have, so a stuck one does not hold a launch."""

ROUNDS = ("round-releases.csv.gz", "submissions.csv")
"""What the paper's rule `round_releases` makes with gh."""

EVIDENCE = "paper/results/evidence"
"""Where a checkout's paper reads them."""

SENT = "output/paper-fetched"
"""Where the laptop leaves them in the host's checkout."""

NEVER = re.compile(
    r"^(simulate_|train_|await_|fetch_batch|evaluate_|select_checkpoint"
    r"|validation_|seven_day|score_germany|score_run_germany"
    r"|germany_nowcasts|germany_heldout|ebola_run_|ebola_reference"
    r"|ft_check|realdata_blocks|real_training)"
)
"""The rules of training, its scoring and the held-out benchmark, which
the paper stage never runs."""

KEPT = (
    "/paper/results/",
    "/paper/build/",
    "/results/germany/",
    "/output/endpoints/paper-*/",
    "/output/paper/synthetic-dev.csv.gz",
    "/results/forecasts.csv.gz",
)
"""What the stage writes in its checkout, not under ROOT."""

HELD_OUT = ("held-out/", "/paper/results/paper/")
"""Held-out results, never copied."""


PUBLISHED_FROM = "output/paper-published-from"
"""The record of the results paper/build/ holds (`paper_run`), empty for
the next render to publish them again."""


def refusal(jobs: Iterable[str]) -> str:
    """Return why the paper stage may not run the rules `jobs`, or nothing."""
    bad = sorted(j for j in jobs if NEVER.match(j))
    if not bad:
        return ""
    return (
        "the paper stage would train or score again, so it did not run: "
        + ", ".join(bad)
    )


def environment(hf_home: str) -> dict[str, str]:
    """Return the settings of the stage's jobs.

    Without `finetune` among its `TARGETS` the paper reads the scores
    there are and asks for no other (`PaperFlow.reads_only`). Its models
    are in the run's own cache.
    """
    return {"TARGETS": "score", "HF_HOME": hf_home, "AUTO_RELEASE": "off"}


def fetch(checkout: Path, hf_home: str, run: Any = None) -> None:
    """Fetch the stage's data on the login node, warning of a failure."""
    run = run or subprocess.run
    env = {**os.environ, "HF_HOME": hf_home}
    command = ["task", f"workflow:{FETCH}"]
    try:
        code = run(command, cwd=checkout, env=env, timeout=FETCH_S).returncode
    except subprocess.TimeoutExpired:
        code = 1
    if code:
        warn("not all of the paper's data could be fetched")
    missing = [f for f in ROUNDS if not (checkout / EVIDENCE / f).is_file()]
    if missing:
        warn(f"{EVIDENCE} lacks {', '.join(missing)}")


def warn(what: str) -> None:
    """Say what the paper stage lacks; the launch goes on."""
    print(
        f"warning: {what}. Training starts all the same; the paper stage "
        f"will fail until it is there (TARGET={PAPER} runs it alone).",
        file=sys.stderr,
    )


def send_rounds(checkout: Path, host: str, path: str, run: Any = None) -> bool:
    """Fetch the rounds' releases here with gh and send them to the host.

    Made in a temporary folder, so this checkout's are left as they are.
    Any failure warns, and returns False.
    """
    run = run or subprocess.run
    try:
        with tempfile.TemporaryDirectory() as tmp:
            made = Path(tmp).resolve() / "evidence"
            command = [
                "uv", "run", "--group", "paper", "snakemake",
                str(made / ROUNDS[0]), "--config", f"results={made.parent}",
                "--cores", "1", "--nolock", "--quiet", "all",
            ]  # fmt: skip
            code = run(command, cwd=checkout, timeout=FETCH_S).returncode
            if not code:
                there = f"{path}/{SENT}"
                code = run(
                    [
                        "rsync", "-a",
                        f"--rsync-path=mkdir -p {shlex.quote(there)} && rsync",
                        *(str(made / f) for f in ROUNDS),
                        f"{host}:{there}/",
                    ]
                ).returncode  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        code = 1
    if code:
        warn("the hub rounds' releases could not be fetched here and sent")
    return not code


def place_command(path: str) -> str:
    """Return the shell putting the sent files where the checkout reads them.

    Run in the checkout of the run, which `path`, the one they were sent
    to, need not be. It never fails.
    """
    sent = shlex.quote(f"{path}/{SENT}")
    # A path not from / is from the login folder.
    where = sent if path.startswith("/") else f'"$HOME"/{sent}'
    return (
        f"{{ mkdir -p {EVIDENCE} && "
        f"cp {' '.join(f'{where}/{f}' for f in ROUNDS)} {EVIDENCE}/ || true; }}"
    )


def rsync_outputs(host: str, checkout: str, local: Path) -> list[str]:
    """Return the rsync bringing the stage's outputs from its checkout.

    To the same places in this one (`KEPT`), never over a newer file and
    deleting nothing. A folder it did not write is no failure.
    """
    parents = dict.fromkeys(
        f"{p}/"
        for kept in KEPT
        for p in reversed([str(q) for q in Path(kept).parents if str(q) != "/"])
    )
    return [
        "rsync", "-az", "--update",
        *(f"--exclude={h}" for h in HELD_OUT),
        *(f"--include={p}" for p in parents),
        *(f"--include={k}***" for k in KEPT),
        "--exclude=*",
        f"{host}:{checkout}/",
        f"{local}/",
    ]  # fmt: skip


def told(record: Mapping[str, Any]) -> str:
    """Return a line on how each stage of the recorded run stands."""
    if not record.get("stage"):
        return ""
    done = ", ".join(record.get("done") or [])
    now = "" if record["state"] == "finished" else f"{record['stage']} "
    return f"Run {now}{record['state']} at {record.get('at', '?')}" + (
        f"; finished: {done}" if done else ""
    )
