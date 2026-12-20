"""Run the workflow on a Slurm cluster from a laptop.

On the laptop, `CLUSTER` in config/local.env names the cluster as
`<ssh host>:<checkout on the cluster>`. Every laptop command reaches the
cluster over ssh with it, and reads the cluster's ROOT from that
checkout's own config/local.env, so none needs a path typed.

On the laptop (`task workflow:<command>`; each with `--local`, the
task's LOCAL=1, does the same for a run on this machine instead):

    hpc.py setup     clone or update the cluster's checkout to this commit,
                     uv sync, fetch the data and Chronos-3, run the doctor
    hpc.py train [--run R | --runs "A B"] [--target T] [--ref R]
                     [--variant V] [--share S] [--parallel-runs N]
                     [--fresh "A,B"]
                     update the checkout (REF: a worktree of its own),
                     then submit (below), with the same options the local
                     tasks take (flowlib.variants); FRESH runs train from
                     step 0, their checkpoints moved aside (`start_afresh`)
    hpc.py status    the controllers by variant, the jobs, and each run's
                     variant, commit, newest checkpoint, trainer step and
                     speed, and its checkpoints scored
    hpc.py dashboard copy the dashboards every 5 minutes and serve them here
    hpc.py publish [--dry-run]  write the dashboard's public copy on the
                     cluster, copy it here, check it and upload it as the
                     `dashboard` release's asset, which the site serves
                     at dashboard/ (flowlib.dashboard.publish); with
                     --dry-run, checked and packed but not uploaded
    hpc.py logs [--run R] [--lines N]  the newest controller log and the
                     run's newest trainer log
    hpc.py stop [--variant V | --all]  stop the controllers and cancel
                     the old scoring jobs, or stop one variant's controller
                     alone; sims and trainers run on. --all cancels every
                     job of ours, sims and trainers too
    hpc.py results [--run R]  copy what the HPC run keeps (the rounds'
                     simulations but the test round's, the runs' links
                     to them, not trainer state, blocks or caches; of
                     run R alone if given) into this machine's ROOT, as
                     the HPC lays it out with its file times, with the
                     staged copies of its checkpoints, so the paper,
                     dashboard and releases read it as a run here. It
                     never overwrites a newer file here but a code key's
                     file or a run's link, deletes nothing, and stops on
                     a run whose checkpoints here have other settings
                     than the HPC's
    hpc.py release --run R [--ck DIR] [--force] [--dry-run]
                     bring run R home (`results --run R`; DIR too, where
                     it is under the HPC's ROOT), then release its
                     reported checkpoint, or the staged copy DIR to its
                     -dev release, with this machine's gh, as the HPC's
                     login node has none. Without CLUSTER, or with
                     --local, the release alone

On the cluster's login node:

    hpc.py login-submit [TARGET]  doctor, data fetch, the FRESH runs'
                     progress moved aside, then sbatch the controller
                     (1 core, 4 GB, 7 days), with the code checked by git
                     here passed to it (flowlib.codestate)
    hpc.py clean [--yes]  remove what can be remade, once results are back

In the controller job:

    hpc.py controller [TARGET]  run the target, again while work is
                     left, so every run of train_runs trains in turn

The login node runs only these steps and the fetches, which need the
internet the nodes lack. Snakemake runs in the controller job and submits
the work. Where a job cannot submit jobs (`sbatch` refused inside a
job), the controller runs on the login node under `nice -n 19` instead,
and `login-submit` says so.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CHECKOUT = Path(__file__).parents[2]
sys.path.insert(0, str(CHECKOUT / "workflow"))

from flowlib import codestate, compute, doctor, localconfig, markers  # noqa: E402
from flowlib.dashboard import publish  # noqa: E402
from flowlib.dashboard.serve import CLUSTER_EVERY  # noqa: E402

CONTROLLER = ("--cpus-per-task=1", "--mem=4G", "--time=7-00:00:00")
"""The controller job's request: it only plans and submits jobs."""

JOB_PREFIX = "bdbv"
"""The prefix of every Slurm job of the workflow (the profile's
`slurm-jobname-prefix`, and the controller's name)."""

REMADE = (
    "rounds/*/sims",
    "runs/*/sims",
    "runs/*/train/state",
    "blocks",
    "jax-cache",
    "dashboard/sims",
)
"""What `clean` removes under ROOT: simulations, trainer state, cut
blocks, compile caches and simulation summaries, all remade from the
code and seeds."""

LEFT = (
    "runs/*/sims",
    "runs/*/train/state",
    "blocks",
    "jax-cache",
    "dashboard/sims",
)
"""What `results` leaves on the cluster, under ROOT: trainer state, cut
blocks, compile caches and simulation summaries. The rounds' simulations
come home, as the paper's simulation figures, the round summaries and the
validation forecasts' inputs read them; the test round's never do
(`config_test_round`). The runs' links to their rounds' batches come
after the rest, with the HPC's times (`rsync_stamps`)."""

ENDPOINTS = "output/endpoints"
"""Where a checkout stages endpoints (the workflow config's `local_root`),
the checkpoints the paper loads among them."""

CONFIG = CHECKOUT / "workflow" / "config.yaml"
"""The workflow config, whose `runs` name the runs a task starts."""

SCORED = "germany-days"
"""The scoring unit a run's checkpoint is scored by once its German unit
is done (`flowlib.scoring.GERMANY_UNIT`; this script runs under the login
node's own Python, without the workflow's packages)."""

LINES = 40
"""The lines `logs` shows of each log."""

OFFLINE = {"UV_NO_SYNC": "1", "UV_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
"""The controller's jobs run with no internet and no environment sync."""

SIZES = ("base", "mini", "tiny")
"""The Chronos-3 sizes the runs of `train_runs` fine-tune."""

CHRONOS = (
    "uv run --group chronos python -c "
    '"from huggingface_hub import snapshot_download; '
    + "; ".join(f"snapshot_download('amazon/chronos-3-{s}')" for s in SIZES)
    + '"'
)


def cluster(cfg: Mapping[str, str]) -> tuple[str, str]:
    """Return the cluster's ssh host and checkout (`CLUSTER`)."""
    host, sep, path = (cfg.get("CLUSTER") or "").partition(":")
    if not (host and sep and path):
        raise SystemExit(
            "set CLUSTER=<ssh host>:<checkout on the cluster> in "
            "config/local.env (for example CLUSTER=hpc:bdbv-hub-modelling)"
        )
    return host, path


def on_cluster(host: str, path: str, command: str) -> list[str]:
    """Return ssh running `command` in the cluster's checkout.

    In a login shell, so `task` and `uv` are on its PATH.
    """
    inner = f"cd {shlex.quote(path)} && {command}"
    return ["ssh", host, f"bash -lc {shlex.quote(inner)}"]


def remote_value(host: str, path: str, key: str) -> str:
    """Return one setting of the cluster checkout's local config."""
    got = subprocess.run(
        on_cluster(
            host, path, f"python3 workflow/flowlib/localconfig.py {key}"
        ),
        capture_output=True,
        text=True,
        check=True,
    )
    return got.stdout.strip()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=CHECKOUT, capture_output=True, text=True, check=True
    ).stdout.strip()


def pushed_commit(ref: str = "HEAD") -> tuple[str, str]:
    """Return `ref`'s commit and the https remote, once pushed."""
    head = _git("rev-parse", f"{ref}^{{commit}}")
    if not _git("branch", "-r", "--contains", head):
        raise SystemExit(f"push {head[:12]} first: the cluster fetches it")
    url = _git("remote", "get-url", "origin")
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.removeprefix("git@github.com:")
    return head, url


def worktree_command(path: str, commit: str) -> str:
    """Return the shell readying `commit` in a worktree of its own.

    `<path>-<commit[:12]>`, beside the checkout, with its environment
    synced, so several refs run side by side and nothing running moves.
    It reads the checkout's config/local.env (flowlib.localconfig).
    """
    q = shlex.quote
    where = f"{path}-{commit[:12]}"
    return (
        f"cd {q(path)} && git fetch -q origin"
        f" && {{ [ -d {q(where)} ] || git worktree add -q --detach"
        f" {q(where)} {q(commit)}; }}"
        f" && cd {q(where)} && uv sync --all-groups"
    )


def busy_command() -> str:
    """Return the shell refusing while a workflow controller is queued.

    A queued or running controller refuses, so two never move one
    checkout. Other workflow jobs left queued or running do not refuse: the new
    controller starts once they end (`old_jobs`).
    """
    return (
        f'if squeue -u "$USER" -h -o %j | grep -q "^{JOB_PREFIX}-controller"; '
        'then echo "a workflow controller is queued or running: '
        'task workflow:stop, and let it end, first" >&2; exit 1; fi'
    )


def update_command(path: str, url: str, commit: str) -> str:
    """Return the shell bringing the cluster's checkout to `commit`.

    It refuses while a controller is queued or running (`busy_command`).
    """
    q = shlex.quote
    return (
        f"{busy_command()}; "
        f"if [ ! -d {q(path)}/.git ]; then git clone -q {q(url)} {q(path)}; fi"
        f" && cd {q(path)} && git fetch -q origin"
        f" && git checkout -q --detach {q(commit)}"
    )


def setup() -> int:
    """Bring the cluster to this commit and ready it (laptop)."""
    host, path = cluster(localconfig.read())
    commit, url = pushed_commit()
    steps = " && ".join(
        [
            "uv sync --all-groups",
            "{ [ -f config/local.env ] || cp config/local.env.example "
            "config/local.env; }",
            "task workflow:fetch",
            'HF_HOME="$(python3 workflow/flowlib/machine.py hf-home)" '
            + CHRONOS,
            "python3 workflow/flowlib/doctor.py",
        ]
    )
    command = f"{update_command(path, url, commit)} && {steps}"
    return subprocess.run(
        ["ssh", host, f"bash -lc {shlex.quote(command)}"]
    ).returncode


def submit(
    target: str,
    share: str = "",
    ref: str = "",
    variant: str = "",
    runs: str = "",
    parallel_runs: str = "",
    fresh: str = "",
) -> int:
    """Bring the cluster to a commit and submit the run (laptop).

    This checkout's HEAD in the cluster's checkout, or `ref` in a worktree
    of its own (`worktree_command`). `share` names the run's share of the
    cluster (`HPC_SHARE`), `parallel_runs` the most runs that train at
    once (`PARALLEL_RUNS`), and `variant` and `runs` are the local tasks'
    VARIANT and RUNS (flowlib.variants); empty: the cluster's settings.
    `fresh` names the runs whose training starts afresh, once, at the
    submit (`login_submit`).
    """
    host, path = cluster(localconfig.read())
    commit, url = pushed_commit(ref or "HEAD")
    ready = (
        worktree_command(path, commit)
        if ref
        else update_command(path, url, commit)
    )
    given = (
        ("HPC_SHARE", share),
        ("PARALLEL_RUNS", parallel_runs),
        ("VARIANT", variant),
        ("RUNS", runs),
        ("FRESH", fresh),
    )
    env = "".join(f"{k}={shlex.quote(v)} " for k, v in given if v)
    command = (
        f"{ready} && {env}"
        f"python3 workflow/scripts/hpc.py login-submit {shlex.quote(target)}"
    )
    return subprocess.run(
        ["ssh", host, f"bash -lc {shlex.quote(command)}"]
    ).returncode


def controller_name(root: str) -> str:
    """Return the job name of the controller of the runs under `root`."""
    key = hashlib.sha256(str(Path(root).expanduser()).encode()).hexdigest()
    return f"{JOB_PREFIX}-controller-{key[:8]}"


KEEP_RULES = ("simulate_batch", "simulate_chunk", *sorted(compute.GPU_RULES))
"""The rules whose old jobs a new controller waits on: the sims and the
trainers (`compute.GPU_RULES`), which write files it plans on (batches,
checkpoints, the trainer's state). A stop leaves them running. Every
other workflow job, its scoring, is planned again, the dates it finished
kept (its done-store), so it is cancelled (`stale_jobs`, `stop_command`).
A test checks these are the workflow's sim and trainer rules."""

PART_RULE = "simulate_part_[0-9]+"
"""The rules of partly done chunks (`simulate_part_<stem>`), one a chunk:
kept as the batch rules are, and counted as one rule, `simulate_part`.
A pattern both Python and awk read."""

KEEP = re.compile(
    rf"^rule_({'|'.join([*KEEP_RULES, PART_RULE])})(_wildcards|$)"
)
"""A kept job's Slurm comment, which the executor sets to `rule_<rule>`
and its wildcards."""


def _workflow_jobs() -> list[tuple[str, str]]:
    """Return the workflow's jobs queued or running here, with comments.

    Its controllers are left out: these are the jobs a stopped run left.
    """
    listing = subprocess.run(
        ["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %j %k"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    out = []
    for line in listing.splitlines():
        job, name, comment = ([*line.split(maxsplit=2), "", ""])[:3]
        if name.startswith(JOB_PREFIX) and not name.startswith(
            f"{JOB_PREFIX}-controller"
        ):
            out.append((job, comment))
    return out


def old_jobs() -> list[str]:
    """Return the ids of the old sims and trainers a controller waits on."""
    return [job for job, c in _workflow_jobs() if KEEP.match(c)]


FRESH_MOVED = (
    "state",
    "state.old",
    "state.tmp",
    "consumed.txt",
    "history.json",
    "stream-status.json",
    "memory.csv",
    "views.csv",
    "evals",
    "timings",
    "benchmarks",
    "trainer",
)
"""What a run's `train` folder holds of its training besides its
checkpoints: the state it resumes from (`state`, and `.old` and `.tmp` of
a save cut short), the order, history, status, memory, views and
evaluation snapshots a resumed trainer carries on, the segments' timings
and benchmarks, and the trainer's parts (`trainrun.PARTS`). Its blocks
and batch cache are not the training's own."""

CHECKPOINT_DIR = re.compile(r"^n\d+$")
"""A saved checkpoint's folder in `train`, moved with the rest."""


def fresh_runs(given: str) -> list[str]:
    """Return the runs `FRESH` names, by comma or space."""
    return [r for r in re.split(r"[,\s]+", given) if r]


def _writable(path: Path) -> None:
    """Give the owner write permission on `path` and all under it.

    A checkpoint's files are read-only (`protected`), so the run moved
    aside can still be removed by hand.
    """
    for p in [path, *path.rglob("*")] if path.is_dir() else [path]:
        if not p.is_symlink():
            p.chmod(p.stat().st_mode | 0o200)


def start_afresh(
    root: Path | str, runs: Sequence[str], now: datetime | None = None
) -> str:
    """Move each run's training aside, so it trains from step 0.

    Its checkpoints `n<N>` and what `FRESH_MOVED` names in
    `<root>/runs/<run>/train` go to `train/state-old-<UTC stamp>` (then
    `-2`, ...), with write permission, never deleted. Returns what it
    did, to print.

    Raises
    ------
    SystemExit
        If a run has no folder under `<root>/runs`.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    lines = []
    for run in runs:
        train = Path(root).expanduser() / "runs" / run / "train"
        if not train.is_dir():
            raise SystemExit(f"FRESH: no run {run} at {train}")
        aside = train / f"state-old-{stamp}"
        i = 1
        while aside.exists():
            i += 1
            aside = train / f"state-old-{stamp}-{i}"
        checkpoints = sorted(
            (p.name for p in train.iterdir() if CHECKPOINT_DIR.match(p.name)),
            key=lambda n: int(n[1:]),
        )
        moved = [n for n in FRESH_MOVED if (train / n).exists()]
        moved += checkpoints
        if moved:
            aside.mkdir()
            for name in moved:
                (train / name).rename(aside / name)
            _writable(aside)
            lines.append(f"{run}: moved {', '.join(moved)} to {aside}")
        else:
            lines.append(f"{run}: nothing of its training to move")
    return "\n".join(lines)


def trainer_jobs(runs: Sequence[str]) -> list[str]:
    """Return the ids of the queued or running trainers of `runs`.

    A trainer's comment is `rule_<rule>_wildcards_<run>_<n or part>`: the
    executor joins its wildcards' values, the run's first.
    """
    names = "|".join(re.escape(r) for r in runs)
    rules = "|".join(sorted(compute.GPU_RULES))
    of_run = re.compile(rf"^rule_({rules})_wildcards_({names})(_|$)")
    return [job for job, c in _workflow_jobs() if of_run.match(c)]


def stale_jobs() -> list[str]:
    """Return the ids of the old scoring jobs, cancelled at a restart."""
    return [job for job, c in _workflow_jobs() if not KEEP.match(c)]


def sbatch_command(
    cfg: Mapping[str, str],
    target: str,
    variant: str = "",
    commit: str = "",
    after: Sequence[str] = (),
) -> list[str]:
    """Return the sbatch line of the controller job running `target`.

    One controller runs per ROOT at a time (`singleton` on a name per
    ROOT): two Snakemake runs from different checkouts each lock only
    their own, so on one ROOT they could write the same shared file (a
    round, the hub data, a score cache) at once. A second waits for the
    first. It starts once the jobs `after` end (`afterany`). Its comment
    names its variant and commit, for status and stop.
    """
    logs = Path(cfg["ROOT"]).expanduser() / "logs"
    account = cfg.get("SLURM_ACCOUNT")
    wait = f",afterany:{':'.join(after)}" if after else ""
    return [
        "sbatch",
        f"--job-name={controller_name(cfg['ROOT'])}",
        f"--dependency=singleton{wait}",
        f"--comment=variant={variant or '-'};commit={commit[:12] or '-'}",
        *CONTROLLER,
        *([f"--account={account}"] if account else []),
        f"--output={logs}/controller-%j.log",
        "--export=ALL",
        f"--wrap=python3 workflow/scripts/hpc.py controller {target}",
    ]


PASSES = 20
"""The most passes of its target a controller runs (`controller`)."""


def planned_jobs(text: str) -> dict[str, int]:
    """Return the jobs per rule of a dry run's job stats (none if done)."""
    rows = re.findall(r"^(\w+)\s+(\d+)$", text, re.M)
    return {rule: int(n) for rule, n in rows if rule != "total"}


def controller(target: str, run: Any = subprocess.run) -> int:
    """Run `target` again while it has work left (the controller job).

    A run's turn comes once the run before it ends, so its work is
    planned only by a pass after (flowlib.training `turn_come`): one
    controller trains every run of `train_runs` in turn. It stops when a
    pass fails, when a dry run plans nothing, or when a pass leaves the
    same jobs planned as before it.
    """
    task = ["task", f"workflow:{target}"]
    before: dict[str, int] | None = None
    for _ in range(PASSES):
        code = run(task, cwd=CHECKOUT).returncode
        if code:
            return int(code)
        plan = run(
            [*task, "--", "-n", "--quiet", "rules"],
            cwd=CHECKOUT,
            capture_output=True,
            text=True,
        )
        if plan.returncode:
            print(plan.stdout + plan.stderr, file=sys.stderr)
            return int(plan.returncode)
        jobs = planned_jobs(plan.stdout)
        if not jobs:
            return 0
        if jobs == before:
            print(
                f"no progress: the same jobs are planned again: {jobs}",
                file=sys.stderr,
            )
            return 1
        before = jobs
        print(f"more work planned, another pass: {jobs}")
    return 0


def jobs_can_submit(cfg: Mapping[str, str]) -> bool:
    """Return whether a job here may submit jobs (`sbatch --test-only`).

    Asked once in a one-minute job and kept in `<ROOT>/.jobs-can-submit`.
    """
    seen = Path(cfg["ROOT"]).expanduser() / ".jobs-can-submit"
    if seen.is_file():
        return seen.read_text().strip() == "yes"
    account = cfg.get("SLURM_ACCOUNT")
    got = subprocess.run(
        [
            "srun", "--cpus-per-task=1", "--mem=500M", "--time=2",
            *([f"--account={account}"] if account else []),
            "sbatch", "--test-only", "--wrap=true",
        ],
        capture_output=True,
        text=True,
    )  # fmt: skip
    ok = got.returncode == 0
    seen.write_text("yes\n" if ok else "no\n")
    return ok


def clean_markers(
    cfg: Mapping[str, str], run: Any = subprocess.run
) -> str | None:
    """Clean up the marks a stopped controller left; return why it can't.

    Snakemake marks a running job's outputs and refuses to plan while a
    marked output exists. A controller stopped while it waited for a
    checkpoint (`await_segment`) leaves its marks on the checkpoint the
    trainer then saves. A whole checkpoint or batch has its metadata
    cleaned up (`flowlib.markers`); any other marked file is named, for a
    human to look at.
    """
    found = markers.stale(CHECKOUT / ".snakemake" / "incomplete", CHECKOUT)
    if not found:
        return None
    clean, bad = markers.triage(found, CHECKOUT)
    if bad:
        return f"{len(bad)} marked files are not whole: " + "; ".join(bad)
    got = run(
        ["uv", "run", "--group", "paper", "snakemake", "--cleanup-metadata",
         *clean, *compute.args(cfg)],
        cwd=CHECKOUT,
    )  # fmt: skip
    if got.returncode:
        return f"cleaning up the metadata of {len(clean)} files failed"
    print(f"cleaned up the metadata of {len(clean)} whole marked files")
    return None


def login_submit(target: str) -> int:
    """Check, fetch and submit the controller (login node).

    The runs `FRESH` names start their training afresh here, once a
    submit (`start_afresh`), unless a trainer of theirs is queued or
    running; the controller is not passed `FRESH`, so its passes and
    retries resume.
    """
    os.environ.update(OFFLINE)
    fresh = fresh_runs(os.environ.pop("FRESH", ""))
    cfg = localconfig.read()
    text, code = doctor.report(doctor.checks())
    print(text)
    if code:
        return code
    # FRESH runs move first, so the marks a stopped run left on their
    # checkpoints are on files no longer there and need no cleanup.
    if fresh:
        busy = trainer_jobs(fresh)
        if busy:
            print(
                "not submitted: FRESH runs' trainers are queued or running "
                f"({' '.join(busy)}); stop them first",
                file=sys.stderr,
            )
            return 1
        print(start_afresh(cfg["ROOT"], fresh))
    why = clean_markers(cfg)
    if why:
        print(f"not submitted: {why}", file=sys.stderr)
        return 1
    subprocess.run(["task", "workflow:fetch"], cwd=CHECKOUT, check=True)
    state = codestate.of(CHECKOUT, doctor.grid_file())
    if state is None:
        raise SystemExit("git must run here, where the run is submitted")
    logs = Path(cfg["ROOT"]).expanduser() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **state.env()}
    if jobs_can_submit(cfg):
        stale = stale_jobs()
        if stale:
            print(
                "Cancelling the old scoring jobs, planned again with their "
                "finished dates kept: " + " ".join(stale)
            )
            subprocess.run(["scancel", *stale], check=False)
        after = old_jobs()
        if after:
            print(
                "The controller starts once these workflow jobs end: "
                + " ".join(after)
            )
        line = sbatch_command(
            cfg, target, cfg.get("VARIANT", ""), state.commit, after
        )
        return subprocess.run(line, env=env).returncode
    log = logs / f"controller-login-{int(time.time())}.log"
    print(
        "A job here cannot submit jobs, so the controller runs on this login "
        f"node at the lowest priority (nice -n 19); its log: {log}"
    )
    with log.open("w") as out:
        subprocess.Popen(
            [
                "nice", "-n", "19",
                "python3", "workflow/scripts/hpc.py", "controller", target,
            ],
            cwd=CHECKOUT, env=env, stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
    return 0


def rsync_snapshot(
    host: str, root: str, local: Path, name: str = "dashboard-snapshot"
) -> list[str]:
    """Return the rsync copying the cluster's dashboard snapshot here.

    `name`: the folder under its reports, the public copy's for
    `publish_dashboard`.
    """
    return [
        "rsync",
        "-az",
        "--delete",
        f"{host}:{root}/reports/{name}/",
        f"{local}/",
    ]


def rsync_results(
    host: str, root: str, local: Path, run: str = ""
) -> list[str]:
    """Return the rsync copying what a run keeps (not `LEFT`) here.

    The HPC's ROOT into this machine's, run `run`'s folder alone if
    given, never the test round's folder. Never over a newer file here
    (`--update`), and deleting nothing; files keep the HPC's times
    (`-a`), so nothing made from them is older here.
    """
    test = config_test_round()
    only = (
        [
            "--include=/runs/",
            f"--include=/runs/{run}/",
            f"--include=/runs/{run}/**",
            "--exclude=*",
        ]
        if run
        else []
    )
    return [
        "rsync",
        "-az",
        "--update",
        *([f"--exclude=/rounds/r{test}/"] if test is not None else []),
        *(f"--exclude=/{k}/" for k in LEFT),
        *only,
        f"{host}:{root}/",
        f"{local}/",
    ]


def rsync_staged(
    host: str, path: str, tags: Sequence[str], local: Path
) -> list[str]:
    """Return the rsync copying the staged copies `tags` here.

    From the HPC checkout's `ENDPOINTS` into this one's, never over a
    newer file.
    """
    return [
        "rsync",
        "-az",
        "--update",
        *(f for t in tags for f in (f"--include=/{t}/", f"--include=/{t}/**")),
        "--exclude=*",
        f"{host}:{path}/{ENDPOINTS}/",
        f"{local}/",
    ]


def rsync_folder(host: str, remote: str, local: Path) -> list[str]:
    """Return the rsync copying folder `remote` on the HPC to `local`."""
    return ["rsync", "-az", "--update", f"{host}:{remote}/", f"{local}/"]


def run_hashes(root: Path | str, run: str = "") -> dict[str, str]:
    """Return the settings hash of each checkpoint under `root`'s runs.

    Keyed by the checkpoint's folder under `root`, of run `run` alone if
    given, trainer state left out. The HPC runs it from its source
    (`hashes_command`), so it reads with the standard library alone.
    """
    import json
    from pathlib import Path

    base = Path(root)
    out = {}
    for p in sorted(base.glob(f"runs/{run or '*'}/train/**/settings.json")):
        rel = p.parent.relative_to(base)
        if "state" in rel.parts:
            continue
        try:
            got = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(got, dict) and got.get("hash"):
            out[str(rel)] = str(got["hash"])
    return out


def hashes_command(root: str, run: str = "") -> str:
    """Return the shell command printing `run_hashes` of `root` as JSON."""
    script = "\n".join(
        [
            "from __future__ import annotations",
            textwrap.dedent(inspect.getsource(run_hashes)),
            "import json, sys",
            "print(json.dumps(run_hashes(sys.argv[1], sys.argv[2])))",
        ]
    )
    return f"python3 -c {shlex.quote(script)} {shlex.quote(root)} " + (
        shlex.quote(run)
    )


def clashes(here: Mapping[str, str], there: Mapping[str, str]) -> list[str]:
    """Return the runs with checkpoints on both machines of other settings.

    A run clashes where a checkpoint on both has another hash on each,
    or where no hash of its checkpoints here is one of the HPC's.
    """

    def by_run(hashes: Mapping[str, str]) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for where, key in hashes.items():
            out.setdefault(Path(where).parts[1], {})[where] = key
        return out

    mine, theirs = by_run(here), by_run(there)
    return [
        run
        for run in sorted(set(mine) & set(theirs))
        if any(
            theirs[run][k] != v
            for k, v in mine[run].items()
            if k in theirs[run]
        )
        or not set(mine[run].values()) & set(theirs[run].values())
    ]


def staged_tags(root: Path, run: str = "") -> list[str]:
    """Return the tags of the staged checkpoints of `root`'s runs."""
    tags = set()
    for p in root.glob(f"runs/{run or '*'}/train/**/published.json"):
        got = _read_json(p)
        if isinstance(got, dict) and got.get("tag"):
            tags.add(str(got["tag"]))
    return sorted(tags)


STAMPS = ("keys", "scores/keys")
"""The code keys' files under ROOT (`flowlib.scoring.key_file`), each
named by its key, which `rsync_stamps` brings with the HPC's times."""


def rsync_stamps(host: str, root: str, local: Path, run: str = "") -> list[str]:
    """Return the rsync of the files whose names say what they stand for.

    The code keys' files (`STAMPS`) and the runs' links to their rounds'
    batches (run `run`'s alone if given), which the validation forecasts
    read. A copy made here first is dated here, after the HPC's outputs
    made from them, which would then run again; so these come over with
    the HPC's times (`-a`) whatever their time here (no `--update`).
    Deleting nothing.
    """
    runs = run or "*"
    return [
        "rsync",
        "-az",
        *(f"--include=/{d}/***" for d in STAMPS),
        "--include=/scores/",
        "--include=/runs/",
        f"--include=/runs/{runs}/",
        f"--include=/runs/{runs}/sims/***",
        "--exclude=*",
        f"{host}:{root}/",
        f"{local}/",
    ]


def results(run: str = "") -> int:
    """Copy what the HPC run keeps into this machine's ROOT.

    Run `run`'s alone if given, then the code keys and the runs' links
    with the HPC's times (`rsync_stamps`), then its checkpoints' staged
    copies (`ENDPOINTS`), which the paper loads. Nothing is copied where a run
    here has checkpoints of other settings than the HPC's (`clashes`).
    """
    cfg = localconfig.read()
    host, path = cluster(cfg)
    root = remote_value(host, path, "ROOT")
    here = Path(cfg["ROOT"]).expanduser()
    got = subprocess.run(
        on_cluster(host, path, hashes_command(root, run)),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = (got.stdout or "").strip().splitlines()
    there = json.loads(lines[-1]) if lines else {}
    if bad := clashes(run_hashes(here, run), there):
        print(
            f"{', '.join(bad)}: the run under {here}/runs has checkpoints "
            "of other settings than the HPC's; move it aside, then copy "
            "again",
            file=sys.stderr,
        )
        return 1
    here.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(rsync_results(host, root, here, run))
    if not done.returncode:
        done = subprocess.run(rsync_stamps(host, root, here, run))
    if done.returncode or not (tags := staged_tags(here, run)):
        return done.returncode
    staged = CHECKOUT / ENDPOINTS
    staged.mkdir(parents=True, exist_ok=True)
    return subprocess.run(rsync_staged(host, path, tags, staged)).returncode


def release_command(run: str, ck: str = "", **flags: bool) -> list[str]:
    """Return `release_endpoint.py checkpoint` of run `run` here.

    With `ck`, that staged copy to the run's -dev release; `flags` are
    `force` and `dry_run`.
    """
    return [
        "uv", "run", "python", "workflow/scripts/release_endpoint.py",
        "checkpoint", run,
        *(["--checkpoint", ck] if ck else []),
        *(f"--{k.replace('_', '-')}" for k, on in flags.items() if on),
    ]  # fmt: skip


def release(o: argparse.Namespace) -> int:
    """Release run `o.run`'s checkpoint with this machine's gh.

    With CLUSTER set and not `o.local`, the run is brought home first
    (`results`), and the staged copy `o.ck`, where it is under the HPC's
    ROOT, to the same place under this machine's; a copy elsewhere is
    one here. A failed copy releases nothing.
    """
    if not o.run:
        raise SystemExit("give the run: RUN=<run>")
    cfg = localconfig.read()
    ck = o.ck
    if cfg.get("CLUSTER") and not o.local:
        if done := results(o.run):
            return done
        host, path = cluster(cfg)
        root = remote_value(host, path, "ROOT").rstrip("/")
        if ck.startswith(f"{root}/"):
            local = Path(cfg["ROOT"]).expanduser() / ck[len(root) + 1 :]
            local.mkdir(parents=True, exist_ok=True)
            copy = subprocess.run(rsync_folder(host, ck.rstrip("/"), local))
            if copy.returncode:
                return copy.returncode
            ck = str(local)
    command = release_command(o.run, ck, force=o.force, dry_run=o.dry_run)
    return subprocess.run(command, cwd=CHECKOUT).returncode


def dashboard(every: float = CLUSTER_EVERY) -> int:
    """Copy the dashboards every `every` seconds and serve them here."""
    cfg = localconfig.read()
    host, path = cluster(cfg)
    root = remote_value(host, path, "DASHBOARD_ROOT")
    local = CHECKOUT / "output" / "dashboard-remote"
    local.mkdir(parents=True, exist_ok=True)
    port = cfg["DASHBOARD_PORT"]
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", "-b", "127.0.0.1", "-d",
         str(local), port]
    )  # fmt: skip
    print(f"http://127.0.0.1:{port}/ and /sims/, copied from {host}:{root}")
    try:
        while True:
            subprocess.run(rsync_snapshot(host, root, local))
            time.sleep(every)
    finally:
        server.terminate()


PUBLIC = CHECKOUT / "output" / "dashboard-public"
"""Where the dashboard's public copy is checked and packed here."""


def public_command(out: str) -> str:
    """Return the shell command writing the dashboard's public copy."""
    return (
        "nice -n 19 uv run --group paper python workflow/scripts/dashboard.py "
        f"--public {shlex.quote(out)}"
    )


def remote_names(host: str, path: str) -> list[str]:
    """Return the cluster's user and host names, which may not go out."""
    got = subprocess.run(
        on_cluster(host, path, "whoami; hostname; hostname -s"),
        capture_output=True,
        text=True,
    )
    return got.stdout.split() if got.returncode == 0 else []


def publish_dashboard(
    local: bool = False,
    dry_run: bool = False,
    repo: str = "",
    run: Any = subprocess.run,
) -> int:
    """Write, check and upload the dashboard's public copy.

    Written on the cluster (`CLUSTER`) and copied here, or written here
    with `local` or no cluster, into `PUBLIC`. The check
    (`flowlib.dashboard.publish`) is told this machine's and the
    cluster's names and paths; a copy failing it is not uploaded. It
    goes up, packed, as the `dashboard` release's asset of `repo` (this
    checkout's GitHub repository by default), unless `dry_run`.
    """
    import getpass
    import socket

    cfg = localconfig.read()
    forbid = [
        getpass.getuser(),
        socket.gethostname(),
        *(cfg.get(k, "") for k in ("ROOT", "DASHBOARD_ROOT", "HOST_NAME")),
    ]
    if cfg.get("CLUSTER") and not local:
        host, path = cluster(cfg)
        root = remote_value(host, path, "DASHBOARD_ROOT").rstrip("/")
        out = f"{root}/reports/dashboard-public"
        steps = [
            on_cluster(host, path, public_command(out)),
            rsync_snapshot(host, root, PUBLIC, "dashboard-public"),
        ]
        forbid += [host, path, root, *remote_names(host, path)]
    else:
        steps = [shlex.split(public_command(str(PUBLIC)))]
    for step in steps:
        if code := run(step, cwd=CHECKOUT).returncode:
            return code
    check = [
        "uv", "run", "python", "workflow/flowlib/dashboard/publish.py",
        "check", str(PUBLIC),
        *(f"--forbid={w}" for w in dict.fromkeys(forbid) if w),
    ]  # fmt: skip
    if code := run(check, cwd=CHECKOUT).returncode:
        print("not uploaded: the public copy failed its check", file=sys.stderr)
        return code
    packed = publish.archive(PUBLIC, PUBLIC.with_name(publish.ASSET))
    if dry_run:
        print(f"checked and packed as {packed}; not uploaded (--dry-run)")
        return 0
    repo = repo or _git("remote", "get-url", "origin")
    repo = re.sub(r"^.*github\.com[:/]|\.git$", "", repo)
    publish.upload(packed, repo)
    print(f"uploaded {packed.name} to the {publish.RELEASE} release of {repo}")
    return 0


FAMILY_SED = r"sed -E 's/simulate_part_[0-9]+/simulate_part/'"
"""Names the jobs of every `PART_RULE` `simulate_part`, to count them."""


def status_command() -> str:
    """Return the shell summarising the controllers, jobs and runs."""
    controller = f"{JOB_PREFIX}-controller"
    return (
        f'squeue -u "$USER" -h -o "%j %T %k" | grep "^{controller}"; '
        f'squeue -u "$USER" -h -o "%j %T" | grep "^{JOB_PREFIX}" | '
        f"grep -v controller | {FAMILY_SED} | sort | uniq -c; "
        "python3 workflow/scripts/hpc.py runs"
    )


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def trainer_state(train: Path) -> str:
    """Return a trainer's stage, step and simulations, from its status."""
    status = _read_json(train / "stream-status.json")
    if not isinstance(status, dict) or not status:
        return ""
    parts = [str(status.get("stage") or "-")]
    if "step" in status:
        parts.append(f"step {status['step']}")
    if "outbreaks" in status:
        parts.append(
            f"{status['outbreaks']}/{status.get('target', '?')} simulations"
        )
    return ", ".join(parts)


def trainer_speed(train: Path) -> str:
    """Return a trainer's speed over its newest segment's finished chunks."""
    files = sorted(
        (train / "timings").glob("*.json"), key=lambda p: p.stat().st_mtime
    )
    timings = _read_json(files[-1]) if files else None
    chunks = (timings or {}).get("chunks") or []
    seconds = sum(float(c.get("seconds") or 0) for c in chunks)
    if seconds <= 0:
        return ""
    sims = sum(int(c["last"]) - int(c["first"]) + 1 for c in chunks)
    steps = sum(int(c.get("steps") or 0) for c in chunks)
    return (
        f"{sims * 3600 / seconds:.0f} simulations/h, "
        f"{steps * 60 / seconds:.1f} steps/min"
    )


def runs_summary(root: Path | str) -> str:
    """Return each run under ROOT: variant, commit, newest checkpoint.

    Then, where they are known, its trainer's stage, step and simulations
    (`trainer_state`), its speed (`trainer_speed`) and how many of its
    saved checkpoints are scored (`SCORED`).
    """
    lines = []
    for run in sorted(Path(root).expanduser().glob("runs/*/")):
        found = {}
        record = run / "variant.json"
        if record.is_file():
            found = json.loads(record.read_text())
        saved = [
            int(p.parent.name[1:])
            for p in (run / "train").glob("n*/settings.json")
            if p.parent.name[1:].isdigit()
        ]
        newest = f"n{max(saved)}" if saved else "none"
        commit = (found.get("commit") or "-")[:12]
        scored = len(list((run / "scores" / SCORED).glob("n*.done")))
        more = [
            trainer_state(run / "train"),
            trainer_speed(run / "train"),
            f"scored {scored}/{len(saved)}" if saved else "",
        ]
        line = f"{run.name}  {found.get('variant') or '-'}  {commit}  {newest}"
        extra = "; ".join(m for m in more if m)
        lines.append(f"{line}  {extra}" if extra else line)
    return "\n".join(lines)


def logs_command(root: str, run: str = "", lines: int = LINES) -> str:
    """Return the shell showing the newest controller and trainer logs.

    The newest of ROOT's controller logs and of the run's trainer logs
    (`runs/<run>/train/*.log`; any run's without `run`), `lines` each.
    """
    where = run or "*"
    tail = f"tail -n {int(lines)}"
    return (
        f"c=$(ls -t {root}/logs/controller-*.log 2>/dev/null | head -1); "
        f"t=$(ls -t {root}/runs/{where}/train/*.log 2>/dev/null | head -1); "
        'for f in $c $t; do echo "== $f"; '
        f'{tail} "$f"; done; '
        '[ -n "$c$t" ] || echo "no logs yet"'
    )


def stop_command(variant: str = "", everything: bool = False) -> str:
    """Return the shell stopping a controller and nothing else.

    Every controller, the coordinator at its next tick too, and the old
    scoring jobs (`stale_jobs`), planned again by the next run; or only
    the controller whose comment names `variant`. Sims and trainers
    (`KEEP_RULES`, `PART_RULE`) run on, and the next controller waits on
    them. With `everything`, the coordinator and every job whose name
    starts with `JOB_PREFIX`: a cancelled trainer resumes from its last
    saved state.
    """
    if everything:
        return (
            "mkdir -p output && touch output/coordinator.stop && "
            f'squeue -u "$USER" -h -o "%i %j" | '
            f"awk '$2 ~ /^{JOB_PREFIX}/ {{print $1}}' | xargs -r scancel"
        )
    pick = f'grep "variant={variant};"' if variant else "cat"
    stop = (
        f'squeue -u "$USER" -h -o "%i %j %k" | '
        f'grep " {JOB_PREFIX}-controller" | '
        f"{pick} | cut -d' ' -f1 | xargs -r scancel"
    )
    if variant:
        return stop
    keep = "|".join([*KEEP_RULES, PART_RULE])
    scoring = (
        f'squeue -u "$USER" -h -o "%i %j %k" | awk '
        f"'$2 ~ /^{JOB_PREFIX}/ && $2 !~ /^{JOB_PREFIX}-controller/ "
        f"&& $3 !~ /^rule_({keep})(_wildcards|$)/ {{print $1}}' | "
        "xargs -r scancel"
    )
    return (
        f"mkdir -p output && touch output/coordinator.stop && {stop}; {scoring}"
    )


def clean_paths(root: Path) -> list[Path]:
    """Return the folders under ROOT `clean` removes (`REMADE`)."""
    return sorted(p for g in REMADE for p in root.glob(g) if p.is_dir())


def clean(yes: bool) -> int:
    """List, and with `yes` remove, what can be remade under ROOT."""
    root = Path(localconfig.read()["ROOT"]).expanduser()
    for p in clean_paths(root):
        print(("removing " if yes else "would remove ") + str(p))
        if yes:
            shutil.rmtree(p)
    if not yes:
        print(
            "Copy the results back first (task workflow:results on the "
            "laptop), then: task workflow:hpc-clean -- --yes"
        )
    return 0


def _remote(command_of_root: str | None, command: str = "") -> int:
    host, path = cluster(localconfig.read())
    if command_of_root is not None:
        root = remote_value(host, path, "ROOT")
        command = command_of_root.format(root=root)
    return subprocess.run(on_cluster(host, path, command)).returncode


def _options(rest: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Return the options and the arguments past them (the dashboard's)."""
    p = argparse.ArgumentParser(prog="hpc.py")
    for name in (
        "target",
        "ref",
        "variant",
        "run",
        "runs",
        "share",
        "parallel-runs",
        "fresh",
    ):
        p.add_argument(f"--{name}", default="")
    p.add_argument("--lines", type=int, default=LINES)
    p.add_argument("--local", action="store_true")
    p.add_argument("--all", action="store_true")
    # `release`: a staged copy for the -dev release, and the release's
    # own options.
    p.add_argument("--ck", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_known_args(rest)


def config_runs(path: Path | None = None) -> list[str]:
    """Return the run names of the workflow config's `runs`.

    Read as text, as the login node's python has no YAML: the keys
    indented two spaces under the top-level `runs:`.
    """
    names, inside = [], False
    for line in (path or CONFIG).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            inside = line.rstrip() == "runs:"
            continue
        key = re.match(r"^  ([A-Za-z0-9_.-]+):", line)
        if inside and key:
            names.append(key[1])
    return names


def config_test_round(path: Path | None = None) -> int | None:
    """Return the workflow config's `grid_rounds.test_round`, if set.

    Read as text, as `config_runs` reads the runs.
    """
    inside = False
    for line in (path or CONFIG).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            inside = line.rstrip() == "grid_rounds:"
            continue
        found = re.match(r"^  test_round:\s*(\d+)\s*(#.*)?$", line)
        if inside and found:
            return int(found[1])
    return None


def unknown_runs(given: str) -> list[str]:
    """Return the runs of `given` (space separated) the config lacks."""
    known = config_runs()
    return [r for r in given.split() if r not in known]


def local_command(
    what: str, o: argparse.Namespace, extra: list[str]
) -> list[str]:
    """Return the command a laptop command runs for a run on this machine.

    `train` the target's task with the runs; `dashboard` the dashboard
    server, of the run if given, with `extra`; `logs` the logs under
    ROOT; `stop` the coordinator's stop file; `status` and `results` run
    nothing (`main` prints them).
    """
    if what == "train":
        given = (
            ("RUNS", o.runs or o.run),
            ("VARIANT", o.variant),
            ("PARALLEL_RUNS", o.parallel_runs),
        )
        return [
            "task",
            f"workflow:{o.target or 'finetune'}",
            *(f"{k}={v}" for k, v in given if v),
        ]
    if what == "dashboard":
        return [
            "uv", "run", "--group", "paper", "python",
            "workflow/scripts/dashboard.py",
            *(["--run", o.run] if o.run else []), *extra,
        ]  # fmt: skip
    if what == "logs":
        root = str(Path(localconfig.read()["ROOT"]).expanduser())
        return ["bash", "-c", logs_command(root, o.run, o.lines)]
    if what == "stop":
        return [
            "bash",
            "-c",
            "mkdir -p output && touch output/coordinator.stop",
        ]
    return []


def _local(what: str, o: argparse.Namespace, extra: list[str]) -> int:
    """Run a laptop command for a run on this machine (`local_command`)."""
    root = Path(localconfig.read()["ROOT"]).expanduser()
    if what == "status":
        print(runs_summary(root))
        return 0
    if what == "results":
        print(f"A run here keeps its results under {root}: nothing to copy.")
        return 0
    if what == "train" and o.fresh:
        print(start_afresh(root, fresh_runs(o.fresh)))
    command = local_command(what, o, extra)
    return subprocess.run(command, cwd=CHECKOUT).returncode


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand."""
    args = list(sys.argv[1:] if argv is None else argv)
    what, rest = (args[0], args[1:]) if args else ("", [])
    target = rest[0] if rest else "finetune"
    if what == "setup":
        return setup()
    laptop = (
        "train",
        "status",
        "dashboard",
        "publish",
        "logs",
        "stop",
        "results",
        "release",
    )
    o, extra = _options(rest) if what in laptop else (None, [])
    if what == "train" and (bad := unknown_runs(o.runs or o.run or "")):
        print(
            f"No run {', '.join(bad)} in workflow/config.yaml; its runs: "
            f"{', '.join(config_runs())}",
            file=sys.stderr,
        )
        return 2
    if what == "release":
        return release(o)
    if what == "publish":
        return publish_dashboard(o.local, o.dry_run)
    if o is not None and o.local:
        return _local(what, o, extra)
    if what == "train":
        return submit(
            o.target or "finetune",
            o.share,
            o.ref,
            o.variant,
            o.runs or o.run,
            o.parallel_runs,
            o.fresh,
        )
    if what == "runs":
        print(runs_summary(localconfig.read()["ROOT"]))
        return 0
    if what == "login-submit":
        return login_submit(target)
    if what == "controller":
        return controller(target)
    if what == "dashboard":
        return dashboard()
    if what == "status":
        host, path = cluster(localconfig.read())
        return subprocess.run(
            on_cluster(host, path, status_command())
        ).returncode
    if what == "logs":
        return _remote(logs_command("{root}", o.run, o.lines))
    if what == "stop":
        if o.all and o.variant:
            print("stop takes --all or --variant, not both", file=sys.stderr)
            return 2
        return _remote(None, stop_command(o.variant, o.all))
    if what == "results":
        return results(o.run)
    if what == "clean":
        return clean("--yes" in rest)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
