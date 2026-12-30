"""Start, watch and bring home a workflow run, wherever it lives.

`CLUSTER` in config/local.env names the host a run lives on as
`<ssh host>:<checkout there>`: a Slurm cluster's login node or any
machine running the workflow. Empty, the run is on this machine. Each
command acts where the run lives, over ssh with it, and reads that
checkout's own config/local.env (its ROOT, its COMPUTE), so none needs a
path typed or a backend named. The host's COMPUTE picks how: on Slurm
the controller job and its jobs, elsewhere the coordinator
(workflow/scripts/coordinate.py).

From any machine (`task workflow:<command>`; the task's LOCAL=1 empties
CLUSTER, for the run on this machine). `--root DIR` (the tasks' ROOT=) acts
on the run under DIR where the run lives, in place of the ROOT its
config/local.env names; a name or `~` is under the home folder there:

    hpc.py setup     ready the run's checkout: on a host, clone or update
                     it to this commit first; uv sync, fetch the data and
                     Chronos-3, run the doctor
    hpc.py train [--run R | --runs "A B"] [--target T] [--ref R]
                     [--root DIR] [--variant V] [--share S] [--parallel-runs N]
                     [--fresh "A,B"]
                     on a host, update its checkout (REF: a worktree of
                     its own), then submit there (below); here, submit on
                     Slurm, else run the target's task. With the same
                     options the local tasks take (flowlib.variants);
                     FRESH runs train from step 0, their checkpoints moved
                     aside (`start_afresh`)
    hpc.py status    on Slurm the controllers by variant and the jobs;
                     each run's variant, commit, newest checkpoint,
                     trainer step and speed, and its checkpoints scored
    hpc.py dashboard [--run R]  serve the dashboard's snapshot here, copied
                     every 5 minutes from where the run lives
    hpc.py dashboard-write [--run R]  write the snapshot once, where the
                     run lives
    hpc.py publish [--dry-run]  write the dashboard's public copy where
                     the run lives, copy it here, check it and upload it
                     as the `dashboard` release's asset, which the site
                     serves at dashboard/ (flowlib.dashboard.publish);
                     with --dry-run, checked and packed but not uploaded
    hpc.py logs [--run R] [--lines N]  the newest controller log and the
                     run's newest trainer log
    hpc.py stop [--variant V | --all]  on Slurm stop the controllers and
                     cancel the old scoring jobs, or stop one variant's
                     controller alone; sims and trainers run on. --all
                     cancels every job of ours, sims and trainers too.
                     Elsewhere stop the coordinator after its tick
    hpc.py results [--run R]  copy what the run on a host keeps (the
                     rounds' simulations but the test round's, the runs'
                     links to them, not trainer state, blocks or caches;
                     of run R alone if given) into this machine's ROOT,
                     as the host lays it out with its file times, with
                     the staged copies of its checkpoints, so the paper,
                     dashboard and releases read it as a run here. It
                     never overwrites a newer file here but a code key's
                     file or a run's link, deletes nothing, and stops on
                     a run whose checkpoints here have other settings
                     than the host's
    hpc.py release --run R [--ck DIR] [--force] [--dry-run]
                     bring run R home from its host (`results --run R`;
                     DIR too, where it is under the host's ROOT), then
                     release its reported checkpoint, or the staged copy
                     DIR to its -dev release, with this machine's gh, as
                     a cluster's login node has none. With the run here,
                     the release alone
    hpc.py clean [--yes]  list, and remove, what can be remade under the
                     run's ROOT, once results are back

On the host the run lives on (sent by `train`):

    hpc.py login-submit [TARGET]  on Slurm: doctor, data fetch, the FRESH
                     runs' progress moved aside, then sbatch the
                     controller (1 core, 8 GB, up to 14 days), with the code
                     checked by git here passed to it (flowlib.codestate).
                     Elsewhere: doctor, FRESH, then the coordinator of
                     TARGET, detached

In the controller job:

    hpc.py controller [TARGET]  run the target, again while work is
                     left, so every run of train_runs trains in turn,
                     recording how it stands (flowlib.controllerstate)

On Slurm the login node runs only these steps and the fetches, which need
the internet the nodes lack. Snakemake runs in the controller job and
submits the work. Where a job cannot submit jobs (`sbatch` refused inside
a job), the controller runs on the login node under `nice -n 19` instead,
and `login-submit` says so.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import inspect
import json
import os
import re
import shlex
import shutil
import signal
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

from flowlib import (  # noqa: E402
    codestate,
    compute,
    controllerstate,
    doctor,
    localconfig,
    machine,
    markers,
    paperstage,
    scorestatus,
)
from flowlib.dashboard import publish, serve, site  # noqa: E402

CONTROLLER = ("--cpus-per-task=1", "--mem=8G")
"""The controller job's request: it plans and submits jobs (4 GB), and
builds the dashboard snapshot beside them
(`flowlib.dashboard.serve.command`), each build under 1 GB."""

JOB_PREFIX = compute.JOB_PREFIX
"""The prefix of every Slurm job of the workflow. A run's jobs add their
ROOT's key (`compute.slurm_args`), as its controller's name does."""

REMADE = (
    "rounds/*/sims",
    "runs/*/sims",
    "runs/*/train/state",
    "blocks",
    "jax-cache",
    "dashboard/sims",
    "dashboard/nowcasts",
)
"""What `clean` removes under ROOT: simulations, trainer state, cut
blocks, compile caches, simulation summaries and the nowcast panels'
digests, all remade from the code, seeds and scores."""

LEFT = (
    "runs/*/sims",
    "runs/*/train/state",
    "blocks",
    "jax-cache",
    "dashboard/sims",
    "dashboard/nowcasts",
)
"""What `results` leaves on the cluster, under ROOT: trainer state, cut
blocks, compile caches, simulation summaries and the nowcast panels'
digests (each keyed by its file's path there). The rounds' simulations
come home, as the paper's simulation figures, the round summaries and the
validation forecasts' inputs read them; the test round's never do
(`config_test_round`). The runs' links to their rounds' batches come
after the rest, with the host's times (`rsync_stamps`)."""

ENDPOINTS = "output/endpoints"
"""Where a checkout stages endpoints (the workflow config's `local_root`),
the checkpoints the paper loads among them."""

CONFIG = CHECKOUT / "workflow" / "config.yaml"
"""The workflow config, whose `runs` name the runs a task starts."""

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
    """Return the ssh host and checkout the run lives on (`CLUSTER`)."""
    host, sep, path = (cfg.get("CLUSTER") or "").partition(":")
    if not (host and sep and path):
        raise SystemExit(
            "set CLUSTER=<ssh host>:<checkout there> in config/local.env "
            "(for example CLUSTER=gpu-box:bdbv-hub-modelling)"
        )
    return host, path


HOST_ROOT = "HOST_ROOT"
"""The environment variable holding the ROOT a command was given for the
run's host (`--root`), which its own config/local.env need not name."""


def _under_home(root: str) -> str | None:
    """Return a ROOT's path under the home folder, or None outside it.

    A `ROOT=~/x` this machine's shell has filled in counts, so it means
    the same folder on a host whose home is elsewhere.
    """
    root = root.rstrip("/")
    if not re.fullmatch(r"(~|\$HOME)?[A-Za-z0-9_./-]+", root):
        raise SystemExit(f"ROOT={root!r} is not a plain folder name or path")
    for home in ("~/", "$HOME/", f"{Path.home()}/"):
        if root.startswith(home):
            return root[len(home) :]
    return None if root.startswith("/") else root


def host_root() -> str:
    """Return the shell's word for the ROOT given for the host, or ""."""
    given = os.environ.get(HOST_ROOT, "")
    if not given:
        return ""
    under = _under_home(given)
    if under is None:
        return shlex.quote(given.rstrip("/"))
    return f'"$HOME"/{shlex.quote(under)}'


def use_root(given: str) -> None:
    """Act on the ROOT `given`, here or on the host the run lives on."""
    under = _under_home(given)
    if where(localconfig.read()) is not None:
        os.environ[HOST_ROOT] = given
    else:
        here = given.rstrip("/") if under is None else Path.home() / under
        os.environ["ROOT"] = str(here)


def on_cluster(host: str, path: str, command: str) -> list[str]:
    """Return ssh running `command` in the cluster's checkout.

    In a login shell, so `task` and `uv` are on its PATH, and on the ROOT
    `HOST_ROOT` names, if one is given, in place of its config's.
    """
    root = host_root()
    given = f"export ROOT={root} && " if root else ""
    inner = f"cd {shlex.quote(path)} && {given}{command}"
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


def _behind(ref: str, theirs: str) -> bool:
    """Return whether `theirs` holds all of `ref`, or `ref` is not here."""
    known = ["git", "rev-parse", "-q", "--verify", f"{ref}^{{commit}}"]
    if subprocess.run(known, cwd=CHECKOUT, capture_output=True).returncode:
        return True
    within = ["git", "merge-base", "--is-ancestor", ref, theirs]
    return subprocess.run(within, cwd=CHECKOUT).returncode == 0


def pushed_commit(ref: str = "HEAD") -> tuple[str, str]:
    """Return `ref`'s commit and the https remote, once pushed.

    A branch behind origin's of its name is origin's, so `main` is what
    has been merged, however old this checkout's is.
    """
    if ref != "HEAD":
        _git("fetch", "-q", "origin")
        theirs = f"refs/remotes/origin/{ref}"
        if _git("for-each-ref", theirs) and _behind(ref, theirs):
            ref = theirs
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
    controller starts once they end (`old_jobs`). A host without Slurm
    has no controller to wait on.
    """
    return (
        "if command -v squeue >/dev/null && "
        f'squeue -u "$USER" -h -o %j | grep -q "^{JOB_PREFIX}-controller"; '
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


SETUP = (
    "uv sync --all-groups",
    "{ [ -f config/local.env ] || cp config/local.env.example "
    "config/local.env; }",
    "task workflow:fetch",
    'HF_HOME="$(python3 workflow/flowlib/machine.py hf-home)" ' + CHRONOS,
    "python3 workflow/flowlib/doctor.py",
)
"""The steps readying a checkout to run the workflow."""


def setup() -> int:
    """Ready the checkout the run lives in.

    On another host (`where`), first bring its checkout to this pushed
    commit; here, this checkout as it is.
    """
    steps = " && ".join(SETUP)
    there = where(localconfig.read())
    if there is None:
        return subprocess.run(["bash", "-c", steps], cwd=CHECKOUT).returncode
    host, path = there
    commit, url = pushed_commit("HEAD")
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
    once: bool = False,
) -> int:
    """Bring the cluster to a commit and submit the run (laptop).

    This checkout's HEAD in the cluster's checkout, or `ref` in a worktree
    of its own (`worktree_command`). `share` names the run's share of the
    cluster (`HPC_SHARE`), `parallel_runs` the most runs that train at
    once (`PARALLEL_RUNS`), and `variant` and `runs` are the local tasks'
    VARIANT and RUNS (flowlib.variants); empty: the cluster's settings.
    A ROOT given (`host_root`) goes with them, to the controller and its
    jobs. `fresh` names the runs whose training starts afresh, once, at the
    submit (`login_submit`). `once` submits only where no run is live
    (`submit_once`).
    """
    host, path = cluster(localconfig.read())
    if live := live_there(host, path):
        print(said_live(live), file=sys.stderr)
        return 0 if once else 1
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
        (ONCE, "1" if once else ""),
    )
    env = "".join(f"{k}={shlex.quote(v)} " for k, v in given if v)
    if root := host_root():
        env += f"ROOT={root} "
    print(f"Submitting {target} at {commit[:12]} on {host}", flush=True)
    if paperstage.PAPER in target.split() and paperstage.send_rounds(
        CHECKOUT, host, path
    ):
        ready += f" && {paperstage.place_command(path)}"
    command = (
        f"{ready} && {env}"
        f"python3 workflow/scripts/hpc.py login-submit {shlex.quote(target)}"
    )
    return subprocess.run(
        ["ssh", host, f"bash -lc {shlex.quote(command)}"]
    ).returncode


def said_live(jobs: Sequence[str]) -> str:
    """Return why nothing is submitted beside this ROOT's controllers."""
    return (
        "not submitted: this ROOT's run is live, controller "
        f"{' '.join(jobs)}. task workflow:status shows it; to start it "
        "again, task workflow:stop first"
    )


def live_there(host: str, path: str) -> list[str]:
    """Return the ids of the ROOT's controllers live on the host.

    Asked before a submit readies anything there, as a live run reads its
    worktree. Empty where the host does not answer or has no checkout
    yet; `login_submit` looks again.
    """
    ask = on_slurm(
        f"{jobs_shell('%i %j')}; printf '%s\\n' \"$jobs\" | "
        f'awk \'$1 == "ours" && $3 ~ /^{JOB_PREFIX}-controller/ '
        "{print $2}'"
    )
    got = subprocess.run(
        on_cluster(host, path, ask), capture_output=True, text=True
    )
    return re.findall(r"^\d\S*$", got.stdout or "", re.M)


ONCE = "SUBMIT_ONCE"
"""Set in a submit's environment, it submits only where no run is live
(`submit_once`)."""


def controller_name(root: str) -> str:
    """Return the job name of the controller of the runs under `root`."""
    return f"{JOB_PREFIX}-controller-{compute.root_key(root)}"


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


ROOT_OF_HERE = '"$(python3 workflow/flowlib/localconfig.py ROOT)"'
"""The shell's ROOT of the checkout a command runs in."""

KEY_OF_ROOT = (
    "import hashlib, pathlib, sys; "
    "p = str(pathlib.Path(sys.argv[1]).expanduser()); "
    "print(hashlib.sha256(p.encode()).hexdigest()[:8])"
)
"""`compute.root_key` for the shell, so the host's checkout needs no code
of this one's."""

_HEX8 = "[0-9a-f]" * 8


def jobs_shell(fmt: str, root: str = ROOT_OF_HERE) -> str:
    """Return the shell setting `jobs` to the workflow's Slurm jobs.

    A line a job: `ours`, `other` or `unknown`, then `squeue`'s `fmt`,
    whose first two fields are the id and the name. A job is of `root`, a
    word of the shell, if its name holds the ROOT's key, or if a
    controller's log under the ROOT gives that name as its run's
    (Snakemake's `SLURM run ID`). It is another's if its name holds
    another key. Any other job's ROOT is unknown.
    """
    return (
        f"root={root}; "
        f'key=$(python3 -c {shlex.quote(KEY_OF_ROOT)} "$root"); '
        'names=$(grep -hoE "SLURM run ID: [A-Za-z0-9_-]+" '
        '"$root"/logs/controller-*.log 2>/dev/null | '
        "sed 's/.*: //' | sort -u | tr '\\n' ' '); "
        f'jobs=$(squeue -u "$USER" -h -o "{fmt}" | '
        'awk -v key="$key" -v names="$names" '
        '\'BEGIN { n = split(names, a, " "); '
        "for (i = 1; i <= n; i++) logged[a[i]] = 1 } "
        f"$2 !~ /^{JOB_PREFIX}/ {{ next }} "
        '{ of = "unknown" } '
        f"$2 ~ /^{JOB_PREFIX}-(controller-)?{_HEX8}(_|$)/ "
        '{ of = "other" } '
        f'$2 == "{JOB_PREFIX}-controller-" key || '
        f'index($2, "{JOB_PREFIX}-" key "_") == 1 || ($2 in logged) '
        '{ of = "ours" } '
        "{ print of, $0 }')"
    )


UNKNOWN_NOTE = "Jobs whose ROOT is not known, left alone:"
"""What `stop`, `status` and a submit call the jobs of no known ROOT."""

SAY_UNKNOWN = (
    "left=$(printf '%s\\n' \"$jobs\" | sed -n 's/^unknown //p'); "
    f'if [ -n "$left" ]; then echo "{UNKNOWN_NOTE}"; echo "$left"; fi'
)
"""The shell naming them, from `jobs_shell`'s `jobs`."""


def _listed() -> list[tuple[str, str, str, str]]:
    """Return whose each workflow job is, its id, name and comment."""
    root = shlex.quote(str(Path(localconfig.read()["ROOT"]).expanduser()))
    listing = subprocess.run(
        [
            "bash", "-c",
            f"set -o pipefail; {jobs_shell('%i %j %k', root)}"
            " && printf '%s\\n' \"$jobs\"",
        ],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    out = []
    for line in listing.splitlines():
        whose, job, name, comment = ([*line.split(maxsplit=3), *[""] * 4])[:4]
        if job:
            out.append((whose, job, name, comment))
    return out


def _jobs(of: str) -> list[tuple[str, str, str]]:
    """Return the id, name and comment of each job of `of` (`jobs_shell`).

    Controllers are left out: these are the jobs a stopped run left.
    """
    return [
        (job, name, comment)
        for whose, job, name, comment in _listed()
        if whose == of and not name.startswith(f"{JOB_PREFIX}-controller")
    ]


def other_runs() -> list[tuple[str, str]]:
    """Return the id and name of each job of another ROOT's run.

    Its controller's too, and the jobs of no known ROOT. Each controller
    counts its own GPUs (MAX_GPUS), so a launch queues behind them all.
    """
    return [(job, name) for whose, job, name, _ in _listed() if whose != "ours"]


def own_controllers() -> list[str]:
    """Return the ids of this ROOT's controllers, queued or running."""
    return [
        job
        for whose, job, name, _ in _listed()
        if whose == "ours" and name.startswith(f"{JOB_PREFIX}-controller")
    ]


def wait_for_others(
    me: str, every: float = 300, sleep: Any = time.sleep
) -> None:
    """Wait until no other run works (the controller job `me`, at its start).

    For the jobs an ended run left, which this one's submit could not
    name, and for the controllers submitted before `me`: a later one waits
    for this one. A queue that does not answer is asked again.
    """
    said = None
    while True:
        try:
            found = other_runs()
        except subprocess.CalledProcessError:
            print("squeue did not answer; asking again", flush=True)
            sleep(every)
            continue
        left = [
            job
            for job, name in found
            if not name.startswith(f"{JOB_PREFIX}-controller")
            or int(re.split(r"\D", job)[0]) < int(me)
        ]
        if not left:
            return
        if left != said:
            names = dict(found)
            text = ", ".join(f"{job} ({names[job]})" for job in left)
            print(f"Waiting for another run's jobs to end: {text}", flush=True)
            said = left
        sleep(every)


def _workflow_jobs() -> list[tuple[str, str]]:
    """Return the ids and comments of this ROOT's jobs queued or running."""
    return [(job, comment) for job, _, comment in _jobs("ours")]


def unknown_jobs() -> list[tuple[str, str, str]]:
    """Return the id, name and comment of each job of no known ROOT."""
    return _jobs("unknown")


def left_alone() -> str:
    """Return a note naming the jobs of no known ROOT, or nothing."""
    found = unknown_jobs()
    if not found:
        return ""
    return "\n".join([UNKNOWN_NOTE, *(" ".join(j) for j in found)])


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
    executor joins its wildcards' values, the run's first. A job of no
    known ROOT counts, as its state may be this ROOT's.
    """
    names = "|".join(re.escape(r) for r in runs)
    rules = "|".join(sorted(compute.GPU_RULES))
    of_run = re.compile(rf"^rule_({rules})_wildcards_({names})(_|$)")
    jobs = [*_workflow_jobs(), *((j, c) for j, _, c in unknown_jobs())]
    return [job for job, c in jobs if of_run.match(c)]


def stale_jobs() -> list[str]:
    """Return the ids of the old scoring jobs, cancelled at a restart."""
    return [job for job, c in _workflow_jobs() if not KEEP.match(c)]


def controller_minutes(cfg: Mapping[str, str]) -> int:
    """Return the controller job's time limit (minutes).

    14 days, which holds every run of `train_runs`, or the shortest limit
    of the CPU partitions in `SLURM_PARTITIONS`. 7 days where no limit is
    known, as a job asking for more than its partition gives never starts.
    """
    limits = [
        int(limit["max_runtime"])
        for limit in compute.read_partitions(
            cfg.get("SLURM_PARTITIONS")
        ).values()
        if limit.get("max_runtime") and not int(limit.get("max_gpu") or 0)
    ]
    day = 24 * 60
    return min(14 * day, *limits) if limits else 7 * day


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
        f"--time={controller_minutes(cfg)}",
        *([f"--account={account}"] if account else []),
        f"--output={logs}/controller-%j.log",
        "--export=ALL",
        f"--wrap=python3 workflow/scripts/hpc.py controller {target}",
    ]


PLACE = "CONTROLLER_PLACE"
"""A controller's place in its queue, in its environment: 1 is the first."""

QUEUED_AT = "CONTROLLER_QUEUED_AT"
"""When its queue was submitted (seconds since the epoch), beside it."""


def controllers(cfg: Mapping[str, str]) -> int:
    """Return how many controllers a submit queues (`CONTROLLERS`).

    Raises
    ------
    ValueError
        If it is not a count of at least 1.
    """
    given = cfg.get("CONTROLLERS") or "2"
    if not given.isdecimal() or int(given) < 1:
        raise ValueError(f"CONTROLLERS={given}: a count of at least 1")
    return int(given)


def queue_controllers(
    line: Sequence[str], env: Mapping[str, str], n: int
) -> int:
    """Submit the controller `line` `n` times, to run one after another.

    They share a name and wait on it (`singleton`), so the next starts
    once the one before ends, however it ends, and a stop cancels them
    all. Returns the first's code: the run is submitted without the rest.
    """
    env = {**env, QUEUED_AT: str(time.time())}
    for place in range(1, n + 1):
        code = subprocess.run(line, env={**env, PLACE: str(place)}).returncode
        if code and place == 1:
            return code
        if code:
            print(
                f"only {place - 1} of {n} controllers queued: the run does "
                "not carry on by itself after them",
                file=sys.stderr,
            )
            break
    return 0


def take_over(target: str, every: float = 60) -> int | None:
    """Ready the run for a controller that follows another.

    Snakemake cannot take up a job it did not submit, and would submit it
    again. So the scoring the last controller left is cancelled, its
    finished dates kept, and its sims and trainers are waited for. Then
    its lock and marks are cleared: one controller runs per ROOT, so the
    lock in this checkout is of one that ended. Returns None to carry on,
    or the code to end with: 0 where the run finished, by a record written
    since its queue was submitted, as an older one is another run's.
    """
    cfg = localconfig.read()
    path = Path(cfg["ROOT"]).expanduser() / controllerstate.RECORD
    record = _read_json(path)
    if (
        isinstance(record, dict)
        and record.get("state") == "finished"
        and path.stat().st_mtime >= float(os.environ.get(QUEUED_AT) or 0)
    ):
        print("The run finished: nothing to carry on.")
        return 0
    cancelled: set[str] = set()
    said: list[str] = []
    while True:
        try:
            left = _workflow_jobs()
        except subprocess.CalledProcessError:
            print("squeue did not answer; asking again", flush=True)
            time.sleep(every)
            continue
        if not left:
            break
        stale = [j for j, c in left if not KEEP.match(c) and j not in cancelled]
        if stale:
            print(f"Cancelling the old scoring jobs: {' '.join(stale)}")
            subprocess.run(["scancel", *stale], check=False)
            cancelled.update(stale)
        ids = [j for j, _ in left]
        if ids != said:
            print(f"Waiting for jobs to end: {' '.join(ids)}", flush=True)
            said = ids
        time.sleep(every)
    for lock in (CHECKOUT / ".snakemake" / "locks").glob("*.lock"):
        lock.unlink(missing_ok=True)
    if why := clean_markers(cfg):
        print(f"not carried on: {why}", file=sys.stderr)
        controllerstate.write(cfg["ROOT"], "failed", target=target, code=1)
        return 1
    return None


PASSES = 20
"""The most passes of its target a controller runs (`controller`)."""


def planned_jobs(text: str) -> dict[str, int]:
    """Return the jobs per rule of a dry run's job stats (none if done)."""
    rows = re.findall(r"^(\w+)\s+(\d+)$", text, re.M)
    return {rule: int(n) for rule, n in rows if rule != "total"}


STOP_FILE = "output/coordinator.stop"
"""What `stop` touches in the checkout to end a run outside Slurm."""

STOPPED = 4
"""The code of a controller that ended at the stop file."""


def controller(
    target: str, run: Any = subprocess.run, stop: Path | None = None
) -> int:
    """Run `target` again while it has work left (the controller job).

    A run's turn comes once the run before it ends, so its work is
    planned only by a pass after (flowlib.training `turn_come`): one
    controller trains every run of `train_runs` in turn. It stops when a
    pass fails, when a dry run plans nothing, or when a pass leaves the
    same jobs planned as before it. It returns 0 only where nothing is
    left to do. With `stop`, it ends after the pass in which that file
    appears (`STOPPED`).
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
        if stop is not None and stop.exists():
            stop.unlink()
            print(f"stopped by {stop}, with work left: {jobs}")
            return STOPPED
        print(f"more work planned, another pass: {jobs}")
    print(f"work is left after {PASSES} passes: {before}", file=sys.stderr)
    return 1


def recorded(target: str) -> int:
    """Run the controller, recording how the run stands under its ROOT.

    `flowlib.controllerstate` reads the record. A controller that is
    killed leaves it `running`, which says it stopped once it is gone.
    `target` may name several, each run to its end before the next
    (`run_stages`); the record has the one it is at and those done. The
    paper stage alone keeps what the record says trained.
    """
    cfg = localconfig.read()
    commit = os.environ.get("BDBV_CODE_COMMIT", "")
    if not commit:
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            commit = _git("rev-parse", "HEAD")
    about = {
        "target": target,
        "runs": os.environ.get("RUNS", "").split(),
        "variant": os.environ.get("VARIANT", ""),
        "commit": commit,
        "checkout": str(CHECKOUT),
    }
    if target == paperstage.PAPER:
        path = Path(cfg["ROOT"]).expanduser() / controllerstate.RECORD
        before = _read_json(path)
        if isinstance(before, dict) and controllerstate.trained(before):
            about["done"] = ["finetune"]
            about["runs"] = before.get("runs") or []
            about["variant"] = before.get("variant") or ""
    # On Slurm a stop cancels the job, and the file is a coordinator's.
    stop = None if slurm(cfg) else CHECKOUT / STOP_FILE
    if stop is not None:
        stop.unlink(missing_ok=True)
    try:
        code = run_stages(cfg, target, about, stop)
    except Exception:
        controllerstate.write(cfg["ROOT"], "failed", **about)
        raise
    state = {0: "finished", STOPPED: "stopped"}.get(code, "failed")
    controllerstate.write(cfg["ROOT"], state, code=code, **about)
    return code


def run_stages(
    cfg: Mapping[str, str],
    target: str,
    about: dict[str, Any],
    stop: Path | None = None,
) -> int:
    """Run each of `target`'s targets to its end; stop at one that fails.

    Records in `about`, and under ROOT, the `stage` it is at and those
    `done`. The paper stage (`flowlib.paperstage`) runs only where its
    plan trains and scores nothing.
    """
    about.setdefault("done", [])
    for one in target.split():
        about["stage"] = one
        controllerstate.write(cfg["ROOT"], "running", **about)
        if one == paperstage.PAPER:
            os.environ.update(paperstage.environment(machine.hf_home(cfg)))
            plan = subprocess.run(
                ["task", f"workflow:{one}", "--", "-n", "--quiet", "rules"],
                cwd=CHECKOUT, capture_output=True, text=True,
            )  # fmt: skip
            why = paperstage.refusal(planned_jobs(plan.stdout))
            if plan.returncode or why:
                print(why or plan.stdout + plan.stderr, file=sys.stderr)
                return plan.returncode or 1
        if code := controller(one, stop=stop):
            return code
        about["done"].append(one)
    return 0


def state_shell() -> str:
    """Return the shell printing how this checkout's ROOT's run stands.

    What `flowlib.controllerstate.read` finds, on any backend, whatever
    commit the checkout is at. It fails where Slurm does not answer.
    """
    listed = (
        f"set -o pipefail; {jobs_shell('%i %j %T')} "
        f"|| exit {controllerstate.UNSEEN}; "
        "jobs=$(printf '%s\\n' \"$jobs\" | "
        f'awk \'$1 == "ours" && $3 ~ /^{JOB_PREFIX}-controller/ '
        "{print $2, $4}')"
    )
    return controllerstate.shell(on_slurm(listed), ROOT_OF_HERE)


def submit_once(target: str) -> int:
    """Submit the run unless one of this ROOT is live (`ONCE`).

    One such submit at a time looks and submits, so two calls never start
    two runs. Nothing it starts uploads a checkpoint, whatever
    AUTO_RELEASE says. On a host without Slurm it starts the controller,
    which ends with the run, not the coordinator, which does not.
    """
    cfg = localconfig.read()
    record = Path(cfg["ROOT"]).expanduser() / controllerstate.RECORD
    record.parent.mkdir(parents=True, exist_ok=True)
    os.environ["AUTO_RELEASE"] = "off"
    with record.with_name(".submit.lock").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        got = subprocess.run(
            ["bash", "-c", state_shell()],
            cwd=CHECKOUT, capture_output=True, text=True,
        )  # fmt: skip
        found = controllerstate.parse(got.stdout or "")
        if got.returncode or found is None:
            print(
                f"not submitted: the run's state is not known: {got.stderr}",
                file=sys.stderr,
            )
            return 1
        if controllerstate.stage(found) in (
            *controllerstate.LIVE,
            "coordinator",
        ):
            print("A run of this ROOT is live already: not submitted again.")
            return 0
        before = record.read_text() if record.exists() else None
        controllerstate.write(
            cfg["ROOT"],
            "submitted",
            target=target,
            runs=os.environ.get("RUNS", "").split(),
            variant=os.environ.get("VARIANT", ""),
            checkout=str(CHECKOUT),
        )
        code = 1
        try:
            if slurm(cfg):
                code = login_submit(target)
            else:
                code = start_coordinator(cfg, target, until_done=True)
        finally:
            if code and before is None:
                record.unlink()
            elif code and before is not None:
                record.write_text(before)
    return code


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


def start_coordinator(
    cfg: Mapping[str, str], target: str, until_done: bool = False
) -> int:
    """Start the run on a host without Slurm: its coordinator, detached.

    After the doctor, the runs `FRESH` names move aside (`start_afresh`),
    then `task workflow:run TARGET=<target>` starts in a session of its
    own, logging to `<ROOT>/logs/controller-<time>.log` (`logs` reads
    it); `stop` ends it after its running tick. With `until_done`, the
    controller starts in its place, which ends once no work is left
    (`recorded`).
    """
    fresh = fresh_runs(os.environ.pop("FRESH", ""))
    text, code = doctor.report(doctor.checks())
    print(text)
    if code:
        return code
    root = Path(cfg["ROOT"]).expanduser()
    if fresh:
        print(start_afresh(root, fresh))
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"controller-{int(time.time())}.log"
    what = "controller" if until_done else "coordinator"
    print(f"The run's {what} starts here; its log: {log}")
    command = (
        [sys.executable, "workflow/scripts/hpc.py", "controller", target]
        if until_done
        else ["task", "workflow:run", f"TARGET={target}"]
    )
    with log.open("w") as out:
        subprocess.Popen(
            command, cwd=CHECKOUT, stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
    return 0


def config_root() -> str:
    """Return the config's own ROOT where another is given, else ""."""
    if "ROOT" not in os.environ:
        return ""
    plain = {k: v for k, v in os.environ.items() if k != "ROOT"}
    old = localconfig.read(environ=plain)["ROOT"].rstrip("/")
    return "" if localconfig.read()["ROOT"].rstrip("/") == old else old


def bring_rounds() -> int:
    """Bring the config's ROOT's finished rounds to the ROOT given.

    So a run in a new folder simulates none of them again (`copy_sims`).
    A round the folder holds whole is left, one not finished is left to
    the run to simulate, and the test round is never copied. Returns
    `copy_sims.copy`'s code, or 0 with nothing to bring.
    """
    if not (given := config_root()):
        return 0
    import copy_sims

    old = Path(given).expanduser()
    new = Path(localconfig.read()["ROOT"]).expanduser()
    test = copy_sims.setting("grid_rounds", "test_round")
    bring = []
    for sims in old.glob("rounds/r*/sims"):
        name = sims.parent.name
        if not re.fullmatch(r"r\d+", name) or (r := int(name[1:])) == test:
            continue
        seeds = copy_sims.round_seeds(r)
        if copy_sims.problem(new / "rounds" / name / "sims", seeds) is None:
            continue
        if why := copy_sims.problem(sims, seeds):
            print(f"{name} of {old} is not finished, left to this run: {why}")
            continue
        bring.append(r)
    if not bring:
        print(f"No simulation rounds to bring from {old}")
        return 0
    print(f"Bringing the simulations of {len(bring)} rounds from {old}")
    return copy_sims.copy(old, new, bring)


def fixed_paths() -> list[str]:
    """Return the settings still under the config's ROOT, not the one given.

    A ROOT in the environment moves every setting written with `$ROOT`,
    and none written out in full.
    """
    if not (old := config_root()):
        return []
    return sorted(
        k
        for k, v in localconfig.read().items()
        if k != "ROOT" and f"{v}/".startswith(f"{old}/")
    )


def login_submit(target: str) -> int:
    """Check, fetch and submit the controller (login node).

    The runs `FRESH` names start their training afresh here, once a
    submit (`start_afresh`), unless a trainer of theirs is queued or
    running; the controller is not passed `FRESH`, so its passes and
    retries resume. On a host without Slurm the run's coordinator
    starts instead (`start_coordinator`). A ROOT given in place of the
    config's first gets the config's finished rounds (`bring_rounds`).
    """
    if not slurm(localconfig.read()):
        # A coordinator has no end for the paper stage to follow.
        return start_coordinator(localconfig.read(), target.split()[0])
    if fixed := fixed_paths():
        print(
            f"not submitted: {', '.join(fixed)} in config/local.env would "
            "stay under its own ROOT; write each with $ROOT",
            file=sys.stderr,
        )
        return 1
    if live := own_controllers():
        # Before anything is moved or cancelled: its jobs are the live run's.
        print(said_live(live), file=sys.stderr)
        return 1
    try:
        many = controllers(localconfig.read())
    except ValueError as bad:
        print(f"not submitted: {bad}", file=sys.stderr)
        return 1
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
    if bring_rounds():
        print(
            "not submitted: the simulations were not all copied; the same "
            "command carries on from there",
            file=sys.stderr,
        )
        return 1
    subprocess.run(["task", "workflow:fetch"], cwd=CHECKOUT, check=True)
    if paperstage.PAPER in target.split():
        paperstage.fetch(CHECKOUT, machine.hf_home(cfg))
    state = codestate.of(CHECKOUT, doctor.grid_file())
    if state is None:
        raise SystemExit("git must run here, where the run is submitted")
    logs = Path(cfg["ROOT"]).expanduser() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    # The ROOT it is submitted for, whatever the config says later.
    env = {**os.environ, "ROOT": cfg["ROOT"], **state.env()}
    if jobs_can_submit(cfg):
        stale = stale_jobs()
        if stale:
            print(
                "Cancelling the old scoring jobs, planned again with their "
                "finished dates kept: " + " ".join(stale)
            )
            subprocess.run(["scancel", *stale], check=False)
        after = old_jobs()
        if note := left_alone():
            print(note)
        if others := other_runs():
            print(
                "Another run is live: this one queues behind it, as each "
                "counts its own GPUs: "
                + ", ".join(f"{job} ({name})" for job, name in others)
            )
            after = [*after, *(job for job, _ in others)]
        if after:
            print(
                "The controller starts once these workflow jobs end: "
                + " ".join(after)
            )
        line = sbatch_command(
            cfg, target, cfg.get("VARIANT", ""), state.commit, after
        )
        return queue_controllers(line, env, many)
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
    """Return the rsync copying `host`'s dashboard snapshot here.

    `name`: the folder under its reports (`serve.snapshot_dir`), the
    public copy's for `publish_dashboard`.
    """
    return [
        "rsync",
        "-az",
        "--delete",
        f"{host}:{serve.snapshot_dir({'ROOT': root}).with_name(name)}/",
        f"{local}/",
    ]


def rsync_results(
    host: str, root: str, local: Path, run: str = ""
) -> list[str]:
    """Return the rsync copying what a run keeps (not `LEFT`) here.

    The host's ROOT into this machine's, run `run`'s folder alone if
    given, never the test round's folder. Never over a newer file here
    (`--update`), and deleting nothing; files keep the host's times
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

    From the host checkout's `ENDPOINTS` into this one's, never over a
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
    """Return the rsync copying folder `remote` on the host to `local`."""
    return ["rsync", "-az", "--update", f"{host}:{remote}/", f"{local}/"]


def run_hashes(root: Path | str, run: str = "") -> dict[str, str]:
    """Return the settings hash of each checkpoint under `root`'s runs.

    Keyed by the checkpoint's folder under `root`, of run `run` alone if
    given, trainer state left out. The host runs it from its source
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
    or where no hash of its checkpoints here is one of the host's.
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
named by its key, which `rsync_stamps` brings with the host's times."""


def rsync_stamps(host: str, root: str, local: Path, run: str = "") -> list[str]:
    """Return the rsync of the files whose names say what they stand for.

    The code keys' files (`STAMPS`) and the runs' links to their rounds'
    batches (run `run`'s alone if given), which the validation forecasts
    read. A copy made here first is dated here, after the host's outputs
    made from them, which would then run again; so these come over with
    the host's times (`-a`) whatever their time here (no `--update`).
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


def run_checkout(host: str, path: str, root: str) -> str:
    """Return the checkout the host's run under `root` ran in, or `path`.

    From its record (`flowlib.controllerstate`): a run of REF is in a
    worktree of its own.
    """
    record = shlex.quote(f"{root}/{controllerstate.RECORD}")
    got = subprocess.run(
        on_cluster(host, path, f"cat {record} 2>/dev/null || true"),
        capture_output=True,
        text=True,
    )
    try:
        found = json.loads(got.stdout or "")
    except ValueError:
        return path
    return str(found.get("checkout") or path)


def home_of(cfg: Mapping[str, str]) -> tuple[Path, Path]:
    """Return where a run on a host comes home to: its ROOT and base here.

    This machine's ROOT and checkout. A ROOT given for the host
    (`HOST_ROOT`) has a folder of its own beside this machine's ROOT, for
    both, so its runs never meet those of the same names kept here. The
    base holds what a checkout does: the staged copies (`ENDPOINTS`) and
    the paper's results.
    """
    here = Path(cfg["ROOT"]).expanduser()
    given = os.environ.get(HOST_ROOT, "")
    if not given:
        return here, CHECKOUT
    there = _under_home(given) or given.rstrip("/")
    name = f"{here.name}-{Path(there).name}-{compute.root_key(there)}"
    own = (CHECKOUT / here).with_name(name)
    return own, own


def home_env(cfg: Mapping[str, str]) -> dict[str, str]:
    """Return the settings that read a run in a folder of its own here.

    Empty without a ROOT given (`home_of`).
    """
    here, base = home_of(cfg)
    if not os.environ.get(HOST_ROOT, ""):
        return {}
    return {
        "ROOT": str(here),
        "SCORE_CACHE": str(here / "scores"),
        "DASHBOARD_ROOT": str(here),
        "BDBV_LOCAL_ROOT": str(base / ENDPOINTS),
    }


def results(run: str = "", checkout: str = "") -> int:
    """Copy what the run on its host keeps into this machine's ROOT.

    Into a folder of its own where a ROOT was given (`home_of`).

    Run `run`'s alone if given, then the code keys and the runs' links
    with the host's times (`rsync_stamps`), then its checkpoints' staged
    copies (`ENDPOINTS`), which the paper loads, from `checkout` on the
    host where the run was in another than CLUSTER's (REF). Nothing is
    copied where a run here has checkpoints of other settings than the
    host's (`clashes`).
    """
    cfg = localconfig.read()
    host, path = cluster(cfg)
    root = remote_value(host, path, "ROOT")
    here, base = home_of(cfg)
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
            "of other settings than the host's; move it aside, then copy "
            "again",
            file=sys.stderr,
        )
        return 1
    here.mkdir(parents=True, exist_ok=True)
    print(f"The results come home to {here}")
    done = subprocess.run(rsync_results(host, root, here, run))
    if not done.returncode:
        done = subprocess.run(rsync_stamps(host, root, here, run))
    if done.returncode:
        return done.returncode
    ran = checkout or run_checkout(host, path, root)
    # The paper stage reads and makes all the runs.
    if not run:
        done = paper_results(host, root, ran, base)
    if not (tags := staged_tags(here, run)):
        return done.returncode
    staged = base / ENDPOINTS
    staged.mkdir(parents=True, exist_ok=True)
    staging = subprocess.run(rsync_staged(host, ran, tags, staged))
    return staging.returncode or done.returncode


def paper_results(host: str, root: str, ran: str, base: Path) -> Any:
    """Bring what the paper stage of the run under `root` made to `base`.

    From `ran`, its checkout on the host, where its record says it
    reached that stage (`paperstage.rsync_outputs`).
    """
    record = shlex.quote(f"{root}/{controllerstate.RECORD}")
    stage = f'"stage": "{paperstage.PAPER}"'
    got = subprocess.run(
        on_cluster(
            host, ran, f"grep -F {shlex.quote(stage)} {record} 2>/dev/null || :"
        ),
        capture_output=True, text=True,
    )  # fmt: skip
    if got.returncode or stage not in (got.stdout or ""):
        return got
    base.mkdir(parents=True, exist_ok=True)
    # The files keep the host's times, which may be before the last render.
    mark = CHECKOUT / paperstage.PUBLISHED_FROM
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text("")
    return subprocess.run(paperstage.rsync_outputs(host, ran, base))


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

    Where the run lives on another host (`where`), it is brought home
    first (`results`), and the staged copy `o.ck`, where it is under the
    host's ROOT, to the same place under this machine's; a copy elsewhere
    is one here. A failed copy releases nothing.
    """
    if not o.run:
        raise SystemExit("give the run: RUN=<run>")
    cfg = localconfig.read()
    ck = o.ck
    if where(cfg) is not None:
        if done := results(o.run):
            return done
        host, path = cluster(cfg)
        root = remote_value(host, path, "ROOT").rstrip("/")
        if ck.startswith(f"{root}/"):
            local = home_of(cfg)[0] / ck[len(root) + 1 :]
            local.mkdir(parents=True, exist_ok=True)
            copy = subprocess.run(rsync_folder(host, ck.rstrip("/"), local))
            if copy.returncode:
                return copy.returncode
            ck = str(local)
        # The release reads the run where it came home to.
        os.environ.update(home_env(cfg))
    command = release_command(o.run, ck, force=o.force, dry_run=o.dry_run)
    return subprocess.run(command, cwd=CHECKOUT).returncode


def snapshot_note(local: Path) -> str | None:
    """Return a note on a snapshot whose last build failed.

    From its `build.json` (workflow/scripts/dashboard.py); None when the
    last build succeeded or the snapshot has no record.
    """
    try:
        status = json.loads((local / "build.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(status, dict) or status.get("ok", True):
        return None
    return (
        f"the run's last dashboard build ({status.get('at')}) "
        f"{status.get('outcome')}; the snapshot is from "
        f"{status.get('last_ok') or 'an earlier build'}"
    )


SNAPSHOT_COPY = "output/dashboard-snapshot"
"""Where `dashboard` copies the snapshot to, in this checkout, when the
run lives on another host."""


def snapshot_copy() -> Path:
    """Return the folder of the copy, one of its own for a ROOT given."""
    given = os.environ.get(HOST_ROOT, "")
    folder = CHECKOUT / SNAPSHOT_COPY
    if not given:
        return folder
    key = compute.root_key(_under_home(given) or given.rstrip("/"))
    return folder.with_name(f"{folder.name}-{key}")


def where(cfg: Mapping[str, str]) -> tuple[str, str] | None:
    """Return the host and checkout the run lives on, or None for here.

    `CLUSTER` names them where the run is on another host, a Slurm
    cluster or any machine running the workflow; empty, it is here.
    """
    return cluster(cfg) if cfg.get("CLUSTER") else None


def write_command(folder: Path | str, run: str = "") -> list[str]:
    """Return the command writing the dashboard's snapshot once.

    Into `folder`, of run `run` alone if given, at the lowest priority.
    """
    return [
        "nice", "-n", "19", "uv", "run", "--group", "paper", "python",
        "workflow/scripts/dashboard.py", "--snapshot", str(folder),
        *(["--run", run] if run else []),
    ]  # fmt: skip


def dashboard_write(run: str = "") -> int:
    """Write the dashboard's snapshot once, where the run lives."""
    cfg = localconfig.read()
    if there := where(cfg):
        host, path = there
        root = remote_value(host, path, "DASHBOARD_ROOT")
        folder = serve.snapshot_dir({"ROOT": root}, run)
        command = shlex.join(write_command(folder, run))
        return subprocess.run(on_cluster(host, path, command)).returncode
    folder = serve.snapshot_dir(cfg, run)
    return subprocess.run(write_command(folder, run), cwd=CHECKOUT).returncode


def dashboard(run: str = "", every: float = serve.SNAPSHOT_EVERY) -> int:
    """Serve the dashboard's snapshot here, kept current.

    Where the run lives on another host (`where`), its snapshot is copied
    here every `every` seconds. Where it is here, the folder is served
    as it is, and written here each time while no run writes it
    (`serve.writing`). With `run`, that run's own snapshot is written
    here; a copy from another host shows every run. This machine's hub
    reports are served at `/hub/` (`flowlib.dashboard.site`), with or
    without a run. A ROOT given (`HOST_ROOT`) that has no snapshot yet
    is served as a page saying so, until its run writes one.
    """
    cfg = localconfig.read()
    there = where(cfg)
    waiting: list[str] = []
    if there:
        host, path = there
        root = remote_value(host, path, "DASHBOARD_ROOT")
        folder = snapshot_copy()
        if os.environ.get(HOST_ROOT):
            waiting = ["--waiting", f"{host}:{root}"]
        if run:
            print(f"The copy from {host} shows every run; {run} has a tab.")

        def step() -> None:
            subprocess.run(rsync_snapshot(host, root, folder))

        source = f"copied from {host}:{root}"
    else:
        folder = serve.snapshot_dir(cfg, run)

        def step() -> None:
            if run or not serve.writing(cfg):
                subprocess.run(write_command(folder, run), cwd=CHECKOUT)

        source = f"from {folder}"
    folder.mkdir(parents=True, exist_ok=True)
    hub = CHECKOUT / Path(cfg["ROOT"]).expanduser() / "hub"
    address = cfg.get("DASHBOARD_HOST") or "127.0.0.1"
    port = cfg.get("DASHBOARD_PORT") or "8765"
    server = subprocess.Popen(
        [sys.executable, site.__file__, "-b", address, "-d", str(folder),
         "--hub", str(hub), *waiting, port]
    )  # fmt: skip
    print(
        f"http://{address}:{port}/ and /sims/, {source} every "
        f"{every / 60:g} minutes; the hub reports of {hub} at /hub/"
    )
    try:
        while True:
            step()
            note = snapshot_note(folder)
            if note:
                print(note, flush=True)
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
    dry_run: bool = False,
    repo: str = "",
    run: Any = subprocess.run,
) -> int:
    """Write, check and upload the dashboard's public copy.

    Written where the run lives (`where`) and copied here, or written
    here, into `PUBLIC`. The check (`flowlib.dashboard.publish`) is told
    this machine's and the run's host's names and paths; a copy failing
    it is not uploaded. It goes up, packed, to the `dashboard` release of
    `repo` (this checkout's GitHub repository by default), unless
    `dry_run`, as the copy this machine's `DASHBOARD_NAME` names.
    """
    import getpass
    import socket

    cfg = localconfig.read()
    asset = publish.asset(cfg.get("DASHBOARD_NAME", ""))
    forbid = [
        getpass.getuser(),
        socket.gethostname(),
        *(cfg.get(k, "") for k in ("ROOT", "DASHBOARD_ROOT", "HOST_NAME")),
    ]
    if there := where(cfg):
        host, path = there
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
    packed = publish.archive(PUBLIC, PUBLIC.with_name(asset))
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


JOB_SED = (
    f"{FAMILY_SED} | sed -E 's/^rule_//; s/^(gpu-[^_ ]*)_[^ ]*/\\1/; "
    "s/(_wildcards_[^ ]*)_[0-9]+ /\\1 /; s/_wildcards_/ /'"
)
"""Names a job by its comment, to count its shards together: its rule and
what it is of, or the GPU group it is (`compute.GPU_SCORE_GROUPS`)."""


def stage_shell() -> str:
    """Return the shell saying which stage the run is at, or failed in."""
    script = "\n".join(
        [
            "from __future__ import annotations",
            "import json, pathlib, sys",
            "from collections.abc import Mapping",
            "from typing import Any",
            inspect.getsource(paperstage.told),
            "p = pathlib.Path(sys.argv[1]).expanduser() / sys.argv[2]",
            "line = told(json.loads(p.read_text())) if p.is_file() else ''",
            "print(line, end='\\n' if line else '')",
        ]
    )
    return (
        f"python3 -c {shlex.quote(script)} {ROOT_OF_HERE} "
        f"{controllerstate.RECORD}"
    )


def status_command() -> str:
    """Return the shell summarising this ROOT's controllers, jobs and runs."""
    return (
        f"{jobs_shell('%i %j %T %k')}; "
        "printf '%s\\n' \"$jobs\" | sed -n 's/^ours [^ ]* //p' | "
        f'grep "^{JOB_PREFIX}-controller"; '
        "printf '%s\\n' \"$jobs\" | "
        f'awk \'$1 == "ours" && $3 !~ /^{JOB_PREFIX}-controller/ '
        f"{{print $5 ? $5 : $3, $4}}' | {JOB_SED} | sort | uniq -c; "
        f"{SAY_UNKNOWN}; "
        f"{stage_shell()}; "
        "python3 workflow/scripts/hpc.py runs"
    )


def slurm(cfg: Mapping[str, str]) -> bool:
    """Return whether this machine runs the workflow on Slurm."""
    return (cfg.get("COMPUTE") or "single") == "slurm"


def on_slurm(command: str, otherwise: str = ":") -> str:
    """Return the shell running `command` where the run is on Slurm.

    Else `otherwise`. The checkout it runs in says, from its own
    `COMPUTE`, so one command serves every backend, here or on a host.
    """
    ask = "python3 workflow/flowlib/localconfig.py COMPUTE"
    return f'if [ "$({ask})" = slurm ]; then {command}; else {otherwise}; fi'


def status_shell() -> str:
    """Return the shell showing the run: its Slurm jobs, and each run."""
    return on_slurm(status_command(), "python3 workflow/scripts/hpc.py runs")


def stop_shell(variant: str = "", everything: bool = False) -> str:
    """Return the shell stopping the run's controller, on any backend.

    On Slurm `stop_command`; elsewhere the coordinator's stop file, which
    ends it after its running tick.
    """
    return on_slurm(
        stop_command(variant, everything),
        f"mkdir -p output && touch {STOP_FILE}",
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
    (`trainer_state`) and its speed (`trainer_speed`).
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
        more = [trainer_state(run / "train"), trainer_speed(run / "train")]
        line = f"{run.name}  {found.get('variant') or '-'}  {commit}  {newest}"
        extra = "; ".join(m for m in more if m)
        lines.append(f"{line}  {extra}" if extra else line)
    return "\n".join(lines)


def logs_command(root: str, run: str = "", lines: int = LINES) -> str:
    """Return the shell showing the newest controller and trainer logs.

    The newest of ROOT's controller logs and of the run's trainer logs
    (`runs/<run>/train/*.log`; any run's without `run`), `lines` each.
    """
    runs = run or "*"
    tail = f"tail -n {int(lines)}"
    return (
        f"c=$(ls -t {root}/logs/controller-*.log 2>/dev/null | head -1); "
        f"t=$(ls -t {root}/runs/{runs}/train/*.log 2>/dev/null | head -1); "
        'for f in $c $t; do echo "== $f"; '
        f'{tail} "$f"; done; '
        '[ -n "$c$t" ] || echo "no logs yet"'
    )


def stop_command(variant: str = "", everything: bool = False) -> str:
    """Return the shell stopping this ROOT's controller and nothing else.

    Its controller, the coordinator at its next tick too, and the old
    scoring jobs (`stale_jobs`), planned again by the next run; or only
    the controller whose comment names `variant`. Sims and trainers
    (`KEEP_RULES`, `PART_RULE`) run on, and the next controller waits on
    them. With `everything`, the coordinator and every job of this ROOT:
    a cancelled trainer resumes from its last saved state. A job whose
    ROOT is not known is named and left (`jobs_shell`).
    """
    controller = f"$3 ~ /^{JOB_PREFIX}-controller/"
    keep = "|".join([*KEEP_RULES, PART_RULE])
    if everything:
        pick = "1"
    elif variant:
        pick = f'{controller} && index($0, "variant={variant};")'
    else:
        pick = f"({controller} || $4 !~ /^rule_({keep})(_wildcards|$)/)"
    cancel = (
        f"{jobs_shell('%i %j %k')}; "
        "printf '%s\\n' \"$jobs\" | "
        f"awk '$1 == \"ours\" && {pick} {{print $2}}' | xargs -r scancel; "
        f"{SAY_UNKNOWN}"
    )
    if variant:
        return cancel
    return f"mkdir -p output && touch output/coordinator.stop && {cancel}"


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
            "machine they go to), then: task workflow:clean -- --yes"
        )
    return 0


def at_run(command_of_root: str) -> int:
    """Run shell `command_of_root` in the checkout the run lives in.

    Its `{root}` filled with that checkout's ROOT: on another host
    (`where`) over ssh, here with bash.
    """
    cfg = localconfig.read()
    there = where(cfg)
    if there is None:
        root = str(Path(cfg["ROOT"]).expanduser())
        command = command_of_root.replace("{root}", root)
        return subprocess.run(["bash", "-c", command], cwd=CHECKOUT).returncode
    host, path = there
    root = remote_value(host, path, "ROOT")
    command = command_of_root.replace("{root}", root)
    return subprocess.run(on_cluster(host, path, command)).returncode


def _options(rest: list[str]) -> argparse.Namespace:
    """Return the options of a command that acts where the run lives."""
    p = argparse.ArgumentParser(prog="hpc.py")
    for name in (
        "target",
        "ref",
        "root",
        "variant",
        "run",
        "runs",
        "share",
        "parallel-runs",
        "fresh",
    ):
        p.add_argument(f"--{name}", default="")
    p.add_argument("--lines", type=int, default=LINES)
    p.add_argument("--all", action="store_true")
    # `release`: a staged copy for the -dev release, and the release's
    # own options; `clean`: remove, not only list.
    p.add_argument("--ck", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    # `train`: only where no run is live (workflow/scripts/run_all.py).
    p.set_defaults(once=False)
    return p.parse_args(rest)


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


def config_train_runs(path: Path | None = None) -> list[str]:
    """Return the workflow config's `train_runs`, read as text too."""
    names, inside = [], False
    for line in (path or CONFIG).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            inside = line.rstrip() == "train_runs:"
            continue
        if inside and (item := re.match(r"^ +- ([A-Za-z0-9_.-]+)", line)):
            names.append(item[1])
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


def train(o: argparse.Namespace) -> int:
    """Start the runs where the run lives.

    On another host (`where`), its checkout at this pushed commit, then
    its submit (`login_submit`). Here on Slurm, the submit; here
    elsewhere, the target's task in the foreground, the runs `FRESH`
    names moved aside first.
    """
    cfg = localconfig.read()
    runs = o.runs or o.run
    # The paper reads every run, so some, or a variant's, have no paper
    # stage; nor has a run in the foreground here.
    alone = runs or o.variant or not (where(cfg) or slurm(cfg))
    target = o.target or ("finetune" if alone else paperstage.DEFAULT)
    if where(cfg) is not None:
        return submit(
            target,
            o.share,
            o.ref,
            o.variant,
            runs,
            o.parallel_runs,
            o.fresh,
            o.once,
        )
    given = (
        ("RUNS", runs),
        ("VARIANT", o.variant),
        ("PARALLEL_RUNS", o.parallel_runs),
    )
    if slurm(cfg):
        os.environ.update(
            {k: v for k, v in (*given, ("HPC_SHARE", o.share)) if v}
        )
        if o.fresh:
            os.environ["FRESH"] = o.fresh
        return login_submit(target)
    if o.fresh:
        root = Path(cfg["ROOT"]).expanduser()
        print(start_afresh(root, fresh_runs(o.fresh)))
    for one in target.split():
        command = [
            "task",
            f"workflow:{one}",
            *(f"{k}={v}" for k, v in given if v),
        ]
        if code := subprocess.run(command, cwd=CHECKOUT).returncode:
            return code
    return 0


def clean_where(yes: bool) -> int:
    """List, and with `yes` remove, what can be remade where the run is."""
    there = where(localconfig.read())
    if there is None:
        return clean(yes)
    host, path = there
    command = "python3 workflow/scripts/hpc.py clean" + (
        " --yes" if yes else ""
    )
    return subprocess.run(on_cluster(host, path, command)).returncode


def results_where(run: str = "") -> int:
    """Bring the run home from the host it lives on (`results`)."""
    cfg = localconfig.read()
    if where(cfg) is None:
        root = Path(cfg["ROOT"]).expanduser()
        print(f"A run here keeps its results under {root}: nothing to copy.")
        return 0
    return results(run)


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand."""
    args = list(sys.argv[1:] if argv is None else argv)
    what, rest = (args[0], args[1:]) if args else ("", [])
    target = " ".join(rest) or "finetune"
    if what == "login-submit":
        if os.environ.pop(ONCE, ""):
            return submit_once(target)
        return login_submit(target)
    if what == "controller":
        if me := os.environ.get("SLURM_JOB_ID", ""):
            wait_for_others(me)
        # One behind another, or one Slurm starts again (a failed node).
        follows = int(os.environ.get(PLACE) or 1) > 1
        if follows or int(os.environ.get("SLURM_RESTART_COUNT") or 0):
            code = take_over(target)
            if code is not None:
                return code
        return recorded(target)
    if what == "runs":
        root = localconfig.read()["ROOT"]
        parts = (runs_summary(root), scorestatus.summary(root))
        print("\n\n".join(p for p in parts if p))
        return 0
    commands = {
        "setup": lambda _o: setup(),
        "train": train,
        "status": lambda _o: at_run(status_shell()),
        "logs": lambda o: at_run(logs_command("{root}", o.run, o.lines)),
        "stop": lambda o: at_run(stop_shell(o.variant, o.all)),
        "results": lambda o: results_where(o.run),
        "release": release,
        "clean": lambda o: clean_where(o.yes),
        "dashboard": lambda o: dashboard(o.run),
        "dashboard-write": lambda o: dashboard_write(o.run),
        "publish": lambda o: publish_dashboard(o.dry_run),
    }
    if what not in commands:
        print(__doc__, file=sys.stderr)
        return 2
    o = _options(rest)
    if o.root:
        use_root(o.root)
    if what == "train" and (bad := unknown_runs(o.runs or o.run or "")):
        print(
            f"No run {', '.join(bad)} in workflow/config.yaml; its runs: "
            f"{', '.join(config_runs())}",
            file=sys.stderr,
        )
        return 2
    if what == "stop" and o.all and o.variant:
        print("stop takes --all or --variant, not both", file=sys.stderr)
        return 2
    if what == "dashboard":
        # Ended by `task workflow:all`, it ends its own server first.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    return commands[what](o)


if __name__ == "__main__":
    raise SystemExit(main())
