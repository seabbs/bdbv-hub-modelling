"""Run the workflow on a Slurm cluster from a laptop.

On the laptop, `CLUSTER` in config/local.env names the cluster as
`<ssh host>:<checkout on the cluster>`. Every laptop command reaches the
cluster over ssh with it, and reads the cluster's ROOT from that
checkout's own config/local.env, so none needs a path typed.

On the laptop (`task workflow:hpc-<command>`):

    hpc.py setup     clone or update the cluster's checkout to this commit,
                     uv sync, fetch the data and Chronos-3, run the doctor
    hpc.py submit [--target T] [--ref R] [--variant V] [--runs "A B"]
                     [--share S] [--parallel-runs N]  update the checkout
                     (REF: a worktree of its own), then submit (below),
                     with the same options the local tasks take
                     (flowlib.variants)
    hpc.py dashboard copy the dashboards every 5 minutes and serve them here
    hpc.py status    the controllers by variant, the jobs, and each run's
                     variant, commit and newest checkpoint
    hpc.py stop [--variant V]  stop the controller (of one variant); work
                     jobs already running finish
    hpc.py results   copy back what a run keeps (not simulations or caches)

On the cluster's login node:

    hpc.py login-submit [TARGET]  doctor, data fetch, then sbatch the
                     controller (1 core, 4 GB, 7 days), with the code
                     checked by git here passed to it (flowlib.codestate)
    hpc.py clean [--yes]  remove what can be remade, once results are back

The login node runs only these steps and the fetches, which need the
internet the nodes lack. Snakemake runs in the controller job and submits
the work. Where a job cannot submit jobs (`sbatch` refused inside a
job), the controller runs on the login node under `nice -n 19` instead,
and `login-submit` says so.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

CHECKOUT = Path(__file__).parents[2]
sys.path.insert(0, str(CHECKOUT / "workflow"))

from flowlib import codestate, compute, doctor, localconfig, markers  # noqa: E402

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
"""What `results` leaves on the cluster and `clean` removes, under ROOT:
simulations, trainer state, cut blocks, compile caches and simulation
summaries, all remade from the code and seeds."""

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


def update_command(path: str, url: str, commit: str) -> str:
    """Return the shell bringing the cluster's checkout to `commit`.

    It refuses while any of the workflow's jobs is queued or running, so
    no job's code changes under it.
    """
    q = shlex.quote
    busy = (
        f'if squeue -u "$USER" -h -o %j | grep -q "^{JOB_PREFIX}"; then '
        'echo "the workflow has jobs queued or running: '
        'task workflow:hpc-stop, and let them end, first" >&2; exit 1; fi'
    )
    return (
        f"{busy}; "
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
) -> int:
    """Bring the cluster to a commit and submit the run (laptop).

    This checkout's HEAD in the cluster's checkout, or `ref` in a worktree
    of its own (`worktree_command`). `share` names the run's share of the
    cluster (`HPC_SHARE`), `parallel_runs` the most runs that train at
    once (`PARALLEL_RUNS`), and `variant` and `runs` are the local tasks'
    VARIANT and RUNS (flowlib.variants); empty: the cluster's settings.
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


def sbatch_command(
    cfg: Mapping[str, str],
    target: str,
    variant: str = "",
    commit: str = "",
) -> list[str]:
    """Return the sbatch line of the controller job running `target`.

    One controller runs per ROOT at a time (`singleton` on a name per
    ROOT): two Snakemake runs from different checkouts each lock only
    their own, so on one ROOT they could write the same shared file (a
    round, the hub data, a score cache) at once. A second waits for the
    first. Its comment names its variant and commit, for status and stop.
    """
    logs = Path(cfg["ROOT"]).expanduser() / "logs"
    account = cfg.get("SLURM_ACCOUNT")
    return [
        "sbatch",
        f"--job-name={controller_name(cfg['ROOT'])}",
        "--dependency=singleton",
        f"--comment=variant={variant or '-'};commit={commit[:12] or '-'}",
        *CONTROLLER,
        *([f"--account={account}"] if account else []),
        f"--output={logs}/controller-%j.log",
        "--export=ALL",
        f"--wrap=task workflow:{target}",
    ]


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
    """Check, fetch and submit the controller (login node)."""
    os.environ.update(OFFLINE)
    cfg = localconfig.read()
    text, code = doctor.report(doctor.checks())
    print(text)
    if code:
        return code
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
        line = sbatch_command(cfg, target, cfg.get("VARIANT", ""), state.commit)
        return subprocess.run(line, env=env).returncode
    log = logs / f"controller-login-{int(time.time())}.log"
    print(
        "A job here cannot submit jobs, so the controller runs on this login "
        f"node at the lowest priority (nice -n 19); its log: {log}"
    )
    with log.open("w") as out:
        subprocess.Popen(
            ["nice", "-n", "19", "task", f"workflow:{target}"],
            cwd=CHECKOUT, env=env, stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
        )  # fmt: skip
    return 0


def rsync_snapshot(host: str, root: str, local: Path) -> list[str]:
    """Return the rsync copying the cluster's dashboard snapshot here."""
    return [
        "rsync",
        "-az",
        "--delete",
        f"{host}:{root}/reports/dashboard-snapshot/",
        f"{local}/",
    ]


def rsync_results(host: str, root: str, local: Path) -> list[str]:
    """Return the rsync copying back what a run keeps (not `REMADE`)."""
    return [
        "rsync",
        "-az",
        *(f"--exclude=/{k}/" for k in REMADE),
        f"{host}:{root}/",
        f"{local}/",
    ]


def dashboard(every: float = 300) -> int:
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


def status_command() -> str:
    """Return the shell summarising the controllers, jobs and runs."""
    controller = f"{JOB_PREFIX}-controller"
    return (
        f'squeue -u "$USER" -h -o "%j %T %k" | grep "^{controller}"; '
        f'squeue -u "$USER" -h -o "%j %T" | grep "^{JOB_PREFIX}" | '
        "grep -v controller | sort | uniq -c; "
        "python3 workflow/scripts/hpc.py runs"
    )


def runs_summary(root: Path | str) -> str:
    """Return each run under ROOT: variant, commit, newest checkpoint."""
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
        lines.append(
            f"{run.name}  {found.get('variant') or '-'}  {commit}  {newest}"
        )
    return "\n".join(lines)


def stop_command(variant: str = "") -> str:
    """Return the shell stopping a controller and nothing else.

    Every controller, the coordinator at its next tick too, or the one
    whose comment names `variant`. Snakemake does not cancel its jobs
    when killed, so work jobs already running (a trainer) finish.
    """
    pick = f'grep "variant={variant};"' if variant else "cat"
    stop = (
        f'squeue -u "$USER" -h -o "%i %j %k" | '
        f'grep " {JOB_PREFIX}-controller" | '
        f"{pick} | cut -d' ' -f1 | xargs -r scancel"
    )
    if variant:
        return stop
    return f"mkdir -p output && touch output/coordinator.stop && {stop}"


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
            "Copy the results back first (task workflow:hpc-results on the "
            "laptop), then: task workflow:hpc-clean -- --yes"
        )
    return 0


def _remote(command_of_root: str | None, command: str = "") -> int:
    host, path = cluster(localconfig.read())
    if command_of_root is not None:
        root = remote_value(host, path, "ROOT")
        command = command_of_root.format(root=root)
    return subprocess.run(on_cluster(host, path, command)).returncode


def _options(rest: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="hpc.py")
    for name in ("target", "ref", "variant", "runs", "share", "parallel-runs"):
        p.add_argument(f"--{name}", default="")
    return p.parse_args(rest)


def main(argv: list[str] | None = None) -> int:
    """Run one subcommand."""
    args = list(sys.argv[1:] if argv is None else argv)
    what, rest = (args[0], args[1:]) if args else ("", [])
    target = rest[0] if rest else "finetune"
    if what == "setup":
        return setup()
    if what == "submit":
        o = _options(rest)
        return submit(
            o.target or "finetune",
            o.share,
            o.ref,
            o.variant,
            o.runs,
            o.parallel_runs,
        )
    if what == "runs":
        print(runs_summary(localconfig.read()["ROOT"]))
        return 0
    if what == "login-submit":
        return login_submit(target)
    if what == "dashboard":
        return dashboard()
    if what == "status":
        host, path = cluster(localconfig.read())
        return subprocess.run(
            on_cluster(host, path, status_command())
        ).returncode
    if what == "stop":
        return _remote(None, stop_command(_options(rest).variant))
    if what == "results":
        host, path = cluster(localconfig.read())
        root = remote_value(host, path, "ROOT")
        local = CHECKOUT / "output" / "cluster-results"
        local.mkdir(parents=True, exist_ok=True)
        return subprocess.run(rsync_results(host, root, local)).returncode
    if what == "clean":
        return clean("--yes" in rest)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
