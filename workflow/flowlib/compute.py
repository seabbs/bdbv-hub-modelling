"""Where the workflow's jobs run: this machine, or workers over ssh.

`COMPUTE` in config/local.env picks how (`single` by default):

- `single`: one machine, `workflow/profiles/default` with its budget
  (flowlib.machine).
- `ssh`: this machine is the coordinator, the one Snakemake run, and
  places each job on a worker (`workflow/profiles/ssh`, the
  cluster-generic executor with `workflow/scripts/remote/`). `WORKERS`
  lists them as `name=host:ROOT:CHECKOUT` (`host` as ssh names it, or
  `local`, which may leave out ROOT and CHECKOUT for this machine's).
  `WORKER_GROUPS` maps rule groups to a worker
  (`train=workstation score=server`); a group left out, or mapped to `any`,
  runs on the first worker with room. The pool is the sum of the
  workers' budgets, each read from the worker itself at launch.
- `slurm`: every job a Slurm job (`workflow/profiles/slurm`), with the
  default resources `SLURM_DEFAULTS`, the site's account
  (`SLURM_ACCOUNT`) and its partitions file (`SLURM_PARTITIONS`, the
  plugin's `--slurm-partition-config`), which sends GPU jobs to a GPU
  partition (workflow/README.md, Run on a Slurm cluster).
- any other name: its profile, `workflow/profiles/<name>`, alone (a
  cluster or cloud executor with its own resources).

`SNAKEMAKE_PROFILE`, a profile kept outside the repository, replaces
the profile and budget any `COMPUTE` gives. With `slurm` the site's
settings (`slurm_args`) still come with it, so a copy of the slurm
profile needs no account or partitions of its own.

A rule names no machine: it declares its threads, memory and GPU, and
its group is `RULE_GROUPS`'. Local rules always run on the coordinator.
A job on another root or checkout has its inputs pushed by rsync before
it runs and its outputs, log and `params.copy_back` files pulled back
after, all at the same paths under the worker's ROOT or checkout. Its
checkout must be at the coordinator's commit. It runs with the
coordinator's run settings (`job_env`) and its own machine settings.
The coordinator's rsync must be GNU rsync 3.1 or later
(`rsync_problem`); submit refuses such a job otherwise.

Freed cores go to the waiting job of highest priority, in one order:

1. the trainers (`TRAIN_PRIORITY`, `Training.trainer_priority`;
   `parallel_runs` at once, the rest waiting their turn,
   `Training.run_before`), so a GPU never waits, then the
   quick hand-offs that unblock other work (`HANDOFF_PRIORITY`): the
   copies of the batches it reads into the run, and a checkpoint's
   verification and release, which its BDBV check needs;
2. the simulation batches the segments still to train read
   (`NEXT_BATCH_PRIORITY`, `Training.next_seeds`), earliest seed first,
   so the trainer never waits for them;
3. the references every checkpoint is compared with
   (`REFERENCE_PRIORITY`): the zero-shots and the random walk nowcast on
   the validation simulations, the German reference units and the Ebola
   and BDBV check's zero-shot and randomwalknowcast forecasts, each
   size's in its run's turn: no checkpoint has a relative score, nor a
   relative validation loss, before them;
4. the validation-loss evaluation (`EVALUATION_PRIORITY`): step 0, each
   checkpoint's validation losses, 7-day check and validation forecasts,
   newest checkpoint first, so the dashboard's validation loss never
   waits behind the scoring;
5. each checkpoint's scoring (`CHECKPOINT_PRIORITY`): its German unit
   and its BDBV check forecast, newest checkpoint first (`newest_first`,
   `releases.priority`);
6. the other simulation batches (`BATCH_PRIORITY`), earliest seed first
   (`segments.batch_priority`).

Each band's jobs take its base plus a fraction below two, so the bands
never overlap. Other jobs take Snakemake's default, 0.

A freed core or freed memory goes to the highest band that fits, so
priority alone would let a small side job take memory a batch cannot
yet use. While a batch the trainers read is still to simulate, the side
jobs other than the batches therefore share the side memory less a
batch's for each simulation slot (`machine.other_mem`). Where the
executor brings its own resources (Slurm, or a profile of its own) no
pool is set and the claim changes nothing.

Training has the GPU. A checkpoint's validation-loss evaluation and
7-day check run on a GPU of its own, the whole GPU, once one has no run to
train (`scoring_forecast`): another GPU of the machine, or its only GPU
when no segment of any run is left to train. While every GPU has a run
to train they share a trainer's card where it has room for both
(flowlib.gpushare: one machine, `GPU_SHARE`), else run on the
forecasting device. Each run re-plans this, so the tick after a run's
last segment moves them to the GPU. The German units run on the config's
`score.device` (`germany_forecast`), the CPU, where their worker
processes beat an 8 GB GPU; unset, they follow the evaluation. The BDBV
check's forecasts stay on the forecasting device: one release's block
does not fit an 8 GB GPU.

On Slurm a run's GPUs are whole, and two jobs never share one.
`SLURM_TRAINER` sets how a run trains (`slurm_trainer`): `run`, the
default, is one job a run that holds its GPU for every segment
(`train_run` in rules/finetune.smk), each checkpoint scored as it lands;
`segment` is one job a segment, as on one machine. `SLURM_SCORING` sets
where the scoring runs (`slurm_scoring`): `gpu`, the default, is one GPU
job a checkpoint, which runs every scoring shard of the checkpoint in
turn (the German units, the Ebola rounds, the validation loss and
forecasts; `score_group`), and one GPU job for each zero-shot or
baseline reference and each BDBV check model, queued beside the trainer;
`gpu-shards` is each scoring shard a GPU job of its own; `cpu` scores on
the CPU nodes, 4 shards a job, while a run trains, on a GPU kept for it
with `HPC_SHARE=large` (`slurm_gpus`), and on the GPU once no run trains.
A Slurm run's simulation batches go `CHUNK_SEEDS` consecutive to a job
on `CHUNK_CORES` cores, at most `SLURM_SIM_CORES` cores at once
(`slurm_sim_cores`); a partly done chunk's missing ones go to one job
(`part_cores`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import claims, forecast, localconfig, machine, monitor

SLURM_DEFAULTS = ("mem_mb=2048<<(attempt-1)", "runtime=60")
"""A Slurm job's memory (MB), doubled at each attempt, and runtime
(minutes) unless its rule or the profile's `set-resources` says. With
no `*` or space, so the Taskfile's unquoted substitution keeps it."""

MODES = ("single", "ssh")
"""The modes this module sets the pool of; any other `COMPUTE` names a
profile, `workflow/profiles/<name>`, whose executor brings its own."""

GROUPS = ("simulate", "train", "evaluate", "publish", "score", "any")
"""The rule groups `WORKER_GROUPS` in the local config can place."""

RULE_GROUPS = {
    "simulate_batch": "simulate",
    "train_segment": "train",
    "train_run": "train",
    "train_real": "train",
    "evaluate_base_shard": "evaluate",
    "evaluate_base": "evaluate",
    "evaluate_checkpoint_shard": "evaluate",
    "evaluate_checkpoint": "evaluate",
    "verify_checkpoint": "publish",
    "publish_checkpoint": "publish",
    "germany_nowcasts_shard": "score",
    "score_germany_cpu_shard": "score",
    "score_germany_shard": "score",
    "score_germany": "score",
    "score_run_germany_shard": "score",
}
"""Each placed rule's group; any other rule is in `any`."""

GPU_RULES = frozenset({"train_segment", "train_run", "train_real"})
"""The rules taking the `gpu` resource: the trainers (a simulation run's
segment or, on Slurm, its whole run, and a real-data run's), so the GPU
is the run's for every segment. Evaluation, scoring and figures run beside it on
the forecasting device (`flowlib.forecast`), and with `forecast.gpu:
exclusive` on CUDA take `gpu` too. Placed on a worker by its group,
a GPU rule also takes that worker's own `gpu_<worker>`, so the pooled
GPUs are not shared across workers."""

TRAIN_PRIORITY = 10**6
"""The trainer's job priority, so the next segment starts the moment the
previous ends. Snakemake's scheduler picks the ready jobs whose
priorities sum highest, so it is above the sum of as many other jobs as
a machine has cores (up to 10,000), each at most `HANDOFF_PRIORITY` + 2:
a finished segment's freed cores never go to its checkpoint's release
and scoring instead of the next segment."""

HANDOFF_PRIORITY = 90
"""The quick jobs that unblock others: a batch's copy into a run
(`fetch_batch`), so a simulated batch never waits for a core to reach the
trainer, and a checkpoint's verification and release
(`verify_checkpoint`, `publish_checkpoint`), which its BDBV check needs,
and the check's own quick jobs (`hub_head`, `hub_data`,
`ft_check_scores`, `ft_check_page`, `ft_check_release`), so its page
never queues behind the CPU jobs. Below the trainer, above every other
job. A release never waits for the validation-loss evaluation
(`EVALUATION_PRIORITY`)."""

NEXT_BATCH_PRIORITY = 70
"""The simulation batches the segments still to train read: below the
hand-offs, above the validation-loss evaluation, so the trainer never waits for
them."""

NOWCAST_PRIORITY = 60
"""The German nowcasts' job priority (rule germany_nowcasts_shard): CPU
fits every German unit reads, wanted from the top of the run (the
`finetune` target's `german_nowcasts`), below the next segment's
batches and above the references, so they are done before any size's
zero-shot GPU job would wait on them."""

EVALUATION_PRIORITY = 50
"""The offloaded validation-loss evaluation (rules/evaluate.smk,
`Scoring.evaluation_priority`): below the next segment's batches and the
references, above the scoring and other batches, so the dashboard's
validation loss comes before the scores. No release or check waits for it;
it joins the checkpoint's staged folder when done."""

REFERENCE_PRIORITY = 55
"""The comparisons' job priority (the references): below the trainer and
the batches it reads, above every checkpoint's scoring, whose relative
scores and validation loss need them. Each size's run only in its run's
turn (`Training.held_sizes`). Snakemake
ranks a group job by its highest member, so in a size's zero-shot GPU
job every unit takes it, step 0's too (`Scoring.base_priority`)."""

CHECKPOINT_PRIORITY = 20
"""A checkpoint's scoring: below the references, above simulation
batches, newer checkpoints a fraction higher."""

BATCH_PRIORITY = 15
"""A simulation batch's job priority, below one above it
(`segments.batch_priority`), under every checkpoint's scoring, unless
a segment still to train reads it (`NEXT_BATCH_PRIORITY`)."""


def scoring_forecast(
    default: forecast.Forecast,
    gpus: int,
    training: int,
    share_mb: int = 0,
) -> forecast.Forecast:
    """Return the device and threads of a checkpoint's scoring.

    Parameters
    ----------
    default : Forecast
        The forecasting device and threads (`forecast` in the config).
    gpus : int
        The CUDA GPUs the run's jobs may take (`machine.gpu_ids`, or a
        Slurm run's share, `slurm_gpus`).
    training : int
        The runs with a segment left to train (`Training.still_training`).
    share_mb : int
        The GPU memory (MB) a scoring job may hold on a trainer's card
        (`gpushare.Share.scorer_mb`), 0 where cards are not shared.

    Returns
    -------
    Forecast
        A whole CUDA GPU when there are more GPUs than runs to train;
        else, with `share_mb`, CUDA on a trainer's card with that share
        when the forecasting device is the CPU; else `default`.
    """
    if gpus > training:
        return dataclasses.replace(default, device="cuda")
    if share_mb and gpus and default.device == "cpu":
        return dataclasses.replace(default, device="cuda", gpu_mem_mb=share_mb)
    return default


def germany_forecast(
    scoring: forecast.Forecast, device: str | None
) -> forecast.Forecast:
    """Return the device and threads of a checkpoint's German units.

    Parameters
    ----------
    scoring : Forecast
        The checkpoint scoring device and threads (`scoring_forecast`).
    device : str or None
        The German units' device (`score.device` in the config), or None
        to follow `scoring`.

    Returns
    -------
    Forecast
        `scoring` on `device`.
    """
    if device is None:
        return scoring
    return scoring.on(device)


def newest_first(base: float) -> Callable[[Any], float]:
    """Return a job's priority beside the trainer: newer segments higher."""
    return lambda wc: side_priority(base, int(wc.n))


def side_priority(base: float, n: int) -> float:
    """Return a job's priority beside the trainer, newest segment first.

    `base`, with segment `n`'s a fraction higher.
    """
    return base + n / 10**6


MACHINE_KEYS = frozenset(
    {
        "HOST_NAME",
        "MAILBOX",
        "NOTIFY",
        "SNAKEMAKE_PROFILE",
        "SLURM_ACCOUNT",
        "SLURM_PARTITIONS",
        "SCRATCH",
        "HPC_SHARE",
        "MAX_CORES",
        "MAX_GPUS",
        "SLURM_NICE",
        "HEADROOM_CORES",
        "HEADROOM_GB",
        "CORES",
        "MEM_MB",
        "SIM_SLOTS",
        "DEVICE",
        "TRAINER_CORES",
        "GPUS",
        "GPU_SHARE",
        "GPU_SCORERS",
        "GPU_SCORER_MB",
        "GPU_SCORER_SERIES",
        "GPU_SHARE_SLOWDOWN",
        "GPU_CARD_MB",
        "CHECKPOINT_ABOVE",
        "TARGETS",
        "SCHEDULE_TARGETS",
        "COORDINATE_PAUSE",
        "COORDINATE_BACKOFF",
        "STATUS_EVERY",
        "MONITOR_HOST",
        "MONITOR_PORT",
        "MONITOR_URL",
        "MONITOR_DAG",
        "MONITOR_DAG_OPTIONS",
        "MONITOR_DAG_EVERY",
        "MIN_FREE_GB",
        "MIN_DISK_GB",
        "PAPER_LOGS",
        "COMPUTE",
        "WORKERS",
        "WORKER_GROUPS",
        "WORKER_SNAKEMAKE",
    }
)
"""Local settings a worker keeps its own of; it takes the rest of
`localconfig.DEFAULTS` from the coordinator."""

SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
# A job's ssh gives up after 10 minutes without an answer (a worker
# asleep), so the job fails and its retry resumes it. Its terminal (-tt)
# makes the worker hang up the job when the session drops.
SSH_JOB = [
    *SSH,
    "-tt",
    "-o",
    "ServerAliveInterval=60",
    "-o",
    "ServerAliveCountMax=10",
]


@dataclass(frozen=True)
class Worker:
    """A machine jobs run on: its ssh host (or `local`), ROOT and checkout."""

    name: str
    host: str
    root: str
    checkout: str

    @property
    def local(self) -> bool:
        """Whether the worker is this machine."""
        return self.host == "local"


def mode(
    cfg: Mapping[str, str], checkout: str | Path = localconfig.ROOT
) -> str:
    """Return `COMPUTE` (`single` when unset).

    Raises `ValueError` for a name not in `MODES` without a profile in
    `workflow/profiles/<name>`.
    """
    got = cfg.get("COMPUTE") or "single"
    profile = f"workflow/profiles/{got}"
    if got not in MODES and not (Path(checkout) / profile).is_dir():
        raise ValueError(f"COMPUTE={got}: no profile {profile}")
    return got


def workers(
    cfg: Mapping[str, str], checkout: str | Path = localconfig.ROOT
) -> dict[str, Worker]:
    """Return the workers of `WORKERS`, in order (only for `ssh`)."""
    if mode(cfg, checkout) != "ssh":
        return {}
    out = {}
    for spec in cfg.get("WORKERS", "").split():
        name, sep, rest = spec.partition("=")
        host, _, paths = rest.partition(":")
        root, _, where = paths.partition(":")
        if not sep or not host:
            raise ValueError(f"not a worker (name=host:ROOT:CHECKOUT): {spec}")
        if host == "local":
            root = root or cfg["ROOT"]
            where = where or str(checkout)
        if not root or not where:
            raise ValueError(f"worker {name} needs host:ROOT:CHECKOUT: {spec}")
        out[name] = Worker(name, host, root, where)
    return out


def groups(cfg: Mapping[str, str], names: Sequence[str]) -> dict[str, str]:
    """Return `WORKER_GROUPS`: each group's worker, or `any`."""
    out = {}
    for spec in cfg.get("WORKER_GROUPS", "").split():
        group, _, worker = spec.partition("=")
        if group not in GROUPS:
            raise ValueError(f"no group {group} (groups: {GROUPS})")
        if worker != "any" and worker not in names:
            raise ValueError(f"group {group} on {worker}: not in WORKERS")
        out[group] = worker
    return out


def group_of(rule: str) -> str:
    """Return a rule's group (`any` if it has none)."""
    return RULE_GROUPS.get(rule, "any")


def mapper(
    root: str | Path, checkout: str | Path, worker: Worker
) -> Callable[[str], str]:
    """Return the function giving a coordinator path's place on `worker`.

    A path under the coordinator's ROOT goes under the worker's; one
    relative or under the checkout goes under the worker's checkout.
    Another path raises `ValueError`, as the worker has no place for it.
    """
    root, checkout = Path(root), Path(checkout)

    def at(path: str) -> str:
        p = Path(path)
        if not p.is_absolute():
            return str(Path(worker.checkout) / p)
        for base, there in ((root, worker.root), (checkout, worker.checkout)):
            if p.is_relative_to(base):
                return str(Path(there) / p.relative_to(base))
        raise ValueError(f"{path} is under neither ROOT nor the checkout")

    return at


def job_env(cfg: Mapping[str, str], worker: Worker) -> dict[str, str]:
    """Return the settings a job on `worker` runs with.

    The coordinator's run settings, paths under its ROOT moved to the
    worker's, and `COMPUTE=single`; the worker keeps its own machine
    settings (`MACHINE_KEYS`, and any not in `localconfig.DEFAULTS`).
    """
    root = cfg["ROOT"]
    out = {}
    for key, _ in localconfig.DEFAULTS:
        if key in MACHINE_KEYS or key not in cfg:
            continue
        value = cfg[key]
        if value == root or value.startswith(root.rstrip("/") + "/"):
            value = worker.root + value[len(root.rstrip("/")) :]
        out[key] = value
    out["COMPUTE"] = "single"
    # A worker's Snakemake runs one job: it never serves the dashboard
    # (flowlib.dashboard.serve), which the coordinator's run does.
    out["WORKFLOW_JOB"] = "1"
    return out


def fits(
    need: Mapping[str, int],
    budget: Mapping[str, int],
    running: Sequence[Mapping[str, int]],
) -> bool:
    """Whether a job needing `need` fits beside `running` in `budget`.

    On a worker that keeps `trainer_cores` (`keep_trainer_cores`), the
    jobs beside the trainer (their `side_cores`, `need`) share its cores
    less the trainer's, each claiming at most all of them, as
    `side_cores=min(threads, side)` does under `single`; a trainer
    claims none of them. Where the trainer's cores leave no side core,
    nothing is kept, as `machine.side_cores` does.
    """
    room = dict(budget)
    side = budget["cores"] - budget.get("trainer_cores", budget["cores"])
    if side >= 1:
        room["side_cores"] = side

    def claim(job: Mapping[str, int], k: str) -> int:
        got = job.get(k, 0)
        return min(got, room[k]) if k == "side_cores" else got

    return all(
        claim(need, k) + sum(claim(r, k) for r in running) <= room[k]
        for k in ("cores", "mem_mb", "gpu", "side_cores")
        if k in room
    )


def keep_trainer_cores(
    budgets: Mapping[str, Mapping[str, int]], train: str | None
) -> dict[str, dict[str, int]]:
    """Return the budgets with `trainer_cores` kept on `train` alone.

    `train` is the worker the `train` group maps to (`groups`); with
    none, or `any`, no worker keeps cores for a trainer.
    """
    return {
        name: {
            k: v for k, v in b.items() if k != "trainer_cores" or name == train
        }
        for name, b in budgets.items()
    }


def place(
    target: str,
    need: Mapping[str, int],
    budgets: Mapping[str, Mapping[str, int]],
    busy: Mapping[str, Sequence[Mapping[str, int]]],
) -> str | None:
    """Return the worker to run on now, or None to wait.

    `target` is the group's worker, or `any` for the first worker in
    order where the job fits.
    """
    names = list(budgets) if target == "any" else [target]
    for name in names:
        if fits(need, budgets.get(name, {}), busy.get(name, [])):
            return name
    return None


def on(worker: Worker, command: str, ssh: Sequence[str] = SSH) -> list[str]:
    """Return the argv running shell `command` on `worker`."""
    if worker.local:
        return ["bash", "-c", command]
    return [*ssh, worker.host, command]


def remote_pid_file(worker: Worker, job: Mapping) -> str:
    """Return where `worker` records the pid of `job`'s Snakemake.

    Keyed by the job's rule and wildcards, so a retry finds the run
    before it.
    """
    key = json.dumps([job["rule"], job.get("wildcards", {})], sort_keys=True)
    name = hashlib.sha256(key.encode()).hexdigest()[:16]
    return str(Path(worker.root) / ".remote-jobs" / f"{name}.pid")


def job_command(
    worker: Worker,
    job: Mapping,
    env: Mapping[str, str],
    snakemake: str,
    argv: Sequence[str],
) -> str:
    """Return the shell command running `job` on `worker`.

    A run of the job still alive there (its ssh dropped) is not joined by
    a second (exit 75); the pid file names this run's Snakemake. Its
    stdin is /dev/null: under `ssh -tt` it would be the session's
    terminal, and a shell the job starts would then be interactive (an
    rc file may start a terminal multiplexer and wait there for ever).
    """
    q = shlex.quote
    pid = q(remote_pid_file(worker, job))
    return (
        f"mkdir -p $(dirname {pid}) && "
        f'if [ -f {pid} ] && kill -0 "$(cat {pid})" 2>/dev/null; then '
        f"echo 'the job is still running on {worker.name}' >&2; exit 75; fi; "
        f"echo $$ > {pid}; "
        f"cd {q(worker.checkout)} && exec env -u LOCAL_CONFIG "
        + " ".join(f"{k}={q(v)}" for k, v in env.items())
        + f" {snakemake} "
        + " ".join(q(a) for a in argv)
        + " </dev/null"
    )


RSYNC_FLAGS = ("--ignore-missing-args",)
"""The rsync options a job's copies use beyond `-a` and `-e`: GNU rsync
3.1 or later. macOS's /usr/bin/rsync (openrsync) rejects them."""


def rsync_problem() -> str | None:
    """Return why this machine's rsync cannot copy a job's files, or None.

    It must take `RSYNC_FLAGS`, checked by running it with them.
    """
    path = shutil.which("rsync")
    if path is None:
        return "no rsync on PATH; a job's copies need GNU rsync >= 3.1"
    got = subprocess.run(
        [path, *RSYNC_FLAGS, "--version"], capture_output=True, text=True
    )
    if got.returncode == 0:
        return None
    said = (got.stderr or got.stdout).strip().splitlines()
    return (
        f"{path} does not take {' '.join(RSYNC_FLAGS)}"
        + (f" ({said[0]})" if said else "")
        + "; a job's copies need GNU rsync >= 3.1 first on PATH"
    )


def copies(worker: Worker, root: str, checkout: str | Path) -> bool:
    """Whether a job on `worker` has its files copied (rsync).

    All but a local worker on this ROOT and checkout.
    """
    return not (
        worker.local
        and Path(worker.root) == Path(root)
        and Path(worker.checkout) == Path(checkout)
    )


def reachable(worker: Worker) -> bool:
    """Whether `worker` answers over ssh within 10 s (`local` always)."""
    if worker.local:
        return True
    got = subprocess.run(on(worker, "true"), capture_output=True)
    return got.returncode == 0


def budget_of(
    worker: Worker, checkout: str | Path, cfg: Mapping[str, str]
) -> dict[str, int]:
    """Return a worker's budget, as its own local config gives it.

    This machine's, from `cfg`, for a local worker in this checkout.
    """
    if worker.local and Path(worker.checkout) == Path(checkout):
        return machine.worker_budget(cfg)
    cmd = f"cd {shlex.quote(worker.checkout)} && "
    cmd += "python3 workflow/flowlib/machine.py budget"
    got = subprocess.run(
        on(worker, cmd), capture_output=True, text=True, check=True
    )
    return json.loads(got.stdout)


def state_dir(checkout: str | Path | None = None) -> Path:
    """Return the folder of the placed jobs' records (`REMOTE_STATE`)."""
    if os.environ.get("REMOTE_STATE"):
        return Path(os.environ["REMOTE_STATE"])
    return Path(checkout or localconfig.ROOT) / "output" / "compute"


def trainer_gpus(
    cfg: Mapping[str, str], checkout: str | Path = localconfig.ROOT
) -> int:
    """Return the GPUs the trainers share: as many runs train at once.

    Under `ssh`, the pool's (`budgets.json` in `state_dir`): the `train`
    group's worker's if `WORKER_GROUPS` places it, else every worker's.
    Otherwise, or before the pool is known, this machine's
    (`machine.gpu_slots`).
    """
    known = state_dir(checkout) / "budgets.json"
    if mode(cfg, checkout) == "ssh" and known.is_file():
        budgets = json.loads(known.read_text())
        train = groups(cfg, list(budgets)).get("train")
        if train in budgets:
            return max(1, int(budgets[train]["gpu"]))
        return max(1, sum(int(b["gpu"]) for b in budgets.values()))
    return machine.gpu_slots(cfg)


def parallel_runs(
    cfg: Mapping[str, str], checkout: str | Path = localconfig.ROOT
) -> int:
    """Return how many runs train at once, a GPU each.

    Unset, the trainers' GPUs: on Slurm the share's less those kept for
    scoring (`slurm_gpus`), one by default; elsewhere `trainer_gpus`.
    `PARALLEL_RUNS` sets it (1: the runs train one after another): on
    Slurm that many trainer jobs at once, each queued for a GPU of its
    own beside the scoring's, which Slurm starts as GPUs free; elsewhere
    at most the trainer GPUs. Raises `ValueError` for a `PARALLEL_RUNS`
    that is not a count of at least one.
    """
    slurm = (cfg.get("COMPUTE") or "single") == "slurm"
    if slurm:
        gpus, kept = slurm_gpus(cfg)
        free = gpus - kept
    else:
        free = trainer_gpus(cfg, checkout)
    given = cfg.get("PARALLEL_RUNS") or ""
    if not given:
        return free
    if not given.isdigit() or int(given) < 1:
        raise ValueError(f"PARALLEL_RUNS={given}: a count of at least 1")
    return int(given) if slurm else min(int(given), free)


def args(
    cfg: Mapping[str, str],
    path: str | None = None,
    budgets: Mapping[str, Mapping[str, int]] | None = None,
    checkout: str | Path = localconfig.ROOT,
) -> list[str]:
    """Return the Snakemake options of the profile, its pool and monitor.

    The monitor's options (`flowlib.monitor`) come last.
    """
    return [*_profile_args(cfg, path, budgets, checkout), *monitor.args(cfg)]


WAIT_RESOURCES: dict[str, int] = {"_nodes": 0}
"""A wait's resources (`await_segment`, `await_batch`): a local rule that
holds a worker of the local pool until what it waits for lands. Every
Snakemake job takes one of `--jobs`' places unless it sets `_nodes` to 0,
so a wait takes none, and the jobs the run submits keep them all."""

LOCAL_JOBS = 128
"""The controller's `--cores` on Slurm and the ssh pool: its local rules
run at once in a pool of this many workers and 5 more. A checkpoint's wait
(`await_segment`, no threads) holds a worker until the trainer saves the
checkpoint, so every wait of every run fits at once with the other local
rules. Snakemake's pool has 5 workers without `--cores`, and on Slurm
it does not read `local-cores`. A Slurm job is passed it in place of
`all`, above any job's threads or group; an ssh worker's job takes its
threads instead (`read_jobscript`). One machine's run keeps its own
`--cores`, where only one batch waits at a time (`awaiting`)."""


JOB_PREFIX = "bdbv"
"""The prefix of every Slurm job of the workflow, its controllers' too."""


def root_key(root: Path | str) -> str:
    """Return the 8 hex digits that name `root` in its Slurm jobs' names."""
    where = str(Path(root).expanduser())
    return hashlib.sha256(where.encode()).hexdigest()[:8]


def slurm_args(cfg: Mapping[str, str]) -> list[str]:
    """Return a Slurm run's default resources and the site's partitions.

    The run takes its share of the cluster (`share`): its jobs hold at
    most that many cores (each claims its threads of `cluster_cores`) at
    once, at normal priority unless `SLURM_NICE` sets a `--nice`, and at
    most `SLURM_JOBS` jobs in flight if set (else the profile's). The
    trainers take at most `train_gpus` GPUs, one a run that trains at
    once (`parallel_runs`). The run's GPU jobs in flight are its
    share's GPUs where the scoring runs on the CPU, or `gpu_jobs` where
    the scoring queues for GPUs of its own (`slurm_scoring`). With one
    GPU job a checkpoint (`grouped_gpu`), `GPU_TURN` is a local resource
    of 1, so each group job runs its shards one after another. The
    simulation batches hold at most `slurm_sim_cores` `sim_slots` at
    once, one a core, outside the share's cores. `--cores` sizes the
    controller's pool of local rules (`LOCAL_JOBS`). Its jobs' names start
    `bdbv-<root_key>`, so a stop or a restart finds its own `ROOT`'s.
    """
    account = cfg.get("SLURM_ACCOUNT")
    partitions = cfg.get("SLURM_PARTITIONS")
    nice = cfg.get("SLURM_NICE")
    jobs = cfg.get("SLURM_JOBS")
    cores = share(cfg)[0]
    kept = slurm_gpus(cfg)[1]
    grouped = grouped_gpu(cfg)
    trainers = parallel_runs(cfg)
    # With the scoring on the CPU, or grouped with a GPU kept for it, the
    # trainers' GPUs and the kept ones: each trainer on one, the scoring
    # jobs in turn on the kept one. Else as many GPU jobs as `gpu_jobs`
    # queue for any GPU.
    on_share = slurm_scoring(cfg) == "cpu" or (grouped and kept >= 1)
    in_flight = (
        trainers + kept if on_share else max(gpu_jobs(cfg), trainers + kept)
    )
    root = cfg.get("ROOT")
    named = f"{JOB_PREFIX}-{root_key(root)}" if root else ""
    return [
        *(["--slurm-jobname-prefix", named] if named else []),
        *(["--jobs", str(int(jobs))] if jobs else []),
        "--cores",
        str(LOCAL_JOBS),
        "--default-resources",
        *SLURM_DEFAULTS,
        *([f"slurm_account={account}"] if account else []),
        "cluster_cores=threads",
        *([f"slurm_extra='--nice={nice}'"] if nice else []),
        "--resources",
        f"cluster_cores={cores}",
        f"gpu={in_flight}",
        f"train_gpus={trainers}",
        f"sim_slots={slurm_sim_cores(cfg)}",
        "awaiting=1",
        *([f"{GPU_TURN}=1"] if grouped else []),
        *(["--set-resource-scopes", f"{GPU_TURN}=local"] if grouped else []),
        *(["--slurm-partition-config", partitions] if partitions else []),
    ]


SLURM_TRAINERS = ("run", "segment")
"""How a Slurm run trains (`SLURM_TRAINER`): one job a run, the first
and default, or one job a segment."""

SLURM_SCORINGS = ("gpu", "gpu-shards", "cpu")
"""Where a Slurm run scores its checkpoints (`SLURM_SCORING`): one GPU
job a checkpoint, its shards in turn, the first and default; each shard
a GPU job of its own; or the CPU nodes."""


def _slurm_choice(
    cfg: Mapping[str, str], key: str, choices: Sequence[str]
) -> str | None:
    """Return `key`'s choice under `COMPUTE=slurm` (the first if unset).

    None under any other `COMPUTE`. Raises `ValueError` for a value not
    in `choices`.
    """
    if (cfg.get("COMPUTE") or "single") != "slurm":
        return None
    got = cfg.get(key) or choices[0]
    if got not in choices:
        raise ValueError(f"{key}={got}: one of {', '.join(choices)}")
    return got


def slurm_trainer(cfg: Mapping[str, str]) -> str | None:
    """Return how a Slurm run trains (`SLURM_TRAINER`), None off Slurm.

    `run`: one job a run holds its GPU for every segment, and each
    checkpoint is scored as it lands; `segment`: one job a segment.
    """
    return _slurm_choice(cfg, "SLURM_TRAINER", SLURM_TRAINERS)


def slurm_scoring(cfg: Mapping[str, str]) -> str | None:
    """Return where a Slurm run scores (`SLURM_SCORING`), None off Slurm.

    `gpu`: one GPU job a checkpoint, and one for each reference, which
    runs its scoring shards in turn (`score_group`); `gpu-shards`: each
    scoring shard a GPU job of its own; `cpu`: the CPU nodes while a run
    trains (`scoring_forecast`), 4 shards a job.
    """
    return _slurm_choice(cfg, "SLURM_SCORING", SLURM_SCORINGS)


def scores_on_gpu(cfg: Mapping[str, str]) -> bool:
    """Whether a Slurm run's scoring shards take a GPU each.

    `SLURM_SCORING` `gpu` or `gpu-shards`.
    """
    return slurm_scoring(cfg) in ("gpu", "gpu-shards")


def grouped_gpu(cfg: Mapping[str, str]) -> bool:
    """Whether a Slurm run scores one GPU job a checkpoint (`gpu`)."""
    return slurm_scoring(cfg) == "gpu"


GPU_TURN = "gpu_turn"
"""The resource of a grouped scoring shard's turn on its group's GPU: 1
each, and 1 in all with scope local, so Snakemake puts each shard of a
group job in a layer of its own. The job then asks for one GPU, the
largest shard's memory and CPUs, and the sum of the shards' runtimes;
the jobs in flight are not capped by it."""

GPU_SCORE_GROUPS = {
    "checkpoint": "gpu-{run}-n{n}",
    "zero_shot": "gpu-zero-shot-{size}",
    "validation_base": "gpu-validation-base-{run}",
    "germany": "gpu-germany-{label}",
    "check": "gpu-check-{fmodel}-{key}",
}
"""Each GPU scoring job's group, by what it scores: a run's checkpoint
(its validation loss, 7-day check and validation forecasts, synthetic
validation, German and Ebola units); every zero-shot unit at one Chronos-3
size (a run's zero-shot validation loss, the synthetic references, the
German reference and the zero-shot BDBV check and Ebola forecasts), so a
size waits once for a GPU and loads its model once; a run's zero-shot
validation forecasts alone, as only the dashboard reads them, so their
failure fails no score; a released checkpoint's German unit; and a
fine-tuned BDBV check model. The profile's `group-components` merges each
one's units."""


ZERO_SHOT_UNITS = 16
"""The most units a size's zero-shot GPU job runs in turn, its runtime
limits' share of the GPU limit (`shard_runtime`): two a run at that size,
the synthetic references, the German reference and the zero-shot check
and Ebola models."""


GPU_UNIT_WORKERS = 8
"""The worker processes, a core each, of a German unit on a GPU of its
own (`whole_units`): each prepares its dates on the CPU and asks one
model server, which holds the model on the card once, for its passes, so
the card is fed while the others prepare
(`nowcastgermany.checkpoint.score_workers`,
`nowcastfoundation.backends.served`)."""


GPU_SYNTHETIC_WORKERS = 4
"""The worker processes of a synthetic validation shard on a GPU of its
own (`whole_units`), each a share of its outbreaks
(paper/scripts/run_synthetic.py `--workers`): its forecast passes are
small, so one process keeps the card about 10% busy while it prepares
the next. They ask one model server, which holds the model on the card,
for their passes (`nowcastfoundation.backends.served`). A mini
checkpoint's process, holding the model, peaked at 6.9 GB of the card
and 7.9 GB of memory; the workers hold no model, so the four and their
server are expected within four such processes' memory."""


def whole_units(cfg: Mapping[str, str], gpu: bool) -> bool:
    """Whether a scoring unit on a GPU (`gpu`) runs whole, in one process.

    Where its GPU is a job's own or the machine's (`SLURM_SCORING=gpu`,
    or one machine): sharding would only load the model and its data
    again for each shard, one after another. Its dates resume from its
    per-date cache. With `gpu-shards` and on CPUs the shards spread a
    unit over jobs.
    """
    return gpu and (grouped_gpu(cfg) or mode(cfg) == "single")


CPU_PARTS = {
    "score_germany_shard": (
        "germany_nowcasts_shard",
        "score_germany_cpu_shard",
    ),
    "score_run_germany_shard": ("germany_nowcasts_shard",),
    "validation_synthetic_reference_shard": (
        "validation_synthetic_nowcasts_shard",
    ),
}
"""The CPU jobs a GPU scoring unit reads, by its rule: the parts of its
work that need no GPU, done first on CPUs (on Slurm the CPU partition),
so its job only loads them. The baselinenowcast models' nowcasts of the
German dates and of the synthetic references' tasks, and a German
reference's randomwalknowcast (`nowcastgermany.checkpoint.cpu_models`).
A group job starts once every input from outside it is there, so a GPU
job never waits on them."""

SCORE_SHARD_RULES = frozenset(
    {
        "evaluate_base_shard",
        "evaluate_checkpoint_shard",
        "seven_day_check",
        "validation_forecasts",
        "validation_forecasts_base",
        "validation_synthetic_shard",
        "validation_synthetic_base_shard",
        "validation_synthetic_reference_shard",
        "score_germany_shard",
        "score_run_germany_shard",
        "ebola_run_forecast_shard",
        "ft_check_forecast_shard",
    }
)
"""The scoring units that forecast: each in a `GPU_SCORE_GROUPS` group
with `SLURM_SCORING=gpu`."""

GROUP_COMPONENTS = 64
"""The shards merged into one job of a GPU scoring group, more than any
group has, so all its shards are one job."""


def score_group(
    cfg: Mapping[str, str],
    key: str,
    cpu: bool = False,
    size: Callable[[Any], str] | None = None,
) -> str | Callable[[Any], str | None] | None:
    """Return a scoring shard rule's `group:`, or None for none.

    With `SLURM_SCORING=gpu`, the `GPU_SCORE_GROUPS` template of `key`,
    filled with `size` of a job's wildcards for `zero_shot`, where `size`
    may give None for a job with no GPU (no group); with `cpu`, `score`
    (the profile's 4 a job) for a rule grouped there (`cpu`); else none,
    one job a shard.
    """
    if grouped_gpu(cfg):
        if size is not None:
            template = GPU_SCORE_GROUPS[key]

            def group(wc: Any) -> str | None:
                got = size(wc)
                return template.format(size=got) if got else None

            return group
        return GPU_SCORE_GROUPS[key]
    if cpu and slurm_scoring(cfg) == "cpu":
        return "score"
    return None


TURN_LOCK = "${{TMPDIR:-/tmp}}/bdbv-gpu-turn.lock"
"""The lock a group job's shards take their turn by: in the job's own
TMPDIR, which the profile's precommand makes and removes and which every
shard of the job shares. Braces doubled for a rule's `shell:`."""


def turn_shell(cfg: Mapping[str, str], command: str, root: str) -> str:
    """Return a scoring shard's `shell:` command, in turn where grouped.

    With one GPU job a checkpoint (`grouped_gpu`), the group's Snakemake
    would start every shard its cores allow at once; the lock (`flock`)
    runs them one at a time on the job's GPU. A failed group job loses
    every shard's outputs, so each finished shard is kept under `root`
    and a retry of the job puts it back rather than running it again
    (`claims.kept`). Else `command` unchanged.
    """
    if not grouped_gpu(cfg):
        return command
    return f'( flock 9; {claims.kept(root, command)} ) 9>"{TURN_LOCK}"'


SHARD_RUNTIME = 240
"""A scoring shard's runtime limit (minutes) as a job of its own, a few
times what one was seen to take."""

GPU_RUNTIME = 4320
"""A GPU job's limit (minutes) where the partitions file sets none: the
LSHTM GPU partitions' 3 days."""

GROUP_LEAD = 60
"""Minutes a GPU scoring group's summed limit keeps below the GPU limit."""


def gpu_runtime(cfg: Mapping[str, str]) -> int:
    """Return the GPU partitions' tightest runtime limit (minutes).

    From `SLURM_PARTITIONS`, else `GPU_RUNTIME`.
    """
    limits = [
        int(limits["max_runtime"])
        for limits in read_partitions(cfg.get("SLURM_PARTITIONS")).values()
        if int(limits.get("max_gpu") or 0) >= 1 and limits.get("max_runtime")
    ]
    return min(limits) if limits else GPU_RUNTIME


def shard_runtime(cfg: Mapping[str, str], shards: int) -> int:
    """Return a scoring shard's runtime limit (minutes).

    `SHARD_RUNTIME`, or where a group job runs up to `shards` in turn
    (`grouped_gpu`), whose limit is their sum, less: their sum ends
    `GROUP_LEAD` before the GPU partitions' limit (`gpu_runtime`).
    Raises `ValueError` if that leaves a shard under 10 minutes.
    """
    if not grouped_gpu(cfg):
        return SHARD_RUNTIME
    got = min(SHARD_RUNTIME, (gpu_runtime(cfg) - GROUP_LEAD) // shards)
    if got < 10:
        raise ValueError(
            f"{shards} shards a GPU scoring job leave each {got} minutes"
            " of the GPU limit: fewer shards, or SLURM_SCORING=gpu-shards"
        )
    return got


CHUNK_SEEDS = 10
"""Consecutive simulation batches a Slurm job runs (rule simulate_chunk):
seeds sharing all but their last digit, so one rule's outputs name them."""

CHUNK_CORES = 5
"""A chunk job's cores, its batches run that many at once: a divisor of
`CHUNK_SEEDS`, so its rounds are even and no core idles, and its setup is
paid once for about 5 minutes of work. Its memory is that many batches'
measured peak (`memory.cluster_mb`)."""


def part_cores(missing: int) -> int:
    """Return a partly done chunk's job's cores, for its `missing` batches.

    One a batch, at most `CHUNK_CORES` (rules `simulate_part_<stem>`).
    """
    return max(1, min(CHUNK_CORES, missing))


SIM_CORES = 40
"""The cores a Slurm run's simulations hold at once by default: 8 chunk
jobs, about 25 minutes for 400 batches."""


def slurm_sim_cores(cfg: Mapping[str, str]) -> int:
    """Return the cores a Slurm run's simulations hold at once.

    `SLURM_SIM_CORES`, else `SIM_CORES`: a whole multiple of
    `CHUNK_CORES`, the run's `sim_slots`. Raises `ValueError` otherwise.
    """
    got = cfg.get("SLURM_SIM_CORES") or str(SIM_CORES)
    if not got.isdigit() or int(got) < 1 or int(got) % CHUNK_CORES:
        raise ValueError(
            f"SLURM_SIM_CORES={got}: a whole multiple of {CHUNK_CORES}"
        )
    return int(got)


def sim_jobs(cfg: Mapping[str, str]) -> int:
    """Return the chunk jobs a Slurm run's simulations hold at once."""
    return slurm_sim_cores(cfg) // CHUNK_CORES


def trains_by_run(cfg: Mapping[str, str]) -> bool:
    """Whether a run trains as one job (`slurm_trainer` `run`)."""
    return slurm_trainer(cfg) == "run"


def gpu_jobs(cfg: Mapping[str, str]) -> int:
    """Return the GPU jobs a Slurm run holds queued or running at once.

    Where each scoring shard is a GPU job: half the run's jobs in flight
    (`SLURM_JOBS`, else the profile's), so the CPU jobs keep the other
    half; at least the share's GPUs (`share`).
    """
    from flowlib import doctor

    jobs = int(cfg.get("SLURM_JOBS") or doctor.profile_jobs())
    return max(share(cfg)[1], jobs // 2)


NODE_CORES = 64
"""A CPU node's cores when the partitions file does not say."""


def slurm_gpus(cfg: Mapping[str, str]) -> tuple[int, int]:
    """Return a Slurm run's GPUs, and those of them kept for scoring.

    Its GPUs are its share's (`share`). Its trainers and its scoring take
    them whole, by the same `gpu` gres; two Slurm jobs never share a GPU.
    `SLURM_SCORE_GPUS` of them are kept for the scoring and the trainers
    take the rest (`train_gpus`); unset, one where the share has two or
    more (`HPC_SHARE` large), else none. With the scoring on the CPU
    (`slurm_scoring`), the kept GPUs are where it runs on CUDA while a run
    trains, and with none it runs on the CPU (`scoring_forecast`). With
    one GPU job a checkpoint (`grouped_gpu`), the run's GPU jobs in
    flight are its GPUs, so the scoring and reference jobs run one at a
    time on the kept GPU beside the trainer; with each shard a GPU job
    of its own, they only cap the trainers.
    """
    gpus = share(cfg)[1]
    given = cfg.get("SLURM_SCORE_GPUS")
    kept = int(given) if given else int(gpus >= 2)
    if not 0 <= kept < max(gpus, 1):
        raise ValueError(
            f"SLURM_SCORE_GPUS={kept}: at least 0 and below the run's"
            f" {gpus} GPUs, so a trainer keeps one"
        )
    return gpus, kept


def read_partitions(partitions: str | Path | None) -> dict[str, dict[str, str]]:
    """Return a partitions file's partitions and their limits, in order.

    Read line by line (standard library only), as the shipped example
    lays it out; a file missing or unread gives none.
    """
    try:
        text = Path(partitions).read_text() if partitions else ""
    except OSError:
        text = ""
    parts: dict[str, dict[str, str]] = {}
    name = ""
    for line in text.splitlines():
        stripped = line.split("#")[0].rstrip()
        indent = len(stripped) - len(stripped.lstrip())
        key, _, value = stripped.strip().partition(":")
        if indent == 2 and not value.strip():
            name = key
            parts[name] = {}
        elif indent > 2 and name:
            parts[name][key] = value.strip()
    return parts


def node_cores(partitions: str | Path | None) -> int:
    """Return a CPU node's cores.

    The partitions file's first partition without GPUs' `max_threads`,
    else `NODE_CORES`.
    """
    for limits in read_partitions(partitions).values():
        if int(limits.get("max_gpu") or 0) == 0 and limits.get("max_threads"):
            return int(limits["max_threads"])
    return NODE_CORES


def node_mem_mb(partitions: str | Path | None) -> int | None:
    """Return the largest `max_mem_mb` of the partitions file, or None.

    No job may ask for more on any partition, so no retry asks past it
    (`memory.NODE_MB`).
    """
    sizes = [
        int(limits["max_mem_mb"])
        for limits in read_partitions(partitions).values()
        if limits.get("max_mem_mb")
    ]
    return max(sizes) if sizes else None


def gpu_partitions(cfg: Mapping[str, str]) -> str:
    """Return the partitions a Slurm GPU job is submitted to, or "".

    Every partition of `SLURM_PARTITIONS` with GPUs, comma-separated, so
    the job starts on whichever frees a GPU first; "" off Slurm, or with
    fewer than two, where the plugin picks the partition itself.
    """
    if (cfg.get("COMPUTE") or "single") != "slurm":
        return ""
    names = [
        name
        for name, limits in read_partitions(cfg.get("SLURM_PARTITIONS")).items()
        if int(limits.get("max_gpu") or 0) >= 1
    ]
    return ",".join(names) if len(names) > 1 else ""


SHARES = {"normal": (1, 1), "large": (2, 2)}
"""Each `HPC_SHARE`: CPU nodes' worth of cores, and GPUs, held at once."""

SHARE = "large"
"""The `HPC_SHARE` unless set: two GPUs, the trainer on one and the
scoring on the other (`slurm_gpus`)."""


def share(cfg: Mapping[str, str]) -> tuple[int, int]:
    """Return the cores and GPUs a Slurm run's jobs hold at once.

    `HPC_SHARE` large (the default, `SHARE`): two CPU nodes' cores
    (`node_cores`) and two GPUs, one kept for scoring (`slurm_gpus`);
    normal: one node's cores and one GPU, which the trainer takes, so
    scoring queues for any free GPU. `MAX_CORES` and `MAX_GPUS` set them
    outright.
    """
    name = cfg.get("HPC_SHARE") or SHARE
    if name not in SHARES:
        raise ValueError(f"HPC_SHARE={name}: one of {', '.join(SHARES)}")
    nodes, gpus = SHARES[name]
    cores = nodes * node_cores(cfg.get("SLURM_PARTITIONS"))
    return (
        int(cfg.get("MAX_CORES") or cores),
        int(cfg.get("MAX_GPUS") or gpus),
    )


def _profile_args(
    cfg: Mapping[str, str],
    path: str | None,
    budgets: Mapping[str, Mapping[str, int]] | None,
    checkout: str | Path,
) -> list[str]:
    """Return the Snakemake options of the profile and its pool.

    For `ssh` without `budgets`, each worker's is read from it and kept
    in `state_dir()/budgets.json` for the submit script. `slurm` is its
    profile with the site's settings (`slurm_args`). Another `COMPUTE` is
    its profile alone. `SNAKEMAKE_PROFILE` replaces the profile: for
    `slurm` the site's settings still come with it (its account,
    partitions file and the run's share, which a copied profile would
    otherwise lose, sending GPU jobs to a CPU partition); for another
    `COMPUTE` it is alone.
    """
    if cfg.get("SNAKEMAKE_PROFILE"):
        site = slurm_args(cfg) if cfg.get("COMPUTE") == "slurm" else []
        return ["--workflow-profile", cfg["SNAKEMAKE_PROFILE"], *site]
    got = mode(cfg, checkout)
    if got == "slurm":
        return [
            "--workflow-profile",
            "workflow/profiles/slurm",
            *slurm_args(cfg),
        ]
    if got not in MODES:
        return ["--workflow-profile", f"workflow/profiles/{got}"]
    if got == "single":
        return [
            "--workflow-profile",
            "workflow/profiles/default",
            *machine.args(cfg, path=path),
        ]
    found = workers(cfg, checkout)
    if budgets is None:
        budgets = {}
        for name, worker in found.items():
            try:
                budgets[name] = budget_of(worker, checkout, cfg)
            except (subprocess.CalledProcessError, OSError, ValueError):
                # Its jobs fail at submit until it answers again.
                print(
                    f"worker {name} ({worker.host}) did not answer:"
                    " left out of the pool",
                    file=sys.stderr,
                )
        train = groups(cfg, list(found)).get("train")
        budgets = keep_trainer_cores(budgets, train)
        state = state_dir(checkout)
        state.mkdir(parents=True, exist_ok=True)
        (state / "budgets.json").write_text(json.dumps(budgets) + "\n")
    keys = ("cores", "mem_mb", "gpu")
    total = {k: sum(b[k] for b in budgets.values()) for k in keys}
    # A trainer's memory kept for each pooled GPU (`machine.side_mem`).
    side = machine.side_mem(cfg, total["mem_mb"], total["gpu"])
    slots = machine.sim_slots(cfg)
    # A batch's memory kept for each simulation slot (`machine.other_mem`).
    other = machine.other_mem(side, slots)
    sets = [
        f"{rule}:gpu_{worker}=1"
        for group, worker in groups(cfg, list(found)).items()
        if worker in budgets
        for rule, of in RULE_GROUPS.items()
        if of == group and rule in GPU_RULES
    ]
    return [
        "--workflow-profile",
        "workflow/profiles/ssh",
        "--jobs",
        str(max(1, total["cores"])),
        "--cores",
        str(LOCAL_JOBS),
        *(["--set-resources", *sets] if sets else []),
        "--resources",
        f"mem_mb={total['mem_mb']}",
        *([f"{machine.SIDE_MEM}={side}"] if side else []),
        *([f"{machine.OTHER_MEM}={other}"] if other else []),
        f"gpu={total['gpu']}",
        *(f"gpu_{n}={b['gpu']}" for n, b in budgets.items()),
        *machine.slot_resources(cfg),
        "awaiting=1",
    ]


# Options of a jobscript's Snakemake that name the coordinator's paths:
# the worker's own Snakemake finds its own.
_DROP = {
    "--snakefile",
    "--wait-for-files",
    "--scheduler-solver-path",
    "--runtime-source-cache-path",
    "--local-storage-prefix",
}


def read_jobscript(text: str) -> tuple[dict, list[str]]:
    """Return a jobscript's job and the Snakemake arguments to run it.

    The arguments are the jobscript's, less those naming the
    coordinator's paths, with `--cores` the job's threads.
    """
    job = None
    command = None
    for line in text.splitlines():
        if line.startswith("# properties = "):
            job = json.loads(line.removeprefix("# properties = "))
        elif "-m snakemake " in line:
            command = line.split("-m snakemake ", 1)[1].split(" && ")[0]
    if job is None or command is None:
        raise ValueError("not a Snakemake jobscript")
    argv: list[str] = []
    drop = False
    for token in shlex.split(command):
        if token.startswith("--"):
            drop = token in _DROP
            if not drop:
                argv.append(token)
        elif not drop:
            argv.append(token)
    if "--cores" in argv:
        argv[argv.index("--cores") + 1] = str(job.get("threads", 1))
    return job, argv


def need(job: Mapping) -> dict[str, int]:
    """Return a job's cores, memory (MB), GPUs and `side_cores`.

    `side_cores`, the cores it takes beside the trainer (`fits`), is its
    threads, or 0 for a trainer (`GPU_RULES`).
    """
    res = job.get("resources", {})
    cores = int(job.get("threads", 1))
    return {
        "cores": cores,
        "mem_mb": int(res.get("mem_mb", 0)),
        "gpu": int(res.get("gpu", 0)),
        "side_cores": 0 if job.get("rule") in GPU_RULES else cores,
    }


def words(options: Sequence[str]) -> str:
    """Return options as one line the shell splits back into them.

    The workflow Taskfile substitutes this line unquoted
    (`$(python3 workflow/flowlib/compute.py)`), so the shell splits it on
    spaces and keeps quotes as literal text: options go out bare, and one
    the shell would split or expand is refused.
    """
    bad = [
        o for o in options if not o or any(c.isspace() or c in "*?[" for c in o)
    ]
    if bad:
        raise ValueError(f"options the shell would split or expand: {bad}")
    return " ".join(options)


if __name__ == "__main__":
    print(words(args(localconfig.read())))
