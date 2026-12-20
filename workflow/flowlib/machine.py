"""Cores, memory and accelerator of this machine, for the default profile.

Every workflow run uses `workflow/profiles/default`, with the cores and
resources from here: the machine's cores and memory less the headroom
its local config keeps free (`HEADROOM_CORES`, `HEADROOM_GB`; `CORES`
and `MEM_MB` set them outright), and its device, `DEVICE` or else CUDA
when `nvidia-smi` lists a GPU, MPS on Apple silicon, or the CPU.
Nothing about a machine is committed.

    python3 workflow/flowlib/machine.py args     # Snakemake options
    python3 workflow/flowlib/machine.py device   # cuda, mps or cpu
    python3 workflow/flowlib/machine.py budget   # cores, mem_mb, gpu (JSON)
    python3 workflow/flowlib/machine.py hf-home  # the jobs' Hugging Face cache

The `gpu` resource has a slot for each CUDA GPU (`gpu_ids`), at least
one: the trainer's turn on whichever device. Each GPU job runs through
`CLAIM` (flowlib.gpus), which gives it a GPU no other job holds.
"""

from __future__ import annotations

import os
import platform
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import localconfig, memory


def gpus(path: str | None = None) -> int:
    """Return how many CUDA GPUs `nvidia-smi` lists (0 without it)."""
    smi = shutil.which("nvidia-smi", path=path)
    if not smi:
        return 0
    out = subprocess.run([smi, "-L"], capture_output=True, text=True)
    if out.returncode:
        return 0
    return sum(line.startswith("GPU ") for line in out.stdout.splitlines())


def device(
    cfg: Mapping[str, str],
    path: str | None = None,
    system: str | None = None,
    arch: str | None = None,
) -> str:
    """Return the device to run on: `DEVICE` unless auto, else detected."""
    set_ = cfg.get("DEVICE", "")
    if set_ and set_ != "auto":
        return set_
    if gpus(path):
        return "cuda"
    system = system or platform.system()
    arch = arch or platform.machine()
    if system == "Darwin" and arch == "arm64":
        return "mps"
    return "cpu"


_device = device

TRAINER_SPEED = ("TRAIN_EMPTY_CACHE_EVERY", "TRAIN_PROFILE_STEPS")
"""This machine's trainer speed settings (nowcastfoundation.finetune.
speed): speed only, so neither is in a checkpoint's settings."""


def trainer_speed_env(cfg: Mapping[str, str]) -> str:
    """Return the trainer's speed settings `cfg` sets, as its environment.

    Each `TRAINER_SPEED` setting `cfg` gives, `KEY=value ` in turn; ""
    with none, so the trainer's command is as without them.
    """
    return "".join(f"{k}={cfg[k]} " for k in TRAINER_SPEED if cfg.get(k))


LAUNCH = "python3 workflow/flowlib/launch.py"
"""The command a job runs through on a shared machine: it pins the job to
its cores and waits for its memory (flowlib.launch), then runs
`KEY=VALUE ... COMMAND` as `env` does."""


def launch_prefix(
    cfg: Mapping[str, str],
    threads: int | None = None,
    trainer: bool = False,
    mem_mb: int = 0,
) -> str:
    """Return the launcher before a job's command, or "" where not used.

    Only where Snakemake runs jobs on a shared machine itself (`COMPUTE`
    single, or ssh, whose workers do); a cluster's or cloud's scheduler
    gives each job its cores and memory.
    """
    if (cfg.get("COMPUTE") or "single") not in ("single", "ssh"):
        return ""
    who = "--trainer" if trainer else f"--threads {threads}"
    return f"{LAUNCH} {who} --mem {mem_mb} "


CLAIM = "python3 workflow/flowlib/gpus.py"
"""The command a GPU job runs through: it claims a free GPU
(flowlib.gpus), then runs `KEY=VALUE ... COMMAND` as `env` does."""

SHARE_FLAG = "--share"
"""`CLAIM`'s option for a job sharing a trainer's card: it takes one of
the card's `GPU_SCORERS` share slots, not the card (flowlib.gpushare)."""


def gpu_ids(
    cfg: Mapping[str, str],
    path: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Return the CUDA GPUs the workflow's jobs share out.

    `GPUS` (comma-separated ids) if set, else those
    `CUDA_VISIBLE_DEVICES` names, else every one `nvidia-smi` lists.
    """
    env = os.environ if environ is None else environ
    for given in (cfg.get("GPUS", ""), env.get("CUDA_VISIBLE_DEVICES", "")):
        got = [g.strip() for g in given.split(",") if g.strip()]
        if got:
            return got
    return [str(i) for i in range(gpus(path))]


def gpu_card_mb(cfg: Mapping[str, str], path: str | None = None) -> int | None:
    """Return the memory (MB) of one of the workflow's CUDA GPUs, or None.

    `GPU_CARD_MB` if set, else the smallest of `gpu_ids` as `nvidia-smi`
    lists it; None without CUDA.
    """
    if cfg.get("GPU_CARD_MB"):
        return int(cfg["GPU_CARD_MB"])
    ids = gpu_ids(cfg, path)
    smi = shutil.which("nvidia-smi", path=path)
    if not ids or not smi:
        return None
    out = subprocess.run(
        [
            smi,
            "--query-gpu=index,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    )
    if out.returncode:
        return None
    sizes = {}
    for line in out.stdout.splitlines():
        index, _, mb = line.partition(",")
        if mb.strip().isdigit():
            sizes[index.strip()] = int(mb.strip())
    got = [sizes[i] for i in ids if i in sizes]
    return min(got) if got else None


GPU_MEM = "gpu_mem_mb"
"""The resource of the CUDA GPUs' memory (MB) that a trainer and the
scoring jobs sharing its card claim from (flowlib.gpushare)."""

GPU_SCORERS = "gpu_scorers"
"""The resource capping the scoring jobs sharing a trainer's card."""


def share_resources(
    cfg: Mapping[str, str], path: str | None = None
) -> list[str]:
    """Return `gpu_mem_mb` and `gpu_scorers` for this machine's GPUs.

    Every card's memory (`gpu_card_mb`) and `GPU_SCORERS` scoring jobs
    a card (1 by default); none without CUDA or with `GPU_SHARE=off`.
    """
    if str(cfg.get("GPU_SHARE") or "on").lower() in ("off", "0", "false"):
        return []
    card = gpu_card_mb(cfg, path)
    n = len(gpu_ids(cfg, path))
    if not card or not n:
        return []
    scorers = int(cfg.get("GPU_SCORERS") or 1)
    return [f"{GPU_MEM}={card * n}", f"{GPU_SCORERS}={scorers * n}"]


def gpu_slots(cfg: Mapping[str, str], path: str | None = None) -> int:
    """Return the `gpu` resource: one slot per GPU, at least one."""
    return max(1, len(gpu_ids(cfg, path)))


THREAD_VARS = (
    "TORCH_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
"""The thread counts torch and BLAS read, all set to a job's threads."""
EIGEN = "--xla_cpu_multi_thread_eigen=false"
"""XLA's flag for a single-threaded Eigen pool on the CPU."""


def torch_env(
    cfg: Mapping[str, str],
    threads: int,
    device: str | None = None,
    path: str | None = None,
) -> dict[str, str]:
    """Return the environment of a job running torch here.

    The job runs on `device`, by default this machine's (`device`), with
    `threads` CPU threads, its rule's, for torch and BLAS. JAX reads
    none of those settings: `XLA_FLAGS` makes XLA's Eigen pool
    single-threaded, kept beside any flags already set (as
    `nowcastutils.devices` keeps them). `CHRONOS_BATCH` in the local
    config, if set, is the series in one Chronos-3 forward pass,
    `SCORE_DATES` the German dates a scoring unit forecasts together,
    `PRECISION` the precision Chronos-3 forecasts in, `auto` by default,
    and `HF_HOME` where Chronos-3 is cached (`hf_home`, as the training and
    evaluation rules pass it), so a job run offline finds it.
    """
    env = {"DEVICE": device or _device(cfg, path)}
    env |= dict.fromkeys(THREAD_VARS, str(threads))
    flags = os.environ.get("XLA_FLAGS", "").split()
    if EIGEN not in flags:
        flags.append(EIGEN)
    env["XLA_FLAGS"] = " ".join(flags)
    for key in ("CHRONOS_BATCH", "SCORE_DATES"):
        if cfg.get(key):
            env[key] = str(cfg[key])
    env["PRECISION"] = str(cfg.get("PRECISION") or "auto")
    env["HF_HOME"] = hf_home(cfg)
    return env


HF_DEFAULT = "output/finetune/hf"
"""Where Chronos-3 is cached unless `HF_HOME` in the local config says,
relative to the checkout."""


def hf_home(cfg: Mapping[str, str]) -> str:
    """Return the Hugging Face cache every job running Chronos-3 reads.

    `HF_HOME` in the local config, else `HF_DEFAULT`. The trainer, the
    evaluation and the scoring all read it here, so a job run offline
    (`HF_HUB_OFFLINE=1`) finds the model the others found.
    """
    return str(cfg.get("HF_HOME") or HF_DEFAULT)


def shell_env(env: Mapping[str, str]) -> str:
    """Return `env` as shell assignments to put before a command."""
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())


def machine_mb() -> int:
    """Return this machine's memory in MB."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    try:
        pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return pages // 2**20
    except (ValueError, OSError):
        out = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=True,
        )
        return int(out.stdout) // 2**20


def budget(
    cfg: Mapping[str, str],
    cores: int | None = None,
    total_mb: int | None = None,
) -> dict[str, int]:
    """Return the cores and memory (MB) the workflow may use here."""
    n = budget_cores(cfg, cores)
    if cfg.get("MEM_MB"):
        mem = int(cfg["MEM_MB"])
    else:
        total = machine_mb() if total_mb is None else total_mb
        mem = total - int(cfg.get("HEADROOM_GB") or 0) * 1024
    return {"cores": n, "mem_mb": max(1024, mem)}


def pool_mem_mb(
    cfg: Mapping[str, str],
    given: Mapping[str, Any],
    total_mb: int | None = None,
) -> int | None:
    """Return the memory (MB) a run on this machine holds its jobs to.

    The budget's (`budget`) where the command line gives no `mem_mb`
    (`given`, Snakemake's resources), so a bare `snakemake` call runs no
    jobs together past this machine's memory. None where it gives one, or
    where jobs run elsewhere (`COMPUTE` other than single), each on its
    own node's memory.
    """
    if "mem_mb" in given or (cfg.get("COMPUTE") or "single") != "single":
        return None
    return budget(cfg, total_mb=total_mb)["mem_mb"]


def budget_cores(cfg: Mapping[str, str], cores: int | None = None) -> int:
    """Return the cores the workflow may use here (`budget`)."""
    if cfg.get("CORES"):
        n = int(cfg["CORES"])
    else:
        n = (cores or os.cpu_count() or 1) - int(cfg.get("HEADROOM_CORES") or 0)
    return max(1, n)


_DEFAULTS = dict(localconfig.DEFAULTS)

DEFAULT_MB = 2048
"""The memory (MB) a job takes unless its rule says."""


def trainer_slots(cfg: Mapping[str, str], slots: int) -> int:
    """Return how many trainers keep their share of `slots` GPU slots.

    One a slot, at most `PARALLEL_RUNS`, the runs that train at once
    (`compute.parallel_runs`, read here as this script runs alone).
    """
    slots = max(1, slots)
    given = cfg.get("PARALLEL_RUNS") or ""
    return min(slots, int(given)) if given.isdigit() and int(given) else slots


def side_cores(
    cfg: Mapping[str, str], cores: int, path: str | None = None
) -> int | None:
    """Return the cores the jobs beside the trainers share, or None.

    The budget less a trainer's (`TRAINER_CORES`) for each run that
    trains at once (`trainer_slots` of `gpu_slots`), so a trainer whose
    inputs appear mid-run never waits behind CPU jobs for its cores.
    None, keeping nothing, where nothing trains (`TRAINER_CORES=0`) or
    no core would be left.
    """
    kept = trainer_cores(cfg) * trainer_slots(cfg, gpu_slots(cfg, path))
    if kept <= 0 or cores - kept < 1:
        return None
    return cores - kept


def worker_budget(
    cfg: Mapping[str, str], path: str | None = None
) -> dict[str, int]:
    """Return this machine's budget as a COMPUTE=ssh worker reports it.

    Its cores, memory (MB) and `gpu` slots, and `trainer_cores`, the
    cores `side_cores` keeps for its trainers, where it keeps any.
    """
    got = {**budget(cfg), "gpu": gpu_slots(cfg, path)}
    side = side_cores(cfg, got["cores"], path)
    if side is not None:
        got["trainer_cores"] = got["cores"] - side
    return got


def trainer_cores(cfg: Mapping[str, str]) -> int:
    """Return the cores kept for a trainer (`TRAINER_CORES`; 0: none)."""
    return int(cfg.get("TRAINER_CORES") or _DEFAULTS["TRAINER_CORES"])


SIDE_MEM = memory.SIDE_MEM
"""The memory resource the jobs beside the trainers share (`side_mem`)."""


def side_mem(cfg: Mapping[str, str], mem_mb: int, slots: int) -> int | None:
    """Return the memory (MB) the jobs beside the trainers share, or None.

    The budget `mem_mb` less a trainer's (`memory.trainer_mb`: the most a
    segment under `ROOT` took) for each run that trains at once
    (`trainer_slots` of `slots` GPU slots). Snakemake gives freed memory
    to the jobs ready at the time, and the next segment is ready only once
    the one before is saved, so without this the scoring that started
    while a segment trained holds the memory the next one needs. None,
    keeping nothing, where nothing trains (`TRAINER_CORES=0`) or no
    memory would be left.
    """
    if trainer_cores(cfg) <= 0:
        return None
    kept = memory.trainer_mb(cfg.get("ROOT")) * trainer_slots(cfg, slots)
    if mem_mb - kept < 1:
        return None
    return mem_mb - kept


BATCH_MB = 5500
"""The memory (MB) a simulation batch claims (rule simulate_batch)."""

OTHER_MEM = "other_mem_mb"
"""The memory resource the side jobs other than the simulation batches
share (`other_mem`)."""


def sim_slots(cfg: Mapping[str, str]) -> int:
    """Return the simulation batches run at once (`SIM_SLOTS`, default 2)."""
    return int(cfg.get("SIM_SLOTS") or 2)


def other_mem(side: int | None, slots: int) -> int | None:
    """Return `side` less `BATCH_MB` for each of `slots`, or None.

    The memory the side jobs other than the batches share (why:
    flowlib.compute). None with no side memory or none left.
    """
    left = None if side is None else side - slots * BATCH_MB
    return left if left is not None and left >= 1 else None


def share_side_memory(
    rules: Iterable[object], reserve: bool = False, above: float | None = None
) -> None:
    """Have each rule's jobs claim their `mem_mb` of `SIDE_MEM` too.

    Called on `workflow.rules` once every rule is defined. A rule that
    sets `SIDE_MEM` itself (the trainer, 0) keeps its own. With no pool
    given (Slurm) the claim changes nothing.

    With `reserve`, each also claims it of `OTHER_MEM`, except rules that
    set it (the batches, 0) or whose fixed priority is `above` or higher.
    """
    for rule in rules:
        res = rule.resources  # type: ignore[attr-defined]
        if SIDE_MEM in res or "mem_mb" not in res:
            continue
        res[SIDE_MEM] = res["mem_mb"].with_name(SIDE_MEM)
        prio = rule.priority  # type: ignore[attr-defined]
        ahead = above is not None and not callable(prio) and prio >= above
        if reserve and OTHER_MEM not in res and not ahead:
            res[OTHER_MEM] = res["mem_mb"].with_name(OTHER_MEM)


def slot_resources(cfg: Mapping[str, str]) -> list[str]:
    """Return `sim_slots` and `synth_slots` (SIM_SLOTS, SYNTH_SLOTS; 2)."""
    return [
        f"sim_slots={sim_slots(cfg)}",
        f"synth_slots={cfg.get('SYNTH_SLOTS') or 2}",
    ]


def args(
    cfg: Mapping[str, str],
    cores: int | None = None,
    total_mb: int | None = None,
    path: str | None = None,
) -> list[str]:
    """Return the Snakemake options of this machine's cores and resources.

    `gpu` is a slot per GPU, one on a machine without CUDA
    (`gpu_slots`); `sim_slots`
    (`SIM_SLOTS`, default 2) caps simulation batches; `synth_slots`
    (`SYNTH_SLOTS`, default 2) caps synthetic validations; `gpu_mem_mb`
    and `gpu_scorers` share a trainer's card with scoring jobs
    (`share_resources`, flowlib.gpushare); `awaiting` lets one
    batch from another host be waited for at a time. Every job but the
    trainer, which claims none, takes its threads of `side_cores`
    (`side_cores`), at most all of them, and its memory of `side_mem_mb`
    (`side_mem`, `share_side_memory`); every one but the batches also of
    `other_mem_mb` (`other_mem`).
    """
    got = budget(cfg, cores, total_mb)
    side = side_cores(cfg, got["cores"], path)
    mem = side_mem(cfg, got["mem_mb"], gpu_slots(cfg, path))
    slots = sim_slots(cfg)
    other = other_mem(mem, slots)
    return [
        "--cores",
        str(got["cores"]),
        "--default-resources",
        f"mem_mb={DEFAULT_MB}",
        *([f"side_cores=min(threads,{side})"] if side else []),
        "--resources",
        *([f"side_cores={side}"] if side else []),
        f"mem_mb={got['mem_mb']}",
        *([f"{SIDE_MEM}={mem}"] if mem else []),
        *([f"{OTHER_MEM}={other}"] if other else []),
        f"gpu={gpu_slots(cfg, path)}",
        *share_resources(cfg, path),
        *slot_resources(cfg),
        "awaiting=1",
    ]


if __name__ == "__main__":
    cfg = localconfig.read()
    what = sys.argv[1] if len(sys.argv) > 1 else "args"
    if what == "device":
        print(device(cfg))
    elif what == "hf-home":
        print(hf_home(cfg))
    elif what == "budget":
        import json

        print(json.dumps(worker_budget(cfg)))
    else:
        print(" ".join(args(cfg)))
