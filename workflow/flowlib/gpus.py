"""Run a GPU job on a GPU no other job holds.

Snakemake's `gpu` resource has a slot per GPU (flowlib.machine), so it
runs as many GPU jobs at once as there are GPUs but does not say which
GPU each takes. A GPU job runs through this script: it takes the lock of
a free GPU among `machine.gpu_ids` in this node's `claims_dir`, sets
`CUDA_VISIBLE_DEVICES` to that GPU and runs the job, which holds the
lock until its last process exits. The locks are this node's, so jobs
of every Snakemake run on it share its GPUs out. With every GPU held, it
waits for one. On a machine without CUDA it runs the job as it is.

Where the executor assigns the GPUs (`assigned`: inside a Slurm job, or
any `COMPUTE` but single and ssh), it runs the job as it is, on the GPUs
the executor gave it.

A scoring job sharing a trainer's card (`--share`, flowlib.gpushare)
takes none of those locks but one of a card's `GPU_SCORERS` share slots
(`share_take`), so at most that many share a card, beside its trainer.

    python3 workflow/flowlib/gpus.py [--share] [KEY=VALUE ...] COMMAND [ARG ...]
"""

from __future__ import annotations

import fcntl
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import localconfig, machine


def claims_dir() -> Path:
    """Return the folder of this node's GPU locks.

    On the node itself, not ROOT, which a cluster's nodes may share and
    whose locks a network filesystem may not keep. `GPU_CLAIMS_DIR` in
    the environment sets another.
    """
    if os.environ.get("GPU_CLAIMS_DIR"):
        return Path(os.environ["GPU_CLAIMS_DIR"])
    return Path("/tmp") / f"bdbv-gpu-claims-{os.getuid()}"


def assigned(cfg: Mapping[str, str]) -> bool:
    """Whether the executor gives each job its GPUs.

    Inside a Slurm job (`SLURM_JOB_ID`), or under a `COMPUTE` other than
    single and ssh (a cluster or cloud executor), which sets
    `CUDA_VISIBLE_DEVICES` to the job's own GPUs.
    """
    if os.environ.get("SLURM_JOB_ID"):
        return True
    return (cfg.get("COMPUTE") or "single") not in ("single", "ssh")


WAIT = 5.0
"""Seconds between tries while every GPU is held."""


def take(ids: Sequence[str], folder: Path) -> tuple[str, int] | None:
    """Return the first free GPU of `ids` and its held lock, or None."""
    folder.mkdir(parents=True, exist_ok=True)
    for gpu in ids:
        fd = os.open(folder / f"gpu-{gpu}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        return gpu, fd
    return None


def share_take(
    ids: Sequence[str], folder: Path, slots: int
) -> tuple[str, int] | None:
    """Return a GPU of `ids` with a free share slot and its lock, or None.

    Each card has `slots` share slots (`gpu-<id>-share-<k>.lock`), apart
    from its own lock, which its trainer holds.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(slots):
        for gpu in ids:
            path = folder / f"gpu-{gpu}-share-{k}.lock"
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            return gpu, fd
    return None


def claim(ids: Sequence[str], folder: Path, slots: int = 0) -> tuple[str, int]:
    """Return a free GPU of `ids` and its held lock, waiting for one.

    With `slots`, a share slot of a card (`share_take`) instead.
    """
    said = False

    def attempt() -> tuple[str, int] | None:
        if slots:
            return share_take(ids, folder, slots)
        return take(ids, folder)

    while (got := attempt()) is None:
        if not said:
            print(
                f"every GPU ({','.join(ids)}) is held: waiting", file=sys.stderr
            )
            said = True
        time.sleep(WAIT)
    return got


def main(argv: Sequence[str]) -> None:
    """Claim a GPU, if this machine has CUDA, and run `argv` as `env` does."""
    argv = list(argv)
    shared = bool(argv) and argv[0] == machine.SHARE_FLAG
    if shared:
        argv = argv[1:]
    if not argv:
        sys.exit("usage: gpus.py [--share] [KEY=VALUE ...] COMMAND [ARG ...]")
    cfg = localconfig.read()
    ids = [] if assigned(cfg) else machine.gpu_ids(cfg)
    if ids:
        slots = int(cfg.get("GPU_SCORERS") or 1) if shared else 0
        gpu, fd = claim(ids, claims_dir(), slots)
        # The job's processes inherit the lock and hold it until they exit.
        os.set_inheritable(fd, True)
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.execvp("env", ["env", *argv])


if __name__ == "__main__":
    main(sys.argv[1:])
