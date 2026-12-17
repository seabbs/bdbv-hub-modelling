# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""How fast the trainer steps, apart from what it trains on.

Nothing here changes a step's blocks, its gradients or a checkpoint's
settings hash, so none of it is in the settings:

- `cache_every`: the steps between returning the GPU memory PyTorch
  caches but does not use to the driver (`CACHE_ENV`). Never unless
  set: a cached block is reused by the next step rather than allocated
  again from the driver, and a step that runs out of memory empties the
  cache before it runs again.
- `StepProfile`: PyTorch's profiler over `PROFILE_ENV` steps after a
  warm-up, its tables and trace written to the run's `PROFILE_DIR`;
  `phase` names the trainer's host work between steps in its trace.
- `StepBench`: times `BENCH_ENV` steps after a warm-up, writes their
  rate and every step's loss (`BENCH_FILE`) and stops the trainer, so
  two settings are compared on the same steps.
- `Batches`: builds the next step's batch on a thread of its own while
  this step runs, when `PREFETCH_ENV` asks, drawing what it would in
  turn.
- `describe_device`: the device line the trainer logs, so a run's speed
  is read beside the card and CPU cores it ran on.
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, cast

CACHE_ENV: Final = "TRAIN_EMPTY_CACHE_EVERY"
"""The environment variable of `cache_every`: a count of steps, 0 never."""

PROFILE_ENV: Final = "TRAIN_PROFILE_STEPS"
"""The environment variable of the steps `StepProfile` records."""

PROFILE_WARMUP: Final = 5
"""Steps run before the profile starts, so it misses the first steps'
one-off costs (kernel selection, the allocator's first blocks)."""

PROFILE_DIR: Final = "profile"
"""Where in the run's training folder `StepProfile` writes."""

PROFILE_ROWS: Final = 40
"""Operations in each of the profile's tables."""

BENCH_ENV: Final = "TRAIN_BENCH_STEPS"
"""The environment variable of the steps `StepBench` times."""

BENCH_FILE: Final = "bench.json"
"""Where in the run's training folder `StepBench` writes."""

PREFETCH_ENV: Final = "TRAIN_PREFETCH"
"""The environment variable of `prefetches`: 1 builds batches ahead."""


def cache_every(env: Mapping[str, str] | None = None) -> int:
    """Return the steps between emptying PyTorch's GPU memory cache.

    `CACHE_ENV` in `env` (by default the environment); 0, never, unless
    set.

    Raises
    ------
    ValueError
        If it is set to anything but a count of 0 or more.
    """
    env = os.environ if env is None else env
    text = (env.get(CACHE_ENV) or "").strip()
    if not text:
        return 0
    if not text.isdigit():
        raise ValueError(f"{CACHE_ENV}={text}: a count of steps, 0 for never")
    return int(text)


def frees_cache(step: int, every: int) -> bool:
    """Return whether step `step` (from 1) ends by emptying the cache."""
    return every > 0 and step % every == 0


class StepProfile:
    """PyTorch's profiler over a few training steps.

    It waits `warmup` steps, records `steps`, then writes the operations
    that took the most time on the device and on the CPU
    (`PROFILE_DIR/<name>-steps.txt`) and a trace Chrome's or Perfetto's
    trace viewer opens (`PROFILE_DIR/<name>-trace.json`). `name` tells
    apart the profiles of a run's segments and restarts. `step` is called
    after each training step; once written, it does nothing. `close`, which
    also runs at exit, stops a profile its trainer ended early and writes
    the steps it recorded.
    """

    def __init__(
        self,
        out: Path,
        device: str,
        steps: int,
        warmup: int = PROFILE_WARMUP,
        name: str = "steps",
    ) -> None:
        import atexit

        import torch
        from torch.profiler import ProfilerActivity, profile, schedule

        self.out = Path(out) / PROFILE_DIR
        self.name = name
        self.device = device
        self.steps = steps
        self.warmup = warmup
        self.seen = 0
        self.cuda = device.startswith("cuda") and torch.cuda.is_available()
        activities = [ProfilerActivity.CPU]
        if self.cuda:
            activities.append(ProfilerActivity.CUDA)
        self.done = False
        self.profiler: Any = profile(
            activities=activities,
            schedule=schedule(wait=warmup, warmup=1, active=steps, repeat=1),
            on_trace_ready=self._write,
        )
        self.profiler.start()
        # A profiler left recording when the process exits aborts it.
        atexit.register(self.close)

    @classmethod
    def from_env(
        cls,
        out: Path,
        device: str,
        env: Mapping[str, str] | None = None,
        warmup: int = PROFILE_WARMUP,
        *,
        name: str,
    ) -> StepProfile | None:
        """Return the profile `PROFILE_ENV` asks for, or None if unset or 0."""
        env = os.environ if env is None else env
        text = (env.get(PROFILE_ENV) or "").strip()
        if not text or int(text) <= 0:
            return None
        return cls(out, device, int(text), warmup, name)

    def step(self) -> None:
        """Mark a training step's end."""
        if self.done:
            return
        self.seen += 1
        self.profiler.step()
        # The profiler's step writes the trace and sets `done` (`_write`).
        if self.finished():
            self.release()

    def finished(self) -> bool:
        """Return whether the profiled steps are written."""
        return self.done

    def close(self) -> None:
        """Stop a profile not yet written, writing the steps it recorded.

        A profile stopped before its first recorded step writes nothing.
        """
        if self.done:
            return
        self.done = True
        self.release()

    def release(self) -> None:
        """Stop the profiler and let its events go.

        Kept, the recorded events are millions of objects that every later
        step's garbage collection walks.
        """
        if self.profiler is None:
            return
        self.profiler.stop()
        self.profiler = None
        gc.collect()

    def recorded(self) -> int:
        """Return the steps recorded so far, after the wait and warm-up."""
        return max(0, min(self.steps, self.seen - self.warmup - 1))

    def _write(self, prof: Any) -> None:
        recorded = self.recorded()
        self.done = True
        if recorded == 0:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        events = prof.key_averages()
        count = (
            f"{self.steps}"
            if recorded >= self.steps
            else f"{recorded} of {self.steps}"
        )
        parts = [
            f"{count} steps on {describe_device(self.device)}",
            "",
        ]
        if self.cuda:
            parts += [
                "By time on the device:",
                events.table(
                    sort_by="self_cuda_time_total", row_limit=PROFILE_ROWS
                ),
                "",
            ]
        parts += [
            "By time on the CPU:",
            events.table(sort_by="self_cpu_time_total", row_limit=PROFILE_ROWS),
        ]
        (self.out / f"{self.name}-steps.txt").write_text(
            "\n".join(parts) + "\n"
        )
        prof.export_chrome_trace(str(self.out / f"{self.name}-trace.json"))
        self.done = True


class StepBench:
    """Times training steps, then stops the trainer.

    It waits `warmup` steps, times the next `steps`, then writes their
    rate in steps a minute and series a second, and every step's loss,
    series, seconds and seconds spent building its batches, warm-up
    included (`BENCH_FILE`). `step` is called after each training step
    with its loss (a float or a tensor, read only once written), series
    and building seconds, and returns True once written. `sync`,
    called before each reading of the clock, waits for the device.
    """

    def __init__(
        self,
        out: Path,
        steps: int,
        warmup: int = PROFILE_WARMUP,
        sync: Callable[[], None] | None = None,
    ) -> None:
        self.path = Path(out) / BENCH_FILE
        self.steps = steps
        self.warmup = warmup
        self.sync = sync or (lambda: None)
        self.losses: list[Any] = []
        self.series: list[int] = []
        self.seconds: list[float] = []
        self.builds: list[float] = []
        self.start = time.perf_counter()
        self.last = self.start

    @classmethod
    def from_env(
        cls,
        out: Path,
        env: Mapping[str, str] | None = None,
        warmup: int = PROFILE_WARMUP,
        sync: Callable[[], None] | None = None,
    ) -> StepBench | None:
        """Return the bench `BENCH_ENV` asks for, or None if unset or 0."""
        env = os.environ if env is None else env
        text = (env.get(BENCH_ENV) or "").strip()
        if not text or int(text) <= 0:
            return None
        return cls(out, int(text), warmup, sync)

    def step(self, loss: Any, series: int, build: float = 0.0) -> bool:
        """Mark a training step's end; return whether the bench is done."""
        now = time.perf_counter()
        self.seconds.append(now - self.last)
        self.last = now
        self.losses.append(loss)
        self.series.append(int(series))
        self.builds.append(float(build))
        n = len(self.losses)
        if n == self.warmup:
            self.sync()
            self.start = time.perf_counter()
        if n < self.warmup + self.steps:
            return False
        self.sync()
        seconds = time.perf_counter() - self.start
        timed = sum(self.series[self.warmup :])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    "steps": self.steps,
                    "warmup": self.warmup,
                    "seconds": seconds,
                    "steps_per_min": self.steps * 60 / seconds,
                    "series_per_s": timed / seconds,
                    "losses": [float(v) for v in self.losses],
                    "series": self.series,
                    "step_seconds": self.seconds,
                    "build_seconds": self.builds,
                },
                indent=1,
            )
        )
        return True


def describe_device(device: str) -> str:
    """Return a line naming `device`, its memory and what it computes in.

    On CUDA the card's name, memory, compute capability and whether it
    has bf16; elsewhere the kind. Both with the CPU cores the process
    may run on, the threads torch uses and torch's version.
    """
    import torch

    kind = device.split(":")[0]
    version = (
        f"{cpu_cores()} CPU cores, {torch.get_num_threads()} torch threads; "
        f"torch {torch.__version__}"
    )
    if kind == "cuda":
        props = torch.cuda.get_device_properties(device)
        major, minor = torch.cuda.get_device_capability(device)
        bf16 = "bf16" if torch.cuda.is_bf16_supported() else "no bf16"
        return (
            f"{device}: {torch.cuda.get_device_name(device)}, "
            f"{props.total_memory / 2**30:.0f} GB, compute capability "
            f"{major}.{minor}, {bf16}; {version}, CUDA {torch.version.cuda}"
        )
    return f"{kind}; {version}"


def phase(name: str) -> Any:
    """Return a context naming its host work `bdbv.<name>` in a profile."""
    import torch

    return torch.profiler.record_function(f"bdbv.{name}")


def cpu_cores() -> int:
    """Return the CPU cores this process may run on (its affinity)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def prefetches(env: Mapping[str, str] | None = None) -> bool:
    """Return whether `Batches` builds ahead: `PREFETCH_ENV` 1, else not."""
    env = os.environ if env is None else env
    return (env.get(PREFETCH_ENV) or "").strip() == "1"


class Batches:
    """A dataset's training batches, the next step's built while this runs.

    `_build_batch(part)` returns the batch of `part`, as `data`'s does.
    With `ahead`, the batch of the part given to `follow` is built on a
    thread of its own once this step's first batch is built, so it is
    ready when the next step asks. Building draws from NumPy's global
    generator (upstream's random windows), so the build ahead starts from
    the state it would in turn: a part built again in this step (a step
    run again in parts) first sets the generator back to before the
    build ahead, which is dropped. Every batch, and the generator after
    `close`, is as built in turn. `seconds` is the time this thread has
    waited for batches since it was last read.
    """

    def __init__(self, data: Any, ahead: bool = False) -> None:
        self.data = data
        self.ahead = ahead
        self.next: tuple[int, ...] | None = None
        self.pending: tuple[tuple[int, ...], Future[Any], Any] | None = None
        self.pool = ThreadPoolExecutor(1) if ahead else None
        self.waited = 0.0

    def follow(self, part: Sequence[int] | None) -> None:
        """Set the part of the step after this one, None for none."""
        self.next = None if part is None else tuple(part)

    def _build_batch(self, part: list[int]) -> dict[str, Any]:
        """Return the batch of `part`, built ahead if it was."""
        import numpy as np

        start = time.perf_counter()
        pending, self.pending = self.pending, None
        with phase("build"):
            if pending is not None and pending[0] == tuple(part):
                batch = pending[1].result()
            else:
                if pending is not None:
                    pending[1].result()
                    np.random.set_state(pending[2])  # noqa: NPY002
                batch = self.data._build_batch(part)
        self.waited += time.perf_counter() - start
        if self.pool is not None and self.next is not None:
            state = np.random.get_state()  # noqa: NPY002
            future = self.pool.submit(self.data._build_batch, list(self.next))
            self.pending = (self.next, future, state)
        self.next = None
        return cast(dict[str, Any], batch)

    def seconds(self) -> float:
        """Return the seconds waited for batches since last read."""
        waited, self.waited = self.waited, 0.0
        return waited

    def close(self) -> None:
        """Drop any batch built ahead, the generator as before it."""
        import numpy as np

        pending, self.pending = self.pending, None
        if pending is not None:
            pending[1].result()
            np.random.set_state(pending[2])  # noqa: NPY002
        self.next = None
        if self.pool is not None:
            self.pool.shutdown()
            self.pool = None
