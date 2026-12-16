# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""How fast the trainer steps, apart from what it trains on.

Nothing here changes a step's blocks, its gradients or a checkpoint's
settings hash, so none of it is in the settings:

- `cache_every`: the steps between returning the GPU memory PyTorch
  caches but does not use to the driver (`CACHE_ENV`). Every step
  unless set; a cached block is reused by the next step rather than
  allocated again from the driver.
- `StepProfile`: PyTorch's profiler over `PROFILE_ENV` steps after a
  warm-up, its tables and trace written to the run's `PROFILE_DIR`.
- `describe_device`: the device line the trainer logs, so a run's speed
  is read beside the card it ran on.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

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


def cache_every(env: Mapping[str, str] | None = None) -> int:
    """Return the steps between emptying PyTorch's GPU memory cache.

    `CACHE_ENV` in `env` (by default the environment); 1, every step,
    unless set, and 0 for never.

    Raises
    ------
    ValueError
        If it is set to anything but a count of 0 or more.
    """
    env = os.environ if env is None else env
    text = (env.get(CACHE_ENV) or "").strip()
    if not text:
        return 1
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
    (`PROFILE_DIR/steps.txt`) and a trace Chrome's or Perfetto's trace
    viewer opens (`PROFILE_DIR/trace.json`). `step` is called after each
    training step; once written, it does nothing.
    """

    def __init__(
        self, out: Path, device: str, steps: int, warmup: int = PROFILE_WARMUP
    ) -> None:
        import torch
        from torch.profiler import ProfilerActivity, profile, schedule

        self.out = Path(out) / PROFILE_DIR
        self.device = device
        self.steps = steps
        self.cuda = device.startswith("cuda") and torch.cuda.is_available()
        activities = [ProfilerActivity.CPU]
        if self.cuda:
            activities.append(ProfilerActivity.CUDA)
        self.done = False
        self.profiler = profile(
            activities=activities,
            schedule=schedule(wait=warmup, warmup=1, active=steps, repeat=1),
            on_trace_ready=self._write,
        )
        self.profiler.start()

    @classmethod
    def from_env(
        cls,
        out: Path,
        device: str,
        env: Mapping[str, str] | None = None,
        warmup: int = PROFILE_WARMUP,
    ) -> StepProfile | None:
        """Return the profile `PROFILE_ENV` asks for, or None if unset or 0."""
        env = os.environ if env is None else env
        text = (env.get(PROFILE_ENV) or "").strip()
        if not text or int(text) <= 0:
            return None
        return cls(out, device, int(text), warmup)

    def step(self) -> None:
        """Mark a training step's end."""
        if self.done:
            return
        self.profiler.step()
        # The profiler's step writes the trace and sets `done` (`_write`).
        if self.finished():
            self.profiler.stop()

    def finished(self) -> bool:
        """Return whether the profiled steps are written."""
        return self.done

    def _write(self, prof: Any) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        events = prof.key_averages()
        parts = [
            f"{self.steps} steps on {describe_device(self.device)}",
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
        (self.out / "steps.txt").write_text("\n".join(parts) + "\n")
        prof.export_chrome_trace(str(self.out / "trace.json"))
        self.done = True


def describe_device(device: str) -> str:
    """Return a line naming `device`, its memory and what it computes in.

    On CUDA the card's name, memory, compute capability and whether it
    has bf16; elsewhere the kind and the CPU threads torch uses. Both
    with torch's version.
    """
    import torch

    kind = device.split(":")[0]
    version = f"torch {torch.__version__}"
    if kind == "cuda":
        props = torch.cuda.get_device_properties(device)
        major, minor = torch.cuda.get_device_capability(device)
        bf16 = "bf16" if torch.cuda.is_bf16_supported() else "no bf16"
        return (
            f"{device}: {torch.cuda.get_device_name(device)}, "
            f"{props.total_memory / 2**30:.0f} GB, compute capability "
            f"{major}.{minor}, {bf16}; {version}, CUDA {torch.version.cuda}"
        )
    return f"{kind}, {torch.get_num_threads()} threads; {version}"
