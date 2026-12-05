"""The device and threads of every forecasting job, from the config.

Checkpoint scoring (the German units), validation-loss evaluation, backtests
(German, Ebola), hub forecasts and the paper's runs all forecast on the
workflow config's `forecast.device` with `forecast.threads` CPU threads.
A machine overrides either with `FORECAST_DEVICE` or `FORECAST_THREADS`
in config/local.env. No rule or script picks a device itself: each
forecasting rule puts `Forecast.env` before its command and asks for
`Forecast.gpu` of the `gpu` resource.

With `device: cuda` a forecasting job takes a whole `gpu` slot, as the
trainer does, so it waits for a free GPU. The one exception is a
checkpoint's scoring sharing a trainer's card (flowlib.gpushare): it
takes no `gpu` slot but `gpu_mem_mb` of the card's memory and one
`gpu_scorers` slot.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from typing import Any

DEVICES = ("cpu", "cuda", "mps")
"""The devices a forecasting job may name."""

JAX_PLATFORM = {"cpu": "cpu", "cuda": "", "mps": "cpu"}
"""JAX's platforms for each device. With cuda it is empty, so JAX takes
CUDA where jaxlib has it and the CPU where it has not (archie's jaxlib),
while torch (Chronos-2) takes CUDA: `cuda,cpu` would fail on a jaxlib
without CUDA, as JAX starts every platform listed. JAX has no MPS backend.
"""


SHARE_ENV = "GPU_MEM_MB"
"""The GPU memory (MB) a job sharing a trainer's card holds
(`nowcastfoundation.memory.SHARE_ENV`)."""

THREAD_VARS = (
    "TORCH_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
)
"""The thread counts torch and BLAS read."""

EIGEN = "--xla_cpu_multi_thread_eigen=false"
"""XLA's flag for a single-threaded Eigen pool on the CPU."""


@dataclasses.dataclass(frozen=True)
class Forecast:
    """A forecasting job's device and CPU threads.

    `gpu_mem_mb`, above 0 only on CUDA, is the share of a trainer's card
    the job holds (flowlib.gpushare); 0 for a GPU of its own.
    """

    device: str
    threads: int
    gpu_mem_mb: int = 0

    def __post_init__(self) -> None:
        """Refuse a device, thread count or share not allowed."""
        if self.device not in DEVICES:
            raise ValueError(
                f"forecast device {self.device!r} is not one of {DEVICES}"
            )
        if self.threads < 1:
            raise ValueError(f"forecast threads {self.threads} is below 1")
        if self.gpu_mem_mb and self.device != "cuda":
            raise ValueError("only a cuda forecast shares a GPU")

    @property
    def shared(self) -> bool:
        """Whether the job shares a trainer's card."""
        return self.gpu_mem_mb > 0

    @property
    def gpu(self) -> int:
        """Return the `gpu` resource a job takes: a whole GPU for CUDA.

        None for a job sharing a trainer's card (`shared`).
        """
        return int(self.device == "cuda" and not self.shared)

    @property
    def gpu_scorers(self) -> int:
        """Return the `gpu_scorers` slots a job takes: one when `shared`."""
        return int(self.shared)

    def on(self, device: str) -> Forecast:
        """Return this forecast on `device`, sharing a card only on CUDA."""
        mem = self.gpu_mem_mb if device == "cuda" else 0
        return dataclasses.replace(self, device=device, gpu_mem_mb=mem)

    def variables(self) -> dict[str, str]:
        """Return the environment a forecasting job runs with.

        `DEVICE` for torch (Chronos-2), `JAX_PLATFORMS` for JAX (the
        renewal and walk models; for cuda, JAX's own choice), the share
        of a trainer's card (`SHARE_ENV`) where it has one, the thread
        counts torch and BLAS read, and a single-threaded XLA Eigen pool,
        kept beside flags already set.
        """
        env = {
            "DEVICE": self.device,
            "JAX_PLATFORMS": JAX_PLATFORM[self.device],
        }
        env |= dict.fromkeys(THREAD_VARS, str(self.threads))
        if self.shared:
            env[SHARE_ENV] = str(self.gpu_mem_mb)
        flags = os.environ.get("XLA_FLAGS", "").split()
        if EIGEN not in flags:
            flags.append(EIGEN)
        env["XLA_FLAGS"] = " ".join(flags)
        return env

    @property
    def env(self) -> str:
        """Return `variables` as a shell prefix (`KEY=value ...`)."""
        return " ".join(
            f"{k}='{v}'" if " " in v or not v else f"{k}={v}"
            for k, v in self.variables().items()
        )


def settings(config: Mapping[str, Any], local: Mapping[str, str]) -> Forecast:
    """Return the forecasting jobs' settings on this machine.

    Parameters
    ----------
    config : mapping
        The workflow config, whose `forecast` gives the defaults.
    local : mapping
        This machine's settings (`localconfig.read`), whose
        `FORECAST_DEVICE` and `FORECAST_THREADS` override them.

    Returns
    -------
    Forecast
        The device and threads.
    """
    fc = config["forecast"]
    return Forecast(
        device=local.get("FORECAST_DEVICE") or str(fc["device"]),
        threads=int(local.get("FORECAST_THREADS") or fc["threads"]),
    )
