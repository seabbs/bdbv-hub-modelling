"""How busy a GPU job keeps its card, logged pass by pass.

`GpuLog` samples the card's utilisation and memory in use (`nvidia-smi`,
`read_card`) in a background thread while a job forecasts. Each pass
then appends a row (`row`, `append`) to a CSV beside its results: the
mean and most utilisation and the most card memory seen since the last
row, with the pass's own torch memory (`torch_memory`). A card that
cannot be read gives rows with no samples; the forecasts are the same.
"""

from __future__ import annotations

import csv
import os
import subprocess
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Final

COLUMNS: Final = (
    "label",
    "dates",
    "seconds",
    "samples",
    "util_mean",
    "util_max",
    "card_mb_max",
    "reserved_mb",
    "allocated_peak_mb",
)
"""A row's columns, in order; others are dropped (`append`)."""

EVERY_S: Final = 1.0
"""Seconds between samples of the card."""

Sample = tuple[float, float]
"""The card's utilisation (%) and memory in use (MB)."""


def parse_smi(text: str) -> Sample | None:
    """Return `nvidia-smi`'s first line as a sample, None if unreadable."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    try:
        util, used = (float(v) for v in line.split(","))
    except ValueError:
        return None
    return util, used


def read_card() -> Sample | None:
    """Return the job's card's utilisation and memory in use, or None.

    The first card `CUDA_VISIBLE_DEVICES` names, as `nvidia-smi` counts
    them where the job sees only its own; None where it cannot be read.
    """
    card = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    try:
        got = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                card,
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_smi(got.stdout) if got.returncode == 0 else None


def torch_memory() -> dict[str, float]:
    """Return this process's torch card memory (MB), its peak reset.

    Reserved by the caching allocator now, and the most allocated since
    the last call; empty where torch has no CUDA.
    """
    try:
        import torch
    except ImportError:
        return {}
    # Typed in some torch releases, not in others.
    cuda: Any = torch.cuda
    if not cuda.is_available() or not cuda.is_initialized():
        return {}
    mb = 2**20
    out = {
        "reserved_mb": torch.cuda.memory_reserved() / mb,
        "allocated_peak_mb": torch.cuda.max_memory_allocated() / mb,
    }
    torch.cuda.reset_peak_memory_stats()
    return out


class GpuLog:
    """Samples of a card, summarised a row a pass.

    `read` gives a sample or None (`read_card` by default); `every` is
    the seconds between samples in the background, while the log is
    entered as a context manager.
    """

    def __init__(
        self,
        read: Callable[[], Sample | None] = read_card,
        every: float = EVERY_S,
    ) -> None:
        self.read = read
        self.every = every
        self._samples: list[Sample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> None:
        """Take one sample of the card, if it can be read."""
        got = self.read()
        if got is not None:
            with self._lock:
                self._samples.append(got)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.every)

    def __enter__(self) -> GpuLog:
        """Start sampling in the background."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Stop sampling."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def row(self, **extra: Any) -> dict[str, Any]:
        """Return the samples since the last row, summarised, and `extra`."""
        with self._lock:
            samples, self._samples = self._samples, []
        utils = [u for u, _ in samples]
        return {
            "samples": len(samples),
            "util_mean": sum(utils) / len(utils) if utils else None,
            "util_max": max(utils) if utils else None,
            "card_mb_max": max(m for _, m in samples) if samples else None,
            **extra,
        }


def append(path: Path, row: Mapping[str, Any]) -> None:
    """Append `row` to the CSV at `path`, its header first if new."""
    new = not path.exists()
    with path.open("a", newline="") as f:
        out = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        if new:
            out.writeheader()
        out.writerow({k: row.get(k) for k in COLUMNS})


def wrap(out: Path, label: str, command: list[str]) -> int:
    """Run `command`, sampling the card, and append a row to `out`.

    The row is the job's whole run (`label`, its seconds and the card's
    samples); the command's exit code is returned. Leading `NAME=VALUE`
    words of `command` set its environment, as `env` takes them. Its own
    torch memory is not seen from here.
    """
    import re
    import time

    env = dict(os.environ)
    while command and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", command[0]):
        name, _, value = command.pop(0).partition("=")
        env[name] = value
    start = time.monotonic()
    with GpuLog() as log:
        code = subprocess.run(command, env=env, check=False).returncode
    row = log.row(label=label, seconds=round(time.monotonic() - start, 1))
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        append(out, row)
    except OSError:
        pass
    return code


def main(argv: list[str]) -> int:
    """`gpulog.py wrap OUT LABEL -- COMMAND...` (`wrap`)."""
    if len(argv) < 4 or argv[0] != "wrap" or argv[3] != "--":
        raise SystemExit("usage: gpulog.py wrap OUT LABEL -- COMMAND...")
    return wrap(Path(argv[1]), argv[2], argv[4:])


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
