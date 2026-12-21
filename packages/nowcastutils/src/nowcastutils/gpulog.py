"""How busy a GPU job keeps its card, logged pass by pass.

`GpuLog` samples the card (`nvidia-smi`, `read_card`) in a background
thread while a job forecasts: its utilisation, memory in use, clocks,
power, temperature, clocks-throttle reasons and PCIe link. Each pass
then appends a row (`row`, `append`) to a CSV beside its results: the
mean and most utilisation and the most card memory seen since the last
row, with the pass's own torch memory (`torch_memory`), then the clocks,
power and throttling seen, the link, the card and the host. A field the
card does not give leaves its column empty; a card that cannot be read
gives rows with no samples. The forecasts are the same.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import os
import socket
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
    "sm_mhz_mean",
    "sm_mhz_max",
    "mem_mhz_mean",
    "power_w_mean",
    "power_w_max",
    "power_limit_w",
    "temp_c_max",
    "throttled_share",
    "throttle_reasons",
    "pcie_gen",
    "pcie_width",
    "gpu",
    "host",
)
"""A row's columns, in order; others are dropped (`append`).

New columns go at the end, so a log written before them stays readable
(`append`)."""

EVERY_S: Final = 1.0
"""Seconds between samples of the card."""

Sample = dict[str, Any]
"""A sample of the card, by `FIELDS` name: its utilisation (%), memory
in use (MB), SM and memory clocks (MHz), power draw and enforced limit
(W), temperature (C), clocks-throttle reasons (a bit mask, `REASONS`),
PCIe link generation and width, and PCI bus id (`gpu`). None where the
card does not give it."""

FIELDS: Final = (
    ("util", "utilization.gpu"),
    ("mb", "memory.used"),
    ("sm_mhz", "clocks.sm"),
    ("mem_mhz", "clocks.mem"),
    ("power_w", "power.draw"),
    ("power_limit_w", "enforced.power.limit"),
    ("temp_c", "temperature.gpu"),
    ("throttle", "clocks_throttle_reasons.active"),
    ("pcie_gen", "pcie.link.gen.current"),
    ("pcie_width", "pcie.link.width.current"),
    ("gpu", "pci.bus_id"),
)
"""Each sample field and the `nvidia-smi --query-gpu` name it is read
from, in order."""

QUERIES: Final = (
    ",".join(q for _, q in FIELDS),
    ",".join(q for _, q in FIELDS).replace(
        "clocks_throttle_reasons", "clocks_event_reasons"
    ),
    "utilization.gpu,memory.used",
)
"""The queries `read_card` tries, in turn, until one is answered: every
field, the same under the throttle reasons' newer name, then utilisation
and memory alone for a driver that knows neither."""

REASONS: Final = {
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}
"""Clocks-throttle reasons by NVML bit. Idle (0x1) is left out: a card
waiting for work is not held back."""

IDLE: Final = 0x1
"""The idle bit of the clocks-throttle reasons."""

_query: str | None = None
"""The first of `QUERIES` the driver answered, once one has."""


def _number(value: str) -> float | int | None:
    value = value.strip()
    try:
        return int(value, 16) if value.startswith("0x") else float(value)
    except ValueError:
        return None


def parse_smi(text: str) -> Sample | None:
    """Return `nvidia-smi`'s first line as a sample, None if unreadable.

    Its values in `FIELDS` order; fields past the line's end, or that
    the card does not give (`[N/A]`), are None. Without utilisation and
    memory in use the line is no sample.
    """
    line = text.strip().splitlines()[0] if text.strip() else ""
    values = [v.strip() for v in line.split(",")]
    out: Sample = {name: None for name, _ in FIELDS}
    for (name, _), value in zip(FIELDS, values, strict=False):
        out[name] = (value or None) if name == "gpu" else _number(value)
    if out["util"] is None or out["mb"] is None:
        return None
    return out


def _smi(card: str, query: str) -> str | None:
    try:
        got = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={query}",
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
    return got.stdout if got.returncode == 0 else None


def read_card() -> Sample | None:
    """Return a sample of the job's card (`Sample`), or None.

    The first card `CUDA_VISIBLE_DEVICES` names, as `nvidia-smi` counts
    them where the job sees only its own; None where it cannot be read.
    The first of `QUERIES` the driver answers is kept for later samples.
    """
    global _query
    card = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    for query in (_query,) if _query else QUERIES:
        text = _smi(card, query)
        if text is not None:
            _query = query
            return parse_smi(text)
    return None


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
        read: Callable[[], Sample | tuple[float, float] | None] | None = None,
        every: float = EVERY_S,
    ) -> None:
        self.read = read or read_card
        self.every = every
        self._samples: list[Sample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def sample(self) -> None:
        """Take one sample of the card, if it can be read."""
        got = self.read()
        if isinstance(got, tuple):
            # Utilisation and memory alone.
            got = {"util": got[0], "mb": got[1]}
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

        def seen(name: str) -> list[Any]:
            return [s[name] for s in samples if s.get(name) is not None]

        def mean(name: str) -> float | None:
            got = seen(name)
            return sum(got) / len(got) if got else None

        def most(name: str) -> Any:
            got = seen(name)
            return max(got) if got else None

        masks = [int(m) & ~IDLE for m in seen("throttle")]
        reasons = sorted({b for m in masks for b in REASONS if m & b})
        other = 0
        for m in masks:
            other |= m & ~sum(REASONS)
        names = [REASONS[b] for b in reasons]
        if other:
            names.append(hex(other))
        gpus = seen("gpu")
        return {
            "samples": len(samples),
            "util_mean": mean("util"),
            "util_max": most("util"),
            "card_mb_max": most("mb"),
            "sm_mhz_mean": mean("sm_mhz"),
            "sm_mhz_max": most("sm_mhz"),
            "mem_mhz_mean": mean("mem_mhz"),
            "power_w_mean": mean("power_w"),
            "power_w_max": most("power_w"),
            "power_limit_w": most("power_limit_w"),
            "temp_c_max": most("temp_c"),
            "throttled_share": (
                sum(m != 0 for m in masks) / len(masks) if masks else None
            ),
            "throttle_reasons": "|".join(names) if masks else None,
            "pcie_gen": most("pcie_gen"),
            "pcie_width": most("pcie_width"),
            "gpu": gpus[-1] if gpus else None,
            "host": socket.gethostname() or None,
            **extra,
        }


def append(path: Path, row: Mapping[str, Any]) -> None:
    """Append `row` to the CSV at `path`, its header first if new.

    A log written with fewer columns, the first of `COLUMNS`, is given
    the rest first, empty in its rows; one with other columns takes the
    row in its own. Jobs appending to one log take turns where the file
    system locks.
    """
    with path.open("a+", newline="") as f:
        with contextlib.suppress(OSError):
            fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        header = next(csv.reader(f), None)
        columns: tuple[str, ...] = COLUMNS
        if header is not None and tuple(header) != COLUMNS:
            if tuple(header) == COLUMNS[: len(header)]:
                _widen(f)
            else:
                columns = tuple(header)
        f.seek(0, os.SEEK_END)
        out = csv.DictWriter(f, columns, extrasaction="ignore")
        if header is None:
            out.writeheader()
        out.writerow({k: row.get(k) for k in columns})


def _widen(f: Any) -> None:
    """Rewrite the open log `f` with every one of `COLUMNS`."""
    f.seek(0)
    rows = list(csv.DictReader(f))
    f.seek(0)
    f.truncate()
    out = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
    out.writeheader()
    out.writerows(rows)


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
