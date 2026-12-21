# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""One process holds Chronos-3 on a card; worker processes ask it for passes.

A scoring unit on a GPU of its own with several workers (`wanted`)
starts a model server (`serve`): one process that loads each pipeline its
workers ask for once (`forecaster._chronos`) and runs their model calls
one at a time, in the order they ask. Its workers prepare their dates on
the CPU and never touch CUDA. In a worker `forecaster._chronos` gives a
`Pipeline`, which holds no model: it sends the groups of a model call to
the server (`SERVER_ENV`), which predicts them in that call's own passes
(`runtime._predict`, or `chronos3.window_quantiles` for window totals),
as one process does, and sends back their quantiles. So every group's
quantiles are one process's bit for bit, and the draws, made from them
in the worker with its own seed, are too.

The server is one process on the card, so its passes size to the card
alone (`runtime.check_mask`) and a pass out of memory is split as in one
process. Calls of different workers never share a pass. An error in a
call is raised in the worker that asked, and the server serves on; a
worker that exits leaves the others served; a server that stops fails
its workers' calls (`ServerGoneError`). The workers take the server's
precision and card (`serve`, `device_name`), so their keys are the
server's without asking CUDA, and the card's memory is the server's
(`Client.memory`).
"""

from __future__ import annotations

import contextlib
import logging
import os
import pickle
import queue
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np

__all__ = [
    "SERVER_ENV",
    "Client",
    "Pipeline",
    "Server",
    "ServerGoneError",
    "client",
    "device_name",
    "serve",
    "wanted",
]

log = logging.getLogger(__name__)

SERVER_ENV: Final = "CHRONOS_SERVER"
"""The model server's socket, which its workers ask (`serve`)."""

KEY_FILE: Final = "key"
"""The file beside the socket holding the key a worker connects with."""

START_SECONDS: Final = 300.0
"""The most seconds a server takes to start listening."""

STOP_SECONDS: Final = 60.0
"""The most seconds a server takes to stop once asked."""

_STOP: Final = "stop"


class ServerGoneError(RuntimeError):
    """The model server stopped before it answered a worker's call."""


def wanted(workers: int) -> bool:
    """Return whether a unit's `workers` ask one model server (`serve`).

    On CUDA (`DEVICE`) with more than one worker: one process holds the
    model on the card for them all. On the CPU, or in one process, the
    model is the process's own, as it always was.
    """
    return os.environ.get("DEVICE", "").startswith("cuda") and workers > 1


class Client:
    """A worker's connection to the model server at `where`."""

    def __init__(self, where: str) -> None:
        from multiprocessing.connection import Client as Connect

        self.where = where
        try:
            key = (Path(where).parent / KEY_FILE).read_bytes()
            self._conn = Connect(where, family="AF_UNIX", authkey=key)
        except OSError as err:
            raise ServerGoneError(f"no model server at {where}") from err
        self._lock = threading.Lock()
        self._facts: dict[str, str] | None = None

    def send(self, kind: str, *args: Any) -> None:
        """Ask the server for `kind` of `args`, its answer still to read."""
        message = pickle.dumps((kind, args), pickle.HIGHEST_PROTOCOL)
        try:
            self._conn.send_bytes(message)
        except OSError as err:
            raise ServerGoneError(
                f"the model server at {self.where} stopped"
            ) from err

    def receive(self) -> Any:
        """Return the answer to the call sent, raising the server's error."""
        try:
            status, value = pickle.loads(self._conn.recv_bytes())
        except (EOFError, OSError) as err:
            raise ServerGoneError(
                f"the model server at {self.where} stopped"
            ) from err
        if status == "error":
            raise value
        return value

    def call(self, kind: str, *args: Any) -> Any:
        """Return the server's answer to `kind` of `args`."""
        with self._lock:
            self.send(kind, *args)
            return self.receive()

    def facts(self) -> dict[str, str]:
        """Return the server's device precision and card name, once read."""
        if self._facts is None:
            self._facts = self.call("facts")
        return self._facts

    def memory(self) -> dict[str, float]:
        """Return the server's torch card memory (`gpulog.torch_memory`)."""
        out: dict[str, float] = self.call("memory")
        return out

    def close(self) -> None:
        """Close the connection."""
        self._conn.close()


_CLIENTS: dict[str, Client] = {}
"""This process's connection to each server, by its socket."""


def client() -> Client | None:
    """Return this worker's connection to its model server, None if none.

    The server `SERVER_ENV` names, connected at the first call.
    """
    where = os.environ.get(SERVER_ENV)
    if not where:
        return None
    if where not in _CLIENTS:
        _CLIENTS[where] = Client(where)
    return _CLIENTS[where]


def device_name(device: str) -> str:
    """Return the name of the CUDA card `device` forecasts on.

    A worker's server's card (`Client.facts`), so the worker never asks
    CUDA; else the card's own.
    """
    server = client()
    if server is not None:
        return server.facts()["gpu"]
    import torch

    return str(torch.cuda.get_device_name(device))


class Pipeline:
    """A worker's Chronos-3 pipeline: its model calls run in the server.

    It holds what a forecast reads of a pipeline beside its model calls:
    the model's quantile levels, its weights' identity
    (`cache_identity`, which keys the quantiles kept) and the model's
    output patch (`forecaster._whole_patches`), all the server's.
    """

    def __init__(self, checkpoint: Any, server: Client) -> None:
        info = server.call("info", checkpoint)
        self.checkpoint = checkpoint
        self.server = server
        self.quantiles: list[float] = info["quantiles"]
        self.cache_identity: str | None = info["cache_identity"]
        patch = info["output_patch_size"]
        self.model = (
            None
            if patch is None
            else SimpleNamespace(
                chronos_config=SimpleNamespace(output_patch_size=patch)
            )
        )

    def predict(
        self, groups: Sequence[Any], horizon: int, levels: np.ndarray
    ) -> list[Any]:
        """Return the groups' quantiles as `runtime._predict` gives them."""
        out: list[Any] = self.server.call(
            "predict", self.checkpoint, list(groups), horizon, levels
        )
        return out

    def window_quantiles(
        self,
        groups: Sequence[Any],
        horizon: int,
        windows: np.ndarray,
        levels: Any,
    ) -> list[Any]:
        """Return the groups' window totals (`chronos3.window_quantiles`)."""
        out: list[Any] = self.server.call(
            "windows", self.checkpoint, list(groups), horizon, windows, levels
        )
        return out


def _on_cpu(values: Sequence[Any]) -> list[Any]:
    """Return a call's tensors on the CPU, each its own copy, unchanged.

    A copy pickles its own values, not a whole batch it is a view of.
    """
    return [
        v.detach().cpu().clone() if hasattr(v, "detach") else v for v in values
    ]


def _sendable(err: BaseException) -> BaseException:
    """Return `err`, or a `RuntimeError` naming it if it does not pickle."""
    try:
        pickle.loads(pickle.dumps(err))
    except Exception:
        return RuntimeError(f"{type(err).__name__}: {err}")
    return err


class _Server:
    """The model server's process: its pipelines and the calls it runs."""

    def __init__(self, loader: Callable[[Any], Any]) -> None:
        self.loader = loader
        self.pipelines: dict[Any, Any] = {}

    def pipeline(self, checkpoint: Any) -> Any:
        """Return the pipeline of `checkpoint`, loaded once."""
        if checkpoint not in self.pipelines:
            self.pipelines[checkpoint] = self.loader(checkpoint)
        return self.pipelines[checkpoint]

    def answer(self, kind: str, args: tuple[Any, ...]) -> Any:
        """Return the answer to a call of `kind` with `args`."""
        from nowcastfoundation.backends import chronos3, runtime
        from nowcastutils import gpulog

        if kind == "facts":
            device = runtime.torch_device()
            gpu = ""
            if device.startswith("cuda"):
                import torch

                gpu = torch.cuda.get_device_name(device)
            return {
                "precision": runtime.inference_precision(device),
                "gpu": gpu,
            }
        if kind == "memory":
            return gpulog.torch_memory()
        pipeline = self.pipeline(args[0])
        if kind == "info":
            config = getattr(
                getattr(pipeline, "model", None), "chronos_config", None
            )
            return {
                "quantiles": [float(q) for q in pipeline.quantiles],
                "cache_identity": getattr(pipeline, "cache_identity", None),
                "output_patch_size": getattr(config, "output_patch_size", None),
            }
        if kind == "predict":
            groups, horizon, levels = args[1:]
            return _on_cpu(runtime._predict(pipeline, groups, horizon, levels))
        if kind == "windows":
            groups, horizon, windows, levels = args[1:]
            return _on_cpu(
                chronos3.window_quantiles(
                    pipeline, groups, horizon, windows, levels
                )
            )
        raise ValueError(f"the model server has no call {kind!r}")

    def run(self, listener: Any) -> None:
        """Answer each worker's calls, one at a time, until asked to stop.

        A thread a worker reads its calls into one queue, in the order
        they come; the calls run here, in this thread. A worker gone
        takes its connection's thread with it.
        """
        from nowcastfoundation.backends.runtime import free_cuda_cache

        calls: queue.Queue[tuple[Any, bytes]] = queue.Queue()

        def read(conn: Any) -> None:
            with contextlib.suppress(EOFError, OSError):
                while True:
                    calls.put((conn, conn.recv_bytes()))

        def accept() -> None:
            while True:
                try:
                    conn = listener.accept()
                except OSError:
                    return
                except Exception:
                    # A connection that failed its key.
                    continue
                threading.Thread(target=read, args=(conn,), daemon=True).start()

        threading.Thread(target=accept, daemon=True).start()
        while True:
            conn, data = calls.get()
            kind, args = pickle.loads(data)
            failed: BaseException | None = None
            value = None
            if kind != _STOP:
                try:
                    value = self.answer(kind, args)
                except Exception as err:
                    log.exception("model server: %s failed", kind)
                    # Without the traceback, which holds the call's tensors.
                    failed = _sendable(err.with_traceback(None))
            if failed is not None:
                # Out of the `except`, the tensors its traceback held are
                # gone, so the cache can free them.
                free_cuda_cache()
            reply = ("error", failed) if failed is not None else ("ok", value)
            with contextlib.suppress(OSError):
                conn.send_bytes(pickle.dumps(reply, pickle.HIGHEST_PROTOCOL))
            if kind == _STOP:
                return


def _loaded(checkpoint: Any) -> Any:
    """Return the pipeline of `checkpoint` as one process loads it."""
    from nowcastfoundation import forecaster

    return forecaster._chronos(checkpoint)


def _serve(
    where: str,
    ready: Any,
    parent: int,
    loader: Callable[[Any], Any] | None,
) -> None:
    """Run the model server at socket `where` (`serve`), in its process.

    It exits when its unit's process, `parent`, does.
    """
    from multiprocessing.connection import Listener

    from nowcastutils import workers

    os.environ.pop(SERVER_ENV, None)
    workers.watch_parent(parent)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    key = (Path(where).parent / KEY_FILE).read_bytes()
    with Listener(where, family="AF_UNIX", authkey=key) as listener:
        ready.set()
        _Server(loader or _loaded).run(listener)


@dataclass(frozen=True)
class Server:
    """A running model server (`serve`)."""

    address: str
    """Its socket."""

    process: Any
    """Its process."""


@contextlib.contextmanager
def serve(loader: Callable[[Any], Any] | None = None) -> Iterator[Server]:
    """Run a model server for this process's workers while the block runs.

    One process, started with this process's environment (its device,
    checkpoint and size), loads each pipeline a worker asks for once:
    `loader(checkpoint)`, by default `forecaster._chronos`. A worker
    started within the block, and this process, asks it for its model
    calls (`SERVER_ENV`, `client`), at the server's precision
    (`PRECISION`). At the end the server stops and its socket goes.

    Raises
    ------
    RuntimeError
        If the server does not start.
    """
    import multiprocessing
    import secrets

    from nowcastfoundation import forecaster
    from nowcastutils import workers

    folder = Path(tempfile.mkdtemp(prefix="chronos-server-"))
    where = str(folder / "socket")
    (folder / KEY_FILE).write_bytes(secrets.token_bytes(32))
    context = multiprocessing.get_context(workers.START_METHOD)
    ready = context.Event()
    process = context.Process(
        target=_serve,
        args=(where, ready, os.getpid(), loader),
        name="chronos-server",
        daemon=True,
    )
    before = {k: os.environ.get(k) for k in (SERVER_ENV, "PRECISION")}
    process.start()
    try:
        started = time.monotonic()
        while not ready.wait(0.1):
            if (
                not process.is_alive()
                or time.monotonic() - started > START_SECONDS
            ):
                raise RuntimeError(
                    f"the model server did not start ({process.exitcode})"
                )
        os.environ[SERVER_ENV] = where
        os.environ["PRECISION"] = client().facts()["precision"]  # type: ignore[union-attr]
        # This process's pipelines, if any, are the server's from now on.
        forecaster._chronos.cache_clear()
        log.info("model server %s at %s", process.pid, where)
        yield Server(where, process)
    finally:
        own = _CLIENTS.pop(where, None)
        if own is not None:
            with contextlib.suppress(ServerGoneError):
                own.call(_STOP)
            own.close()
        process.join(STOP_SECONDS)
        if process.is_alive():
            process.kill()
            process.join()
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        forecaster._chronos.cache_clear()
        shutil.rmtree(folder, ignore_errors=True)
