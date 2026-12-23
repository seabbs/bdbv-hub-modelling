"""Cut blocks saved once, keyed by everything they were cut from.

Runs that cut the same simulations with the same settings and code get
the same blocks, so a store shared by them (`--block-store`) holds one
copy: `<kind>-<hash>.pkl.gz` beside its key, `<kind>-<hash>.json`, where
the hash is of the key. Blocks are pickled through gzip at level 1,
which shrinks them many times over, and load as a stream, so loading
needs no more memory than the blocks themselves. A run cutting blocks
claims them first (`claim`, `<kind>-<hash>.lock`), so runs started
together cut each once.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
import re
import socket
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GZIP_MAGIC = b"\x1f\x8b"
"""The first bytes of a gzip file."""


def canonical(key: dict[str, Any]) -> Any:
    """Return `key` as it reads back from JSON, so keys compare equal."""
    return json.loads(json.dumps(key))


def digest(key: dict[str, Any]) -> str:
    """Return the hash naming a key's blocks in a store."""
    text = json.dumps(canonical(key), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def dump(obj: Any, path: Path) -> None:
    """Pickle `obj` to `path` through gzip, replacing it whole."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


class _AsList:
    """Items that pickle as a list of them, taken one at a time."""

    def __init__(self, items: Iterable[Any]) -> None:
        self.items = items

    def __reduce__(self) -> tuple[Any, ...]:
        return list, (), None, iter(self.items)


def dump_list(items: Iterable[Any], path: Path) -> None:
    """Pickle `items` to `path` as `dump` does a list, one at a time.

    An item is written before the next few are taken and none is kept, so
    it needs the memory of a few. The same items give the same bytes:
    the file holds neither its name nor its time.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with (
            tmp.open("wb") as f,
            gzip.GzipFile("", "wb", compresslevel=1, fileobj=f, mtime=0) as g,
        ):
            # Protocol 5 writes an array and a view of the same values
            # differently; 4 does not.
            pickler = pickle.Pickler(g, protocol=4)
            # No memo, which would keep every item until the last.
            pickler.fast = True
            pickler.dump(_AsList(items))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path: Path) -> Any:
    """Return what is pickled at `path`, through gzip or not."""
    with path.open("rb") as f:
        compressed = f.read(2) == GZIP_MAGIC
        f.seek(0)
        if not compressed:
            return pickle.load(f)
        with gzip.GzipFile(fileobj=f) as g:
            return pickle.load(g)


def paths(store: Path, kind: str, key: dict[str, Any]) -> tuple[Path, Path]:
    """Return the blocks file and key file of `key`'s `kind` in `store`."""
    name = f"{kind}-{digest(key)}"
    return store / f"{name}.pkl.gz", store / f"{name}.json"


def has(store: Path, kind: str, key: dict[str, Any]) -> bool:
    """Return whether `store` holds `key`'s blocks of `kind`."""
    path, saved = paths(store, kind, key)
    if not (path.is_file() and saved.is_file()):
        return False
    return bool(json.loads(saved.read_text()) == canonical(key))


def get(store: Path, kind: str, key: dict[str, Any]) -> Any | None:
    """Return `key`'s blocks of `kind` from `store`, None if not there.

    Blocks that do not read in full are not there, so they are cut again.
    """
    if not has(store, kind, key):
        return None
    try:
        return load(paths(store, kind, key)[0])
    except (EOFError, OSError, pickle.UnpicklingError, zlib.error):
        return None


def put(store: Path, kind: str, key: dict[str, Any], obj: Any) -> Path:
    """Save `key`'s blocks of `kind` in `store`; return their file.

    The key is written after the blocks, so a key means whole blocks.
    """
    store.mkdir(parents=True, exist_ok=True)
    path, saved = paths(store, kind, key)
    dump(obj, path)
    tmp = saved.with_name(f"{saved.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(canonical(key)))
    tmp.replace(saved)
    unclaim(store, kind, key)
    return path


def lock_path(store: Path, kind: str, key: dict[str, Any]) -> Path:
    """Return the claim file of `key`'s blocks of `kind` in `store`."""
    return store / f"{kind}-{digest(key)}.lock"


def _owner() -> str:
    return f"{socket.gethostname()} {os.getpid()}"


def _alive(owner: str) -> bool:
    """Return whether the run named in a claim may still be cutting.

    A run on another host is taken to be alive.
    """
    host, _, pid = owner.partition(" ")
    if host != socket.gethostname() or not pid.isdigit():
        return host != socket.gethostname()
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def claim(store: Path, kind: str, key: dict[str, Any]) -> bool:
    """Claim the cutting of `key`'s blocks; return whether this run has it.

    A claim of a run that has exited on this host is taken over.
    """
    store.mkdir(parents=True, exist_ok=True)
    lock = lock_path(store, kind, key)
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = lock.read_text().strip()
            except FileNotFoundError:
                continue
            if owner == _owner():
                return True
            if _alive(owner):
                return False
            lock.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            f.write(_owner())
        return True
    return False


def unclaim(store: Path, kind: str, key: dict[str, Any]) -> None:
    """End this run's claim of `key`'s blocks of `kind`, if it holds one."""
    lock = lock_path(store, kind, key)
    try:
        if lock.read_text().strip() == _owner():
            lock.unlink()
    except FileNotFoundError:
        pass


TMP = re.compile(r"\.(\d+)\.tmp$")
"""A file being written by the run with that pid (`dump`, `put`)."""


def sweep(store: Path) -> None:
    """Remove files left part-written by runs that have exited."""
    if not store.is_dir():
        return
    host = socket.gethostname()
    for path in store.iterdir():
        found = TMP.search(path.name)
        if found and not _alive(f"{host} {found[1]}"):
            path.unlink(missing_ok=True)
