"""Cut blocks saved once, keyed by everything they were cut from.

Runs that cut the same simulations with the same settings and code get
the same blocks, so a store shared by them (`--block-store`) holds one
copy: `<kind>-<hash>.pkl.gz` beside its key, `<kind>-<hash>.json`, where
the hash is of the key. Blocks are pickled through gzip at level 1,
which shrinks them many times over, and load as a stream, so loading
needs no more memory than the blocks themselves.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import pickle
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
    """Return `key`'s blocks of `kind` from `store`, None if not there."""
    return load(paths(store, kind, key)[0]) if has(store, kind, key) else None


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
    return path
