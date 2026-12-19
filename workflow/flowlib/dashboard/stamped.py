"""Values computed from files, kept one per file while it is unchanged.

A served dashboard runs for days while its files are rewritten: a cache
keyed by a file and its time would keep every version. Here each file
(or pair of files) keeps one entry, its value for the stamp (time, size)
it was computed at, replaced when the stamp changes.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, MutableMapping
from typing import Any, TypeVar

T = TypeVar("T")


def get(
    cache: MutableMapping[Hashable, tuple[Any, Any]],
    key: Hashable,
    stamp: Any,
    compute: Callable[[], T],
) -> T:
    """Return `key`'s value for `stamp`, computed again when it changes."""
    hit = cache.get(key)
    if hit is None or hit[0] != stamp:
        hit = (stamp, compute())
        cache[key] = hit
    return hit[1]
