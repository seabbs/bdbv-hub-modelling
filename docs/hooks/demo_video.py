# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""MkDocs hook: play the demo's video from the site's own copy.

The published video and its still are in the demo's Space, and are too
large to commit. Each build downloads them and serves them at
`assets/demo/`. A page that holds `<!-- demo-video -->` shows the player.
Without the download the player uses the Space's address, so a build does
not fail while Hugging Face cannot be reached.
"""

from __future__ import annotations

import hashlib
import posixpath
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
KEPT = ROOT / "output" / "demo-site"
PUBLISHED = (
    "https://huggingface.co/spaces/seabbs/chronos-3-nowcast/resolve/main/media/"
)
FILES = ("nowcast-demo.mp4", "nowcast-demo.png")
FOLDER = "assets/demo"
MARKER = "<!-- demo-video -->"

_versions: dict[str, str] = {}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read()


def on_pre_build(config: Any) -> None:
    """Download the published files, or leave the site to link them."""
    del config
    _versions.clear()
    found = {}
    try:
        for name in FILES:
            found[name] = _get(PUBLISHED + name)
    except OSError as err:
        print(
            "::warning::the demo's video could not be downloaded, so the "
            f"site plays it from Hugging Face: {err}"
        )
        return
    KEPT.mkdir(parents=True, exist_ok=True)
    for name, data in found.items():
        (KEPT / name).write_bytes(data)
        _versions[name] = hashlib.sha256(data).hexdigest()[:8]


def _file(config: Any, uri: str, path: str) -> Any:
    from mkdocs.structure.files import File

    return File.generated(config, uri, abs_src_path=path)


def on_files(files: Any, config: Any) -> Any:
    """Add the downloaded files to the site."""
    for name in _versions:
        files.append(_file(config, f"{FOLDER}/{name}", str(KEPT / name)))
    return files


def _address(name: str, page: str) -> str:
    if name not in _versions:
        return PUBLISHED + name
    here = posixpath.relpath(f"{FOLDER}/{name}", page or ".")
    return f"{here}?v={_versions[name]}"


def on_page_markdown(markdown: str, page: Any, **_: Any) -> str:
    """Put the player where a page asks for it."""
    video, still = (_address(name, page.url) for name in FILES)
    return markdown.replace(
        MARKER,
        '<video class="demo-video" controls playsinline preload="metadata" '
        f'poster="{still}" aria-label="Video of the demo">'
        f'<source src="{video}" type="video/mp4"></video>',
    )
