"""Relative symbolic links, made the same way on Linux and macOS.

BSD `ln` (macOS) has no `-r`, so the rules make their relative links
here. A link is relative from its own folder to its target, both with
their symbolic links resolved (as GNU ln's `-r` does), so the links still
resolve when ROOT moves. An existing link or file at the link's path is
replaced in one step.

    python3 workflow/flowlib/links.py TARGET LINK
    python3 workflow/flowlib/links.py TARGET... DIR/

With a folder (an existing one, or a path ending in `/`, made if
missing) each target is linked into it under its own name. Standard
library only, so any `python3` runs it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def relative_link(target: str | os.PathLike, link: str | os.PathLike) -> Path:
    """Link `link` to `target` by a relative path, replacing what is there."""
    link = Path(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    rel = os.path.relpath(
        os.path.realpath(target), os.path.realpath(link.parent)
    )
    tmp = link.with_name(f".{link.name}.{os.getpid()}.link")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(rel)
    tmp.replace(link)
    return link


def main(argv: list[str] | None = None) -> int:
    """Link each target to the link path, or into the folder given last."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    *targets, dest = args
    to = Path(dest)
    folder = dest.endswith("/") or (to.is_dir() and not to.is_symlink())
    if not folder and len(targets) > 1:
        print(f"links.py: {dest} is not a folder", file=sys.stderr)
        return 2
    for t in targets:
        relative_link(t, to / Path(t).name if folder else to)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
