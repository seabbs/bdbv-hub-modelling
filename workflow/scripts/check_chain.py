"""Check a run's final checkpoint against the chain's first run's.

    check_chain.py SETTINGS [REFERENCE]

Exits 1 naming what differs in code or precision (`flowlib.chain`).
Without REFERENCE, or where it is not saved yet, or for the first run
itself, there is nothing to check. Standard library only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowlib import chain


def main(argv: list[str]) -> int:
    """Check `argv[0]` against `argv[1]`; return the exit code."""
    if len(argv) < 2 or not argv[1] or not Path(argv[1]).is_file():
        return 0
    settings, reference = (Path(a) for a in argv[:2])
    if settings.resolve() == reference.resolve():
        return 0
    found = chain.problems(
        json.loads(reference.read_text()), json.loads(settings.read_text())
    )
    for line in found:
        print(f"{settings}: {line} (against {reference})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
