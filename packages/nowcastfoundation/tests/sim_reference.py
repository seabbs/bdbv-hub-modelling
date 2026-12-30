"""Simulate a few one-simulation batches, for the reference comparison.

`test_simulator_reference` runs this file twice, in subprocesses: once
with the working tree's packages and once with a reference commit's
packages first on `PYTHONPATH`, so each side imports its own simulator
and reads its own grid file.

    python sim_reference.py GRID OUT WEEKS SEED [SEED ...]

writes each seed's one-simulation batch into OUT, as the simulate rule
does (`simulate_batch`), and `OUT/done` last.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Each seed's first design, drawn at 8 weeks, together covers every level
# of every grid factor and every component of the five time-varying
# processes (`rt_change`, `ascertainment_change`, `incubation_change`,
# `delay_change`, `quality_change`), by a greedy cover of seeds 100 to
# 3099 at the grid of 2026-12-30. A simulation whose first design gives no
# cases draws another, so the cover is of the first draws.
SEEDS = (1578, 1882, 2495, 3034, 2045, 977, 101, 212, 252)
WEEKS = 8

VOLATILE = ("seconds", "host")
"""Settings columns that differ between runs of the same code. Columns
ending in `_version` (the package stack) are left out too."""


def main(argv: list[str]) -> None:
    """Simulate each seed's one-simulation batch."""
    from nowcastfoundation.simulator import simulate_batch

    grid, out, weeks, *seeds = argv
    out_dir = Path(out)
    for seed in seeds:
        simulate_batch(grid, int(seed), 1, out_dir, weeks=int(weeks))
    (out_dir / "done").write_text("\n".join(seeds) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
