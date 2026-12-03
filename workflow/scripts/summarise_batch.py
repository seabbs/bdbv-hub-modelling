"""Write a simulation batch's dashboard summary, where the batch ran.

    summarise_batch.py SIMS SEED CACHE GRID

On a cluster the simulation batch's job runs this on its node once the
batch is written, so the dashboard server on the login node finds the
summary cached (`<DASHBOARD_ROOT>/dashboard/sims/<source>/<seed>.json`,
flowlib.dashboard.sims) and summarises nothing itself. A batch whose
files change later is summarised again by the server, as before.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib.dashboard import sims


def write(
    folder: Path | str,
    seed: int,
    cache: Path | str,
    layer_of: Mapping[str, str],
) -> None:
    """Cache batch `seed`'s summary under `cache`, as the index would.

    The source is the round or run whose `sims/` folder `folder` is.
    """
    folder = Path(folder)
    index = sims.Index(folder.parents[2], cache, layer_of)
    index._batch(folder.parent.name, folder / f"settings-{seed}.csv")


def main(argv: list[str] | None = None) -> int:
    """Write one batch's summary; never fail the batch that called it."""
    folder, seed, cache, grid = list(sys.argv[1:] if argv is None else argv)
    try:
        write(folder, int(seed), cache, sims.layers(grid))
    except Exception as err:  # the server summarises it instead
        print(f"no dashboard summary: {err!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
