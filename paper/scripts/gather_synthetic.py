"""Join the synthetic runner's shards into one run's outputs.

    PYTHONPATH=. python scripts/gather_synthetic.py OUT SHARD...

Each SHARD is a shard's forecasts (`run_synthetic.py --shard`), with its
files beside it; OUT and its files are the whole run's, rows in its
order (`paperdata.synthetic.gather`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from paperdata.synthetic import gather


def main() -> None:
    """Join the shards."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    gather(args.shards, args.out)


if __name__ == "__main__":
    main()
