"""Ready the trainer's folder for one training segment.

    prepare_segment.py TRAIN [--prev DIR --prev-n N] [--n N] [--check]

Puts the state the segment resumes from in TRAIN/state
(`flowlib.segments.resume_state`). `--n` is the segment's own prefix: a
state already there without checkpoint n is set aside and the segment
retrains. `--check` prints what it would do
and changes nothing (`flowlib.segments.resume_kind`), as
workflow/scripts/update_run.py asks a candidate head.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import segments


def main() -> None:
    """Ready the segment's folder."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("--prev", type=Path)
    p.add_argument("--prev-n", type=int)
    p.add_argument("--n", type=int)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    act = segments.resume_kind if a.check else segments.resume_state
    print("state:", act(a.train / "state", a.prev, a.prev_n, a.n))


if __name__ == "__main__":
    main()
