"""Score a host's scoring shards on this machine (flowlib.scorehere).

    python3 workflow/scripts/score_here.py run --host NAME [--run RUN]
        [--what heldout,germany,ebola,validation] [--checkpoints 100,200]
        [--variant V] [--jobs N] [--until HH:MM | --overnight] [--awake]
    python3 workflow/scripts/score_here.py status --host NAME [...]
    python3 workflow/scripts/score_here.py stop --host NAME

Run by `task workflow:score-here`, `score-here-status` and
`score-here-stop`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flowlib import scorehere

if __name__ == "__main__":
    sys.exit(scorehere.main())
