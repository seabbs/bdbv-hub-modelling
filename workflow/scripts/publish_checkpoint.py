"""Stage a verified checkpoint locally with the trainer's own `stage`.

    python workflow/scripts/publish_checkpoint.py CHECKPOINT OUT

CHECKPOINT is a run's `n<N>/` folder. It is staged as `checkpoint-<spec>`
(`nowcastfoundation.forecaster.staged_name`): `checkpoint-slots-<hash>`
with the series bias, else `checkpoint-<hash>`, and one of the real-only
run (`data: real`) as `checkpoint-<hash>`. Its `sha256sums.txt` is
written and its folder linked under the local root
(`nowcastutils.endpoints`), where readers find it before any release.
Safe to run again. OUT records the tag, the hash and the staged folder.

Nothing is uploaded: `task workflow:release-checkpoint` releases a run's
reported checkpoint on purpose (workflow/scripts/release_endpoint.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from nowcastfoundation.finetune import realdata
from nowcastfoundation.finetune import stream as fs
from nowcastfoundation.forecaster import checkpoint_spec
from nowcastutils import endpoints


def main() -> None:
    """Stage the checkpoint in `sys.argv[1]`, recording it in argv[2]."""
    where, out = Path(sys.argv[1]), Path(sys.argv[2])
    settings = json.loads((where / "settings.json").read_text())
    key = settings["hash"]
    if realdata.is_real(settings):
        # The real-only run's checkpoint, `foundation_real`'s.
        tag = realdata.stage(where)
    else:
        tag = fs.stage(where, checkpoint_spec(settings))
    local = str(endpoints.local_dir(tag))
    out.write_text(json.dumps({"tag": tag, "hash": key, "local": local}) + "\n")


if __name__ == "__main__":
    main()
