"""Stage a verified checkpoint locally with the trainer's own `stage`.

    python workflow/scripts/publish_checkpoint.py CHECKPOINT OUT
    python workflow/scripts/publish_checkpoint.py --main RUN CHECKPOINT OUT

CHECKPOINT is a run's `n<N>/` folder. A checkpoint with the series bias
is staged as `chronos-slots-<hash>`, else `chronos-ft-<hash>`, and one
of the real-only run (`data: real`) as `realdata-ft-<hash>`: its
`sha256sums.txt` is written and its folder linked under the local root
(`nowcastutils.endpoints`), where readers find it before any release.
Safe to run again. OUT records the tag, the hash and the staged folder.
With `--main`, CHECKPOINT of the main fine-tuning run RUN (the paper's
`live_run`) becomes the one the fine-tuned models load: the local
`chronos-main` record names it (`fs.promote_main`), and OUT records it.
CHECKPOINT needs only its `settings.json` for that.

Nothing is uploaded: `task workflow:release-checkpoint` and
`task workflow:release-chronos-main` release on purpose
(workflow/scripts/release_endpoint.py).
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
    if sys.argv[1] == "--main":
        record = fs.promote_main(Path(sys.argv[3]), sys.argv[2])
        Path(sys.argv[4]).write_text(json.dumps(record) + "\n")
        return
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
