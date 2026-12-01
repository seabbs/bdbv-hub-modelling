"""Release a hub round's fine-tuned checkpoint.

`task workflow:release-hub-checkpoint` runs:

    python workflow/scripts/release_hub_checkpoint.py --round DATE
        [--run RUN] [--checkpoint n<N>|HASH] [--replace] [--dry-run]

Publishes the checkpoint as the release
`foundation-hub-submission-<DATE>`, which that round's foundation
submission loads (`nowcastfoundation.hub_release`). By default the main
run's (`live_run` in paper/workflow/config.yaml) newest saved checkpoint
under this machine's ROOT. A round's existing release is refused unless
`--replace`. No workflow step calls this.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))

from flowlib import localconfig, runs  # noqa: E402

from nowcastfoundation import hub_release  # noqa: E402
from nowcastutils import endpoints  # noqa: E402


def main(argv: list[str]) -> int:
    """Release one round's checkpoint; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", required=True, help="reference date")
    parser.add_argument("--run", default=None, help="default: live_run")
    parser.add_argument("--checkpoint", default=None, help="n<N> or hash")
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = runs.with_paper_config(runs.load_config())
    live = config["live_run"]
    run = args.run or live
    found = runs.resolve(config, localconfig.read())
    if run not in found:
        raise SystemExit(
            f"--run must be one of {', '.join(found)}, not {run!r}"
        )
    try:
        where = hub_release.choose(found[run].train, args.checkpoint)
    except LookupError as err:
        raise SystemExit(str(err)) from err
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()  # fmt: skip
    print(f"releasing {where} (run {run}) for the {args.round} round")
    try:
        tag = hub_release.release_round(
            args.round, where, run, commit=commit, main=run == live,
            replace=args.replace, dry_run=args.dry_run,
        )  # fmt: skip
    except endpoints.ReleaseExistsError:
        return 1
    print(f"{'dry run: ' if args.dry_run else ''}{tag} released")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
