"""The local dry run of the fine-tuned Chronos-2 track (#241)."""

import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "steps" / "foundation_dry.sh"


def test_the_script_parses() -> None:
    out = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True)
    assert out.returncode == 0, out.stderr


def test_it_is_always_a_dry_run_of_the_foundation_track() -> None:
    text = SCRIPT.read_text()
    # Never live, whatever the caller's environment: nothing is pushed
    # and no pull request is opened.
    assert "export DRY_RUN=true" in text
    assert "TRACK_MODEL=foundation" in text
    # The plausibility gate and the hub validation run, on a hub clone.
    assert "VALIDATE=true" in text
    assert "HUB_PATH=" in text
