"""The hub reports build on demand, or whenever their inputs move."""

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


def _stub(folder: Path, name: str, body: str) -> None:
    path = folder / name
    path.write_text(f"#!/usr/bin/env bash\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def _watch(tmp_path, uv_exit=0, check=True, gh="exit 0", **env):
    bin_ = tmp_path / "bin"
    bin_.mkdir(parents=True)
    calls = tmp_path / "calls.txt"
    # Nothing has moved on the hub or GitHub: gh and the store say
    # nothing new.
    _stub(bin_, "gh", gh)
    _stub(bin_, "uv", f'echo "$@" >> {calls}; exit {uv_exit}')
    out = tmp_path / "root"
    (out / "hub" / "round").mkdir(parents=True)
    env = {
        **os.environ,
        "PATH": f"{bin_}:{os.environ['PATH']}",
        "ROOT": str(out),
        "ONCE": "true",
        **env,
    }
    out = subprocess.run(
        ["bash", "workflow/scripts/hub_watch.sh"],
        cwd=ROOT,
        env=env,
        check=check,
        capture_output=True,
        text=True,
    )
    if not check:
        return out
    return calls.read_text() if calls.exists() else ""


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_nothing_moved_builds_nothing(tmp_path):
    calls = _watch(tmp_path)
    assert "snakemake" not in calls


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_always_builds_both_reports(tmp_path):
    calls = _watch(tmp_path, ALWAYS="true")
    assert "hub_rounds" in calls
    assert "this_round" in calls


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_a_failed_build_fails_a_single_check(tmp_path):
    out = _watch(tmp_path, uv_exit=1, check=False, ALWAYS="true")
    assert out.returncode != 0
    # A failed first build does not stop the second.
    assert "hub_rounds failed" in out.stdout
    assert "this_round failed" in out.stdout
    assert "moved" not in out.stdout


# A stand-in for gh where the newest round's release holds FORECASTS.
_GH = """case "$*" in
  *matching-refs*) echo foundation-hub-submission-2026-12-26 ;;
  *releases/tags/foundation-hub-submission-2026-12-26*) echo "$FORECASTS" ;;
esac"""


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_a_round_forecast_added_to_the_release_builds_this_round(tmp_path):
    first = _watch(tmp_path / "a", gh=_GH, FORECASTS="")
    assert "this_round" in first
    root = tmp_path / "a" / "root"
    seen = root / "hub" / "round" / "foundation.txt"
    assert "2026-12-26" in seen.read_text()
    again = _watch(tmp_path / "b", gh=_GH, ROOT=str(root), FORECASTS="")
    assert "snakemake" not in again
    added = _watch(
        tmp_path / "c",
        gh=_GH,
        ROOT=str(root),
        FORECASTS="foundation-forecast-2026-12-20-k.json.gz 2026-12-22",
    )
    assert "this_round" in added
    assert "hub_rounds" not in added


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_the_round_forecast_record_exists_without_github(tmp_path):
    # this_round_inputs reads it, so a host with no answer still builds.
    calls = _watch(tmp_path)
    assert "snakemake" not in calls
    assert (tmp_path / "root" / "hub" / "round" / "foundation.txt").exists()
