"""steps/record_local.sh: a submission made outside CI goes on the ledger."""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "steps" / "record_local.sh"
WHO = ["-c", "user.name=t", "-c", "user.email=t@t"]
REF = "2026-12-12"
PR = "https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/193"
STATE = {
    "schema_version": 1,
    "rounds": {
        REF: {
            "status": "submitted",
            "code_commit": "aaa",
            "models": {
                "seabbs-foundation": {
                    "status": "failed",
                    "pr_url": "",
                    "produced_by": "",
                    "run": "https://github.com/o/r/actions/runs/1",
                    "code_commit": "aaa",
                    "archive": "",
                }
            },
        }
    },
}


def _git(*args: str, cwd: Path) -> str:
    out = subprocess.run(
        ["git", *WHO, *args], cwd=cwd, check=True, capture_output=True,
        text=True,
    )  # fmt: skip
    return out.stdout


def _origin(tmp_path: Path) -> Path:
    """A bare origin with a ledger branch, and a clone at `repo`."""
    origin = tmp_path / "origin.git"
    _git("init", "-q", "--bare", str(origin), cwd=tmp_path)
    seed = tmp_path / "seed"
    _git("clone", "-q", str(origin), str(seed), cwd=tmp_path)
    _git("checkout", "-q", "--orphan", "submission-ledger", cwd=seed)
    (seed / "state.json").write_text(json.dumps(STATE))
    _git("add", "-A", cwd=seed)
    _git("commit", "-q", "-m", "init", cwd=seed)
    _git("push", "-q", "origin", "submission-ledger", cwd=seed)
    _git("clone", "-q", str(origin), str(tmp_path / "repo"), cwd=tmp_path)
    return origin


def _gate(work: Path, action: str) -> None:
    gate = work / "gate"
    sub = gate / "selected" / "submission"
    sub.mkdir(parents=True)
    (gate / "provenance.json").write_text(
        json.dumps({"produced_by": "fine-tuned Chronos-2", "status": "ok"})
    )
    (gate / "pr-body.md").write_text("body\n")
    (sub / f"{REF}-seabbs-foundation.csv").write_text("a,b\n")
    (gate / "pr-outcome.json").write_text(
        json.dumps({"action": action, "pr_url": PR if action != "x" else ""})
    )


def _run(tmp_path: Path, action: str) -> subprocess.CompletedProcess[str]:
    work = tmp_path / "work"
    _gate(work, action)
    env = {
        **os.environ,
        "WORK": str(work),
        "CI_DIR": str(SCRIPT.parents[1]),
        "MODEL_ID": "seabbs-foundation",
        "REFERENCE_DATE": REF,
        "SOURCE_SHA": "bbb",
        "LEDGER_PUSH_WAIT": "0",
    }
    env.pop("GITHUB_OUTPUT", None)
    return subprocess.run(
        ["bash", str(SCRIPT)], cwd=tmp_path / "repo", env=env,
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip


def test_a_local_submission_is_recorded_with_its_pr(tmp_path: Path) -> None:
    origin = _origin(tmp_path)
    run = _run(tmp_path, "created")
    assert run.returncode == 0, run.stdout + run.stderr
    state = json.loads(
        _git("show", "submission-ledger:state.json", cwd=origin)
    )
    rec = state["rounds"][REF]["models"]["seabbs-foundation"]
    assert rec["status"] == "submitted"
    assert rec["pr_url"] == PR
    assert rec["produced_by"] == "fine-tuned Chronos-2"
    assert rec["run"] == ""
    assert rec["code_commit"] == "bbb"
    archive = f"archive/{REF}/local/seabbs-foundation"
    assert rec["archive"] == archive
    files = _git(
        "ls-tree", "-r", "--name-only", "submission-ledger", cwd=origin
    ).split()
    assert f"{archive}/provenance.json" in files
    assert f"{archive}/{REF}-seabbs-foundation.csv" in files
    table = _git("show", "submission-ledger:submissions.csv", cwd=origin)
    (row,) = list(csv.DictReader(io.StringIO(table)))
    assert row["hub_id"] == "seabbs-foundation"
    assert row["status"] == "submitted"
    assert row["pr_url"] == PR


def test_a_pr_that_was_not_opened_or_updated_records_nothing(
    tmp_path: Path,
) -> None:
    origin = _origin(tmp_path)
    before = _git("rev-parse", "submission-ledger", cwd=origin)
    run = _run(tmp_path, "skipped-merged")
    assert run.returncode == 0, run.stdout + run.stderr
    assert "not recorded" in run.stdout
    assert _git("rev-parse", "submission-ledger", cwd=origin) == before
