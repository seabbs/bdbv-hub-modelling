"""Reconciling the ledger with the hub's merged pull requests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeRunner

from bdbvsubmission.build_pr_body import marker
from bdbvsubmission.reconcile_ledger import (
    find_pr,
    hub_file,
    main,
    model_label,
    reconcile,
)

REF = "2026-12-12"
HUB_PR = "https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/"
RUN = "https://github.com/seabbs/bdbv-hub-modelling/actions/runs/1"
SHA = "38c48423a3eb8630bfc17a48764b5c250a2a884e"


def pr(
    number: int,
    *,
    body: str = "",
    files: tuple[str, ...] = (),
    merged: str = "2026-12-09T00:40:57Z",
) -> dict[str, Any]:
    return {
        "number": number,
        "url": f"{HUB_PR}{number}",
        "body": body,
        "files": [{"path": f} for f in files],
        "mergedAt": merged,
    }


def ledger() -> dict[str, Any]:
    failed = {
        "status": "failed",
        "pr_url": "",
        "produced_by": "",
        "run": RUN,
        "code_commit": SHA,
        "archive": f"archive/{REF}/1/chronos",
    }
    renewal = {
        "status": "submitted",
        "pr_url": f"{HUB_PR}191",
        "produced_by": "renewal model",
        "run": RUN,
        "code_commit": SHA,
        "archive": f"archive/{REF}/1",
    }
    return {
        "rounds": {
            REF: {
                "status": "submitted",
                "code_commit": SHA,
                "models": {
                    "seabbs-foundation": failed,
                    "seabbs-renewal": renewal,
                },
            }
        }
    }


FOUNDATION = pr(
    193,
    body=(
        f"{marker('seabbs-foundation', REF)}\nSubmission of x.\n\n"
        "Model: fine-tuned Chronos-2 (`foundation`).\n"
    ),
    files=(f"model-output/seabbs-foundation/{REF}-seabbs-foundation.csv",),
)


def test_a_pr_is_found_by_its_marker() -> None:
    found = pr(193, body=marker("seabbs-foundation", REF))
    other = pr(191, body=marker("seabbs-renewal", REF))
    assert find_pr([other, found], "seabbs-foundation", REF) == found


def test_a_pr_with_no_marker_is_found_by_its_hub_file() -> None:
    found = pr(175, files=(hub_file("seabbs-foundation", REF),))
    assert find_pr([found], "seabbs-foundation", REF) == found
    assert find_pr([found], "seabbs-foundation", "2026-12-05") is None


def test_the_latest_merged_pr_is_taken() -> None:
    old = pr(1, body=marker("m", REF), merged="2026-12-08T00:00:00Z")
    new = pr(2, body=marker("m", REF), merged="2026-12-09T00:00:00Z")
    assert find_pr([old, new], "m", REF) == new


@pytest.mark.parametrize(
    ("body", "label"),
    [
        ("Model: fine-tuned Chronos-2 (`foundation`).", "fine-tuned Chronos-2"),
        ("Model: random walk on a nowcast.", "random walk on a nowcast"),
        (
            "Model: renewal (`main`), because bvd was ruled out.",
            "renewal",
        ),
        (
            "Model: renewal (`bvd`), the first model in our chain and the "
            "first to clear its checks.",
            "renewal",
        ),
        ("No model line here.", ""),
    ],
)
def test_the_model_label_is_read_from_the_body(body: str, label: str) -> None:
    assert model_label(f"intro\n\n{body}\n\nmore") == label


def test_a_failed_model_with_a_merged_pr_is_recorded_as_submitted() -> None:
    new, changes = reconcile(ledger(), [REF], None, [FOUNDATION])
    rec = new["rounds"][REF]["models"]["seabbs-foundation"]
    assert rec["status"] == "submitted"
    assert rec["pr_url"] == f"{HUB_PR}193"
    assert rec["produced_by"] == "fine-tuned Chronos-2"
    # Not produced by the ledger's run: no run, and no gate archive.
    assert rec["run"] == ""
    assert rec["archive"] == ""
    assert rec["code_commit"] == SHA
    assert [(c.model_id, c.action) for c in changes] == [
        ("seabbs-foundation", "recorded"),
        ("seabbs-renewal", "already submitted"),
    ]
    # The renewal record is left as it was.
    assert (
        new["rounds"][REF]["models"]["seabbs-renewal"]
        == (ledger()["rounds"][REF]["models"]["seabbs-renewal"])
    )


def test_produced_by_can_be_given() -> None:
    found = pr(175, files=(hub_file("seabbs-foundation", REF),))
    new, _ = reconcile(
        ledger(),
        [REF],
        ["seabbs-foundation"],
        [found],
        produced_by="fine-tuned Chronos-2",
    )
    rec = new["rounds"][REF]["models"]["seabbs-foundation"]
    assert rec["produced_by"] == "fine-tuned Chronos-2"
    assert rec["pr_url"] == f"{HUB_PR}175"


def test_a_model_with_no_merged_pr_is_left_alone() -> None:
    new, changes = reconcile(ledger(), [REF], ["seabbs-foundation"], [])
    assert new == ledger()
    assert [c.action for c in changes] == ["no merged hub PR"]


def test_a_model_missing_from_the_ledger_is_added() -> None:
    found = pr(200, body=marker("seabbs-rwnowcast", REF))
    new, _ = reconcile(ledger(), [REF], ["seabbs-rwnowcast"], [found])
    rec = new["rounds"][REF]["models"]["seabbs-rwnowcast"]
    assert rec["status"] == "submitted"
    assert rec["code_commit"] == SHA


def test_the_cli_reads_the_bot_s_merged_prs_and_writes_the_ledger(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "state.json"
    path.write_text(json.dumps(ledger()))
    r = FakeRunner(real_git=False)
    r.on(["gh", "pr", "list"], json.dumps([FOUNDATION]))
    assert main(["--state", str(path), "--round", REF], runner=r) == 0
    (call,) = r.gh_calls()
    assert call[call.index("--state") + 1] == "merged"
    assert call[call.index("--author") + 1] == "seabbs-bot"
    assert call[call.index("-R") + 1] == "InsightNet-US/BDBV-Modeling-Hub"
    state = json.loads(path.read_text())
    rec = state["rounds"][REF]["models"]["seabbs-foundation"]
    assert rec["status"] == "submitted"
    out = capsys.readouterr().out
    assert f"| {REF} | seabbs-foundation | recorded | {HUB_PR}193 |" in out
