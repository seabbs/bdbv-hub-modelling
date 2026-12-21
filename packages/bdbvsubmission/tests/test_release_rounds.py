"""Round releases: when a round is released and what the release says."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeRunner

from bdbvsubmission.release_rounds import FOOTER, Plan, main, plan

REF = "2026-11-07"
PR_A = "https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/95"
PR_B = "https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/94"
RUN = "https://github.com/seabbs/bdbv-hub-modelling/actions/runs/41691221605"
SHA = "16340ee3556f578b7482d79f98657e7611b60b7a"
AFTER = dt.datetime(2026, 11, 6, tzinfo=dt.UTC)
DURING = dt.datetime(2026, 11, 2, tzinfo=dt.UTC)


def model(pr: str, produced_by: str) -> dict[str, str]:
    return {
        "status": "submitted",
        "pr_url": pr,
        "run": RUN,
        "produced_by": produced_by,
        "code_commit": SHA,
    }


STATE = {
    "rounds": {
        REF: {
            "status": "submitted",
            "models": {
                "seabbs-rwnowcast": model(PR_B, "random walk on a nowcast"),
                "seabbs-renewal": model(PR_A, "renewal model"),
            },
        }
    }
}


def states(**by_pr: str) -> dict[str, str]:
    return {PR_A: "MERGED", PR_B: "MERGED"} | by_pr


def plan_with(
    now: dt.datetime = AFTER,
    pr: dict[str, str] | None = None,
    tags: tuple[str, ...] | set[str] = (),
) -> Plan:
    pr = pr or states()
    return plan(STATE, now, pr.__getitem__, lambda t: t in tags)[0]


def test_a_closed_round_with_every_pr_done_is_released() -> None:
    p = plan_with(pr=states(**{PR_B: "CLOSED"}))
    assert p.release is not None
    assert p.release.tag == f"round-{REF}"
    assert p.release.title == f"BDBV Hub round {REF}"
    assert p.release.target == SHA
    notes = p.release.notes
    assert notes.index("seabbs-renewal") < notes.index("seabbs-rwnowcast")
    assert "| seabbs-renewal | renewal model |" in notes
    assert f"[#95]({PR_A}) | merged |" in notes
    assert f"[#94]({PR_B}) | closed |" in notes
    assert f"[41691221605]({RUN})" in notes
    assert notes.rstrip().endswith(FOOTER)


def test_an_open_window_is_not_released() -> None:
    assert plan_with(now=DURING).release is None


def test_an_open_pr_holds_the_release() -> None:
    p = plan_with(pr=states(**{PR_B: "OPEN"}))
    assert p.release is None
    assert PR_B in p.reason


def test_an_existing_tag_is_skipped() -> None:
    p = plan_with(tags={f"round-{REF}"})
    assert p.release is None
    assert "exists" in p.reason


def test_the_round_commit_is_preferred_to_the_models() -> None:
    state = json.loads(json.dumps(STATE))
    state["rounds"][REF]["code_commit"] = "abc"
    p = plan(state, AFTER, states().__getitem__, lambda _t: False)[0]
    assert p.release is not None
    assert p.release.target == "abc"


def ledger(tmp_path: Path) -> Path:
    path = tmp_path / "state.json"
    path.write_text(json.dumps(STATE))
    return path


def runner(pr_state: str = "MERGED") -> FakeRunner:
    r = FakeRunner(real_git=False)
    r.on(["gh", "pr", "view"], f"{pr_state}\n")
    r.on(["gh", "api"], "", code=1)  # no tag yet
    r.on(["gh", "release", "create"], "")
    return r


def args(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--state", str(ledger(tmp_path)),
        "--repo", "seabbs/bdbv-hub-modelling",
        "--now", AFTER.isoformat(),
        *extra,
    ]  # fmt: skip


def creates(r: FakeRunner) -> list[list[str]]:
    return [c for c in r.gh_calls() if c[:3] == ["gh", "release", "create"]]


def test_a_dry_run_only_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r = runner()
    assert main(args(tmp_path, "--dry-run"), runner=r) == 0
    assert creates(r) == []
    assert f"would release round-{REF} at {SHA}" in capsys.readouterr().out


def test_a_live_run_creates_the_release_once(tmp_path: Path) -> None:
    r = runner()
    main(args(tmp_path), runner=r)
    (call,) = creates(r)
    assert call[3] == f"round-{REF}"
    assert call[call.index("--target") + 1] == SHA
    assert "--latest=false" in call


def test_nothing_is_created_while_a_pr_is_open(tmp_path: Path) -> None:
    r = runner("OPEN")
    main(args(tmp_path), runner=r)
    assert creates(r) == []


# A model submitted outside CI, added to the ledger after the release.
PR_C = "https://github.com/InsightNet-US/BDBV-Modeling-Hub/pull/96"
LOCAL = {
    "status": "submitted",
    "pr_url": PR_C,
    "run": "",
    "produced_by": "fine-tuned Chronos-2",
    "code_commit": SHA,
    "archive": "",
}


def with_local() -> dict[str, Any]:
    state: dict[str, Any] = json.loads(json.dumps(STATE))
    state["rounds"][REF]["models"]["seabbs-foundation"] = LOCAL
    return state


def released_notes() -> str:
    """The notes the round was released with, before the local model."""
    p = plan_with()
    assert p.release is not None
    return p.release.notes


def update_plan(
    body: str, assets: tuple[str, ...] = (), rounds: list[str] | None = None
) -> list[Plan]:
    return plan(
        with_local(),
        AFTER,
        states(**{PR_C: "MERGED"}).__getitem__,
        lambda _t: True,
        release_view=lambda _t: (body, assets),
        rounds=rounds,
    )


def test_a_released_round_that_gains_a_model_is_updated() -> None:
    (p,) = update_plan(released_notes())
    assert p.release is not None
    assert p.release.update
    assert p.release.tag == f"round-{REF}"
    notes = p.release.notes
    assert "| seabbs-foundation | fine-tuned Chronos-2 | local |" in notes
    assert f"[#96]({PR_C}) | merged |" in notes
    assert "| seabbs-renewal | renewal model |" in notes
    # The model has no run pack, so its hub file is attached.
    (asset,) = p.release.assets
    assert asset.name == f"{REF}-seabbs-foundation.csv"
    assert asset.path == (
        f"model-output/seabbs-foundation/{REF}-seabbs-foundation.csv"
    )
    assert asset.pr_url == PR_C


def test_the_results_section_is_kept_on_update() -> None:
    results = "## Results\n\nEvery model's results.\n"
    (p,) = update_plan(released_notes() + "\n" + results)
    assert p.release is not None
    assert p.release.notes.endswith(results)
    assert p.release.notes.count("## Results") == 1


def test_a_release_whose_notes_match_the_ledger_is_left() -> None:
    (p,) = update_plan(released_notes())
    assert p.release is not None
    name = f"{REF}-seabbs-foundation.csv"
    (q,) = update_plan(p.release.notes, assets=(name,))
    assert q.release is None
    assert "up to date" in q.reason


def test_only_the_rounds_asked_for_are_planned() -> None:
    assert update_plan(released_notes(), rounds=["2026-11-14"]) == []


def update_runner(body: str) -> FakeRunner:
    r = FakeRunner(real_git=False)
    r.on(["gh", "pr", "view"], "MERGED\n")
    r.on(["gh", "api"], "")  # the tag exists
    r.on(["gh", "release", "view"], json.dumps({"body": body, "assets": []}))
    r.on(["gh", "pr", "view", PR_C, "--json", "mergeCommit"], "abc123\n")
    r.on(["gh", "api", "-H"], "the,hub,file\n")
    r.on(["gh", "release", "edit"], "")
    r.on(["gh", "release", "upload"], "")
    return r


def update_args(tmp_path: Path, *extra: str) -> list[str]:
    path = tmp_path / "state.json"
    path.write_text(json.dumps(with_local()))
    return [
        "--state", str(path),
        "--repo", "seabbs/bdbv-hub-modelling",
        "--now", AFTER.isoformat(),
        "--update",
        *extra,
    ]  # fmt: skip


def test_an_update_edits_the_notes_and_never_moves_the_tag(
    tmp_path: Path,
) -> None:
    r = update_runner(released_notes())
    assert main(update_args(tmp_path), runner=r) == 0
    assert creates(r) == []
    (edit,) = [c for c in r.gh_calls() if c[:3] == ["gh", "release", "edit"]]
    assert edit[3] == f"round-{REF}"
    assert "--target" not in edit and "--tag" not in edit
    assert "seabbs-foundation" in edit[edit.index("--notes") + 1]
    # The hub file at the PR's merge commit goes on the release.
    (fetch,) = [c for c in r.gh_calls() if c[:3] == ["gh", "api", "-H"]]
    assert fetch[-1] == (
        "repos/InsightNet-US/BDBV-Modeling-Hub/contents/model-output/"
        f"seabbs-foundation/{REF}-seabbs-foundation.csv?ref=abc123"
    )
    (upload,) = [
        c for c in r.gh_calls() if c[:3] == ["gh", "release", "upload"]
    ]
    assert upload[3] == f"round-{REF}"
    assert Path(upload[4]).name == f"{REF}-seabbs-foundation.csv"
    assert Path(upload[4]).read_text() == "the,hub,file\n"
    assert "--clobber" in upload


def test_an_update_dry_run_only_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r = update_runner(released_notes())
    main(update_args(tmp_path, "--dry-run"), runner=r)
    assert not [c for c in r.gh_calls() if c[2] in ("edit", "upload")]
    out = capsys.readouterr().out
    assert f"would update round-{REF}" in out
    assert f"would attach {REF}-seabbs-foundation.csv" in out


def test_without_update_an_existing_release_is_not_read(
    tmp_path: Path,
) -> None:
    r = update_runner(released_notes())
    args = [a for a in update_args(tmp_path) if a != "--update"]
    main(args, runner=r)
    assert not [c for c in r.gh_calls() if c[:3] == ["gh", "release", "view"]]
