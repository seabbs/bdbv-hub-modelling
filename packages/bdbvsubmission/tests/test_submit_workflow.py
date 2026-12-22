"""The submission workflow's wiring of the hub models it may submit."""

from __future__ import annotations

import itertools
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[3]


def test_only_the_chronos_job_submits_chronos_and_only_when_on() -> None:
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    prepare = jobs["prepare"]["outputs"]
    assert prepare["chronos"] == "${{ steps.tracks.outputs.chronos }}"
    assert prepare["chronos_model"] == (
        "${{ steps.tracks.outputs.chronos_model }}"
    )
    job = jobs["chronos"]
    assert "needs.prepare.outputs.chronos == 'true'" in job["if"]
    track = next(s for s in job["steps"] if s.get("id") == "track")
    assert track["run"] == "packages/bdbvsubmission/steps/track.sh"
    assert track["env"]["TRACK_MODEL"] == (
        "${{ needs.prepare.outputs.chronos_model }}"
    )
    # Every other job that runs track.sh is the baseline's.
    runs = [
        name
        for name, j in jobs.items()
        for s in j.get("steps", [])
        if s.get("run") == "packages/bdbvsubmission/steps/track.sh"
    ]
    assert sorted(runs) == ["baseline", "chronos"]
    assert "chronos" in jobs["record"]["needs"]
    assert "chronos" in jobs["outcome"]["needs"]


def _expand(field: str, low: int, high: int) -> set[int]:
    """Expand one cron field (`*`, `*/n`, `a-b`, lists) to its values."""
    out: set[int] = set()
    for part in field.split(","):
        step = 1
        if "/" in part:
            part, n = part.split("/")
            step = int(n)
        if part == "*":
            a, b = low, high
        elif "-" in part:
            a, b = (int(x) for x in part.split("-"))
        else:
            a = b = int(part)
        out.update(range(a, b + 1, step))
    return out


def _schedule_minutes() -> list[int]:
    """Minutes of the week (Sunday 00:00 UTC = 0) the schedule fires."""
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    on = yaml.safe_load(workflow.read_text())[True]
    times = []
    for entry in on["schedule"]:
        minute, hour, dom, month, dow = entry["cron"].split()
        assert (dom, month) == ("*", "*")
        for d in _expand(dow, 0, 6):
            for h in _expand(hour, 0, 23):
                for m in _expand(minute, 0, 59):
                    times.append((d * 24 + h) * 60 + m)
    return sorted(times)


def test_the_window_is_checked_often_and_off_the_hour() -> None:
    # The hub merges a round into its tasks.json at any time in the window
    # (2026-11-21 merged Monday 14:37 UTC, nine minutes after that day's
    # only check), and GitHub delays or drops schedules at the top of the
    # hour by hours. So the window, Saturday 23:00 to Tuesday 22:59 UTC, is
    # checked at least every 3 hours, never on the hour.
    week = 7 * 24 * 60
    opens = (
        6 * 24 + 23
    ) * 60 - week  # Saturday 23:00, as minutes before Sunday
    closes = (2 * 24 + 22) * 60 + 59  # Tuesday 22:59
    times = [t - week if t >= opens + week else t for t in _schedule_minutes()]
    checks = sorted(t for t in times if opens <= t <= closes)
    edges = [opens, *checks, closes]
    gaps = [b - a for a, b in itertools.pairwise(edges)]
    assert max(gaps) <= 3 * 60, gaps
    assert all(t % 60 != 0 for t in checks), checks


def test_the_hub_submission_environment_is_used_on_main_only() -> None:
    """GitHub rejects a job of the protected `hub-submission` environment
    on any other branch, so a dry run from a branch would fail them. Its
    jobs take the environment on main only, and the release, which needs
    the environment's bot token to tag, runs on main only."""
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    main_only = "github.ref == 'refs/heads/main'"
    for name in ("submit", "baseline", "chronos"):
        env = str(jobs[name]["environment"])
        assert main_only in env, (name, env)
        assert "'hub-submission'" in env, (name, env)
    assert jobs["release"]["environment"] == "hub-submission"
    assert main_only in str(jobs["release"]["if"])
    plain = [
        n
        for n, j in jobs.items()
        if j.get("environment") == "hub-submission" and n != "release"
    ]
    assert plain == []


def test_every_hub_checkout_holds_the_hubs_custom_checks() -> None:
    """The hub's validations.yml sources its custom checks from src/, so
    every sparse checkout of the hub that validation reads holds src/."""
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    sparse = [
        (name, step["with"]["sparse-checkout"].split())
        for name, job in jobs.items()
        for step in job.get("steps", [])
        if "hub-config" in str(step.get("with", {}).get("sparse-checkout", ""))
    ]
    assert sparse
    for name, paths in sparse:
        assert "src" in paths, (name, paths)


def _preflight_args(script: str, dry_run: str) -> list[str]:
    """Run a step's script with `uv` stubbed, and return uv's arguments
    after `run`."""
    stub = 'uv() { shift; printf "%s\\n" "$@"; }\n'
    out = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", stub + script],
        env={
            "PATH": os.environ["PATH"],
            "DRY_RUN": dry_run,
            "REFERENCE_DATE": "2026-12-05",
            "GITHUB_REPOSITORY": "seabbs/bdbv-hub-modelling",
            "CI_DIR": "packages/bdbvsubmission",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.splitlines()


def test_the_foundation_release_is_checked_before_chronos_only() -> None:
    """A job checks the round's foundation release as soon as detect
    finishes. No track waits for it: without the release chronos submits
    the small checkpoint's forecast."""
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    job = jobs["foundation-release"]
    assert job["needs"] == "detect"
    assert "needs.detect.outputs.should_run == 'true'" in job["if"]
    step = next(s for s in job["steps"] if "submission-preflight" in str(s))
    for dry_run, flagged in (("true", True), ("false", False), ("", True)):
        args = _preflight_args(step["run"], dry_run)
        assert args[:4] == [
            "--project",
            "packages/bdbvsubmission",
            "submission-preflight",
            "--foundation-release",
        ]
        assert ("--dry-run" in args) is flagged, dry_run
    assert "foundation-release" in jobs["outcome"]["needs"]
    tracks = ("prepare", "await-fits", "fit", "gate", "submit", "baseline")
    for name in (*tracks, "chronos"):
        assert "foundation-release" not in str(jobs[name].get("needs")), name


def test_the_track_jobs_stream_python_output_live() -> None:
    # Python's prints reach the live log as they happen, not at exit.
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    assert yaml.safe_load(workflow.read_text())["env"]["PYTHONUNBUFFERED"] == (
        "1"
    )


def test_progress_lines_carry_the_time() -> None:
    lib = ROOT / "packages" / "bdbvsubmission" / "steps" / "lib.sh"
    out = subprocess.run(
        ["bash", "-c", f"source {lib}\nprogress nowcast started"],
        capture_output=True, text=True, check=True,
        env={**os.environ, "WORK": "/nonexistent"},
    )  # fmt: skip
    assert re.fullmatch(r"\[\d\d:\d\d:\d\d\] nowcast started\n", out.stdout)


def test_chronos_reads_the_stored_forecast_and_never_forecasts() -> None:
    # The fit store's forecast of the round's own checkpoint, fitted with
    # its copula there: the job installs no Chronos-3 and loads no
    # checkpoint.
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    job = jobs["chronos"]
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "--group chronos" not in runs
    assert "artifact.py fetch output/fit-store\n" in runs + "\n"
    # The HPC's base forecast is in the round's release, read after the
    # fetch, which would replace it.
    fetch = runs.index("artifact.py fetch output/fit-store")
    add = runs.index("-m bdbvhub.store.round_forecast")
    assert runs.index("steps/pin_finetuned.sh") < fetch < add
    assert '[ -n "$BDBV_CHRONOS_ROUND" ]' in runs
    # The checkpoint of the size await-fits chose: the HPC's base
    # forecast of the round's release, or the small one CI made.
    (pin,) = [
        s
        for s in job["steps"]
        if s.get("run") == "packages/bdbvsubmission/steps/pin_finetuned.sh"
    ]
    assert pin["env"]["SIZE"] == "${{ needs.await-fits.outputs.size }}"
    caches = [
        s for s in job["steps"] if s.get("uses", "").startswith("actions/cache")
    ]
    assert caches == []
    track = next(s for s in job["steps"] if s.get("id") == "track")
    assert "CHRONOS_COPULA" not in track["env"]
    assert "CHRONOS_QUANTILE_CACHE" not in track["env"]
    assert job["timeout-minutes"] <= 45
    # It waits for the fit store, and runs whatever the wait found: a
    # forecast still missing rules the model out.
    assert "await-fits" in job["needs"]
    assert "!cancelled()" in job["if"]
    candidate = (
        ROOT / "packages" / "bdbvsubmission" / "steps" / "candidate.sh"
    ).read_text()
    assert "--copula" not in candidate
    assert "--current-only" in candidate
    assert '--stored "$fit"' in candidate
    # Which copula it drew by goes into run.json, so the PR body and the
    # ledger name it.
    assert '"copula_source": $copula_source' in candidate


def test_the_wait_covers_the_fine_tuned_forecast_when_it_is_on() -> None:
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    job = yaml.safe_load(workflow.read_text())["jobs"]["await-fits"]
    assert "needs.prepare.outputs.chronos == 'true'" in job["if"]
    assert "needs.prepare.outputs.renewal == 'true'" in job["if"]
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "EXACT_MODELS=" in runs
    # The size is chosen from the store before the wait, so the wait is
    # for the forecast the submission reads, and passed to chronos.
    names = [s.get("run", "") for s in job["steps"]]
    pin = names.index("packages/bdbvsubmission/steps/pin_finetuned.sh")
    wait = names.index("packages/bdbvsubmission/steps/await_fits.sh")
    assert pin < wait
    assert "artifact.py fetch output/fit-store" in "\n".join(names[:pin])
    step = job["steps"][pin]
    assert "SIZE" not in step.get("env", {})
    size = f"${{{{ steps.{step['id']}.outputs.size }}}}"
    assert job["outputs"]["size"] == size


def test_a_missing_round_release_does_not_stop_chronos() -> None:
    # With no release of the round the HPC's base forecast is absent, so
    # chronos falls back to the small checkpoint rather than skip.
    workflow = ROOT / ".github" / "workflows" / "submit.yml"
    jobs = yaml.safe_load(workflow.read_text())["jobs"]
    assert "foundation-release" not in jobs["chronos"]["needs"]
    assert "foundation-release" not in jobs["chronos"]["if"]
