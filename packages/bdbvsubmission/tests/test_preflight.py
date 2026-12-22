"""`gh` and `git` are mocked: the preflight only reads settings."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeRunner

from bdbvsubmission.common import CommandResult
from bdbvsubmission.preflight import (
    Settings,
    check_foundation_release,
    main,
    render,
    run_checks,
)

REPO = "seabbs/bdbv-hub-modelling"
FORK = "seabbs-bot/BDBV-Modeling-Hub"
HUB = "InsightNet-US/BDBV-Modeling-Hub"
MID = "seabbs-renewal"
MID2 = "seabbs-rwnowcast"
ENV = f"repos/{REPO}/environments/hub-submission"
NOW = dt.datetime(2026, 10, 27, 12, tzinfo=dt.UTC)


def api(runner: FakeRunner, path: str, data: object, code: int = 0) -> None:
    prefix = ["gh", "api", path] if path else ["gh", "api"]
    runner.on(prefix, json.dumps(data), code)


def ready_runner(**overrides: object) -> FakeRunner:
    """A runner whose answers describe a fully set-up repository."""
    r = FakeRunner(real_git=False)
    # Anything not answered below does not exist.
    api(r, "", {"message": "Not Found"}, code=1)
    r.on(["gh", "auth", "status"], "Logged in")
    r.on(["git", "ls-remote"], "abc123\tHEAD\n")
    r.on(["git", "log"], "Sam Abbott\tsam.abbott@lshtm.ac.uk\n")
    answers: dict[str, object] = {
        f"repos/{FORK}": {"fork": True, "parent": {"full_name": HUB}},
        f"repos/{FORK}/actions/permissions": {"enabled": False},
        f"repos/{REPO}/environments/hub-submission": {
            "name": "hub-submission",
            "protection_rules": [{"type": "branch_policy"}],
            "deployment_branch_policy": {
                "protected_branches": False,
                "custom_branch_policies": True,
            },
        },
        f"{ENV}/deployment-branch-policies": {
            "branch_policies": [{"name": "main", "type": "branch"}]
        },
        f"repos/{REPO}/environments/hub-submission/secrets": {
            "secrets": [
                {
                    "name": "HUB_SUBMIT_TOKEN",
                    "updated_at": "2026-10-20T00:00:00Z",
                }
            ]
        },
        f"repos/{REPO}/actions/secrets": {"secrets": []},
        f"repos/{REPO}/actions/permissions/workflow": {
            "default_workflow_permissions": "read"
        },
        f"repos/{REPO}/actions/variables": {
            "variables": [
                {"name": "DRY_RUN", "value": "true"},
                {"name": "EXPECTED_LOCATIONS", "value": "CD,CD-IT"},
            ]
        },
        f"repos/{REPO}/actions/workflows/submit.yml": {"state": "active"},
        f"repos/{HUB}/contents/model-metadata/{MID}.yml": {
            "name": f"{MID}.yml"
        },
    }
    answers.update(overrides)
    for path, data in answers.items():
        if data is None:
            api(r, path, {"message": "Not Found"}, code=1)
        else:
            api(r, path, data)
    return r


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / f"{MID}.yml").write_text(
        "team_name: seabbs\nteam_abbr: seabbs\n"
        "model_name: Renewal\nmodel_abbr: renewal\n"
    )
    (meta / f"{MID2}.yml").write_text(
        "team_abbr: seabbs\nmodel_abbr: rwnowcast\n"
    )
    return Settings(
        repo=REPO,
        hub=HUB,
        fork_default=FORK,
        model_id_default=MID,
        other_model_ids=(MID2,),
        opted_in=(MID2,),
        metadata_dir=meta,
        configured_model="renewal",
        workflow_file=Path(".github/workflows/submit.yml"),
        now=NOW,
    )


def statuses(checks: list) -> dict[str, str]:  # type: ignore[type-arg]
    return {c.name: c.status for c in checks}


def test_everything_set_up_passes(settings: Settings) -> None:
    checks = run_checks(ready_runner(), settings)
    bad = {c.name: c.detail for c in checks if c.status != "ok"}
    # A dry run is reported, not a gap: it is the safe default.
    assert set(bad) <= {"mode"}
    assert statuses(checks)["mode"] == "warn"


def test_nothing_set_up_lists_every_gap(settings: Settings) -> None:
    runner = ready_runner(
        **{
            f"repos/{FORK}": None,
            f"repos/{FORK}/actions/permissions": None,
            f"repos/{REPO}/environments/hub-submission": None,
            f"{ENV}/deployment-branch-policies": None,
            f"repos/{REPO}/environments/hub-submission/secrets": None,
            f"repos/{REPO}/actions/permissions/workflow": {
                "default_workflow_permissions": "write"
            },
            f"repos/{REPO}/actions/variables": {"variables": []},
        }
    )
    s = statuses(run_checks(runner, settings))
    assert s["fork"] == "missing"
    assert s["environment"] == "missing"
    assert s["token secret"] == "missing"
    assert s["workflow permissions"] == "missing"
    assert s["expected locations"] == "warn"


def test_fork_of_wrong_repo_is_missing(settings: Settings) -> None:
    runner = ready_runner(
        **{f"repos/{FORK}": {"fork": True, "parent": {"full_name": "a/b"}}}
    )
    check = {c.name: c for c in run_checks(runner, settings)}["fork"]
    assert check.status == "missing"
    assert "a/b" in check.detail


def test_fork_with_actions_on_warns(settings: Settings) -> None:
    runner = ready_runner(
        **{f"repos/{FORK}/actions/permissions": {"enabled": True}}
    )
    assert statuses(run_checks(runner, settings))["fork actions"] == "warn"


def test_environment_open_to_all_branches_is_missing(
    settings: Settings,
) -> None:
    runner = ready_runner(
        **{
            f"repos/{REPO}/environments/hub-submission": {
                "name": "hub-submission",
                "protection_rules": [],
                "deployment_branch_policy": None,
            }
        }
    )
    check = {c.name: c for c in run_checks(runner, settings)}["environment"]
    assert check.status == "missing"
    assert "main" in check.fix


def test_required_reviewers_warn(settings: Settings) -> None:
    runner = ready_runner(
        **{
            f"repos/{REPO}/environments/hub-submission": {
                "name": "hub-submission",
                "protection_rules": [
                    {"type": "branch_policy"},
                    {"type": "required_reviewers"},
                ],
                "deployment_branch_policy": {
                    "protected_branches": False,
                    "custom_branch_policies": True,
                },
            }
        }
    )
    assert statuses(run_checks(runner, settings))["environment"] == "warn"


def test_old_token_warns_before_expiry(settings: Settings) -> None:
    runner = ready_runner(
        **{
            f"repos/{REPO}/environments/hub-submission/secrets": {
                "secrets": [
                    {
                        "name": "HUB_SUBMIT_TOKEN",
                        "updated_at": "2026-08-01T00:00:00Z",
                    }
                ]
            }
        }
    )
    check = {c.name: c for c in run_checks(runner, settings)}["token secret"]
    assert check.status == "warn"
    assert "87 days" in check.detail


def test_repository_level_token_warns(settings: Settings) -> None:
    runner = ready_runner(
        **{
            f"repos/{REPO}/actions/secrets": {
                "secrets": [{"name": "HUB_SUBMIT_TOKEN"}]
            }
        }
    )
    assert statuses(run_checks(runner, settings))["token scope"] == "warn"


def test_live_mode_is_ok(settings: Settings) -> None:
    runner = ready_runner(
        **{
            f"repos/{REPO}/actions/variables": {
                "variables": [
                    {"name": "DRY_RUN", "value": "false"},
                    {"name": "EXPECTED_LOCATIONS", "value": "CD"},
                ]
            }
        }
    )
    check = {c.name: c for c in run_checks(runner, settings)}["mode"]
    assert check.status == "ok"
    assert "live" in check.detail


def test_metadata_name_mismatch_is_missing(settings: Settings) -> None:
    (settings.metadata_dir / f"{MID}.yml").write_text(
        "team_abbr: seabbs\nmodel_abbr: hubrenewal\n"
    )
    check = {c.name: c for c in run_checks(ready_runner(), settings)}[
        "metadata"
    ]
    assert check.status == "missing"
    assert "seabbs-hubrenewal" in check.detail


def test_metadata_abbr_too_long_is_missing(settings: Settings) -> None:
    mid = "seabbs-abcdefghijklmnop"
    (settings.metadata_dir / f"{mid}.yml").write_text(
        "team_abbr: seabbs\nmodel_abbr: abcdefghijklmnop\n"
    )
    long_id = replace(settings, model_id_default=mid)
    check = {c.name: c for c in run_checks(ready_runner(), long_id)}["metadata"]
    assert check.status == "missing"
    assert "16" in check.detail


def test_configured_model_is_what_submits(settings: Settings) -> None:
    check = {c.name: c for c in run_checks(ready_runner(), settings)}["model"]
    assert check.status == "ok"
    assert (
        check.detail == "submits `renewal` (packages/bdbvhub/config/hub.toml)"
    )


def test_unregistered_model_id_is_reported(settings: Settings) -> None:
    runner = ready_runner(
        **{f"repos/{HUB}/contents/model-metadata/{MID}.yml": None}
    )
    check = {c.name: c for c in run_checks(runner, settings)}["hub model id"]
    assert check.status == "ok"
    assert "first" in check.detail


def test_bot_owned_cron_lines_warn(settings: Settings) -> None:
    runner = ready_runner()
    runner.on(["git", "log"], "seabbs-bot\tsignin@samabbott.co.uk\n")
    assert statuses(run_checks(runner, settings))["cron owner"] == "warn"


def test_unreachable_hub_is_missing(settings: Settings) -> None:
    runner = ready_runner()
    runner.on(["git", "ls-remote"], "", 128)
    assert statuses(run_checks(runner, settings))["hub reachable"] == "missing"


def test_unreadable_settings_are_unknown(settings: Settings) -> None:
    runner = ready_runner(
        **{f"repos/{REPO}/actions/permissions/workflow": None}
    )
    runner.on(
        ["gh", "api", f"repos/{REPO}/actions/permissions/workflow"],
        json.dumps({"message": "Must have admin rights"}),
        1,
    )
    s = statuses(run_checks(runner, settings))
    assert s["workflow permissions"] == "unknown"


def test_render_lists_fixes_for_gaps(settings: Settings) -> None:
    runner = ready_runner(**{f"repos/{FORK}": None})
    text = render(run_checks(runner, settings))
    assert "MISSING" in text
    assert "gh repo fork" in text
    assert text.rstrip().splitlines()[-1].startswith("1 missing")


def test_main_exits_1_on_gaps(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = ready_runner(**{f"repos/{FORK}": None})
    monkeypatch.setattr("bdbvsubmission.preflight.subprocess_runner", runner)
    hub_toml = settings.metadata_dir / "hub.toml"
    hub_toml.write_text(
        '[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n'
    )
    args = [
        "--hub-config",
        str(hub_toml),
        "--repo",
        REPO,
        "--metadata-dir",
        str(settings.metadata_dir),
        "--now",
        NOW.isoformat(),
    ]
    assert main(args) == 1
    monkeypatch.setattr(
        "bdbvsubmission.preflight.subprocess_runner", ready_runner()
    )
    assert main(args) == 0


def test_second_hub_model_is_checked(settings: Settings) -> None:
    checks = {c.name: c for c in run_checks(ready_runner(), settings)}
    assert checks[f"metadata {MID2}"].status == "ok"
    assert checks[f"hub model id {MID2}"].status == "ok"
    (settings.metadata_dir / f"{MID2}.yml").unlink()
    checks = {c.name: c for c in run_checks(ready_runner(), settings)}
    assert checks[f"metadata {MID2}"].status == "missing"


def test_opt_in_is_reported(settings: Settings) -> None:
    none = replace(settings, opted_in=())
    check = {c.name: c for c in run_checks(ready_runner(), none)}["opt-in"]
    assert check.status == "warn"
    assert "submit = true" in check.fix
    opted = replace(settings, opted_in=(MID2,))
    check = {c.name: c for c in run_checks(ready_runner(), opted)}["opt-in"]
    assert check.status == "ok"
    assert MID2 in check.detail


def test_default_hub_id_is_the_submitting_model(tmp_path: Path) -> None:
    from bdbvsubmission.preflight import (
        opted_in,
        other_model_ids,
        submitting_model_id,
    )

    path = tmp_path / "hub.toml"
    path.write_text(
        '[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n'
        "submit = false\n"
        '[models.randomwalknowcast]\nmodel_abbr = "rwnowcast"\n'
        "submit = true\n"
        '[models.randomwalk]\nmodel_abbr = "randomwalk"\nsubmit = false\n'
    )
    assert submitting_model_id(path) == "seabbs-rwnowcast"
    assert opted_in(path) == ("seabbs-rwnowcast",)
    # Models that are not opted in need no metadata.
    assert other_model_ids(path) == ()
    path.write_text(
        '[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n'
        "submit = true\n"
        '[models.randomwalknowcast]\nmodel_abbr = "rwnowcast"\n'
        "submit = true\n"
        '[models.randomwalk]\nmodel_abbr = "randomwalk"\nsubmit = false\n'
    )
    assert submitting_model_id(path) == "seabbs-renewal"
    assert other_model_ids(path) == ("seabbs-rwnowcast",)
    path.write_text('[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n')
    assert submitting_model_id(path) == "seabbs-renewal"


def test_print_submitting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "hub.toml"
    path.write_text(
        '[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n'
        '[models.a]\nmodel_abbr = "rwnowcast"\nsubmit = true\n'
    )
    assert main(["--hub-config", str(path), "--print-submitting"]) == 0
    assert capsys.readouterr().out.strip() == "seabbs-rwnowcast"


ROUND = "2026-12-05"
TAG = f"foundation-hub-submission-{ROUND}"
RELEASE = ["gh", "release", "view", TAG]
ASSETS = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "settings.json",
    "manifest.json",
    "sha256sums.txt",
)
HUB_TOML = (
    '[submission]\nmodel_abbr = "renewal"\nmodel = "renewal"\n'
    "submit = true\n"
    '[models.randomwalknowcast]\nmodel_abbr = "rwnowcast"\n'
    "submit = true\n"
    '[models.foundation]\nmodel_abbr = "foundation"\nsubmit = {on}\n'
)


DOWNLOAD = ["gh", "release", "download", TAG]


def release(
    runner: FakeRunner,
    assets: tuple[str, ...] | None,
    base: str = "amazon/chronos-3-base",
) -> None:
    """Answer `gh release view` with `assets`, or as a missing release,
    and its adapter config's download with `base` as the base model."""
    if assets is None:
        runner.on(
            RELEASE, lambda _a: CommandResult(1, "", "release not found\n")
        )
    else:
        out = json.dumps({"assets": [{"name": a} for a in assets]})
        runner.on(RELEASE, out)
        runner.on(DOWNLOAD, json.dumps({"base_model_name_or_path": base}))


def test_foundation_release_with_every_asset_is_ok() -> None:
    runner = FakeRunner(real_git=False)
    release(runner, ASSETS)
    check = check_foundation_release(runner, REPO, ROUND, dry_run=False)
    assert check.status == "ok"
    assert TAG in check.detail
    assert runner.gh_calls()[0][:4] == RELEASE
    assert runner.gh_calls()[0][4:6] == ["-R", REPO]


def test_the_hpc_s_forecast_beside_the_checkpoint_is_no_gap() -> None:
    runner = FakeRunner(real_git=False)
    release(runner, (*ASSETS, "foundation-forecast-2026-12-20-0f.json.gz"))
    check = check_foundation_release(runner, REPO, ROUND, dry_run=False)
    assert check.status == "ok"


def test_missing_foundation_release_names_the_command() -> None:
    runner = FakeRunner(real_git=False)
    release(runner, None)
    check = check_foundation_release(runner, REPO, ROUND, dry_run=False)
    assert check.status == "missing"
    assert TAG in check.detail
    assert f"task workflow:release-hub-checkpoint ROUND={ROUND}" in check.fix


@pytest.mark.parametrize("lacking", ASSETS)
def test_foundation_release_missing_an_asset_is_missing(lacking: str) -> None:
    runner = FakeRunner(real_git=False)
    release(runner, tuple(a for a in ASSETS if a != lacking))
    check = check_foundation_release(runner, REPO, ROUND, dry_run=False)
    assert check.status == "missing"
    assert check.detail.endswith(f"lacks {lacking}")
    assert f"ROUND={ROUND}" in check.fix


def test_release_assets_match_what_the_release_uploads() -> None:
    """The files `nowcastfoundation.hub_release` uploads, read from its
    source: this package cannot import it."""
    import ast

    from bdbvsubmission.preflight import RELEASE_ASSETS

    root = Path(__file__).parents[3] / "packages" / "nowcastfoundation"
    source = root / "src" / "nowcastfoundation" / "forecaster.py"
    consts = {
        node.target.id: ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in {"ADAPTER_FILES", "SUMS_FILE"}
        and node.value is not None
    }
    uploaded = {
        *consts["ADAPTER_FILES"],
        "settings.json",
        "manifest.json",
        consts["SUMS_FILE"],
    }
    assert set(RELEASE_ASSETS) == uploaded


def test_missing_foundation_release_only_warns_in_a_dry_run() -> None:
    runner = FakeRunner(real_git=False)
    release(runner, None)
    check = check_foundation_release(runner, REPO, ROUND, dry_run=True)
    assert check.status == "warn"
    assert f"ROUND={ROUND}" in check.fix


def test_unreadable_foundation_release_is_unknown() -> None:
    runner = FakeRunner(real_git=False)
    runner.on(RELEASE, lambda _a: CommandResult(1, "", "HTTP 502\n"))
    check = check_foundation_release(runner, REPO, ROUND, dry_run=False)
    assert check.status == "unknown"


def test_full_preflight_checks_the_release_only_for_foundation(
    settings: Settings,
) -> None:
    # Not opted in: no `gh release` call (the fake would refuse it).
    assert "foundation release" not in statuses(
        run_checks(ready_runner(), settings)
    )
    on = replace(settings, foundation=True, round_date=ROUND)
    runner = ready_runner()
    release(runner, None)
    # DRY_RUN is `true` in ready_runner, so a missing release warns.
    assert statuses(run_checks(runner, on))["foundation release"] == "warn"
    runner = ready_runner(
        **{
            f"repos/{REPO}/actions/variables": {
                "variables": [{"name": "DRY_RUN", "value": "false"}]
            }
        }
    )
    release(runner, None)
    assert statuses(run_checks(runner, on))["foundation release"] == "missing"


def foundation_args(tmp_path: Path, on: bool) -> list[str]:
    hub_toml = tmp_path / "hub.toml"
    hub_toml.write_text(HUB_TOML.format(on=str(on).lower()))
    return [
        "--hub-config",
        str(hub_toml),
        "--repo",
        REPO,
        "--foundation-release",
        "--round",
        ROUND,
    ]


def test_foundation_release_mode_fails_a_live_run_without_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = FakeRunner(real_git=False)
    release(runner, None)
    monkeypatch.setattr("bdbvsubmission.preflight.subprocess_runner", runner)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert main(foundation_args(tmp_path, on=True)) == 1
    out = capsys.readouterr().out
    assert "::error::" in out
    assert f"task workflow:release-hub-checkpoint ROUND={ROUND}" in out
    # The only command it runs is the release lookup.
    assert [c[:3] for c in runner.calls] == [["gh", "release", "view"]]


def test_foundation_release_mode_warns_in_a_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = FakeRunner(real_git=False)
    release(runner, None)
    monkeypatch.setattr("bdbvsubmission.preflight.subprocess_runner", runner)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert main([*foundation_args(tmp_path, on=True), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "::warning::" in out
    assert "::error::" not in out
    assert f"ROUND={ROUND}" in out


def test_foundation_release_mode_passes_with_the_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = FakeRunner(real_git=False)
    release(runner, ASSETS)
    monkeypatch.setattr("bdbvsubmission.preflight.subprocess_runner", runner)
    assert main(foundation_args(tmp_path, on=True)) == 0


def test_foundation_release_mode_skips_without_foundation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Renewal and the random walk opted in, foundation not: nothing to
    # check, and no command runs (the fake answers none).
    runner = FakeRunner(real_git=False)
    monkeypatch.setattr("bdbvsubmission.preflight.subprocess_runner", runner)
    assert main(foundation_args(tmp_path, on=False)) == 0
    assert runner.calls == []
    assert "not opted in" in capsys.readouterr().out


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_foundation_release_not_on_chronos_3_is_refused(
    dry_run: bool,
) -> None:
    runner = FakeRunner(real_git=False)
    release(runner, ASSETS, base="amazon/chronos-2")
    check = check_foundation_release(runner, REPO, ROUND, dry_run=dry_run)
    assert check.status == ("warn" if dry_run else "missing")
    assert "amazon/chronos-2" in check.detail
    assert "not a Chronos-3 adapter" in check.detail
    download = [c for c in runner.gh_calls() if c[:4] == DOWNLOAD]
    assert download and "adapter_config.json" in download[0]


def test_the_release_check_takes_the_forecaster_s_chronos_3_sizes() -> None:
    """The base models `nowcastfoundation.backends.chronos3.MODELS` names,
    read from its source: this package cannot import it."""
    import ast

    from bdbvsubmission.preflight import BASE_MODELS

    root = Path(__file__).parents[3] / "packages" / "nowcastfoundation"
    source = root / "src" / "nowcastfoundation" / "backends" / "chronos3.py"
    sizes = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "SIZES"
        and node.value is not None
    )
    assert set(BASE_MODELS) == {f"amazon/chronos-3-{s}" for s in sizes}
