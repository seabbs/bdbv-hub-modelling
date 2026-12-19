"""AUTO_RELEASE uploads a run's reported checkpoint, opt-in, as staged.

Off by default (empty or `off`): nothing is uploaded. `dev` uploads the
reported checkpoint to `checkpoint-<run>-dev`, `release` to the pinned
`checkpoint-<run>`, each only when the release does not hold its hash.
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
from flowlib import localconfig, rounds, runs, training

ROOT = Path(__file__).parents[2]


def _endpoint():
    pytest.importorskip("pandas")
    path = ROOT / "workflow" / "scripts" / "release_endpoint.py"
    spec = importlib.util.spec_from_file_location("release_endpoint", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _training(tmp_path, auto=""):
    cfg = runs.load_config()
    cfg["runs"] = {"x": {"prefixes": [500, 1000], "data": "real"}}
    cfg["train_runs"] = ["x"]
    local = {
        "ROOT": str(tmp_path),
        "HOST_NAME": "box",
        "REMOTE": "",
        "REMOTE_ROOT": "",
        "SIM_SEEDS": "",
        "SIMS_FROM": "local",
        "PUBLISH": "",
        "AUTO_RELEASE": auto,
    }
    return training.Training(cfg, local, rounds.Rounds(cfg, local, None))


def test_it_is_off_unless_a_machine_turns_it_on():
    assert dict(localconfig.DEFAULTS)["AUTO_RELEASE"] == ""
    assert training.auto_release_mode({}) is None
    assert training.auto_release_mode({"AUTO_RELEASE": ""}) is None
    assert training.auto_release_mode({"AUTO_RELEASE": "off"}) is None
    assert training.auto_release_mode({"AUTO_RELEASE": "dev"}) == "dev"
    assert training.auto_release_mode({"AUTO_RELEASE": "release"}) == "release"
    with pytest.raises(ValueError, match="AUTO_RELEASE"):
        training.auto_release_mode({"AUTO_RELEASE": "yes"})


@pytest.mark.parametrize("auto", ["", "off"])
def test_off_asks_for_no_release(tmp_path, auto):
    t = _training(tmp_path, auto)
    assert t.auto_release("x") == []
    assert not any("auto-release" in f for f in t.finetune_inputs(None))


@pytest.mark.parametrize("auto", ["dev", "release"])
def test_on_each_run_s_reported_checkpoint_is_released(tmp_path, auto):
    t = _training(tmp_path, auto)
    want = f"{t.train_dir('x')}/auto-release.json"
    assert t.auto_release("x") == [want]
    assert want in t.finetune_inputs(None)


def _checkpoint(tmp_path, hash_="h1"):
    where = tmp_path / "n1000"
    where.mkdir()
    (where / "settings.json").write_text(json.dumps({"hash": hash_}))
    (where / "published.json").write_text("{}")
    return where


def _gh(held):
    """A `gh` that holds a release whose settings have hash `held`."""

    def run(cmd, **_kw):
        if cmd[:3] == ["gh", "release", "view"]:
            if held is None:
                return subprocess.CompletedProcess(cmd, 1, "", "not found")
            assets = {"assets": [{"name": "settings.json"}]}
            return subprocess.CompletedProcess(cmd, 0, json.dumps(assets), "")
        if cmd[:3] == ["gh", "release", "download"]:
            dest = Path(cmd[cmd.index("-O") + 1])
            dest.write_text(json.dumps({"hash": held}))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)

    return run


def _uploads(calls):
    def upload(where, run_name, **kw):
        calls.append((where, run_name, kw))
        return "tag"

    return upload


@pytest.mark.parametrize(
    ("mode", "tag", "dev"),
    [("dev", "checkpoint-x-dev", True), ("release", "checkpoint-x", False)],
)
def test_a_new_checkpoint_is_uploaded_to_the_mode_s_release(
    tmp_path, mode, tag, dev
):
    endpoint = _endpoint()
    where, calls = _checkpoint(tmp_path), []
    got = endpoint.auto_release(
        where, "x", mode, run=_gh("old"), upload=_uploads(calls)
    )
    assert got == {"tag": tag, "hash": "h1", "held": "old", "uploaded": True}
    assert len(calls) == 1
    assert calls[0][2]["dev"] is dev
    assert calls[0][2]["force"] is True


def test_a_release_that_holds_the_hash_is_left_alone(tmp_path):
    endpoint = _endpoint()
    where, calls = _checkpoint(tmp_path), []
    got = endpoint.auto_release(
        where, "x", "dev", run=_gh("h1"), upload=_uploads(calls)
    )
    assert got["uploaded"] is False
    assert calls == []


def test_a_missing_release_is_made(tmp_path):
    endpoint = _endpoint()
    where, calls = _checkpoint(tmp_path), []
    got = endpoint.auto_release(
        where, "x", "release", run=_gh(None), upload=_uploads(calls)
    )
    assert got["held"] is None
    assert got["uploaded"] is True
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["", "off"])
def test_off_uploads_and_writes_nothing(tmp_path, mode):
    endpoint = _endpoint()
    out = tmp_path / "auto-release.json"
    argv = ["auto", "x", "--mode", mode, "--out", str(out)]
    assert endpoint.main(argv) == 0
    assert not out.exists()


def test_the_rule_runs_on_the_controller_after_the_selection():
    rules = (ROOT / "workflow/rules/finetune.smk").read_text()
    assert "checkpoint select_checkpoint:" in rules
    publish = (ROOT / "workflow/rules/publish.smk").read_text()
    block = publish.split("rule auto_release:", 1)[1].split("\nrule ", 1)[0]
    assert "localrule: True" in block
    assert "release_endpoint.py auto" in block


def test_the_workflow_builds_with_it_on(tmp_path):
    pytest.importorskip("snakemake")
    from test_workflow_dryrun import FT, _checkpoint, _hub, dry_run

    _hub(tmp_path)
    _checkpoint(tmp_path, 250)
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nAUTO_RELEASE=dev\n"
        "TARGETS=simulate finetune score\n"
    )
    out = dry_run(tmp_path, "finetune", config={**FT, "live_run": "finetuned"})
    assert out.returncode == 0, out.stderr + out.stdout
