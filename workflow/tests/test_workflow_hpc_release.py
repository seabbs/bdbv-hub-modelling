"""An HPC run brought home (`hpc.py results`) and released from here.

`results` copies what the HPC run keeps into this machine's own ROOT, as
the HPC lays it out, so the paper, dashboard and releases read it as a
run here. The HPC's login node has no gh, so `release` brings the run
home first, then releases it with this machine's gh.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))

import hpc  # noqa: E402


def _checkpoint(root, run, n, key, tag=""):
    where = Path(root) / "runs" / run / "train" / f"n{n}"
    where.mkdir(parents=True, exist_ok=True)
    (where / "settings.json").write_text(json.dumps({"hash": key}))
    if tag:
        (where / "published.json").write_text(
            json.dumps({"tag": tag, "hash": key, "local": f"/hpc/{tag}"})
        )
    return where


def _laptop(monkeypatch, tmp_path, there=None, code=0, cluster="h:p"):
    """This machine with HPC `cluster`, whose checkpoints hash `there`."""
    calls = []
    home = tmp_path / "root"
    cfg = {"ROOT": str(home)}
    if cluster:
        cfg["CLUSTER"] = cluster

    def run(cmd, *_a, **_kw):
        calls.append(list(cmd))
        out = json.dumps(there or {}) if cmd[0] == "ssh" else ""
        return subprocess.CompletedProcess(cmd, code, out, "")

    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "remote_value", lambda *_: "/r")
    monkeypatch.setattr(hpc.subprocess, "run", run)
    return calls, home


def _of(calls, first):
    return [c for c in calls if c[0] == first]


def _release(calls):
    return [c for c in calls if "release_endpoint.py" in " ".join(c)]


def test_results_copy_into_this_machine_s_root_never_over_newer(tmp_path):
    got = hpc.rsync_results("h", "/r", tmp_path)
    assert got[-2:] == ["h:/r/", f"{tmp_path}/"]
    assert "--update" in got
    assert not any(a.startswith("--delete") for a in got)
    assert "--exclude=/runs/*/train/state/" in got


def test_one_run_s_results_are_its_folder_alone(tmp_path):
    got = hpc.rsync_results("h", "/r", tmp_path, run="tiny")
    filters = [a for a in got if a.startswith(("--include", "--exclude"))]
    # What can be remade stays out first, then the run alone comes in.
    assert filters.index("--exclude=/runs/*/sims/") < filters.index(
        "--include=/runs/tiny/**"
    )
    assert filters[-1] == "--exclude=*"
    assert "--include=/runs/" in filters


def test_keys_and_run_links_come_home_with_the_hpc_s_times(tmp_path):
    # A code key's file and a run's links to its rounds' batches stand for
    # their names: a copy made here first is dated here, after the HPC's
    # outputs made from them, which would then run again. They come over
    # whatever their time here, as the HPC dated them.
    got = hpc.rsync_stamps("h", "/r", tmp_path)
    assert "--update" not in got
    assert "-az" in got
    filters = [a for a in got if a.startswith(("--include", "--exclude"))]
    assert "--include=/keys/***" in filters
    assert "--include=/scores/keys/***" in filters
    assert "--include=/runs/*/sims/***" in filters
    assert filters[-1] == "--exclude=*"
    assert got[-2:] == ["h:/r/", f"{tmp_path}/"]
    one = hpc.rsync_stamps("h", "/r", tmp_path, run="tiny")
    assert "--include=/runs/tiny/sims/***" in one
    assert "--include=/runs/*/sims/***" not in one


def test_a_run_s_hashes_are_its_checkpoints_not_its_state(tmp_path):
    _checkpoint(tmp_path, "tiny", 100, "a")
    _checkpoint(tmp_path, "base", 100, "b")
    state = tmp_path / "runs" / "tiny" / "train" / "state"
    state.mkdir()
    (state / "settings.json").write_text(json.dumps({"hash": "s"}))
    assert hpc.run_hashes(tmp_path) == {
        "runs/base/train/n100": "b",
        "runs/tiny/train/n100": "a",
    }
    assert hpc.run_hashes(tmp_path, "tiny") == {"runs/tiny/train/n100": "a"}


def test_the_hpc_s_hashes_come_from_the_same_code(tmp_path):
    _checkpoint(tmp_path, "tiny", 100, "a")
    command = hpc.hashes_command(str(tmp_path), "tiny")
    got = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, check=True
    )
    assert json.loads(got.stdout) == hpc.run_hashes(tmp_path, "tiny")


def test_a_run_trained_to_other_settings_on_each_machine_clashes():
    here = {"runs/tiny/train/n100": "a", "runs/base/train/n100": "b"}
    there = {"runs/tiny/train/n200": "z", "runs/base/train/n200": "b"}
    assert hpc.clashes(here, there) == ["tiny"]
    # The same checkpoint with another hash clashes too.
    assert hpc.clashes(
        {"runs/x/train/n1": "a", "runs/x/train/n2": "b"},
        {"runs/x/train/n1": "c", "runs/x/train/n2": "b"},
    ) == ["x"]
    assert hpc.clashes(here, {"runs/new/train/n1": "q"}) == []


def test_results_stop_on_a_clash_and_name_the_run(
    monkeypatch, tmp_path, capsys
):
    calls, home = _laptop(
        monkeypatch, tmp_path, there={"runs/tiny/train/n200": "z"}
    )
    _checkpoint(home, "tiny", 100, "a")
    assert hpc.main(["results"]) == 1
    assert "tiny" in capsys.readouterr().err
    assert _of(calls, "rsync") == []


def test_results_bring_the_run_and_its_staged_copies_home(
    monkeypatch, tmp_path
):
    calls, home = _laptop(
        monkeypatch, tmp_path, there={"runs/tiny/train/n200": "a"}
    )
    _checkpoint(home, "tiny", 100, "a", tag="slots-a")
    assert hpc.main(["results", "--run", "tiny"]) == 0
    (ssh,) = _of(calls, "ssh")
    assert "/r" in ssh[2]
    copy, stamps, staged = _of(calls, "rsync")
    assert copy[-2:] == ["h:/r/", f"{home}/"]
    assert "--include=/runs/tiny/**" in copy
    assert stamps == hpc.rsync_stamps("h", "/r", home, "tiny")
    assert "--include=/slots-a/**" in staged
    assert staged[-2:] == [
        f"h:p/{hpc.ENDPOINTS}/",
        f"{tmp_path / hpc.ENDPOINTS}/",
    ]


def test_release_brings_the_run_home_then_releases_it_here(
    monkeypatch, tmp_path
):
    calls, _home = _laptop(monkeypatch, tmp_path)
    argv = ["release", "--run", "tiny", "--dry-run", "--force"]
    assert hpc.main(argv) == 0
    copy, _stamps = _of(calls, "rsync")
    assert "--include=/runs/tiny/**" in copy
    (release,) = _release(calls)
    assert calls.index(copy) < calls.index(release)
    assert release[-4:] == ["checkpoint", "tiny", "--force", "--dry-run"]
    # gh runs here: nothing but the hash check goes over ssh.
    assert all("release_endpoint" not in " ".join(c) for c in _of(calls, "ssh"))


@pytest.mark.parametrize("how", ["local", "no cluster"])
def test_release_here_runs_the_release_alone(how, monkeypatch, tmp_path):
    calls, _ = _laptop(
        monkeypatch, tmp_path, cluster="" if how == "no cluster" else "h:p"
    )
    argv = [
        "release",
        "--run",
        "tiny",
        *(["--local"] if how == "local" else []),
    ]
    assert hpc.main(argv) == 0
    assert calls == [
        [
            "uv", "run", "python", "workflow/scripts/release_endpoint.py",
            "checkpoint", "tiny",
        ]
    ]  # fmt: skip


def test_a_copy_under_the_hpc_s_root_comes_home_to_the_same_place(
    monkeypatch, tmp_path
):
    calls, home = _laptop(monkeypatch, tmp_path)
    argv = ["release", "--run", "tiny", "--ck", "/r/copies/n500"]
    assert hpc.main(argv) == 0
    copy = _of(calls, "rsync")[-1]
    assert copy[-2:] == ["h:/r/copies/n500/", f"{home}/copies/n500/"]
    (release,) = _release(calls)
    assert release[release.index("--checkpoint") + 1] == f"{home}/copies/n500"


def test_a_copy_elsewhere_is_one_on_this_machine(monkeypatch, tmp_path):
    calls, _ = _laptop(monkeypatch, tmp_path)
    argv = ["release", "--run", "tiny", "--ck", "/here/n500"]
    assert hpc.main(argv) == 0
    assert len(_of(calls, "rsync")) == 2
    (release,) = _release(calls)
    assert release[release.index("--checkpoint") + 1] == "/here/n500"


def test_a_failed_copy_releases_nothing(monkeypatch, tmp_path):
    calls, _ = _laptop(monkeypatch, tmp_path, code=23)
    assert hpc.main(["release", "--run", "tiny"]) == 23
    assert _release(calls) == []


def test_a_run_is_needed(monkeypatch, tmp_path):
    _laptop(monkeypatch, tmp_path)
    with pytest.raises(SystemExit, match="RUN"):
        hpc.main(["release"])


def test_the_tasks_go_through_the_hpc_unless_local():
    text = (ROOT / "workflow" / "Taskfile.yml").read_text()
    local = '{{if eq (.LOCAL | default "0") "1"}} --local{{end}}'
    for task, command in (
        ("release-checkpoint", "hpc.py release"),
        ("results", "hpc.py results"),
    ):
        block = text.split(f"\n  {task}:\n", 1)[1].split("\n\n", 1)[0]
        assert command in block
        assert local in block
        assert "cluster-results" not in block
