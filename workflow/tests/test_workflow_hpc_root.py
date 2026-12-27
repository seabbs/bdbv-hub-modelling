"""`ROOT=` on a command: the run under a ROOT the host's config doesn't name.

`ssh`, `sbatch`, `squeue` and `task` stand in; nothing reaches a cluster.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_workflow_copy_sims import _files, _round

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
from flowlib import compute, localconfig  # noqa: E402


def _script(path, text):
    path.write_text(f"#!/bin/bash\n{text}\n")
    path.chmod(0o755)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host reached by a stand-in ssh, whose config names the old ROOT."""
    home, bin_ = tmp_path / "home", tmp_path / "bin"
    bin_.mkdir()
    (home / "repo" / "config").mkdir(parents=True)
    (home / "repo" / "workflow").symlink_to(ROOT / "workflow")
    config = home / "repo" / "config" / "local.env"
    config.write_text("ROOT=$HOME/old\nCOMPUTE=slurm\n")
    _script(
        bin_ / "ssh",
        f"shift; export HOME={home} LOCAL_CONFIG={config}; cd; "
        # Not a login shell, whose PATH would drop the stand-ins.
        'eval "${1/bash -lc/bash -c}"',
    )
    _script(bin_ / "squeue", "exit 0")
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    for key in ("ROOT", "HOST_ROOT", "SCORE_CACHE", "DASHBOARD_ROOT"):
        # Set first, so what a command sets is undone after the test.
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    here = tmp_path / "laptop.env"
    here.write_text(f"CLUSTER=hpc:{home}/repo\nROOT={tmp_path}/here\n")
    monkeypatch.setenv("LOCAL_CONFIG", str(here))
    return home


@pytest.mark.parametrize("given", ["new", "~/new", "$HOME/new"])
def test_a_root_is_the_host_s_own_folder(host, monkeypatch, given):
    # A name or `~` is under the host's home, never this machine's.
    monkeypatch.setenv("HOST_ROOT", given)
    for key, end in (("ROOT", ""), ("SCORE_CACHE", "/scores")):
        got = hpc.remote_value("hpc", f"{host}/repo", key)
        assert got == f"{host}/new{end}"
    assert (
        hpc.remote_value("hpc", f"{host}/repo", "DASHBOARD_ROOT")
        == f"{host}/new"
    )


def test_this_machine_s_home_expanded_by_the_shell_is_the_host_s(
    host, monkeypatch
):
    monkeypatch.setenv("HOST_ROOT", str(Path.home() / "new"))
    got = hpc.remote_value("hpc", f"{host}/repo", "ROOT")
    assert got == f"{host}/new"


def test_without_a_root_the_host_s_config_names_it(host):
    assert hpc.remote_value("hpc", f"{host}/repo", "ROOT") == f"{host}/old"


@pytest.mark.usefixtures("host")
def test_a_root_the_shell_would_split_is_refused():
    with pytest.raises(SystemExit, match="ROOT"):
        hpc.main(["status", "--root", "a b; rm x"])


@pytest.mark.parametrize("what", ["status", "logs"])
def test_status_and_logs_read_the_root_given(host, capfd, what):
    for name, run in (("old", "was"), ("new", "now")):
        train = host / name / "runs" / run / "train"
        train.mkdir(parents=True)
        (train / "n1.log").write_text(f"log of {run}\n")
    assert hpc.main([what, "--root", "new"]) == 0
    out = capfd.readouterr().out
    assert "now" in out
    assert "was" not in out


def test_the_dashboard_and_results_copy_the_root_given(host, monkeypatch):
    sent = []

    def run(command, **kwargs):
        if command[0] != "rsync":
            return REAL(command, **kwargs)
        sent.append(command)
        return subprocess.CompletedProcess(command, 0)

    REAL = subprocess.run  # noqa: N806
    (host / "new" / "logs").mkdir(parents=True)
    (host / "new" / "logs" / "controller-state.json").write_text(
        json.dumps({"state": "finished", "checkout": f"{host}/repo-abc"})
    )
    monkeypatch.setattr(hpc.subprocess, "run", run)
    monkeypatch.setattr(hpc, "staged_tags", lambda *_: ["slots-abc"])
    assert hpc.main(["results", "--root", "new"]) == 0
    copied = [c[-2] for c in sent]
    assert copied[0] == f"hpc:{host}/new/"
    # The staged copies are in the checkout the run ran in.
    assert copied[-1] == f"hpc:{host}/repo-abc/{hpc.ENDPOINTS}/"
    # Its home is a folder of that ROOT's own, never this machine's ROOT.
    here, base = hpc.home_of(localconfig.read())
    assert sent[0][-1] == f"{here}/"
    assert sent[-1][-1] == f"{base / hpc.ENDPOINTS}/"
    assert here.name.startswith("here-new-")


def test_a_root_given_never_clashes_with_the_run_kept_here(
    tmp_path, monkeypatch
):
    # The laptop holds an older `finetuned` of other settings.
    old = tmp_path / "rounds" / "runs" / "finetuned" / "train" / "n1"
    old.mkdir(parents=True)
    (old / "settings.json").write_text('{"hash": "old"}')
    cfg = {"ROOT": str(tmp_path / "rounds"), "CLUSTER": "h:p"}
    monkeypatch.setattr(localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc, "remote_value", lambda *_: "/r/new")
    copied = []

    def run(command, **_):
        copied.extend([command] if command[0] == "rsync" else [])
        out = '{"runs/finetuned/train/n1": "new"}'
        return subprocess.CompletedProcess(command, 0, out, "")

    monkeypatch.setattr(hpc.subprocess, "run", run)
    monkeypatch.delenv("HOST_ROOT", raising=False)
    assert hpc.results() == 1
    assert copied == []
    monkeypatch.setenv("HOST_ROOT", "/r/new")
    assert hpc.results() == 0
    assert copied
    assert all(not c[-1].startswith(f"{old.parents[3]}/") for c in copied)


def test_without_a_root_the_results_home_is_this_machine_s(monkeypatch):
    monkeypatch.delenv("HOST_ROOT", raising=False)
    cfg = {"ROOT": "/data/rounds"}
    assert hpc.home_of(cfg) == (Path("/data/rounds"), hpc.CHECKOUT)
    assert hpc.home_env(cfg) == {}
    homes = set()
    for given in ("new", "~/new", "/scratch/new", "/scratch/other"):
        monkeypatch.setenv("HOST_ROOT", given)
        homes.add(hpc.home_of(cfg)[0])
    # `new` and `~/new` are one folder there.
    assert len(homes) == 3
    assert all(h.parent == Path("/data") for h in homes)


def test_two_roots_snapshots_are_copied_apart(monkeypatch):
    monkeypatch.delenv("HOST_ROOT", raising=False)
    old = hpc.snapshot_copy()
    monkeypatch.setenv("HOST_ROOT", "new")
    assert old == hpc.CHECKOUT / hpc.SNAPSHOT_COPY
    assert hpc.snapshot_copy() != old


@pytest.mark.parametrize("given", [["--root", "new"], []])
def test_the_dashboard_waits_for_a_root_given(
    host, tmp_path, monkeypatch, given
):
    class StoppedError(Exception):
        pass

    def stop(_):
        raise StoppedError

    def run(command, **kwargs):
        if command[0] == "rsync":
            return subprocess.CompletedProcess(command, 23)
        return real(command, **kwargs)

    def popen(command, *args, **kwargs):
        if hpc.site.__file__ not in command:
            return start(command, *args, **kwargs)
        served.append(command)
        return type("Server", (), {"terminate": lambda _: None})()

    served, real, start = [], subprocess.run, subprocess.Popen
    monkeypatch.setattr(hpc, "snapshot_copy", lambda: tmp_path / "copy")
    monkeypatch.setattr(hpc.subprocess, "run", run)
    monkeypatch.setattr(hpc.subprocess, "Popen", popen)
    monkeypatch.setattr(hpc.time, "sleep", stop)
    with pytest.raises(StoppedError):
        hpc.main(["dashboard", *given])
    (command,) = served
    assert ("--waiting" in command) == bool(given)
    if given:
        root = command[command.index("--waiting") + 1]
        assert root == f"hpc:{host}/new"


def test_a_submit_carries_the_root_and_the_ref(host, monkeypatch):
    sent = []
    monkeypatch.setattr(hpc, "pushed_commit", lambda _r: ("a" * 40, "url"))
    monkeypatch.setattr(
        hpc.subprocess,
        "run",
        lambda c, **_k: (
            sent.append(c) or subprocess.CompletedProcess(c, 0, "", "")
        ),
    )
    assert hpc.main(["train", "--ref", "main", "--root", "new"]) == 0
    shell = sent[-1][-1]
    assert f"repo-{'a' * 12}" in shell
    assert "$HOME" in shell
    assert "/new python3 workflow/scripts/hpc.py login-submit" in shell
    assert str(host) in shell


def test_the_controller_and_its_jobs_keep_the_root_given(
    host, tmp_path, monkeypatch
):
    # The submit, the controller it queues and what that runs all read
    # the ROOT given, while the host's config still names the old one.
    seen, bin_ = tmp_path / "seen", tmp_path / "bin"
    keys = "ROOT SCORE_CACHE JAX_CACHE DASHBOARD_ROOT"
    _script(
        bin_ / "task",
        f"python3 {ROOT}/workflow/flowlib/localconfig.py {keys} >>{seen}",
    )
    _script(
        bin_ / "sbatch",
        f'printf "%s\\n" "$@" >{tmp_path}/sbatch\n'
        'for a; do case $a in --wrap=*) eval "${a#--wrap=}";; esac; done',
    )
    new = host / "new"
    monkeypatch.setenv("HOME", str(host))
    monkeypatch.setenv("LOCAL_CONFIG", str(host / "repo/config/local.env"))
    monkeypatch.setenv("ROOT", str(new))
    monkeypatch.setattr(hpc.doctor, "checks", list)
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("", 0))
    monkeypatch.setattr(hpc, "clean_markers", lambda _cfg: None)
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    monkeypatch.chdir(ROOT)
    assert hpc.login_submit("finetune") == 0
    lines = seen.read_text().split()
    # The fetch, the pass and its dry run.
    assert len(lines) == 3 * len(keys.split())
    assert {str(new), f"{new}/scores", f"{new}/jax-cache"} == set(lines)
    asked = (tmp_path / "sbatch").read_text()
    assert f"--output={new}/logs/controller-%j.log" in asked
    assert compute.root_key(new) in asked
    assert not (host / "old").exists()
    state = json.loads((new / "logs" / "controller-state.json").read_text())
    assert state["state"] == "finished"


def test_a_path_the_config_fixes_under_the_old_root_is_refused(
    host, monkeypatch, capsys
):
    config = host / "repo" / "config" / "local.env"
    config.write_text(f"ROOT={host}/old\nSCORE_CACHE={host}/old/scores\n")
    monkeypatch.setenv("LOCAL_CONFIG", str(config))
    monkeypatch.setenv("ROOT", str(host / "new"))
    assert hpc.fixed_paths() == ["SCORE_CACHE"]
    config.write_text(f"ROOT={host}/old\nCOMPUTE=slurm\n")
    assert hpc.fixed_paths() == []
    config.write_text(
        f"ROOT={host}/old\nCOMPUTE=slurm\nSCORE_CACHE={host}/old/scores\n"
    )
    assert hpc.login_submit("finetune") == 1
    assert "SCORE_CACHE" in capsys.readouterr().err


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Set the queue's jobs, as (id, name) pairs; ours is `new`."""
    root = tmp_path / "new"
    monkeypatch.setattr(localconfig, "read", lambda: {"ROOT": str(root)})
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")

    def put(*rows):
        lines = "\n".join(f"echo '{i} {name} x'" for i, name in rows)
        _script(bin_ / "squeue", lines or ":")

    put.ours = compute.root_key(root)
    put.other = compute.root_key(tmp_path / "old")
    return put


def test_a_launch_queues_behind_another_root_s_run(queue):
    # Its controller, its jobs and an older run's that name no ROOT: each
    # controller counts its own GPUs, so two runs never work at once.
    queue(
        (1, f"bdbv-controller-{queue.other}"),
        (2, f"bdbv-{queue.other}_u"),
        (3, "bdbv_39aaa580-0199"),
        (4, f"bdbv-controller-{queue.ours}"),
        (5, f"bdbv-{queue.ours}_u"),
        (6, "hub-forecast-2027-01-02"),
    )
    assert [job for job, _ in hpc.other_runs()] == ["1", "2", "3"]
    queue((4, f"bdbv-controller-{queue.ours}"))
    assert hpc.other_runs() == []


def test_a_controller_starts_only_once_other_runs_have_ended(queue, capsys):
    # Jobs an ended controller left, and a controller submitted before
    # this one; a later one waits for this.
    steps = [
        [(2, f"bdbv-{queue.other}_u"), (9, f"bdbv-controller-{queue.other}")],
        [(1, f"bdbv-controller-{queue.other}")],
        [(9, f"bdbv-controller-{queue.other}")],
    ]
    queue(*steps.pop(0))
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        queue(*steps.pop(0))

    hpc.wait_for_others("5", sleep=sleep)
    assert len(slept) == 2
    assert not steps
    assert "bdbv-" in capsys.readouterr().out


def test_a_queue_that_does_not_answer_is_asked_again(queue, tmp_path):
    _script(tmp_path / "bin" / "squeue", "exit 1")
    slept = []
    hpc.wait_for_others("5", sleep=lambda s: (slept.append(s), queue()))
    assert len(slept) == 1


def _repo(tmp_path):
    def git(*args, at):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=at,
            check=True,
            capture_output=True,
        )

    origin, here, other = (tmp_path / n for n in ("origin", "here", "other"))
    origin.mkdir()
    git("init", "-qb", "main", at=origin)
    git("commit", "-q", "--allow-empty", "-m", "one", at=origin)
    git("clone", "-q", str(origin), str(here), at=tmp_path)
    git("commit", "-q", "--allow-empty", "-m", "two", at=origin)
    return git, origin, here, other


def test_a_ref_behind_origin_is_origin_s(tmp_path, monkeypatch):
    # REF=main is the main that is merged, not this checkout's old one.
    git, origin, here, _ = _repo(tmp_path)
    monkeypatch.setattr(hpc, "CHECKOUT", here)
    want = subprocess.run(
        ["git", "rev-parse", "main"],
        cwd=origin,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert hpc.pushed_commit("main")[0] == want
    # A commit only here is still refused.
    git("commit", "-q", "--allow-empty", "-m", "mine", at=here)
    with pytest.raises(SystemExit, match="push"):
        hpc.pushed_commit("main")


def test_every_task_of_a_run_takes_root():
    text = (ROOT / "workflow" / "Taskfile.yml").read_text()
    for what in (
        "train",
        "status",
        "logs",
        "stop",
        "results",
        "dashboard",
        "dashboard-write",
    ):
        lines = [
            line
            for line in text.splitlines()
            if f"hpc.py {what} " in line or f"hpc.py {what}{{{{" in line
        ]
        assert lines, what
        assert all('--root "{{.ROOT}}"' in line for line in lines), what


@pytest.fixture
def submitted(host, monkeypatch):
    """Submit under the ROOT `new`; return its code and what was sent."""
    monkeypatch.setenv("LOCAL_CONFIG", str(host / "repo/config/local.env"))
    monkeypatch.setenv("HOME", str(host))
    monkeypatch.setenv("ROOT", str(host / "new"))
    monkeypatch.setattr(hpc.doctor, "checks", list)
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("", 0))
    monkeypatch.setattr(hpc, "clean_markers", lambda _cfg: None)
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    monkeypatch.setattr(hpc, "_listed", list)
    sent = []

    def run(command, **_k):
        sent.append(command[0])
        return subprocess.CompletedProcess(command, 0, "", "")

    state = type("S", (), {"commit": "abc", "env": lambda _s: {}})()
    monkeypatch.setattr(hpc.codestate, "of", lambda *_: state)

    def submit():
        sent.clear()
        with monkeypatch.context() as m:
            m.setattr(hpc.subprocess, "run", run)
            return hpc.login_submit("finetune"), list(sent)

    return submit


def test_a_new_root_gets_the_finished_rounds_before_its_controller(
    host, submitted
):
    test = hpc.config_test_round()
    _round(host / "old", 70)
    _round(host / "old", 71, batches=39)
    _round(host / "old", test)
    before = _files(host / "old")
    assert submitted() == (0, ["task", "sbatch", "sbatch"])
    assert [p.name for p in (host / "new/rounds").iterdir()] == ["r70"]
    assert _files(host / "old") == before
    # Again, with its rounds in, it copies nothing.
    held = _files(host / "new")
    assert submitted()[0] == 0
    assert _files(host / "new") == held


def test_no_controller_is_submitted_after_a_failed_copy(
    host, submitted, monkeypatch, capsys
):
    import copy_sims

    _round(host / "old", 70)
    monkeypatch.setattr(copy_sims, "copy", lambda *_: 1)
    assert submitted() == (1, [])
    assert "not submitted" in capsys.readouterr().err


def test_nothing_is_brought_without_rounds_or_to_the_config_s_own_root(
    host, submitted, monkeypatch
):
    assert submitted()[0] == 0
    _round(host / "old", 70)
    monkeypatch.setenv("ROOT", str(host / "old"))
    before = _files(host / "old")
    assert submitted()[0] == 0
    assert _files(host / "old") == before


@pytest.mark.parametrize("fresh", ["", "finetuned"])
def test_a_second_launch_leaves_the_live_run_as_it_is(
    host, submitted, monkeypatch, capsys, fresh
):
    # Its scoring jobs would be cancelled and its training moved aside.
    _round(host / "old", 70)
    rows = [
        ("ours", "7", f"bdbv-controller-{compute.root_key(host / 'new')}", ""),
        ("ours", "8", "bdbv-x_u", "rule_score_germany_shard_wildcards_x"),
    ]
    monkeypatch.setattr(hpc, "_listed", lambda: rows)
    monkeypatch.setenv("FRESH", fresh)
    assert submitted() == (1, [])
    assert "7" in capsys.readouterr().err
    assert not (host / "new").exists()


def test_a_second_launch_readies_nothing_on_the_host(
    host, tmp_path, monkeypatch, capsys
):
    # The live run reads its worktree and the paper's files in it.
    name = f"bdbv-controller-{compute.root_key(host / 'new')}"
    _script(tmp_path / "bin" / "squeue", f"echo '7 {name}'")
    readied = []
    monkeypatch.setattr(hpc, "pushed_commit", readied.append)
    monkeypatch.setattr(hpc.paperstage, "send_rounds", readied.append)
    assert hpc.main(["train", "--ref", "main", "--root", "new"]) == 1
    assert "controller 7" in capsys.readouterr().err
    assert readied == []
    monkeypatch.delenv("HOST_ROOT")
    assert hpc.live_there("hpc", f"{host}/repo") == []


def test_a_host_with_no_checkout_yet_has_no_live_run(host):
    assert hpc.live_there("hpc", f"{host}/none") == []
