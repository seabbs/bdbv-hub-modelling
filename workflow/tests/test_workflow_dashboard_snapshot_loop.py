"""The cluster's snapshot loop: each build in a process of its own,
logged, ended when it runs long, and the loop carries on."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))

import dashboard


def _child(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def _loop(argv, out, **kw):
    lines: list[str] = []
    kw.setdefault("timeout", 30.0)
    dashboard.snapshot_loop(
        argv, out, every=0.0, rounds=2, log=lines.append, **kw
    )
    return lines


def _ok_child(out: Path) -> list[str]:
    code = (
        "import pathlib,sys;p=pathlib.Path(sys.argv[1]);"
        "p.mkdir(exist_ok=True);(p/'index.html').write_text('x')"
    )
    return [*_child(code), str(out)]


def test_a_build_that_fails_is_logged_and_the_loop_carries_on(tmp_path):
    out = tmp_path / "snap"
    lines = _loop(_child("raise SystemExit(3)"), out)
    failed = [x for x in lines if "failed" in x]
    assert len(failed) == 2
    assert "exit 3" in failed[0]


def test_a_build_killed_by_a_signal_names_the_likely_memory_limit(tmp_path):
    out = tmp_path / "snap"
    lines = _loop(_child("import os,signal;os.kill(os.getpid(),9)"), out)
    assert any("SIGKILL" in x and "memory" in x for x in lines)


def test_a_build_that_runs_long_is_ended_and_logged(tmp_path):
    out = tmp_path / "snap"
    lines = _loop(_child("import time;time.sleep(30)"), out, timeout=0.5)
    ended = [x for x in lines if "ended" in x]
    assert len(ended) == 2


def test_a_good_build_is_logged_with_its_time(tmp_path):
    out = tmp_path / "snap"
    lines = _loop(_ok_child(out), out)
    assert sum("built in" in x for x in lines) == 2
    status = json.loads((out / dashboard.BUILD_STATUS).read_text())
    assert status["ok"] is True
    assert status["last_ok"] == status["at"]


def test_a_failed_build_marks_the_last_snapshot_stale(tmp_path):
    out = tmp_path / "snap"
    _loop(_ok_child(out), out)
    good = json.loads((out / dashboard.BUILD_STATUS).read_text())
    # A build that fails part way leaves its own folder beside the snapshot.
    half = (
        "import os,pathlib,sys;"
        "pathlib.Path(sys.argv[1]+'.new-'+str(os.getpid())).mkdir();"
        "raise SystemExit(1)"
    )
    _loop([*_child(half), str(out)], out)
    status = json.loads((out / dashboard.BUILD_STATUS).read_text())
    assert status["ok"] is False
    assert "exit 1" in status["outcome"]
    assert status["last_ok"] == good["at"]
    # The old snapshot is kept whole and the half-written one removed.
    assert (out / "index.html").read_text() == "x"
    assert list(tmp_path.glob("snap.new-*")) == []


def test_the_build_command_is_one_snapshot_without_the_loop():
    a = dashboard.parser().parse_args(
        ["--snapshot", "/s", "--every", "300", "--run", "r", "--while-pid", "9"]
    )
    argv = dashboard.snapshot_command(a)
    assert "--every" not in argv
    assert argv[argv.index("--snapshot") + 1] == "/s"
    assert argv[argv.index("--run") + 1] == "r"
    # Each build posts the alerts, as the served page does.
    assert "--alerts" in argv
    # A build ends with the run it is for.
    assert argv[argv.index("--while-pid") + 1] == "9"


def test_the_timeout_can_be_set_on_the_command_line():
    a = dashboard.parser().parse_args(["--timeout", "60"])
    assert a.timeout == 60
    assert dashboard.parser().parse_args([]).timeout == (
        dashboard.SNAPSHOT_TIMEOUT
    )


def test_a_link_whose_target_is_gone_does_not_stop_a_build(tmp_path):
    from flowlib.dashboard import context

    train = tmp_path / "runs" / "r" / "train"
    train.mkdir(parents=True)
    (train / "blocks.pkl").symlink_to(tmp_path / "gone.pkl")
    assert context.active_runs(["r"], tmp_path) == ["r"]
