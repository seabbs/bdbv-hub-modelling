"""`task workflow:all`: from training to the development paper.

Every command is a stand-in: no ssh, no Slurm, no training, no paper.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "workflow" / "scripts"), str(ROOT / "workflow")]

import hpc  # noqa: E402
import run_all  # noqa: E402
from flowlib import compute  # noqa: E402

NEW = {"jobs": [], "record": {}, "alive": False, "log": ""}
QUEUED = {**NEW, "jobs": [["7", "PENDING"]]}
LIVE = {**NEW, "jobs": [["7", "RUNNING"]]}
RECORD = {"runs": [], "variant": "", "commit": "abc", "checkout": "/r/c-abc"}
FINISHED = {
    **NEW,
    "record": {
        **RECORD,
        "state": "finished",
        "done": ["finetune", "paper-development"],
    },
}
NO_PAPER = {
    **NEW,
    "record": {
        **RECORD,
        "state": "failed",
        "stage": "paper-development",
        "done": ["finetune"],
    },
    "log": "/r/l.log",
}
FAILED = {**NEW, "record": {**RECORD, "state": "failed"}, "log": "/r/l.log"}
STOPPED = {**NEW, "record": {**RECORD, "state": "running"}}
REAL_TRAIN = hpc.train
DROP = run_all.UnseenError("Connection timed out")


class World:
    """The host as each look finds it, and what the command then did."""

    def __init__(self):
        self.did, self.looks, self.slept = [], [], []
        self.train_code, self.results_codes = 0, [0]


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World()
    cfg = {
        "CLUSTER": "h:p",
        "ROOT": str(tmp_path),
        "TARGETS": "simulate finetune score",
        "DASHBOARD_PORT": "1",
    }
    w.cfg = cfg
    monkeypatch.setattr(run_all.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(run_all.signal, "signal", lambda *_: None)
    monkeypatch.setattr(run_all.time, "sleep", w.slept.append)
    for name in ("RUNS", "VARIANT", "PARALLEL_RUNS", "TARGETS"):
        # Set first, so what the command sets ends with the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("AUTO_RELEASE", "dev")
    monkeypatch.setenv("RSYNC_RSH", "ssh")

    def look(_cfg):
        found = w.looks.pop(0)
        if isinstance(found, Exception):
            raise found
        return found

    def train(o):
        w.did.append(("train", o.target, o.runs, o.ref, o.variant, o.once))
        return w.train_code

    def recorded(target):
        w.did.append(("here", target, os.environ.get("RUNS", "")))
        return w.train_code

    def results(run="", checkout=""):
        w.did.append(("results", run, checkout))
        code = w.results_codes.pop(0)
        if code == 255:
            raise subprocess.CalledProcessError(255, "ssh")
        return code

    def run(cmd, env, **_):
        w.did.append(("run", cmd))
        w.env = env
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_all, "look", look)
    monkeypatch.setattr(hpc, "train", train)
    monkeypatch.setattr(hpc, "recorded", recorded)
    monkeypatch.setattr(hpc, "results", results)
    monkeypatch.setattr(run_all.subprocess, "run", run)
    kept = []
    monkeypatch.setattr(run_all.Dashboard, "keep", lambda _: kept.append("on"))
    monkeypatch.setattr(run_all.Dashboard, "stop", lambda _: kept.append("off"))
    w.dashboard = kept
    return w


PAPER = ("run", ["task", "workflow:paper", "MODE=development"])
HOME = ("results", "", "/r/c-abc")
# No target: `train`'s own default, the paper stage with it.
TRAIN = ("train", "", "", "", "", True)


def test_one_call_goes_from_nothing_to_the_paper(world):
    world.looks = [NEW, QUEUED, LIVE, LIVE, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [TRAIN, HOME, PAPER]
    assert world.dashboard == ["on", "on", "on", "off"]
    assert world.slept == [run_all.EVERY] * 3


@pytest.mark.parametrize("live", [QUEUED, LIVE])
def test_a_live_run_is_waited_for_not_submitted(world, live):
    world.looks = [live, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [HOME, PAPER]


def test_a_finished_run_is_not_trained_again(world):
    world.looks = [FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [HOME, PAPER]


@pytest.mark.parametrize(
    ("found", "says"), [(FAILED, "failed"), (STOPPED, "stopped")]
)
def test_a_run_that_did_not_finish_is_reported_not_restarted(
    world, found, says
):
    world.looks = [found]
    with pytest.raises(SystemExit) as e:
        run_all.main([])
    assert says in str(e.value)
    assert "workflow:logs" in str(e.value)
    assert "RESTART=1" in str(e.value)
    assert found["log"] in str(e.value)
    assert world.did == []


def test_a_run_that_fails_while_waited_for_builds_no_paper(world):
    # A second look first, as a shared disk may show the record late.
    world.looks = [LIVE, STOPPED, FAILED]
    with pytest.raises(SystemExit, match="failed"):
        run_all.main([])
    assert world.did == []
    assert world.slept == [run_all.EVERY, run_all.SOON]
    world.looks = [LIVE, STOPPED, FINISHED]
    assert run_all.main([]) == 0


def test_a_restart_is_asked_for_and_happens_once(world):
    world.looks = [FAILED, LIVE, FAILED, FAILED]
    with pytest.raises(SystemExit, match="failed"):
        run_all.main(["--restart"])
    assert world.did == [TRAIN]


def test_a_coordinator_is_never_joined_even_on_a_restart(world):
    world.looks = [{**NEW, "coordinator": True}]
    with pytest.raises(SystemExit, match="workflow:stop"):
        run_all.main(["--restart"])
    assert world.did == []


def test_a_dropped_connection_only_delays_the_next_look(world):
    world.looks = [LIVE, DROP, DROP, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [HOME, PAPER]
    assert world.slept == [run_all.EVERY] * 3


def test_a_first_look_that_fails_starts_nothing(world):
    world.looks = [DROP]
    with pytest.raises(SystemExit, match="Nothing was started"):
        run_all.main([])
    assert world.did == []


def test_a_submit_cut_short_is_looked_for_not_sent_again(world):
    world.train_code = 255
    world.looks = [NEW, NEW, DROP, NEW, QUEUED, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [TRAIN, HOME, PAPER]
    world.did.clear()
    world.looks = [NEW] * (run_all.LOOKS + 2)
    with pytest.raises(SystemExit, match="did not start"):
        run_all.main([])
    assert world.did == [TRAIN]


def test_a_refused_submit_ends_the_command_with_its_code(world):
    world.train_code = 3
    world.looks = [NEW]
    with pytest.raises(SystemExit) as e:
        run_all.main([])
    assert e.value.code == 3
    assert world.did == [TRAIN]


def test_the_options_are_train_s(world):
    record = {**RECORD, "state": "finished", "variant": "half-lr"}
    world.looks = [NEW, LIVE, {**NEW, "record": record}]
    args = ["--runs", "tiny-finetuned", "--ref", "r1", "--variant", "half-lr"]
    assert run_all.main(args) == 0
    sent = ("train", "", "tiny-finetuned", "r1", "half-lr", True)
    assert world.did[0] == sent
    assert world.env["VARIANT"] == "half-lr"


def test_other_options_finished_here_start_a_run(world):
    other = {**NEW, "record": {**FINISHED["record"], "runs": ["nobiases"]}}
    world.looks = [other, LIVE, FINISHED]
    assert run_all.main([]) == 0
    assert world.did[0] == TRAIN


@pytest.mark.parametrize(
    ("args", "target"),
    [
        ([], "finetune paper-development"),
        (["--runs", "tiny-finetuned"], "finetune"),
        (["--variant", "half-lr"], "finetune"),
    ],
)
def test_it_starts_the_targets_train_does(world, monkeypatch, args, target):
    sent = []
    monkeypatch.setattr(hpc, "train", REAL_TRAIN)
    monkeypatch.setattr(
        hpc, "submit", lambda t, *a: sent.append((t, a[-1])) or 0
    )
    record = {
        **FINISHED["record"],
        "variant": "half-lr" if "--variant" in args else "",
    }
    world.looks = [NEW, LIVE, {**NEW, "record": record}]
    assert run_all.main(args) == 0
    assert sent == [(target, True)]


def test_a_failed_paper_stage_is_said_and_nothing_made_here(world):
    world.looks = [LIVE, NO_PAPER, NO_PAPER]
    with pytest.raises(SystemExit) as e:
        run_all.main(["--ref", "r1"])
    said = str(e.value)
    assert "Training finished" in said
    assert "paper stage failed" in said
    # The run's own commit, as a branch may have moved since.
    assert "task workflow:train TARGET=paper-development REF=abc" in said
    assert "/r/l.log" in said
    assert world.did == []


def test_the_offer_names_the_root_and_the_run_s_own_commit(world, monkeypatch):
    monkeypatch.setenv(hpc.HOST_ROOT, "")
    commit = "abcdef0123456789"
    record = {
        **NO_PAPER["record"],
        "state": "running",
        "commit": commit,
        "checkout": "/r/c-abcdef012345",
    }
    world.looks = [{**NO_PAPER, "record": record}]
    with pytest.raises(SystemExit) as e:
        run_all.main(["--root", "/other"])
    said = str(e.value)
    assert f"TARGET=paper-development REF={commit} ROOT=/other" in said
    assert "paper stage stopped" in said


def test_a_run_trained_with_no_paper_stage_makes_none_here(world):
    record = {**RECORD, "state": "finished", "target": "finetune"}
    world.looks = [{**NEW, "record": record}]
    with pytest.raises(SystemExit, match="paper stage has not run"):
        run_all.main([])
    assert world.did == []
    # Some runs, or a variant's, have none to wait for.
    world.looks = [{**NEW, "record": record}]
    assert run_all.main(["--runs", "tiny-finetuned"]) == 0
    assert world.did == [HOME, PAPER]


def test_a_record_that_shows_late_is_not_a_failed_paper_stage(world):
    world.looks = [LIVE, NO_PAPER, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [HOME, PAPER]


@pytest.mark.parametrize("found", [FINISHED, NO_PAPER])
def test_a_restart_of_a_trained_run_is_started_once(world, found):
    world.looks = [found, LIVE, FINISHED]
    assert run_all.main(["--restart"]) == 0
    assert world.did == [TRAIN, HOME, PAPER]


def test_an_old_end_is_not_the_end_of_a_restart_cut_short(world):
    world.train_code = 255
    world.looks = [FINISHED] * (run_all.LOOKS + 2)
    with pytest.raises(SystemExit, match="did not start"):
        run_all.main(["--restart"])
    assert world.did == [TRAIN]


def test_the_paper_here_trains_nothing_and_nothing_uploads(world, monkeypatch):
    monkeypatch.setenv("MODE", "paper")
    monkeypatch.setenv("RUNS", "")
    world.looks = [FINISHED]
    assert run_all.main([]) == 0
    assert world.did[-1] == PAPER
    assert world.env["TARGETS"] == "simulate score"
    assert world.env["AUTO_RELEASE"] == "off"
    assert "RUNS" not in world.env


def test_the_copy_home_is_tried_again_when_the_line_drops(world):
    world.looks = [FINISHED]
    world.results_codes = [255, 12, 0]
    assert run_all.main([]) == 0
    assert world.did == [HOME, HOME, HOME, PAPER]


def test_results_that_clash_build_no_paper(world):
    world.looks = [FINISHED]
    world.results_codes = [1]
    assert run_all.main([]) == 1
    assert world.did == [HOME]


def test_with_no_cluster_it_trains_here_then_builds_the_paper(world):
    world.cfg["CLUSTER"] = ""
    world.looks = [NEW, FINISHED]
    assert run_all.main([]) == 0
    assert world.did == [("here", "finetune", ""), PAPER]
    assert "TARGETS" not in world.env
    assert world.dashboard[0] == "on"


def test_here_an_interrupted_run_resumes_and_a_failed_one_does_not(world):
    world.cfg["CLUSTER"] = ""
    world.looks = [STOPPED, FINISHED]
    assert run_all.main([]) == 0
    assert world.did[0][0] == "here"
    world.did.clear()
    world.looks = [NEW, FAILED]
    world.train_code = 1
    with pytest.raises(SystemExit, match="failed"):
        run_all.main([])
    assert [d[0] for d in world.did] == ["here"]
    world.looks = [FAILED]
    with pytest.raises(SystemExit, match="failed"):
        run_all.main([])
    assert [d[0] for d in world.did] == ["here"]


def test_here_with_some_runs_the_paper_trains_no_other(world):
    world.cfg["CLUSTER"] = ""
    world.looks = [NEW, FINISHED]
    assert run_all.main(["--runs", "tiny-finetuned"]) == 0
    assert world.did[0] == ("here", "finetune", "tiny-finetuned")
    assert "finetune" not in world.env["TARGETS"]


@pytest.mark.parametrize(
    ("args", "cfg", "says"),
    [
        (["--runs", "nope"], {}, "No run nope"),
        (["--fresh", "tiny-finetuned"], {}, "FRESH"),
        ([], {"CLUSTER": "", "COMPUTE": "slurm"}, "login node"),
        (["--ref", "r"], {"CLUSTER": ""}, "REF"),
        ([], {"CLUSTER": "", "TARGETS": "score"}, "TARGETS"),
    ],
)
def test_what_it_cannot_do_it_refuses_first(world, capsys, args, cfg, says):
    world.cfg.update(cfg)
    assert run_all.main(args) == 2
    assert says in capsys.readouterr().err
    assert world.did == []


def test_ctrl_c_leaves_the_run_going(world, monkeypatch, capsys):
    def interrupted(_):
        raise KeyboardInterrupt

    world.looks = [LIVE]
    monkeypatch.setattr(run_all.time, "sleep", interrupted)
    assert run_all.main([]) == 130
    assert "Call this again" in capsys.readouterr().out
    assert world.did == []
    assert world.dashboard[-1] == "off"


def test_a_root_on_the_host_goes_with_every_command(world, monkeypatch):
    # Set, so the test's end takes away what the command puts there.
    monkeypatch.setenv(hpc.HOST_ROOT, "")
    monkeypatch.setenv("ROOT", "/laptop")
    world.looks = [NEW, LIVE, FINISHED]
    assert run_all.main(["--root", "/other"]) == 0
    assert "export ROOT=/other" in hpc.on_cluster("h", "p", "x")[-1]
    # The paper reads that ROOT's own folder here, and nothing of the
    # run this machine keeps.
    own = str(hpc.home_of(world.cfg)[0])
    assert own != world.cfg["ROOT"]
    assert world.env["ROOT"] == own
    assert world.env["SCORE_CACHE"] == f"{own}/scores"
    assert world.env["BDBV_LOCAL_ROOT"] == f"{own}/{hpc.ENDPOINTS}"
    overlay = json.loads(Path(world.env["PAPER_CONFIG"]).read_text())
    assert overlay["results"] == f"{own}/paper/results"
    assert overlay["germany"]["results"].startswith(own)
    assert overlay["synthetic"]["forecasts"]["development"].startswith(own)
    assert "paper" not in overlay["synthetic"]["forecasts"]
    world.looks = [FAILED]
    with pytest.raises(SystemExit, match="all ROOT=/other RESTART=1"):
        run_all.main(["--root", "/other"])


def test_here_a_root_is_the_run_s_and_the_paper_s(world, monkeypatch):
    monkeypatch.setenv("ROOT", "/default")
    world.cfg["CLUSTER"] = ""
    world.looks = [FINISHED]
    assert run_all.main(["--root", "/other"]) == 0
    assert world.env["ROOT"] == "/other"


def test_the_runs_to_train_are_the_config_s():
    import yaml

    want = yaml.safe_load(hpc.CONFIG.read_text())["train_runs"]
    assert hpc.config_train_runs() == want


def test_a_look_is_one_ssh_call_that_reads_the_host(tmp_path, monkeypatch):
    # `ssh` runs its command here, in a stand-in checkout of the host's.
    there, root, bin_ = (tmp_path / n for n in ("there", "root", "bin"))
    for folder in (there, bin_, root / "logs"):
        folder.mkdir(parents=True)
    (there / "workflow").symlink_to(ROOT / "workflow")
    (tmp_path / "host.env").write_text(f"ROOT={root}\nCOMPUTE=slurm\n")
    calls = tmp_path / "calls"
    name = f"bdbv-controller-{compute.root_key(root)}"
    path = f"{bin_}:{Path(sys.executable).parent}:/usr/bin:/bin"
    programs = {
        "ssh": f'echo call >>{calls}\nfor c; do :; done\necho "a banner"\n'
        f'export LOCAL_CONFIG={tmp_path}/host.env\ncase "$c" in "bash -lc "*) '
        # Not a login shell, which would reset PATH.
        f'eval "bash -c ${{c#bash -lc }}";; esac',
        "squeue": f"echo 7 {name} RUNNING",
        "sacct": "exit 0",
        "pgrep": "exit 1",
    }
    for program, body in programs.items():
        (bin_ / program).write_text(f"#!/bin/bash\n{body}\n")
        (bin_ / program).chmod(0o755)
    monkeypatch.setenv("PATH", path)
    for key in ("ROOT", "COMPUTE"):
        monkeypatch.delenv(key, raising=False)
    cfg = {"CLUSTER": f"h:{there}"}
    found = run_all.look(cfg)
    assert found["jobs"] == [["7", "RUNNING"]]
    assert calls.read_text().split() == ["call"]
    (bin_ / "squeue").write_text("#!/bin/bash\necho slow >&2; exit 1\n")
    with pytest.raises(run_all.UnseenError):
        run_all.look(cfg)
    with pytest.raises(run_all.UnseenError, match="No such file"):
        run_all.look({"CLUSTER": f"h:{tmp_path}/absent"})


def test_the_dashboard_starts_once_and_not_beside_another(monkeypatch):
    started = []

    class Process:
        def __init__(self, cmd, **_):
            started.append(cmd)
            self.code = None

        def poll(self):
            return self.code

        def terminate(self):
            self.code = 0

        def wait(self, _):
            return 0

    monkeypatch.setattr(run_all.subprocess, "Popen", Process)
    d = run_all.Dashboard({"DASHBOARD_PORT": "1"})
    monkeypatch.setattr(d, "taken", lambda: False)
    d.keep()
    d.keep()
    assert len(started) == 1
    assert started[0][-1] == "dashboard"
    # It ended by itself, such as when the line dropped: started again.
    d.process.code = 1
    d.keep()
    assert len(started) == 2
    d.stop()
    monkeypatch.setattr(d, "taken", lambda: True)
    d.keep()
    assert len(started) == 2


def _dry(*args):
    out = subprocess.run(
        ["task", "--dry", *args], cwd=ROOT, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    return out.stdout + out.stderr


@pytest.mark.skipif(not shutil.which("task"), reason="needs task")
def test_the_task_passes_its_options_and_restarts_only_when_asked():
    got = _dry("workflow:all", "RUNS=a b", "ROOT=/x", "REF=r", "VARIANT=v")
    assert "run_all.py" in got
    assert '--runs "a b" --root "/x" --ref "r" --variant "v"' in got
    assert "--restart" not in got
    assert "--restart" not in _dry("workflow:all", "RESTART=0")
    assert "--restart" in _dry("workflow:all", "RESTART=1")
    assert "CLUSTER= python3" in _dry("workflow:all", "LOCAL=1")
    assert "snakemake all" in _dry("workflow:this-machine")


def test_the_public_dashboard_is_published_only_when_asked(monkeypatch):
    made = []

    class Copy:
        def __init__(self, cmd, **_):
            made.append(cmd[-1])

        def poll(self):
            return 0

        def wait(self, *_):
            return 0

    now = [0.0]
    monkeypatch.setattr(run_all.subprocess, "Popen", Copy)
    monkeypatch.setattr(run_all.time, "monotonic", lambda: now[0])
    off = run_all.Public({})
    off.keep()
    off.finish()
    assert made == []
    on = run_all.Public({"DASHBOARD_EVERY": "60"})
    for minutes in (0, 5, 55, 60, 65):
        now[0] = 60.0 * minutes
        on.keep()
    assert made == ["publish"] * 2
    on.finish()
    assert made == ["publish"] * 3


def test_dashboard_every_must_be_minutes():
    with pytest.raises(SystemExit, match="DASHBOARD_EVERY"):
        run_all.Public({"DASHBOARD_EVERY": "hourly"})
