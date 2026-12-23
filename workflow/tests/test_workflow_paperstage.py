"""The paper stage follows training and never touches it.

No cluster, GPU or network: Slurm, ssh and Snakemake are stand-ins, but
for the dry run of the stage's own plan.
"""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "workflow" / "scripts"))
sys.path.insert(0, str(ROOT / "workflow"))

import hpc  # noqa: E402
import paper_run  # noqa: E402
from flowlib import controllerstate, paperstage  # noqa: E402

GPU_JOBS = (
    "forecasts",
    "pairing_ebola",
    "ebola_backtest",
    "ebola_backtest_draws",
    "ebola_ablation_development",
    "synthetic_forecasts_development",
)


def _done(argv, code=0, out=""):
    return subprocess.CompletedProcess(argv, code, out, "")


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A Slurm host's `recorded`, its tasks failing as `codes` says."""
    calls, codes, plans = [], {}, {}
    cfg = {"COMPUTE": "slurm", "ROOT": str(tmp_path), "HF_HOME": "/hf"}
    monkeypatch.setattr(hpc.localconfig, "read", lambda *_a: cfg)
    monkeypatch.setenv("BDBV_CODE_COMMIT", "abc")
    for key in ("TARGETS", "HF_HOME", "AUTO_RELEASE", "RUNS", "VARIANT"):
        monkeypatch.setenv(key, "")

    def run(argv, **_kw):
        name = argv[1].removeprefix("workflow:")
        if "-n" in argv:
            return _done(argv, out=plans.get(name, ""))
        calls.append(name)
        return _done(argv, codes.get(name, 0))

    monkeypatch.setattr(hpc.subprocess, "run", run)
    # `controller` holds the real `run` as its default.
    real = hpc.controller
    monkeypatch.setattr(
        hpc, "controller", lambda t, stop=None: real(t, run=run, stop=stop)
    )

    class Host:
        def record(self):
            return json.loads((tmp_path / controllerstate.RECORD).read_text())

    Host.calls, Host.codes, Host.plans = calls, codes, plans
    return Host()


def test_the_paper_follows_training_to_its_end(host):
    assert hpc.main(["controller", *paperstage.DEFAULT.split()]) == 0
    assert host.calls == ["finetune", "paper-development"]
    assert host.record()["state"] == "finished"
    assert host.record()["done"] == ["finetune", "paper-development"]


def test_failed_training_starts_no_paper(host):
    host.codes["finetune"] = 1
    assert hpc.recorded(paperstage.DEFAULT) == 1
    assert host.calls == ["finetune"]
    record = host.record()
    assert (record["state"], record["stage"]) == ("failed", "finetune")
    assert "finetune failed" in paperstage.told(record)


def test_a_failed_paper_leaves_the_training_finished(host):
    host.codes["paper-development"] = 1
    assert hpc.recorded(paperstage.DEFAULT) == 1
    assert host.calls == ["finetune", "paper-development"]
    record = host.record()
    assert (record["state"], record["stage"]) == ("failed", "paper-development")
    assert "paper-development failed" in paperstage.told(record)
    assert "finished: finetune" in paperstage.told(record)
    found = {"record": record, "alive": False}
    assert controllerstate.stage(found, every=["a"]) == "finished"


@pytest.mark.parametrize(
    "rule", ["train_run", "simulate_part", "score_run_germany", "await_segment"]
)
def test_the_paper_stage_never_trains_or_scores(host, rule, capsys):
    host.plans["paper-development"] = f"{rule} 1\nforecasts 3\ntotal 4\n"
    assert hpc.recorded(paperstage.DEFAULT) != 0
    assert host.calls == ["finetune"]
    assert rule in capsys.readouterr().err


def test_a_missing_download_does_not_stop_the_launch(tmp_path, capsys):
    paperstage.fetch(tmp_path, "/hf", run=lambda argv, **_: _done(argv, 1))
    assert "Training starts all the same" in capsys.readouterr().err
    assert not paperstage.send_rounds(
        tmp_path, "h", "p", run=lambda argv, **_: _done(argv, 1)
    )

    def absent(*_a, **_k):
        raise FileNotFoundError("uv")

    assert not paperstage.send_rounds(tmp_path, "h", "p", run=absent)


def _submitted(monkeypatch, tmp_path, *args, fails=""):
    """The commands `hpc.py train` runs on the laptop."""
    sent = []
    cfg = {"CLUSTER": "h:p", "ROOT": str(tmp_path)}
    monkeypatch.setattr(hpc.localconfig, "read", lambda: cfg)
    monkeypatch.setattr(hpc, "pushed_commit", lambda _ref: ("abc", "url"))
    monkeypatch.setattr(hpc, "live_there", lambda *_: [])

    def run(argv, **_kw):
        sent.append(argv)
        return _done(argv, int(argv[0] == fails))

    monkeypatch.setattr(hpc.subprocess, "run", run)
    assert hpc.main(["train", *args]) == 0
    return sent


def test_the_laptop_sends_the_rounds_before_the_submit(monkeypatch, tmp_path):
    made, rsync, ssh = _submitted(monkeypatch, tmp_path, "--ref", "r")
    assert made[0] == "uv"
    assert any(a.endswith(paperstage.ROUNDS[0]) for a in made)
    assert rsync[-1] == f"h:p/{paperstage.SENT}/"
    command = shlex.split(ssh[2])[2]
    assert command.index("cp ") < command.index("login-submit")
    assert "finetune paper-development" in command


def test_rounds_that_cannot_be_fetched_still_submit(monkeypatch, tmp_path):
    made, ssh = _submitted(monkeypatch, tmp_path, "--ref", "r", fails="uv")
    assert made[0] == "uv"
    assert "login-submit" in ssh[2]
    assert "cp " not in ssh[2]


@pytest.mark.parametrize(
    "args", [("--run", "tiny-finetuned"), ("--target", "finetune")]
)
def test_one_run_or_target_starts_no_paper(monkeypatch, tmp_path, args):
    (ssh,) = _submitted(monkeypatch, tmp_path, *args)
    assert "paper-development" not in ssh[2]


def test_a_stuck_paper_fetch_ends_with_a_warning(tmp_path, capsys):
    def stuck(argv, **kw):
        raise subprocess.TimeoutExpired(argv, kw["timeout"])

    paperstage.fetch(tmp_path, "/hf", run=stuck)
    assert not paperstage.send_rounds(tmp_path, "h", "p", run=stuck)
    assert capsys.readouterr().err.count("Training starts all the same") == 3


def test_a_failed_paper_fetch_on_the_login_node_still_submits(
    monkeypatch, tmp_path
):
    sent = []
    cfg = {"COMPUTE": "slurm", "ROOT": str(tmp_path)}
    monkeypatch.setattr(hpc.localconfig, "read", lambda *_a: cfg)
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    monkeypatch.setattr(hpc.doctor, "checks", list)
    monkeypatch.setattr(hpc.doctor, "report", lambda _c: ("", 0))
    monkeypatch.setattr(hpc, "clean_markers", lambda _cfg: "")
    monkeypatch.setattr(hpc, "jobs_can_submit", lambda _cfg: True)
    for name in ("stale_jobs", "old_jobs", "left_alone"):
        monkeypatch.setattr(hpc, name, list)
    for key in hpc.OFFLINE:
        monkeypatch.setenv(key, "")

    class State:
        commit = "abc"

        def env(self):
            return {}

    monkeypatch.setattr(hpc.codestate, "of", lambda *_a: State())

    def run(argv, **_kw):
        sent.append(argv)
        return _done(argv, int("workflow:fetch-paper" in argv))

    monkeypatch.setattr(hpc.subprocess, "run", run)
    assert hpc.login_submit(paperstage.DEFAULT) == 0
    names = [a[1] for a in sent if a[0] == "task"]
    assert names == ["workflow:fetch", "workflow:fetch-paper"]
    assert sent[-1][0] == "sbatch"
    wrap = next(a for a in sent[-1] if a.startswith("--wrap="))
    assert wrap.endswith("controller finetune paper-development")


def test_the_sent_files_are_placed_and_their_absence_is_no_failure(tmp_path):
    sent, checkout = tmp_path / "p" / paperstage.SENT, tmp_path / "ref"
    checkout.mkdir()
    command = f"{paperstage.place_command(str(tmp_path / 'p'))} && echo on"
    for there in (False, True):
        if there:
            sent.mkdir(parents=True)
            for name in paperstage.ROUNDS:
                (sent / name).write_text("x")
        got = subprocess.run(
            ["bash", "-c", command],
            cwd=checkout,
            capture_output=True,
            text=True,
        )
        assert got.stdout == "on\n"
    assert (checkout / paperstage.EVIDENCE / "submissions.csv").is_file()


def test_the_paper_s_outputs_come_home_but_nothing_held_out(tmp_path):
    there, here = tmp_path / "there", tmp_path / "here"
    here.mkdir()
    kept = (
        "paper/results/development/a.csv",
        "paper/build/b.csv",
        "results/germany/c.csv",
        "output/endpoints/paper-x/paper-inputs.tar.gz",
        "output/paper/synthetic-dev.csv.gz",
        "results/forecasts.csv.gz",
    )
    left = (
        "paper/text.qmd",
        "results/other/d.csv",
        "output/endpoints/run-dev/e.bin",
        "results/germany/held-out/f.csv",
        "paper/results/paper/g.csv",
        "output/paper/synthetic.csv.gz",
    )
    for name in (*kept, *left):
        (there / name).parent.mkdir(parents=True, exist_ok=True)
        (there / name).write_text("x")
    command = paperstage.rsync_outputs("h", str(there), here)
    command[-2] = command[-2].removeprefix("h:")
    subprocess.run(command, check=True)
    got = {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()}
    assert got == set(kept)


def test_results_bring_the_paper_from_the_run_s_checkout(monkeypatch, tmp_path):
    sent = []
    record = {"stage": "paper-development"}

    def run(argv, **_kw):
        sent.append(argv)
        return _done(argv, out=json.dumps(record, indent=1))

    monkeypatch.setattr(hpc.subprocess, "run", run)
    monkeypatch.setattr(hpc, "CHECKOUT", tmp_path)
    base = tmp_path / "own"
    assert hpc.paper_results("h", "/r", "/c/ref", base).returncode == 0
    # Its files keep the host's times, so the next render publishes anew.
    monkeypatch.setattr(paper_run, "ROOT", tmp_path)
    monkeypatch.delenv("PAPER_CONFIG", raising=False)
    assert "publish_paper" in paper_run.results_args(renders=True)
    assert sent[-1][-2:] == ["h:/c/ref/", f"{base}/"]
    sent.clear()
    record["stage"] = "finetune"
    assert hpc.paper_results("h", "/r", "/c/ref", base).returncode == 0
    assert [a[0] for a in sent] == ["ssh"]


def test_status_says_which_stage_failed(tmp_path):
    root = tmp_path / "root"
    controllerstate.write(
        root, "failed", stage="paper-development", done=["finetune"]
    )
    script = hpc.stage_shell().replace(hpc.ROOT_OF_HERE, shlex.quote(str(root)))
    got = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert "paper-development failed" in got.stdout, got.stderr
    assert "finished: finetune" in got.stdout


def test_the_paper_s_gpu_jobs_have_four_hours():
    profile = yaml.safe_load(
        (ROOT / "workflow/profiles/slurm/config.yaml").read_text()
    )
    for rule in GPU_JOBS:
        assert f"{rule}:runtime=240" in profile["set-resources"]


@pytest.fixture(scope="module")
def plan(tmp_path_factory):
    """The stage's plan with every output of training missing."""
    pytest.importorskip("snakemake")
    from test_workflow_dryrun import dry_run

    tmp = tmp_path_factory.mktemp("stage")
    # `environment`'s TARGETS, as the controller sets it.
    (tmp / "local.env").write_text(
        f"ROOT={tmp}\nHOST_NAME=test-host\nTARGETS=score\n"
    )
    out = dry_run(tmp, "paper_inputs", "development", quiet=False, extra=["-p"])
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout


def test_the_stage_plans_nothing_held_out(plan):
    rules = set(
        re.findall(r"^\s*(?:local)?(?:rule|checkpoint) (\w+):", plan, re.M)
    )
    assert "forecasts" in rules
    assert "germany_heldout" not in rules
    # The configuration a script is passed names the held-out data its
    # guards refuse, so the JSON is no path or seed the job reads.
    shells = [
        [a for a in shlex.split(x) if not a.startswith("{")]
        for x in plan.splitlines()
        if x.startswith("Shell command:")
    ]
    assert shells
    assert not [x for x in shells if "--held-out" in x]
    held = re.compile(r"/r74/|\b374[0-3]\d\b")
    lines = [
        x
        for x in plan.splitlines()
        if re.match(r"^\s+(input|output|wildcards):", x)
    ]
    args = [a for x in shells for a in x]
    assert not [x for x in (*lines, *args) if held.search(x)]


def test_the_stage_uploads_nothing(plan):
    assert "gh release upload" not in plan
    assert "gh release create" not in plan
