"""Scoring a host's shards on a helping machine (flowlib.scorehere).

The host is a folder here (`local`), so every step runs as it would over
ssh but with no network. Most tests stand a small script in for
Snakemake; one plans real shard jobs with the workflow's own Snakemake.
"""

import copy
import json
import os
import re
import socket
import stat
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
from flowlib import claims, scorehere

ROOT = Path(__file__).parents[2]

FAKE_SNAKEMAKE = r'''#!/usr/bin/env python3
"""A stand-in Snakemake: a shard's summary and job, as the rules make them."""
import os, sys, time
from pathlib import Path

args = sys.argv[1:]
target = Path(args[0])
root = Path(os.environ["ROOT"])
rel = str(target.relative_to(root))
need = root / "germany" / "COVID-19_hospitalizations.csv"
if "--summary" in args:
    print("output_file\tdate\trule\tlog-file(s)\tstatus\tplan")
    print(f"{target}\t-\tscore_run_germany_shard\t-\tmissing\tupdate pending")
    if not need.exists():
        print(f"{need}\t-\tgermany_triangle\t-\tmissing\tupdate pending")
    sys.exit(0)
if not need.exists():
    sys.exit("no triangle")
Path(os.environ["FAKE_STARTED"], rel.replace("/", "_")).touch()
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
run = rel.split("/")[1]
name = target.name.removesuffix(".done")
unit = root / "runs" / run / "scores" / "germany-days"
n, k = name.split("-")
log = root / "runs" / run / "scores" / "log" / f"germany-days-{n}-shard-{k}.log"
log.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("FAKE_FAIL"):
    log.write_text("no forecasts: delays.csv.gz is missing\n")
    sys.exit(1)
log.write_text(f"made {rel}\n")
bench = root / "runs" / run / "scores" / "benchmarks" / f"{name}.tsv"
bench.parent.mkdir(parents=True, exist_ok=True)
bench.write_text("s\tmax_rss\n1.0\t100\n")
(unit / n).mkdir(parents=True, exist_ok=True)
(unit / n / f"rows-{name}.csv").write_text("date,score\n")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text("")
'''


def _host(tmp_path, saved=(100,)):
    """Return a host folder with run `finetuned`'s `saved` checkpoints."""
    root = tmp_path / "host"
    for n in saved:
        where = root / "runs" / "finetuned" / "train" / f"n{n}"
        (where / "finetuned-ckpt").mkdir(parents=True)
        (where / "settings.json").write_text("{}")
        (where / "finetuned-ckpt" / "adapter_model.safetensors").write_text("w")
        (where / "finetuned-ckpt" / "adapter_config.json").write_text("{}")
    (root / "germany").mkdir(parents=True)
    (root / "germany" / "COVID-19_hospitalizations.csv").write_text("t")
    env = tmp_path / "host.env"
    env.write_text(f"ROOT={root}\nGERMANY_SHARDS=2\n")
    return root, env


def _link(tmp_path, env):
    host = scorehere.Host("box", "local", str(ROOT))
    environ = {**os.environ, "LOCAL_CONFIG": str(env)}
    return scorehere.Link(host, tmp_path / "ssh", env=environ)


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    """Keep each test's environment (and Snakemake's caches) its own."""
    for key in ("FAKE_STARTED", "FAKE_SLEEP", "FAKE_FAIL", "LOCAL_CONFIG"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "home" / "cache"))


def _settings(tmp_path, root, name="laptop", sleep=0.0, fail=False):
    fake = tmp_path / "snakemake"
    fake.write_text(FAKE_SNAKEMAKE)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    started = tmp_path / "started"
    started.mkdir(exist_ok=True)
    os.environ["FAKE_STARTED"] = str(started)
    os.environ["FAKE_SLEEP"] = str(sleep)
    os.environ.pop("FAKE_FAIL", None)
    if fail:
        os.environ["FAKE_FAIL"] = "1"
    return scorehere.Settings(
        root=tmp_path / name,
        host_root=str(root),
        counts=scorehere.Counts(loss=2, germany=2, ebola=2, validation=2),
        snakemake=(sys.executable, str(fake)),
    )


def _planner(link, root, kinds=("germany",), me="laptop"):
    run = scorehere.run_of(scorehere.workflow_config(), "finetuned")
    counts = scorehere.Counts(loss=2, germany=2, ebola=2, validation=2)
    return lambda: scorehere.plan(link, str(root), run, counts, kinds, (), me)


def _committed(root):
    path = root / claims.FOLDER / "provenance.jsonl"
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_hosts_are_named_in_the_local_config():
    cfg = {"SCORE_HOSTS": "trainer=gpu-box:/srv/co gpu=gpu1:/x"}
    assert scorehere.host_of("trainer", cfg) == scorehere.Host(
        "trainer", "gpu-box", "/srv/co"
    )
    assert scorehere.host_of("box:/y", cfg).checkout == "/y"
    with pytest.raises(SystemExit, match="SCORE_HOSTS"):
        scorehere.host_of("nowhere", cfg)
    with pytest.raises(ValueError, match="name=host:CHECKOUT"):
        scorehere.parse_hosts("bad")


def test_the_host_s_shard_counts_win_over_the_config():
    config = scorehere.workflow_config()
    counts = scorehere.counts_of(config, {"EVAL_SHARDS": "3"})
    assert counts.loss == 3
    assert counts.germany == config["score"]["germany_shards"]
    assert counts.ebola == config["ebola_dev"]["shards"]


def test_a_run_on_simulations_has_every_kind_of_shard():
    config = scorehere.workflow_config()
    run = scorehere.run_of(config, "finetuned")
    counts = scorehere.Counts(loss=8, germany=8, ebola=6, validation=8)
    found = scorehere.shards(run, [100, 200], counts)
    kinds = {s.kind for s in found}
    assert kinds == set(scorehere.KINDS)
    # Step 0's eight, and each checkpoint's of every kind.
    assert len(found) == 8 + 2 * (8 + 8 + 6 + 8)
    assert len({s.output for s in found}) == len(found)


def test_an_ebola_shard_brings_the_hub_s_whole_data_folder():
    # Its rule declares only target.csv, but its forecasts read the rest
    # of the hub's tidy data (delays, health zones, hub-config).
    config = scorehere.workflow_config()
    run = scorehere.run_of(config, "finetuned")
    counts = scorehere.Counts(loss=1, germany=1, ebola=2, validation=1)
    for shard in scorehere.shards(run, [100], counts, ["ebola"]):
        assert "hub/data/" in shard.extras
        assert "runs/finetuned/train/n100/finetuned-ckpt/" in shard.extras


@pytest.mark.parametrize(
    "rule", sorted(__import__("test_workflow_claims").SHARDS)
)
def test_each_shard_s_files_are_those_its_rule_names(tmp_path, rule):
    # Against the workflow's own dry run, so the helper never names a
    # file the host's rule does not make.
    pytest.importorskip("snakemake")
    from test_workflow_claims import SHARDS
    from test_workflow_dryrun import FT, _checkpoint, dry_run

    overlay = copy.deepcopy(FT)
    overlay["finetune"]["eval"] = "offload"
    config = scorehere.workflow_config()
    scorehere._merge(config, overlay)
    run = scorehere.run_of(config, "finetuned")
    _checkpoint(tmp_path, 250)
    counts = scorehere.Counts(loss=8, germany=8, ebola=6, validation=8)
    (shard,) = [
        s
        for s in scorehere.shards(run, [250], counts)
        if s.rule == rule and s.shard == 0
    ]
    assert shard.output == SHARDS[rule]
    out = dry_run(
        tmp_path, str(tmp_path / shard.output), config=overlay, quiet=False
    )
    assert out.returncode == 0, out.stderr + out.stdout
    block = out.stdout.split(f"rule {rule}:", 1)[1].split("\n\n", 1)[0]
    logs = re.search(r"log: (\S+)", block).group(1)
    assert logs == str(tmp_path / shard.log)
    outputs = re.search(r"output: (.+)", block).group(1).split(", ")
    assert sorted(outputs) == sorted(str(tmp_path / o) for o in shard.outputs)


def test_shards_are_done_running_claimed_or_left():
    config = scorehere.workflow_config()
    run = scorehere.run_of(config, "finetuned")
    counts = scorehere.Counts(loss=1, germany=4, ebola=1, validation=1)
    found = scorehere.shards(run, [100], counts, ["germany"])
    a, b, c, d = (s.output for s in found)
    answer = {
        "exists": [a],
        "incomplete": [b],
        "claims": {
            "x": {"rel": c, "owner": "other", "live": True},
            "y": {"rel": d, "owner": "laptop", "live": True},
        },
        "done": {},
    }
    got = scorehere.classify(found, answer, me="laptop")
    assert [got.state[o] for o in (a, b, c, d)] == [
        "done",
        "running",
        "claimed",
        "left",
    ]
    assert got.holder[c] == "other"
    # A shard whose join exists is done, whatever its own file.
    join = {"exists": [found[0].join], "incomplete": [], "claims": {}}
    assert set(scorehere.classify(found, join).state.values()) == {"done"}


def test_the_summary_names_what_must_come_from_the_host(tmp_path):
    text = (
        "output_file\tdate\trule\tlog-file(s)\tstatus\tplan\n"
        f"{tmp_path}/a.pkl\t-\tevaluate_checkpoint_shard\t-\tmissing"
        "\tupdate pending\n"
        f"{tmp_path}/b.json\tdate\ttrain_segment\t-\tok\tno update\n"
        f"{tmp_path}/c.csv\t-\tgermany_triangle\t-\tmissing\tupdate pending\n"
    )
    got = scorehere.summary_pending(text, tmp_path, "evaluate_checkpoint_shard")
    assert got == ["c.csv"]
    with pytest.raises(ValueError, match="outside ROOT"):
        scorehere.summary_pending(
            text.replace(str(tmp_path) + "/c", "/elsewhere/c"),
            tmp_path,
            "evaluate_checkpoint_shard",
        )


def test_this_checkout_scores_with_the_host_s_own_code(tmp_path):
    _, env = _host(tmp_path)
    link = _link(tmp_path, env)
    assert scorehere.same_code(link, scorehere.KINDS) is None
    # Its shard rules take a claim before they run.
    assert scorehere.guarded(link)
    elsewhere = scorehere.Host("old", "local", str(tmp_path))
    assert not scorehere.guarded(scorehere.Link(elsewhere, tmp_path / "s"))
    files = scorehere.code_files(["loss"])
    assert "workflow/scripts/evaluate_offloaded.py" in files
    assert "workflow/config.yaml" in files


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_shards_here_forecast_at_fp32_so_the_host_counts_them(
    tmp_path, monkeypatch, device
):
    # Score keys hold the precision, not the device, and the host scores
    # at fp32, so a laptop's GPU at fp32 makes shards under the host's
    # own keys, whatever PRECISION this machine sets.
    monkeypatch.setenv("PRECISION", "bf16")
    s = scorehere.Settings(
        root=tmp_path,
        host_root="/host",
        counts=scorehere.Counts(loss=2, germany=2, ebola=2, validation=2),
        device=device,
    )
    env = scorehere.job_env(s, tmp_path / "job", "finetuned")
    assert env["PRECISION"] == "fp32"
    assert env["FORECAST_DEVICE"] == device


def test_shards_here_take_the_host_s_precision():
    # auto is fp32 on the host's scoring device, the CPU.
    assert scorehere.host_precision({}) == "fp32"
    assert scorehere.host_precision({"PRECISION": ""}) == "fp32"
    assert scorehere.host_precision({"PRECISION": "auto"}) == "fp32"
    assert scorehere.host_precision({"PRECISION": "bf16"}) == "bf16"


def test_until_is_the_next_such_time_of_day():
    now = datetime(2026, 12, 5, 22, 30)
    assert scorehere.until_time("07:00", now) == datetime(2026, 12, 6, 7, 0)
    assert scorehere.until_time("23:15", now) == datetime(2026, 12, 5, 23, 15)


def test_a_helper_makes_the_left_shards_and_hands_them_back(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    s = _settings(tmp_path, root)
    session = scorehere.Session(link, s, "laptop", say=lambda _: None)
    rc = scorehere.run(session, _planner(link, root), jobs=2, mem_mb=10**6)
    assert rc == 0
    unit = root / "runs/finetuned/scores/germany-days"
    for k in (0, 1):
        assert (unit / f"shards/n100-{k}.done").is_file()
        assert (unit / f"n100/rows-n100-{k}.csv").is_file()
        log = (
            root / f"runs/finetuned/scores/log/germany-days-n100-shard-{k}.log"
        )
        assert "[score-here] made on" in log.read_text()
    # The benchmark the host's own job would write.
    assert (root / "runs/finetuned/scores/benchmarks/n100-0.tsv").is_file()
    made = _committed(root)
    assert len(made) == 2
    assert made[0]["provenance"]["device"] == "cpu"
    assert made[0]["provenance"]["precision"] == "fp32"
    assert (
        made[0]["provenance"]["machine"] == socket.gethostname().split(".")[0]
    )
    assert "processor" in made[0]["provenance"]
    # Nothing is left claimed or staged, and the jobs' folders are gone.
    assert not list((root / claims.FOLDER / "claims").glob("*"))
    assert not list((root / claims.FOLDER / "stage").glob("*/*"))
    assert not (s.root / "jobs").exists() or not list(
        (s.root / "jobs").iterdir()
    )
    # Inputs came from the host into this machine's cache.
    assert (s.cache / "germany/COVID-19_hospitalizations.csv").is_file()
    plan = _planner(link, root)()
    assert set(plan.state.values()) == {"done"}


def test_a_failed_shard_is_released_for_the_host(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    s = _settings(tmp_path, root, fail=True)
    session = scorehere.Session(link, s, "laptop", say=lambda _: None)
    assert scorehere.run(session, _planner(link, root), 2, 10**6) == 1
    assert not (root / "runs/finetuned/scores/germany-days/shards").exists()
    assert not list((root / claims.FOLDER / "claims").glob("*"))
    # The rule's own log outlives the job's folder, beside its Snakemake
    # log, so the failure can be read here.
    for shard in scorehere.shards(
        scorehere.run_of(scorehere.workflow_config(), "finetuned"),
        [100],
        s.counts,
        ["germany"],
    ):
        sid = claims.shard_id(shard.output)
        kept = s.root / "logs" / f"{sid}-rule.log"
        assert "delays.csv.gz is missing" in kept.read_text()


def test_stopping_leaves_nothing_half_made_and_a_later_run_resumes(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    s = _settings(tmp_path, root, sleep=30)
    session = scorehere.Session(link, s, "laptop", say=lambda _: None)
    done = {}

    def go():
        done["rc"] = scorehere.run(session, _planner(link, root), 2, 10**6)

    thread = threading.Thread(target=go)
    thread.start()
    started = tmp_path / "started"
    for _ in range(200):
        if len(list(started.iterdir())) == 2:
            break
        time.sleep(0.1)
    # Ctrl-C, `score-here-stop` or `--until`: the session is told to stop.
    session.stop.set()
    thread.join(60)
    assert not thread.is_alive()
    assert not (root / "runs/finetuned/scores/germany-days/shards").exists()
    assert not list((root / claims.FOLDER / "claims").glob("*"))
    assert _committed(root) == []
    # A later run takes the same shards and finishes them.
    s2 = _settings(tmp_path, root)
    again = scorehere.Session(link, s2, "laptop", say=lambda _: None)
    assert scorehere.run(again, _planner(link, root), 2, 10**6) == 0
    assert len(_committed(root)) == 2


def test_two_helpers_at_once_never_make_one_shard_twice(tmp_path):
    root, env = _host(tmp_path, saved=(100, 200))
    link = _link(tmp_path, env)
    sessions, rcs = [], {}
    for name in ("one", "two"):
        s = _settings(tmp_path, root, name=name, sleep=0.2)
        sessions.append(scorehere.Session(link, s, name, say=lambda _: None))

    def go(i):
        rcs[i] = scorehere.run(
            sessions[i], _planner(link, root, me=sessions[i].owner), 1, 10**6
        )

    threads = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    made = [m["rel"] for m in _committed(root)]
    assert len(made) == 4
    assert len(set(made)) == 4
    assert rcs == {0: 0, 1: 0}


def test_a_shard_the_host_took_back_is_not_handed_back(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    s = _settings(tmp_path, root, sleep=3)
    session = scorehere.Session(link, s, "laptop", say=lambda _: None)
    out = root / "runs/finetuned/scores/germany-days/shards/n100-0.done"
    took = {}

    def host_takes_it():
        started = tmp_path / "started"
        for _ in range(100):
            if any(started.iterdir()):
                break
            time.sleep(0.1)
        # The helper slept past its heartbeat: the host's job takes it.
        took["rc"] = claims.take(
            str(root), str(out), stale=0, started=time.time()
        )

    thread = threading.Thread(target=host_takes_it)
    thread.start()
    planner = _planner(link, root)
    one = lambda: scorehere.Plan(  # noqa: E731
        [x for x in planner().shards if x.output.endswith("n100-0.done")],
        planner().state,
    )
    scorehere.run(session, one, 1, 10**6)
    thread.join(30)
    assert took["rc"] == 0
    assert not out.exists()
    assert _committed(root) == []


def test_status_shows_each_kind_by_state(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    claims.claim(
        str(root),
        str(ROOT),
        "runs/finetuned/scores/germany-days/shards/n100-1.done",
        "other",
        "t",
    )
    text = scorehere.format_status(_planner(link, root)(), "laptop")
    assert re.search(r"germany\s+0\s+0\s+1\s+1", text)
    assert "claimed by other: 1" in text


def test_stop_drops_the_claims_of_a_run_that_is_gone(tmp_path):
    root, env = _host(tmp_path)
    link = _link(tmp_path, env)
    rel = "runs/finetuned/scores/germany-days/shards/n100-1.done"
    claims.claim(str(root), str(ROOT), rel, "laptop", "tok")
    here = tmp_path / "laptop"
    here.mkdir()
    scorehere.state_file(here).write_text(
        json.dumps({"pid": 2**22 + 7, "token": "tok"})
    )
    assert scorehere.stop_session(here, link, str(root)) == "dropped its claims"
    assert not list((root / claims.FOLDER / "claims").glob("*"))
    assert not scorehere.state_file(here).exists()


def test_real_shard_jobs_find_every_input_on_the_host(tmp_path):
    # This machine's Snakemake plans each kind's shard against a host
    # holding a saved checkpoint and the files its jobs read: the inputs
    # settle to the shard's job alone, and the files upstream of the
    # host's inputs (its simulations' rounds) are never needed.
    pytest.importorskip("snakemake")
    from test_workflow_dryrun import FT, MPLCONFIGDIR, SNAKEMAKE

    overlay = copy.deepcopy(FT)
    overlay["finetune"]["eval"] = "offload"
    over = tmp_path / "overlay.yaml"
    import yaml

    over.write_text(yaml.safe_dump(overlay))
    config = scorehere.workflow_config()
    scorehere._merge(config, overlay)
    run = scorehere.run_of(config, "finetuned")
    root, env = _host(tmp_path, saved=(250,))
    train = root / "runs/finetuned/train"
    (train / "held-out-blocks.pkl").write_text("blocks")
    (train / "held-out-blocks.json").write_text("{}")
    (train / "evals/step-0000000").mkdir(parents=True)
    (train / "evals/step-0000000/request.json").write_text("{}")
    local = tmp_path / "laptop.env"
    local.write_text(f"ROOT={tmp_path / 'laptop-root'}\nHOST_NAME=laptop\n")
    os.environ.update(
        {"LOCAL_CONFIG": str(local), "MPLCONFIGDIR": MPLCONFIGDIR}
    )
    s = scorehere.Settings(
        root=tmp_path / "laptop",
        host_root=str(root),
        counts=scorehere.Counts(loss=8, germany=8, ebola=6, validation=8),
        snakemake=(str(SNAKEMAKE), f"--configfile={over}"),
    )
    link = _link(tmp_path, env)
    session = scorehere.Session(link, s, "laptop", say=lambda _: None)
    found = [x for x in scorehere.shards(run, [250], s.counts) if x.shard == 0]
    # The host holds what its own rules made upstream of the shards.
    for shard in found:
        job = scorehere.Job(shard)
        where = tmp_path / "probe" / shard.kind / str(shard.n)
        where.mkdir(parents=True)
        text = session._snakemake(job, where, "--summary").stdout
        for line in text.splitlines():
            cols = line.split("\t")
            if len(cols) > 5 and cols[2] in (
                "fetch_batch",
                "hub_data",
                "hub_head",
            ):
                rel = Path(cols[0]).relative_to(where)
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text("x")
    (root / "hub/data").mkdir(parents=True, exist_ok=True)
    (root / "hub/data/delays.csv.gz").write_text("d")
    # As the host made them: its hub data after the commit it read.
    old = time.time() - 3600
    os.utime(root / "hub" / "head.txt", (old, old))
    for shard in found:
        job = scorehere.Job(shard)
        where = tmp_path / "jobs" / shard.kind / str(shard.n)
        where.mkdir(parents=True)
        session.inputs(job, where)
        assert (where / "runs/finetuned/train/n250/finetuned-ckpt").is_dir()
        if shard.kind == "ebola":
            assert (where / "hub/data/delays.csv.gz").is_file()
        assert not list(where.glob("rounds/*/sims/*")), shard.label
