"""Claims on scoring shards between a host and a helper (flowlib.claims)."""

import base64
import copy
import json
import multiprocessing
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from flowlib import claims

CLAIMS_PY = Path(claims.__file__)
REL = "runs/r/train/n100/held-out-shards/0.pkl"


def _stage(root, token, rel, files):
    """Stage `files` ({rel: text}) of shard `rel` as a helper pushes them."""
    stage = root / claims.FOLDER / "stage" / token / claims.shard_id(rel)
    for name, text in files.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        (stage / name).write_text(text)


def _spec(rel, files, outputs, logs=()):
    return {
        "rel": rel,
        "outputs": list(outputs),
        "files": list(files),
        "logs": list(logs),
        "provenance": {"machine": "laptop", "device": "cpu"},
    }


def _mark(checkout, path):
    """Mark `path` incomplete as a running Snakemake job does."""
    folder = checkout / ".snakemake" / "incomplete"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / base64.urlsafe_b64encode(str(path).encode()).decode()).write_text(
        "{}"
    )


def test_one_helper_claims_a_shard_and_another_is_refused(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    assert claims.claim(str(root), str(co), REL, "laptop", "t1") == "ok"
    assert claims.claim(str(root), str(co), REL, "other", "t2") == "taken"
    # The holder asking again keeps it.
    assert claims.claim(str(root), str(co), REL, "laptop", "t1") == "ok"


def test_a_lapsed_claim_is_free_again(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t1")
    assert claims.claim(str(root), str(co), REL, "b", "t2", stale=0) == "ok"


def test_a_shard_made_or_running_on_the_host_is_not_claimed(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    (root / REL).parent.mkdir(parents=True)
    (root / REL).write_text("x")
    assert claims.claim(str(root), str(co), REL, "laptop", "t") == "exists"
    other = "runs/r/train/n100/held-out-shards/1.pkl"
    _mark(co, root / other)
    assert claims.claim(str(root), str(co), other, "laptop", "t") == "running"


def _race(args):
    root, co, token = args
    return claims.claim(root, co, REL, token, token)


def test_of_many_helpers_claiming_at_once_exactly_one_wins(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        jobs = [(str(root), str(co), f"t{i}") for i in range(16)]
        got = pool.map(_race, jobs)
    assert got.count("ok") == 1
    assert got.count("taken") == 15


def test_a_commit_puts_every_file_in_place_with_its_record(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    log = "runs/r/train/logs/evaluate-checkpoint-n100-shard-0.log"
    bench = "runs/r/train/benchmarks/evaluate_checkpoint_shard/n100-0.tsv"
    files = {REL: "pkl", log: "log", bench: "s\tmax_rss\n1\t2\n"}
    _stage(root, "t", REL, files)
    old = time.time() - 3600
    stage = root / claims.FOLDER / "stage" / "t" / claims.shard_id(REL)
    os.utime(stage / REL, (old, old))
    spec = _spec(REL, files, [REL], [log])
    got = claims.commit(str(root), str(co), "t", spec)
    assert got["status"] == "committed"
    for name, text in files.items():
        assert (root / name).read_text() == text
    # Dated now, so Snakemake finds it newer than its inputs.
    assert (root / REL).stat().st_mtime > time.time() - 60
    record = json.loads(
        (
            root / claims.FOLDER / "done" / claims.shard_id(REL) / "record.json"
        ).read_text()
    )
    assert record["provenance"]["machine"] == "laptop"
    lines = (root / claims.FOLDER / "provenance.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["rel"] == REL
    # The claim and the staging are gone.
    assert not list((root / claims.FOLDER / "claims").glob("*.json"))
    assert not stage.exists()


def test_a_helper_that_lost_its_claim_commits_nothing(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    # The host took the shard over while the laptop slept.
    claims.claim(str(root), str(co), REL, "host", "h", stale=0)
    _stage(root, "t", REL, {REL: "pkl"})
    got = claims.commit(str(root), str(co), "t", _spec(REL, [REL], [REL]))
    assert got["status"] == "lost"
    assert not (root / REL).exists()


def test_a_shard_the_host_made_meanwhile_is_not_overwritten(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    (root / REL).parent.mkdir(parents=True)
    (root / REL).write_text("host")
    _stage(root, "t", REL, {REL: "laptop"})
    got = claims.commit(str(root), str(co), "t", _spec(REL, [REL], [REL]))
    assert got["status"] == "exists"
    assert (root / REL).read_text() == "host"


def test_side_files_the_host_already_has_are_kept(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    out = "runs/r/scores/germany-days/shards/n100-0.done"
    side = "runs/r/scores/germany-days/truth.csv.gz"
    new = "runs/r/scores/germany-days/n100/2024-01-01.json"
    claims.claim(str(root), str(co), out, "laptop", "t")
    (root / side).parent.mkdir(parents=True)
    (root / side).write_text("host")
    files = {out: "", side: "laptop", new: "rows"}
    _stage(root, "t", out, files)
    got = claims.commit(str(root), str(co), "t", _spec(out, files, [out]))
    assert got["kept"] == [side]
    assert (root / side).read_text() == "host"
    assert (root / new).read_text() == "rows"


def test_release_drops_a_helpers_claims_and_staging(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    _stage(root, "t", REL, {REL: "half"})
    assert claims.release(str(root), "t") == [REL]
    assert not (root / claims.FOLDER / "stage" / "t").exists()
    assert claims.claim(str(root), str(co), REL, "b", "u") == "ok"


def test_beat_keeps_a_claim_and_says_which_are_held(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    assert claims.beat(str(root), "t") == [REL]
    assert claims.beat(str(root), "other") == []


def test_a_host_job_runs_a_shard_nobody_holds_and_holds_it(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    out = str(root / REL)
    assert claims.take(str(root), out, started=time.time()) == 0
    # While its shell runs, no helper claims it.
    assert claims.claim(str(root), str(co), REL, "laptop", "t") == "taken"
    claims.untake(str(root), out)
    assert claims.claim(str(root), str(co), REL, "laptop", "t") == "ok"


def test_a_host_job_waits_for_a_helper_and_adopts_its_result(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")

    def finish():
        time.sleep(0.3)
        _stage(root, "t", REL, {REL: "laptop"})
        claims.commit(str(root), str(co), "t", _spec(REL, [REL], [REL]))

    thread = threading.Thread(target=finish)
    thread.start()
    rc = claims.take(str(root), str(root / REL), poll=0.1, started=time.time())
    thread.join()
    assert rc == claims.ADOPTED
    assert (root / REL).read_text() == "laptop"


def test_a_host_job_takes_over_a_lapsed_helper_claim(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    rc = claims.take(str(root), str(root / REL), stale=0, started=time.time())
    assert rc == 0
    # The helper, back from sleep, commits nothing.
    _stage(root, "t", REL, {REL: "laptop"})
    got = claims.commit(str(root), str(co), "t", _spec(REL, [REL], [REL]))
    assert got["status"] == "lost"


def test_a_result_committed_after_the_host_planned_the_job_is_put_back(
    tmp_path,
):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    planned = time.time() - 10
    log = "runs/r/train/logs/x.log"
    claims.claim(str(root), str(co), REL, "laptop", "t")
    _stage(root, "t", REL, {REL: "laptop", log: "laptop log"})
    claims.commit(str(root), str(co), "t", _spec(REL, [REL, log], [REL], [log]))
    # Snakemake removes a job's outputs and log before it starts.
    (root / REL).unlink()
    (root / log).unlink()
    assert claims.take(str(root), str(root / REL), started=planned) == (
        claims.ADOPTED
    )
    assert (root / REL).read_text() == "laptop"
    assert (root / log).read_text() == "laptop log"


def test_a_result_older_than_the_hosts_plan_is_made_again(tmp_path):
    # The host plans a shard again (its inputs moved): the old result
    # does not stand for it.
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    claims.claim(str(root), str(co), REL, "laptop", "t")
    _stage(root, "t", REL, {REL: "old"})
    claims.commit(str(root), str(co), "t", _spec(REL, [REL], [REL]))
    (root / REL).unlink()
    assert claims.take(str(root), str(root / REL), started=time.time()) == 0
    assert not (root / claims.FOLDER / "done" / claims.shard_id(REL)).exists()


def test_the_guard_runs_the_command_only_when_the_job_holds_the_shard(
    tmp_path,
):
    root = tmp_path / "root"
    out = root / REL
    out.parent.mkdir(parents=True)
    shell = claims.guard(str(root), f"echo made > {out}", output=str(out))
    repo = CLAIMS_PY.parents[2]
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", shell], cwd=repo, check=True
    )
    assert out.read_text() == "made\n"
    # Its claim is dropped when it ends.
    assert not list((root / claims.FOLDER / "claims").glob("*.json"))


def test_the_guard_names_its_output_rather_than_indexing_it():
    # `snakemake --lint` flags `{output[0]}` in a shell command.
    assert "{output[" not in claims.guard("/root", "true")


def test_the_helper_runs_on_the_host_from_its_stdin(tmp_path):
    root, co = tmp_path / "root", tmp_path / "co"
    co.mkdir()
    (root / "runs/r/train/n100").mkdir(parents=True)
    (root / "runs/r/train/n100/settings.json").write_text("{}")
    spec = json.dumps(
        {"globs": ["runs/r/train/n*/settings.json"], "paths": [REL]}
    )
    got = subprocess.run(
        [sys.executable, "-", "state", str(root), str(co), spec],
        input=CLAIMS_PY.read_text(),
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    answer = json.loads(got.stdout)
    assert answer["globs"]["runs/r/train/n*/settings.json"] == [
        "runs/r/train/n100/settings.json"
    ]
    assert answer["exists"] == []


SHARDS = {
    "evaluate_base_shard": (
        "runs/finetuned/train/evals/step-0000000-shards/0.pkl"
    ),
    "evaluate_checkpoint_shard": (
        "runs/finetuned/train/n250/held-out-shards/0.pkl"
    ),
    "score_run_germany_shard": (
        "runs/finetuned/scores/germany-days/shards/n250-0.done"
    ),
    "ebola_run_forecast_shard": (
        "runs/finetuned/scores/ebola-forecasts/shards/n250-0.done"
    ),
    "validation_synthetic_shard": (
        "runs/finetuned/train/n250/validation-synthetic-shards/0.csv.gz"
    ),
}
"""The shard rules a helper may run, and one output of each."""


def test_every_shard_rule_runs_behind_the_claim_guard(tmp_path):
    pytest.importorskip("snakemake")
    from test_workflow_dryrun import FT, _checkpoint, dry_run

    config = copy.deepcopy(FT)
    config["finetune"]["eval"] = "offload"
    _checkpoint(tmp_path, 250)
    for rule, rel in SHARDS.items():
        target = str(tmp_path / rel)
        out = dry_run(tmp_path, target, config=config, quiet=False)
        assert out.returncode == 0, out.stderr + out.stdout
        block = out.stdout.split(f"rule {rule}:", 1)[1]
        assert f"claims.py take {tmp_path} {target}" in block, rule


# A group job's finished shards, kept for its retry (`keep`, `reuse`).


def _shard(tmp_path, text="made\n"):
    """Make a shard's input and output; return the root and both paths."""
    root = tmp_path / "root"
    inp = root / "in.txt"
    out = root / "runs" / "r" / "0.pkl"
    out.parent.mkdir(parents=True)
    inp.write_text("input\n")
    out.write_text(text)
    return root, inp, out


def _key(inp, out, run="run-1", template="t"):
    return claims.kept_key(run, template, [str(inp)], [str(out)])


def test_a_kept_shard_is_put_back_for_its_retry(tmp_path):
    root, inp, out = _shard(tmp_path)
    key = _key(inp, out)
    claims.keep(str(root), key, [str(out)])
    out.unlink()
    assert claims.reuse(str(root), key, [str(out)])
    assert out.read_text() == "made\n"


def test_a_shard_never_kept_is_not_reused(tmp_path):
    # Only a shard whose command ended well is kept, so one that died
    # half-written has nothing to put back.
    root, inp, out = _shard(tmp_path)
    out.unlink()
    assert not claims.reuse(str(root), _key(inp, out), [str(out)])
    assert not out.exists()


def test_a_half_kept_shard_is_not_reused(tmp_path):
    # A keep stopped part way leaves only its temporary folder.
    root, inp, out = _shard(tmp_path)
    key = _key(inp, out)
    claims.keep(str(root), key, [str(out)])
    kept = root / claims.FOLDER / "kept" / key
    kept.rename(kept.with_name(f".{key}.tmp"))
    out.unlink()
    assert not claims.reuse(str(root), key, [str(out)])


def test_a_kept_shard_changed_since_is_not_reused(tmp_path):
    root, inp, out = _shard(tmp_path)
    key = _key(inp, out)
    claims.keep(str(root), key, [str(out)])
    with out.open("a") as fh:
        fh.write("more\n")
    out.unlink()
    assert not claims.reuse(str(root), key, [str(out)])
    assert not out.exists()


def test_a_shard_is_kept_under_its_run_inputs_and_command(tmp_path):
    _root, inp, out = _shard(tmp_path)
    key = _key(inp, out)
    assert _key(inp, out) == key
    assert _key(inp, out, run="run-2") != key
    assert _key(inp, out, template="u") != key
    inp.write_text("changed input\n")
    assert _key(inp, out) != key
    # With no run to scope it to, nothing is kept or reused.
    assert claims.kept_key("", "t", [str(inp)], [str(out)]) is None


def test_the_kept_shell_reuses_a_kept_shard_and_keeps_a_made_one(tmp_path):
    root, inp, out = _shard(tmp_path)
    out.unlink()
    trace = tmp_path / "trace.txt"
    shell = claims.kept(
        str(root), f"echo ran >> {trace}; echo made > {out}"
    ).format(input=str(inp), output=str(out))
    repo = CLAIMS_PY.parents[2]
    env = {**os.environ, claims.RUN: "run-1"}

    def run():
        return subprocess.run(
            ["bash", "-euo", "pipefail", "-c", shell], cwd=repo, env=env
        )

    assert run().returncode == 0
    out.unlink()
    assert run().returncode == 0
    assert out.read_text() == "made\n"
    assert trace.read_text() == "ran\n"


def test_the_kept_shell_keeps_nothing_when_its_command_fails(tmp_path):
    root, inp, out = _shard(tmp_path)
    out.unlink()
    shell = claims.kept(str(root), f"echo half > {out}; false").format(
        input=str(inp), output=str(out)
    )
    repo = CLAIMS_PY.parents[2]
    env = {**os.environ, claims.RUN: "run-1"}
    done = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", shell], cwd=repo, env=env
    )
    assert done.returncode != 0
    assert not list((root / claims.FOLDER).glob("kept/*"))


def _killed(out: Path) -> str:
    """A unit's shell whose scorer is killed (as by an OOM kill)."""
    log = out.parent / "unit.log"
    kill = "sh -c 'kill -9 $$'"
    return f"mkdir -p {out.parent} && {kill} > {log} 2>&1 && touch {out}"


def test_a_killed_scorer_fails_the_guarded_shell(tmp_path):
    root = tmp_path / "root"
    out = root / REL
    out.parent.mkdir(parents=True)
    shell = claims.guard(str(root), _killed(out), output=str(out))
    done = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", shell], cwd=CLAIMS_PY.parents[2]
    )
    assert done.returncode == 128 + 9
    # It drops its claim all the same.
    assert not list((root / claims.FOLDER / "claims").glob("*.json"))


def test_a_killed_scorer_fails_a_grouped_shard_with_its_code(tmp_path):
    # The group job's shell: its turn on the GPU, the keep store, then
    # the claim guard, around the unit.
    root, inp, out = _shard(tmp_path)
    out.unlink()
    inner = claims.guard(str(root), _killed(out), output="{output}")
    shell = f'( flock 9; {claims.kept(str(root), inner)} ) 9>"{tmp_path}/lock"'
    shell = shell.format(input=str(inp), output=str(out))
    env = {**os.environ, claims.RUN: "run-1"}
    done = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", shell],
        cwd=CLAIMS_PY.parents[2],
        env=env,
    )
    assert done.returncode == 128 + 9
    assert not out.exists()
    assert not list((root / claims.FOLDER).glob("kept/*"))
