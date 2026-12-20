"""Waits on the controller start at once and take no job's place.

A wait (`await_segment`, `await_batch`) is a local rule that holds a
worker of Snakemake's local pool until what it waits for lands. The pool
has `--cores` + 5 workers. A run on Slurm or the ssh pool passes no
`--cores` of its own, so 5. Every job, a local one too, also takes one
of `--jobs`' places unless it declares `_nodes=0`
(`compute.WAIT_RESOURCES`). Each path runs the same reproduction: two
runs' nine checkpoints waiting at once, beside the jobs the run submits.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import compute, machine

pytest.importorskip("snakemake")

REPO = Path(__file__).parents[2]
RULES = REPO / "workflow" / "rules"

WAITS = 2 * 9
"""Two runs' nine checkpoints."""

JOBS = 32
"""The Slurm profile's jobs in flight."""

SNAKEFILE = """
import sys
sys.path.insert(0, {flowlib!r})
from flowlib import compute

rule all:
    input:
        expand("n{{n}}.txt", n=range({waits})),
        expand("r{{n}}.txt", n=range({jobs})),

# A checkpoint's wait: it ends once every wait has started.
rule await_segment:
    output:
        "n{{n}}.txt",
    localrule: True
    threads: 0
    resources:
        **compute.WAIT_RESOURCES,
    shell:
        "touch started-{{wildcards.n}}; "
        "for k in $(seq 200); do "
        "[ $(ls started-* | wc -l) -ge {waits} ] && break; "
        "sleep 0.1; done; "
        "ls started-* | wc -l > {{output}}"

# Work the run submits (scoring, sims): it ends once all have started.
rule work:
    output:
        "r{{n}}.txt",
    shell:
        "touch rstarted-{{wildcards.n}}; "
        "for k in $(seq 200); do "
        "[ $(ls rstarted-* | wc -l) -ge {jobs} ] && break; "
        "sleep 0.1; done; "
        "ls rstarted-* | wc -l > {{output}}"
"""

SUBMIT = '#!/bin/bash\nnohup bash "$1" >/dev/null 2>&1 &\necho $!\n'


def _option(args, name):
    at = len(args) - 1 - args[::-1].index(name)
    return [name, args[at + 1]]


def _run(tmp_path, args, jobs=JOBS, remote=True):
    """Run the reproduction; return the counts each wait and job saw."""
    (tmp_path / "Snakefile").write_text(
        SNAKEFILE.format(flowlib=str(REPO / "workflow"), waits=WAITS, jobs=jobs)
    )
    submit = tmp_path / "submit.sh"
    submit.write_text(SUBMIT)
    submit.chmod(0o755)
    executor = (
        ["--executor", "cluster-generic",
         "--cluster-generic-submit-cmd", str(submit),
         "--max-status-checks-per-second", "5", "--latency-wait", "5"]
        if remote
        else []
    )  # fmt: skip
    got = subprocess.run(
        [sys.executable, "-m", "snakemake", *executor, *args],
        cwd=tmp_path, capture_output=True, text=True, timeout=240,
        env={**os.environ},
    )  # fmt: skip
    assert got.returncode == 0, got.stderr[-2000:]
    waits = {int((tmp_path / f"n{n}.txt").read_text()) for n in range(WAITS)}
    work = {int((tmp_path / f"r{n}.txt").read_text()) for n in range(jobs)}
    return waits, work


def test_both_waits_take_no_job_s_place():
    for rules, rule in (
        ("finetune.smk", "await_segment"),
        ("simulate.smk", "await_batch"),
    ):
        text = (RULES / rules).read_text()
        body = text.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        assert "**compute.WAIT_RESOURCES" in body, rule
    assert compute.WAIT_RESOURCES == {"_nodes": 0}


def test_the_remote_paths_size_the_local_pool(tmp_path):
    slurm = compute.args({"COMPUTE": "slurm"})
    assert _option(slurm, "--cores") == ["--cores", str(compute.LOCAL_JOBS)]
    budgets = {"a": {"cores": 12, "mem_mb": 50000, "gpu": 1}}
    cfg = {"COMPUTE": "ssh", "WORKERS": "a=local", "ROOT": str(tmp_path)}
    ssh = compute.args(cfg, budgets=budgets)
    assert _option(ssh, "--cores") == ["--cores", str(compute.LOCAL_JOBS)]


def test_the_pool_holds_every_run_s_waits_at_once():
    cfg = yaml.safe_load((REPO / "workflow" / "config.yaml").read_text())
    prefixes = len(cfg["finetune"]["prefixes"])
    runs = len(cfg["runs"])
    # Every checkpoint of every run waiting at once, and a few local
    # rules besides.
    assert runs * prefixes + 8 <= compute.LOCAL_JOBS


def test_off_slurm_one_batch_waits_at_a_time():
    # Off Slurm a run trains by segment, so its only wait is a batch's,
    # and `awaiting` lets one run at a time: one worker of the pool.
    assert compute.trains_by_run({"COMPUTE": "single"}) is False
    for args in (machine.args({"CORES": "4", "MEM_MB": "8000"}, path=""),):
        assert "awaiting=1" in args


@pytest.mark.slow
def test_on_slurm_the_waits_and_the_jobs_all_run_at_once(tmp_path):
    args = compute.slurm_args({"COMPUTE": "slurm"})
    waits, work = _run(
        tmp_path, ["--jobs", str(JOBS), *_option(args, "--cores")]
    )
    assert waits == {WAITS}
    assert work == {JOBS}


@pytest.mark.slow
def test_on_the_ssh_pool_the_waits_and_the_jobs_all_run_at_once(tmp_path):
    budgets = {"a": {"cores": JOBS, "mem_mb": 50000, "gpu": 1}}
    cfg = {"COMPUTE": "ssh", "WORKERS": "a=local", "ROOT": str(tmp_path)}
    args = compute.args(cfg, budgets=budgets)
    run = tmp_path / "run"
    run.mkdir()
    waits, work = _run(
        run, [*_option(args, "--jobs"), *_option(args, "--cores")]
    )
    assert waits == {WAITS}
    assert work == {JOBS}


@pytest.mark.slow
def test_on_one_machine_the_waits_all_run_at_once(tmp_path):
    # This machine's cores cap the work; the waits take none, and the
    # pool has a worker for each of them beside the work.
    waits, work = _run(tmp_path, ["--cores", "16"], jobs=4, remote=False)
    assert waits == {WAITS}
    assert work == {4}
