"""On Slurm the simulation batches go 10 consecutive to a job.

Each job (rule simulate_chunk) runs its 10 seeds on 5 cores, 5 at a time,
each batch written and linked as it finishes, so the trainer reads them
as they land. A chunk any of whose batches is already in falls back to
one job a batch (rule simulate_batch), so a batch is never made twice.
"""

import re
from pathlib import Path

import pytest
from flowlib import compute, memory
from test_workflow_dryrun import FT, dry_run

ROOT = Path(__file__).parents[2]


def _blocks(out, rule):
    """Each planned job of `rule` (grouped or not) in a dry run."""
    blocks = re.split(r"\n(?=\s*(?:local)?(?:rule|checkpoint) \w+:)", out)
    return [
        b
        for b in blocks
        if re.match(rf"\s*(?:local)?(?:rule|checkpoint) {rule}:", b)
    ]


def _resources(block):
    got = re.search(r"resources: (.*)", block)
    return dict(kv.split("=", 1) for kv in got[1].split(", ") if "=" in kv)


def _priority(block):
    return float(re.search(r"priority: ([\d.]+)", block)[1])


def _plan(tmp_path, local="COMPUTE=slurm\nDEVICE=cuda"):
    pytest.importorskip("snakemake_executor_plugin_slurm")
    cfg = dict(line.split("=", 1) for line in local.split())
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n{local}\n"
    )
    extra = (
        ["-p", *compute.args(cfg), "--cores", "1"]
        if cfg.get("COMPUTE") == "slurm"
        else []
    )
    out = dry_run(tmp_path, "finetune", config=FT, quiet=False, extra=extra)
    assert out.returncode == 0, out.stderr + out.stdout
    return out.stdout


def _seeds(block):
    return sorted({int(s) for s in re.findall(r"counts-(\d+)\.csv\.gz", block)})


def test_a_slurm_run_simulates_ten_consecutive_batches_a_job(tmp_path):
    out = _plan(tmp_path)
    assert not _blocks(out, "simulate_batch")
    chunks = _blocks(out, "simulate_chunk")
    # The validation round's 40 batches and round 2's first 30: the 26
    # training batches the segments read, and the rest of their tens.
    got = sorted(tuple(_seeds(b)) for b in chunks)
    assert [c[0] for c in got] == [
        30100,
        30110,
        30120,
        30130,
        30200,
        30210,
        30220,
    ]
    assert all(list(c) == list(range(c[0], c[0] + 10)) for c in got)
    # The dry run does not print a run: rule's threads.
    rule = (ROOT / "workflow/rules/simulate.smk").read_text()
    assert "threads: compute.CHUNK_CORES" in rule
    per_batch = memory.cluster_mb("simulate_batch")
    for block in chunks:
        res = _resources(block)
        assert int(res["mem_mb"]) == 5 * per_batch
        assert res["sim_slots"] == "5"
    # Seed order: the earlier tens first.
    first = {_seeds(b)[0]: _priority(b) for b in chunks}
    assert first[30100] > first[30200] > first[30220]


def test_a_chunk_with_a_batch_in_falls_back_to_one_job_a_batch(tmp_path):
    sims = tmp_path / "rounds" / "r2" / "sims"
    sims.mkdir(parents=True)
    for name in ("counts-30205.csv.gz", "settings-30205.csv"):
        (sims / name).write_text("x")
    (sims / "latent-30205.csv.gz").write_text("x")
    out = _plan(tmp_path)
    starts = {_seeds(b)[0] for b in _blocks(out, "simulate_chunk")}
    assert 30200 not in starts
    single = sorted(
        int(re.search(r"seed=(\d+)", b)[1])
        for b in _blocks(out, "simulate_batch")
    )
    assert single == [s for s in range(30200, 30210) if s != 30205]


def test_one_machine_simulates_one_batch_a_job(tmp_path):
    out = _plan(tmp_path, local="COMPUTE=single")
    assert not _blocks(out, "simulate_chunk")
    assert len(_blocks(out, "simulate_batch")) == 66
