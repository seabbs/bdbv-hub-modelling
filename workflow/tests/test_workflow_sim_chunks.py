"""On Slurm the simulation batches go 10 consecutive to a job.

Each job (rule simulate_chunk) runs its 10 seeds on 5 cores, 5 at a time,
each batch written and linked as it finishes, so the trainer reads them
as they land. A chunk some of whose batches are already in runs its
missing ones in one job the same way (a `simulate_part_<stem>` rule), so
a batch is never made twice; a chunk missing one batch runs it alone
(rule simulate_batch).
"""

import re
from pathlib import Path

import pytest
import yaml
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
    # Nothing is in yet: no partly done chunk, so no part rule.
    assert "simulate_part_" not in out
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


def _done(sims, seed):
    for name in ("counts-{}.csv.gz", "settings-{}.csv", "latent-{}.csv.gz"):
        (sims / name.format(seed)).write_text("x")


def test_a_partly_done_chunk_runs_its_missing_seeds_in_one_job(tmp_path):
    sims = tmp_path / "rounds" / "r2" / "sims"
    sims.mkdir(parents=True)
    _done(sims, 30205)
    for seed in range(30220, 30227):
        _done(sims, seed)
    out = _plan(tmp_path)
    starts = {_seeds(b)[0] for b in _blocks(out, "simulate_chunk")}
    assert not starts & {30200, 30220}
    parts = {
        tuple(_seeds(b)): _resources(b)
        for b in re.split(r"\n(?=\s*rule )", out)
        if re.match(r"\s*rule simulate_part_\d+:", b)
    }
    # Each partly done chunk's missing seeds, never a finished one, on
    # up to a chunk's cores, its memory theirs.
    per_batch = memory.cluster_mb("simulate_batch")
    nine = tuple(s for s in range(30200, 30210) if s != 30205)
    assert parts.keys() == {nine, (30227, 30228, 30229)}
    assert parts[nine]["sim_slots"] == "5"
    assert int(parts[nine]["mem_mb"]) == 5 * per_batch
    assert parts[(30227, 30228, 30229)]["sim_slots"] == "3"
    assert not _blocks(out, "simulate_batch")
    # Their runtime and cores as simulate_chunk's in the Slurm profile.
    profile = yaml.safe_load(
        (ROOT / "workflow/profiles/slurm/config.yaml").read_text()
    )
    chunk = dict(
        line.split(":", 1)[1].split("=", 1)
        for line in profile["set-resources"]
        if line.startswith("simulate_chunk:")
    )
    for res in parts.values():
        assert res["runtime"] == chunk["runtime"]
        assert res["cluster_cores"] == chunk["cluster_cores"]


def _rule_list(tmp_path):
    pytest.importorskip("snakemake_executor_plugin_slurm")
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nCOMPUTE=slurm\n"
    )
    out = dry_run(tmp_path, config=FT, quiet=False, extra=["--list-rules"])
    assert out.returncode == 0, out.stderr
    return [r for r in out.stdout.split() if r.startswith("simulate_part")]


def test_the_part_rules_are_the_same_on_each_parse(tmp_path):
    sims = tmp_path / "rounds" / "r2" / "sims"
    sims.mkdir(parents=True)
    for seed in (30205, 30214):
        _done(sims, seed)
    first = _rule_list(tmp_path)
    assert first == ["simulate_part_3020", "simulate_part_3021"]
    assert _rule_list(tmp_path) == first


def test_a_chunk_missing_one_seed_runs_it_alone(tmp_path):
    sims = tmp_path / "rounds" / "r2" / "sims"
    sims.mkdir(parents=True)
    for seed in range(30200, 30209):
        _done(sims, seed)
    out = _plan(tmp_path)
    single = [
        int(re.search(r"seed=(\d+)", b)[1])
        for b in _blocks(out, "simulate_batch")
    ]
    assert single == [30209]
    assert "rule simulate_part_" not in out


def test_one_machine_simulates_one_batch_a_job(tmp_path):
    out = _plan(tmp_path, local="COMPUTE=single")
    assert not _blocks(out, "simulate_chunk")
    assert len(_blocks(out, "simulate_batch")) == 66
