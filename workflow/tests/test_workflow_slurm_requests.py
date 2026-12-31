"""Each Slurm job asks for what its rule was measured to use.

A Slurm job is held to its request: a trainer that asked for 4 GB was
killed while cutting its first blocks. Each rule's measured peak, with a
margin, is the least it asks for on a cluster (`flowlib.memory`), and
each job's runtime limit is set in the profile, so a hung job is ended.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from flowlib import compute, doctor, memory

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm" / "config.yaml"
RULES = ROOT / "workflow" / "rules"


def _profile() -> dict:
    return yaml.safe_load(PROFILE.read_text())


def _set(key: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for line in _profile()[key]:
        rule, value = line.split(":", 1)
        name, got = value.split("=", 1)
        out.setdefault(rule, {})[name] = got
    return out


def _threads() -> dict[str, int]:
    return {
        r: int(n) for r, n in (x.split("=") for x in _profile()["set-threads"])
    }


def test_the_trainer_asks_for_its_measured_peak_with_a_margin():
    # Measured on archie: 14.8 GB with 3 cutting workers (n100).
    assert memory.CLUSTER_PEAK_MB["train_segment"] == 14_800
    got = memory.cluster_mb("train_segment", threads=4)
    assert got == memory.padded(14_800)
    assert 18_000 <= got <= 20_480
    # More cutting workers, more memory: each holds its simulations.
    assert memory.cluster_mb("train_segment", threads=8) == memory.padded(
        14_800 + 4 * memory.CUT_WORKER_MB
    )
    # Fewer never asks for less than was measured.
    assert memory.cluster_mb("train_segment", threads=2) == got


def test_the_cpu_jobs_ask_for_their_measured_peaks():
    # About 6 GB each on archie.
    for rule in (
        "evaluate_base_shard",
        "evaluate_checkpoint_shard",
        "validation_synthetic_shard",
        "validation_synthetic_base_shard",
    ):
        peak = memory.CLUSTER_PEAK_MB[rule]
        assert 5_000 <= peak <= 7_000, rule
        assert memory.cluster_mb(rule) == memory.padded(peak), rule
    assert memory.cluster_mb("no_such_rule") == 0
    # A German shard peaked at 10.1 GB on the LSHTM cluster (a smoke run).
    for rule in ("score_germany_shard", "score_run_germany_shard"):
        assert memory.CLUSTER_PEAK_MB[rule] == 10_100
        assert memory.cluster_mb(rule) >= memory.padded(10_100)


def test_a_simulation_batch_asks_for_what_either_simulator_used():
    # On archie a batch of the simulator's version 2 peaked at 7.7 GB,
    # one of version 1 at up to 10 GB.
    got = memory.cluster_mb("simulate_batch")
    assert got >= memory.padded(7_700)
    assert got >= 10_000


def test_the_ebola_references_ask_for_more_than_they_were_killed_at():
    # On the LSHTM cluster ebola_reference ran in 8 GB and
    # ebola_reference_skill was killed in 8 GB.
    assert memory.cluster_mb("ebola_reference") >= 8_192
    assert memory.cluster_mb("ebola_reference_skill") >= 2 * 8_192


def test_a_run_s_ebola_skill_asks_for_its_own_scoring_only():
    # A checkpoint's skill scores only its own forecasts (the references'
    # scores are kept): on a laptop it peaked at 2.1 GB, where scoring the
    # references with it peaked at 13.6 GB.
    got = memory.cluster_mb("ebola_run_skill")
    assert memory.padded(2_139) <= got <= 4_096
    rules = (Path(__file__).parents[1] / "rules" / "ebola.smk").read_text()
    block = rules.split("rule ebola_run_skill:", 1)[1].split("\nrule ", 1)[0]
    assert 'cluster=cluster_rule("ebola_run_skill")' in block


def test_a_run_s_ebola_forecast_shard_asks_above_its_killed_request():
    # On the LSHTM cluster (a smoke run) an ebola_run_forecast_shard was
    # killed at 16.2 GB, its 16 GB request.
    assert memory.cluster_mb("ebola_run_forecast_shard") >= 2 * 16_384


def test_the_german_gathers_ask_above_their_killed_request():
    # On the LSHTM cluster (a smoke run) a run's German gather was killed
    # at its 2 GB request and its retry finished at 4 GB. The reference's
    # gather runs the same code.
    rules = (Path(__file__).parents[1] / "rules" / "score.smk").read_text()
    for rule in ("score_germany", "score_run_germany"):
        assert memory.cluster_mb(rule) >= 2 * 2048, rule
        block = rules.split(f"rule {rule}:", 1)[1].split("\nrule ", 1)[0]
        assert "benchmark:" in block, rule
        assert f'cluster=cluster_rule("{rule}")' in block, rule


def test_the_rules_killed_at_their_request_ask_twice_it():
    # On the LSHTM cluster (a smoke run) each ran out of memory at its
    # request, its true peak unknown: a BDBV check shard at 7.5 and
    # 15 GB, its join at 4 GB, ebola_reference at 8 GB.
    assert memory.cluster_mb("ft_check_forecast_shard") >= 2 * 15 * 1024
    assert memory.cluster_mb("ft_check_forecast") >= 2 * 4 * 1024
    assert memory.cluster_mb("ebola_reference") >= 2 * 8 * 1024
    # The doctor holds the partitions to them.
    got = doctor.cluster_requests(_profile())
    for rule in ("ft_check_forecast_shard", "ft_check_forecast"):
        assert got[rule]["mem_mb"] == str(memory.cluster_mb(rule)), rule


def test_a_retry_after_running_out_asks_for_more():
    # Each request doubles at each attempt (flowlib.memory), and the
    # retries take it to at least four times the first.
    retries = int(_profile()["retries"])
    assert retries >= 2
    mem = memory.per_attempt(1024)
    assert mem(None, 1 + retries) >= 4 * mem(None, 1)


def test_the_validation_score_table_asks_for_more_than_it_was_killed_at():
    # On Unicorn validation_scores was killed at the 2 GB default, and at
    # 2 GB again on each retry.
    assert memory.cluster_mb("validation_scores") == 16_384
    (block,) = re.findall(
        r"\nrule validation_scores:\n(.*?)\n    shell:",
        (RULES / "evaluate.smk").read_text(),
        flags=re.S,
    )
    # Sized by from_benchmark, which doubles the request at each retry.
    assert "mem_mb=memory.from_benchmark(" in block
    assert 'cluster=cluster_rule("validation_scores")' in block
    mem = memory.from_benchmark("none.tsv", 2_048, cluster="validation_scores")
    assert [mem({}, attempt=k) for k in (1, 2, 3)] == [16_384, 32_768, 65_536]


def test_the_german_report_asks_for_more_than_it_was_killed_at():
    # On Unicorn german_report was killed at the 2 GB default, and at 2 GB
    # again on each retry; with 16 GB it reached 2.2 GB before another
    # error stopped it, so its true peak is unknown.
    assert memory.cluster_mb("german_report") == 4_096
    (block,) = re.findall(
        r"\nrule german_report:\n(.*?)\n    shell:",
        (RULES / "report.smk").read_text(),
        flags=re.S,
    )
    # Sized by from_benchmark, which doubles the request at each retry.
    assert "benchmark:" in block
    assert "mem_mb=memory.from_benchmark(" in block
    assert 'cluster=cluster_rule("german_report")' in block
    mem = memory.from_benchmark("none.tsv", 2_048, cluster="german_report")
    assert [mem({}, attempt=k) for k in (1, 2, 3)] == [4_096, 8_192, 16_384]


def test_the_ebola_backtest_asks_for_more_than_it_was_killed_at():
    # On Unicorn the paper's ebola_backtest was killed at 2, 4 and 8 GB
    # (the default, doubled at each retry), so it asks for twice the last.
    assert memory.cluster_mb("ebola_backtest") == 16_384
    (block,) = re.findall(
        r"\nrule ebola_backtest:\n(.*?)\n    shell:",
        (ROOT / "paper" / "workflow" / "Snakefile").read_text(),
        flags=re.S,
    )
    assert "benchmark:" in block
    assert "mem_mb=memory.from_benchmark(" in block
    assert 'cluster=cluster_rule("ebola_backtest")' in block
    mem = memory.from_benchmark("none.tsv", 2_048, cluster="ebola_backtest")
    assert [mem({}, attempt=k) for k in (1, 2, 3)] == [16_384, 32_768, 65_536]


def test_the_german_real_data_blocks_ask_for_their_measured_peak():
    # Killed at the 2 GB default on Unicorn, they peaked at 2,030 MB.
    rule = "realdata_blocks_germany"
    assert memory.cluster_mb(rule) == memory.padded(2_030)
    (block,) = re.findall(
        rf"\nrule {rule}:\n(.*?)\n    shell:",
        (RULES / "realdata.smk").read_text(),
        flags=re.S,
    )
    assert "benchmark:" in block
    assert "mem_mb=memory.from_benchmark(" in block
    assert f'cluster=cluster_rule("{rule}")' in block


def test_the_sierra_leone_blocks_ask_for_their_measured_peak():
    # Its blocks are written as they are cut, so its memory is that of
    # its workers, one for each core it asks for.
    rule = "realdata_blocks_sierra_leone"
    peak = memory.CLUSTER_PEAK_MB[rule]
    assert memory.cluster_mb(rule) == memory.padded(peak)
    (block,) = re.findall(
        rf"\nrule {rule}:\n(.*?)\n        \"--block-limit",
        (RULES / "realdata.smk").read_text(),
        flags=re.S,
    )
    assert "benchmark:" in block
    assert "mem_mb=memory.from_benchmark(" in block
    assert f'cluster=cluster_rule("{rule}")' in block
    assert "\n    threads: 2\n" in block
    assert "--workers {threads} " in block


def test_the_profile_leaves_memory_to_the_measured_table():
    # One place for the numbers: the profile would override them.
    sized = _set("set-resources")
    assert not any("mem_mb" in v for v in sized.values())


def _job_rules(limited: bool = False) -> set[str]:
    """The rules that run a command as a job of their own; with
    `limited`, those that set their own runtime limit (`SHARD_LIMIT`)."""
    out = set()
    for f in RULES.glob("*.smk"):
        for block in re.split(r"\n(?=(?:rule|checkpoint) )", f.read_text()):
            m = re.match(r"(?:rule|checkpoint) (\w+):", block)
            if not m or "localrule: True" in block:
                continue
            if limited and "**SHARD_LIMIT" not in block:
                continue
            if re.search(r"\n    (shell|run|script|notebook):", block):
                out.add(m[1])
    return out


def test_every_job_has_a_runtime_limit_so_a_hung_one_is_ended():
    # In the profile, or for a scoring shard in its rule, where a GPU job
    # of a checkpoint's shards asks for their sum.
    sized = _set("set-resources")
    own = _job_rules(limited=True)
    missing = sorted(
        r for r in _job_rules() - own if "runtime" not in sized.get(r, {})
    )
    assert missing == []
    assert len(own) == 12
    assert not any("runtime" in sized.get(r, {}) for r in own)


def test_the_trainer_s_limit_is_a_few_times_its_measured_runtime():
    # n100 took 73 minutes on archie; a hung trainer once held its GPU
    # for its whole 12 hours.
    runtime = int(_set("set-resources")["train_segment"]["runtime"])
    assert 2 * 73 <= runtime <= 8 * 60


def test_the_doctor_holds_the_partitions_to_the_measured_requests():
    profile = _profile()
    got = doctor.cluster_requests(profile)
    threads = _threads()
    assert got["train_segment"]["mem_mb"] == str(
        memory.cluster_mb("train_segment", threads["train_segment"])
    )
    assert got["simulate_batch"]["mem_mb"] == str(
        memory.cluster_mb("simulate_batch")
    )
    small_gpu = {
        "normal": {"max_runtime": 4320, "max_mem_mb": 500_000, "max_gpu": 0},
        "gpu": {"max_runtime": 4320, "max_mem_mb": 16_000, "max_gpu": 2},
    }
    checks = doctor.check_partitions(
        {"COMPUTE": "slurm", "SLURM_PARTITIONS": "p.yaml", "DEVICE": "cuda"},
        small_gpu,
        got,
        None,
    )
    failed = [c for c in checks if c.status == doctor.FAIL]
    assert sorted(c.name for c in failed) == [
        "train_real size",
        "train_run size",
        "train_segment size",
    ]


def test_the_footprint_names_the_largest_memory_a_job_asks_for():
    dry = (
        "rule simulate_batch:\n    threads: 1\n"
        "    resources: mem_mb=6912, runtime=120\n\n"
        "rule train_segment:\n    threads: 8\n"
        "    resources: mem_mb=26368, runtime=360, gpu=1\n"
    )
    got = doctor.footprint(dry)
    assert got["mem_mb"] == 26368
    assert "25.8 GB" in doctor.footprint_check(got).detail


def _slurm_asked(tmp_path: Path, *extra: str) -> dict[str, set[int]]:
    """Each rule's `mem_mb` in a Slurm dry run of `finetune`."""
    pytest.importorskip("snakemake")
    pytest.importorskip("snakemake_executor_plugin_slurm")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, SNAKEMAKE

    tmp_path.mkdir(parents=True, exist_ok=True)
    local = tmp_path / "local.env"
    local.write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nCOMPUTE=slurm\nDEVICE=cuda\n"
    )
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(yaml.safe_dump(FT))
    # A dry run takes one core unless told, and no more than it is told;
    # the controller's Slurm run has no such limit, so each job keeps the
    # profile's threads, however few cores the machine running this has.
    threads = _threads()
    out = subprocess.run(
        [
            str(SNAKEMAKE),
            "finetune",
            "-s",
            "workflow/Snakefile",
            "-n",
            *compute.args({"COMPUTE": "slurm"}),
            "--cores",
            str(max(threads.values())),
            "--configfile",
            str(overlay),
            *extra,
        ],
        cwd=ROOT,
        env={
            "PATH": f"{SNAKEMAKE.parent}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "LOCAL_CONFIG": str(local),
        },
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr + out.stdout
    asked: dict[str, set[int]] = {}
    for block in re.split(r"\n *(?:rule|checkpoint) ", out.stdout)[1:]:
        rule = block.split(":", 1)[0]
        res = re.search(r"resources: (.*)", block)
        mem = re.search(r"\bmem_mb=(\d+)", res[1]) if res else None
        if mem:
            asked.setdefault(rule, set()).add(int(mem[1]))
    return asked


def test_a_slurm_dry_run_asks_the_measured_memory(tmp_path):
    asked = _slurm_asked(tmp_path)
    threads = _threads()
    assert asked["train_run"] == {
        memory.cluster_mb("train_run", threads["train_run"])
    }
    assert asked["simulate_chunk"] == {
        compute.CHUNK_CORES * memory.cluster_mb("simulate_batch")
    }
    for rule in (
        "ebola_reference",
        "ebola_reference_skill",
        "validation_scores",
        "german_report",
    ):
        assert asked[rule] == {memory.cluster_mb(rule)}, rule
    # A baseline's BDBV check shard asks for its own peak; a Chronos-3
    # model's for at least the rule's floor (`memory.cluster_floor`).
    check = asked.pop("ft_check_forecast_shard")
    assert min(check) < memory.cluster_mb("ft_check_forecast_shard")
    assert max(check) >= memory.cluster_mb("ft_check_forecast_shard")
    for rule, got in asked.items():
        assert min(got) >= memory.cluster_mb(rule), rule


def test_every_slurm_job_asks_for_twice_its_memory_on_a_retry(tmp_path):
    first = _slurm_asked(tmp_path / "first")
    retry = _slurm_asked(tmp_path / "retry", "--attempt", "2")
    assert first.keys() == retry.keys()
    for rule, got in first.items():
        assert retry[rule] == {2 * m for m in got}, rule


def test_one_machine_keeps_its_own_trainer_minimum(tmp_path):
    pytest.importorskip("snakemake")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    out = dry_run(tmp_path, "finetune", config=FT, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    block = out.stdout.split("\nrule train_segment:")[1]
    res = re.search(r"resources: (.*)", block)[1]
    assert f"mem_mb={memory.TRAINER_MIN_MB}" in res
