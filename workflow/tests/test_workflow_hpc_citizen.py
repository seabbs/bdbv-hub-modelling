"""A cluster run keeps to what shared clusters ask: few jobs in flight,
slow polling, grouped small jobs, scratch for temporary files, and the
login node only for the controller."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from flowlib import compute, doctor, localconfig

ROOT = Path(__file__).parents[2]
PROFILE = ROOT / "workflow" / "profiles" / "slurm" / "config.yaml"


def _profile() -> dict:
    return yaml.safe_load(PROFILE.read_text())


def test_the_slurm_profile_caps_jobs_submissions_and_polling():
    got = _profile()
    assert got["jobs"] <= 50
    n, _, per = got["max-jobs-per-timespan"].partition("/")
    assert per == "1m"
    assert int(n) <= 30
    assert got["seconds-between-status-checks"] >= 60
    assert got["max-status-checks-per-second"] <= 1
    # Snakemake does not read `local-cores` on Slurm: the local rules'
    # pool is sized by `--cores` (test_workflow_slurm_local_jobs).
    assert "local-cores" not in got


def test_the_many_small_simulations_go_several_to_a_job():
    # Not a group, whose job runs its members one at a time: a chunk job
    # runs its batches side by side on its cores.
    assert "simulate_batch" not in str(_profile().get("groups") or "")
    assert compute.CHUNK_SEEDS == 10
    assert compute.CHUNK_SEEDS % compute.CHUNK_CORES == 0
    rules = (ROOT / "workflow" / "rules" / "simulate.smk").read_text()
    assert "rule simulate_chunk:" in rules
    assert "threads: compute.CHUNK_CORES" in rules
    # No GPU job is grouped with another rule's: a trainer has its GPU
    # and cores alone.
    assert "simulate_chunk" not in compute.GPU_RULES


def test_each_job_has_its_own_temporary_folder_removed_when_it_ends():
    pre = _profile()["precommand"]
    assert "${SCRATCH:-" in pre
    assert "mktemp -d" in pre
    assert "export TMPDIR" in pre
    assert "trap" in pre
    assert "EXIT" in pre
    assert _profile()["slurm-pass-command-as-script"] is True
    assert "SCRATCH" in dict(localconfig.DEFAULTS)
    assert "SCRATCH" in compute.MACHINE_KEYS


def test_a_nearly_full_home_warns():
    def usage(path):  # noqa: ARG001
        return (100 * 2**30, 97 * 2**30, 3 * 2**30)

    got = doctor.check_disk({"ROOT": "/r"}, usage=usage, home="/h")
    assert got.status == doctor.WARN
    assert "/h" in got.detail

    def roomy(path):  # noqa: ARG001
        return (100 * 2**30, 10 * 2**30, 90 * 2**30)

    assert doctor.check_disk({"ROOT": "/r"}, usage=roomy).status == doctor.OK


DRY = """
localrule hub_head:
    output: /r/hub/head.txt
    jobid: 3
    resources: tmpdir=<TBD>

rule simulate_batch:
    output: /r/a
    jobid: 1
    threads: 1
    resources: mem_mb=8192, disk_mb=1000, tmpdir=<TBD>, runtime=120

rule simulate_batch:
    output: /r/b
    jobid: 2
    threads: 1
    resources: mem_mb=8192, disk_mb=3000, tmpdir=<TBD>, runtime=120

rule train_segment:
    output: /r/c
    jobid: 4
    threads: 8
    resources: mem_mb=20000, disk_mb=1000, tmpdir=<TBD>, runtime=720, gpu=1
"""


def test_the_footprint_sums_the_planned_cluster_jobs():
    got = doctor.footprint(DRY)
    assert got["jobs"] == 3
    assert got["local"] == 1
    assert got["core_hours"] == pytest.approx(2 * 2 + 8 * 12)
    assert got["gpu_hours"] == pytest.approx(12)
    assert got["disk_mb"] == 3000
    text = doctor.footprint_check(got).detail
    assert "3 jobs" in text
    assert "GPU-hours" in text


def _planned_cores(monkeypatch, cfg: dict[str, str]) -> str:
    seen = []

    def run(argv, **_):
        seen.append(argv)
        return doctor.subprocess.CompletedProcess(argv, 0, DRY, "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    doctor.plan(cfg, "all")
    argv = seen[0]
    # The last `--cores` is the one Snakemake takes: the plan's, after a
    # Slurm run's local pool (compute.LOCAL_JOBS).
    at = len(argv) - 1 - argv[::-1].index("--cores")
    return argv[at + 1]


def test_the_slurm_footprint_plans_the_profile_s_threads(monkeypatch):
    # A login node with fewer cores than a trainer's threads would cap
    # them, and so the memory each job asks for.
    monkeypatch.setattr(doctor.os, "cpu_count", lambda: 2)
    threads = [int(t.split("=")[1]) for t in _profile()["set-threads"]]
    got = _planned_cores(monkeypatch, {"COMPUTE": "slurm"})
    assert got == str(max(threads))


def test_the_footprint_plans_a_copied_profile_s_threads(monkeypatch, tmp_path):
    # A site's copy of the slurm profile (SNAKEMAKE_PROFILE) is the one
    # the run uses, so its threads are the ones planned.
    copy = tmp_path / "site"
    copy.mkdir()
    (copy / "config.yaml").write_text(
        "jobs: 10\nset-threads:\n  - simulate_batch=1\n"
        "  - train_segment=16  # more cutting workers\n"
        "set-resources:\n  - train_segment:runtime=360\n"
    )
    cfg = {"COMPUTE": "slurm", "SNAKEMAKE_PROFILE": str(copy)}
    assert _planned_cores(monkeypatch, cfg) == "16"


@pytest.mark.parametrize(
    ("name", "mem", "cc", "precision"),
    [
        ("NVIDIA A100-SXM4-80GB", 81920, "8.0", "bf16"),
        ("Tesla V100-SXM2-32GB", 32768, "7.0", "fp16"),
    ],
)
def test_the_gpu_report_names_what_auto_resolves_to(name, mem, cc, precision):
    got = doctor.gpu_report(f"{name}, {mem} MiB, {cc}\n")
    assert name in got.detail
    assert f"precision auto: {precision}" in got.detail
    assert "block_limit auto" in got.detail
    # Each auto setting from the one memory model, for this card.
    from nowcastfoundation import memory

    total = mem * 2**20
    assert f"{memory.training_capacity(total):,} series" in got.detail
    assert f"checkpoint_above auto: {memory.held_capacity(total):,}" in (
        got.detail
    )


def test_the_gpu_report_without_nowcastfoundation_still_names_the_card(
    monkeypatch,
):
    # `task workflow:doctor` runs plain python3, outside the uv
    # environment: the memory figures need nowcastfoundation, the rest
    # does not, so the check reports the card and how to get them.
    monkeypatch.setitem(sys.modules, "nowcastfoundation", None)
    monkeypatch.setitem(sys.modules, "nowcastfoundation.memory", None)
    got = doctor.gpu_report(
        "NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0\n", from_uv=lambda _total: None
    )
    assert got.status == doctor.OK
    assert "NVIDIA A100-SXM4-80GB, 80 GB" in got.detail
    assert "precision auto: bf16" in got.detail
    assert "series" not in got.detail
    assert "uv run" in got.fix


def test_the_gpu_report_outside_uv_asks_the_uv_environment(monkeypatch):
    # Plain python3 cannot import nowcastfoundation: the figures come
    # from the uv environment, so `task workflow:doctor` gives them all.
    monkeypatch.setitem(sys.modules, "nowcastfoundation", None)
    monkeypatch.setitem(sys.modules, "nowcastfoundation.memory", None)
    asked = []

    def from_uv(total):
        asked.append(total)
        return {"fits": 9000, "limit": 6000, "held": 1925}

    got = doctor.gpu_report(
        "NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0\n", from_uv=from_uv
    )
    assert asked == [81920 * 2**20]
    assert "block_limit auto: 6,000 series" in got.detail
    assert "checkpoint_above auto: 1,925" in got.detail
    assert "uv run" not in (got.fix or "")


def test_the_gpu_report_says_the_block_limit_changes_what_is_trained():
    # `auto` resolves to a different block limit on cards of different
    # memory, and the limit is in the settings hash: runs to compare or
    # resume on another card need BLOCK_LIMIT set to match.
    got = doctor.gpu_report("Tesla V100-SXM2-32GB, 32768 MiB, 7.0\n")
    assert "BLOCK_LIMIT" in got.fix
    assert "hash" in got.fix


def test_the_memory_figures_are_the_trainer_s():
    from nowcastfoundation.finetune import chronos as ft

    total = 8192 * 2**20
    got = doctor.memory_figures(total)
    assert got["limit"] == ft.auto_block_limit(total)


def _smi(out):
    def run(cmd, **_kwargs):
        assert cmd[0] == "nvidia-smi"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    return run


def test_gpu_off_slurm_reads_this_machine_s_card():
    got = doctor.local_gpu(
        which=lambda _name: "/usr/bin/nvidia-smi",
        run=_smi("NVIDIA GeForce RTX 2070, 8192 MiB, 7.5\n"),
    )
    assert "NVIDIA GeForce RTX 2070" in got.detail
    assert "precision auto: fp16" in got.detail


@pytest.mark.parametrize(
    ("system", "arch", "said"),
    [("Darwin", "arm64", "mps"), ("Linux", "x86_64", "cpu")],
)
def test_gpu_off_slurm_without_nvidia_names_the_device(system, arch, said):
    got = doctor.local_gpu(which=lambda _name: None, system=system, arch=arch)
    assert got.status == doctor.OK
    assert said in got.detail
    assert "fp32" in got.detail


def test_doctor_gpu_off_slurm_checks_this_machine(monkeypatch, capsys):
    monkeypatch.setattr(doctor, "checks", lambda: [])
    monkeypatch.setattr(doctor.localconfig, "read", lambda *_a: {})
    monkeypatch.setattr(
        doctor, "local_gpu", lambda: doctor.Check("GPU", doctor.OK, "here")
    )
    assert doctor.main(["--gpu"]) == 0
    assert "GPU: here" in capsys.readouterr().out


def test_the_batch_job_writes_the_dashboard_summary(tmp_path):
    sys.path.insert(0, str(ROOT / "workflow" / "scripts"))
    sys.path.insert(0, str(Path(__file__).parent))
    import summarise_batch
    from flowlib.dashboard import sims
    from test_workflow_dashboard_sims import LAYERS, _batch

    folder = tmp_path / "rounds" / "r1" / "sims"
    _batch(folder, 101)
    cache = tmp_path / "dashboard" / "sims"
    summarise_batch.write(folder, 101, cache, LAYERS)
    written = cache / "r1" / "101.json"
    assert json.loads(written.read_text())["rows"]
    # The login node's server finds it and summarises nothing again.
    index = sims.Index(tmp_path, cache, LAYERS)
    stamp = written.stat().st_mtime_ns
    assert index.data("r1")["ids"]
    assert written.stat().st_mtime_ns == stamp
