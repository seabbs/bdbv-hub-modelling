"""A cluster run keeps to what shared clusters ask: few jobs in flight,
slow polling, grouped small jobs, scratch for temporary files, and the
login node only for the controller."""

import json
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
    # Local rules (bookkeeping and the fetches) one at a time.
    assert got["local-cores"] == 1


def test_the_many_small_cpu_jobs_go_together_to_fill_a_node():
    got = _profile()
    groups = dict(g.split("=") for g in got["groups"])
    assert groups["simulate_batch"] == "sims"
    sizes = {
        k: int(v) for k, v in (g.split("=") for g in got["group-components"])
    }
    assert sizes["sims"] >= 8
    rules = "".join(
        p.read_text() for p in (ROOT / "workflow" / "rules").glob("*.smk")
    )
    for rule in groups:
        assert f"rule {rule}:" in rules, rule
    # No GPU job is grouped: a trainer has its GPU and cores alone.
    assert not set(groups) & compute.GPU_RULES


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
    return argv[argv.index("--cores") + 1]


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
    assert "a forecast pass" in got.detail


def test_the_gpu_report_without_nowcastfoundation_still_names_the_card(
    monkeypatch,
):
    # `task workflow:doctor` runs plain python3, outside the uv
    # environment: the memory figures need nowcastfoundation, the rest
    # does not, so the check reports the card and how to get them.
    monkeypatch.setitem(sys.modules, "nowcastfoundation", None)
    monkeypatch.setitem(sys.modules, "nowcastfoundation.memory", None)
    got = doctor.gpu_report("NVIDIA A100-SXM4-80GB, 81920 MiB, 8.0\n")
    assert got.status == doctor.OK
    assert "NVIDIA A100-SXM4-80GB, 80 GB" in got.detail
    assert "precision auto: bf16" in got.detail
    assert "series" not in got.detail
    assert "uv run" in got.fix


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
