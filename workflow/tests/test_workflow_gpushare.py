"""Scoring beside a trainer on its GPU (flowlib.gpushare)."""

import sys
from pathlib import Path

import pytest
from flowlib import compute, forecast, gpus, gpushare, machine

MB = 2**20


def _rows(*steps):
    """Return trainer steps: (predicted MB, measured MB, recomputed)."""
    return [
        {"predicted": p * MB, "measured": m * MB, "recomputed": r}
        for p, m, r in steps
    ]


SMALL = _rows((2000, 2100, False), (3000, 3100, False), (6000, 2500, True))
"""A trainer whose steps peak at about 3 GB above its footprint."""


def test_a_trainer_and_a_scorer_that_fit_share_the_card():
    # 8 GB card, one 2 GB scorer: the trainer plans in 6 GB, whose steps
    # (5 GB less its footprint) hold its largest measured step.
    got = gpushare.plan(gpushare.Settings(), 8192, SMALL, 2048)
    assert got is not None
    assert (got.trainer_mb, got.scorer_mb, got.scorers) == (6144, 2048, 1)
    assert got.trainer_mb + got.pool_mb <= 8192
    assert got.slowdown == 0.0


def test_a_trainer_that_does_not_fit_beside_a_scorer_keeps_the_card():
    big = _rows((4500, 4800, False))
    assert gpushare.plan(gpushare.Settings(), 8192, big, 2048) is None
    # On a 48 GB card the same trainer fits beside it.
    assert gpushare.plan(gpushare.Settings(), 49152, big, 2048) is not None


def test_more_scorers_leave_the_trainer_less():
    given = gpushare.Settings(scorers=2)
    got = gpushare.plan(given, 49152, SMALL, 4096)
    assert (got.trainer_mb, got.pool_mb) == (49152 - 8192, 8192)
    # Two scorers on an 8 GB card leave too little.
    assert gpushare.plan(given, 8192, SMALL, 2048) is None


def test_nothing_is_shared_before_a_trainer_has_measured_a_step():
    assert gpushare.plan(gpushare.Settings(), 8192, [], 2048) is None


def test_nothing_is_shared_without_a_card_or_when_off():
    assert gpushare.plan(gpushare.Settings(), None, SMALL, 2048) is None
    off = gpushare.Settings(enabled=False)
    assert gpushare.plan(off, 8192, SMALL, 2048) is None


def test_the_slowdown_counts_the_steps_the_trainer_would_now_recompute():
    # Budget in 6144 MB: 6144 * 0.85 - 500 = 4722 MB. One of four steps
    # ran whole above it and would now recompute.
    rows = _rows(
        (2000, 2000, False),
        (3000, 3000, False),
        (4800, 3000, False),
        (9000, 3000, True),
    )
    got = gpushare.slowdown(rows, 6144)
    assert got == pytest.approx(gpushare.RECOMPUTE_COST / 4)
    # Allowed up to 5% by default: refused here (8%), allowed at 10%.
    assert gpushare.plan(gpushare.Settings(), 8192, rows, 2048) is None
    lax = gpushare.Settings(max_slowdown=0.1)
    assert gpushare.plan(lax, 8192, rows, 2048) is not None


def test_the_settings_come_from_the_local_config():
    got = gpushare.settings(
        {"GPU_SHARE": "off", "GPU_SCORERS": "2", "GPU_SCORER_MB": "3000"}
    )
    assert (got.enabled, got.scorers, got.scorer_mb) == (False, 2, 3000)
    assert gpushare.settings({}) == gpushare.Settings()
    with pytest.raises(ValueError, match="GPU_SHARE"):
        gpushare.settings({"GPU_SHARE": "maybe"})


def test_a_scorer_s_claim_is_sized_from_the_gpu_memory_model():
    pytest.importorskip("nowcastfoundation")
    from nowcastfoundation import memory

    got = gpushare.scorer_mb(gpushare.Settings(series=1000))
    need = memory.scorer_bytes(1000, gpushare.TOKENS) / MB
    assert need <= got < need + gpushare.STEP_MB
    assert got % gpushare.STEP_MB == 0
    # A larger pass claims more; a given claim is kept.
    assert gpushare.scorer_mb(gpushare.Settings(series=4000)) > got
    assert gpushare.scorer_mb(gpushare.Settings(scorer_mb=1234)) == 1234


def test_the_trainer_steps_are_read_from_every_run_under_root(tmp_path):
    for run, measured in (("a", 100), ("b", 300)):
        train = tmp_path / "runs" / run / "train"
        train.mkdir(parents=True)
        (train / "memory.csv").write_text(
            "series,tokens,recomputed,kept_bias,predicted,measured,cost,step\n"
            f"10,27,False,False,{measured * 2},{measured},750000,1\n"
            f"10,27,True,False,{measured * 3},{measured},750000,2\n"
        )
    rows = gpushare.trainer_rows(tmp_path)
    assert sorted(r["measured"] for r in rows) == [100, 100, 300, 300]
    assert sum(r["recomputed"] for r in rows) == 2
    assert gpushare.trainer_rows(None) == []


def test_a_shared_scorer_takes_cuda_without_a_gpu_slot():
    fc = forecast.Forecast("cpu", 2)
    got = compute.scoring_forecast(fc, 1, 1, share_mb=2048)
    assert (got.device, got.gpu, got.gpu_mem_mb, got.gpu_scorers) == (
        "cuda",
        0,
        2048,
        1,
    )
    assert got.variables()["GPU_MEM_MB"] == "2048"


def test_scoring_falls_back_to_the_cpu_without_a_share():
    fc = forecast.Forecast("cpu", 2)
    got = compute.scoring_forecast(fc, 1, 1, share_mb=0)
    assert (got.device, got.gpu, got.gpu_mem_mb) == ("cpu", 0, 0)
    assert "GPU_MEM_MB" not in got.variables()


def test_a_free_gpu_is_still_taken_whole():
    fc = forecast.Forecast("cpu", 2)
    got = compute.scoring_forecast(fc, 2, 1, share_mb=2048)
    assert (got.device, got.gpu, got.gpu_mem_mb) == ("cuda", 1, 0)


def test_german_units_on_the_cpu_drop_the_share():
    fc = forecast.Forecast("cuda", 2, gpu_mem_mb=2048)
    got = compute.germany_forecast(fc, "cpu")
    assert (got.device, got.gpu_mem_mb, got.gpu_scorers) == ("cpu", 0, 0)
    assert compute.germany_forecast(fc, None) == fc


def test_only_a_cuda_forecast_shares_a_gpu():
    with pytest.raises(ValueError, match="cuda"):
        forecast.Forecast("cpu", 2, gpu_mem_mb=1024)


def test_the_machine_pools_each_card_s_memory_and_caps_the_scorers():
    cfg = {"GPU_CARD_MB": "8192", "GPUS": "0"}
    assert machine.share_resources(cfg) == ["gpu_mem_mb=8192", "gpu_scorers=1"]
    two = {"GPU_CARD_MB": "49152", "GPUS": "0,1", "GPU_SCORERS": "2"}
    assert machine.share_resources(two) == [
        "gpu_mem_mb=98304",
        "gpu_scorers=4",
    ]
    assert machine.share_resources({**cfg, "GPU_SHARE": "off"}) == []
    args = machine.args(cfg, cores=8, total_mb=32768)
    assert "gpu_mem_mb=8192" in args


def test_the_card_memory_is_read_from_nvidia_smi(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text(
        "#!/bin/sh\n"
        'case "$1" in -L) echo "GPU 0: A"; echo "GPU 1: B";;\n'
        '*) echo "0, 49140"; echo "1, 8192";; esac\n'
    )
    (bin_dir / "nvidia-smi").chmod(0o755)
    path = str(bin_dir)
    assert machine.gpu_card_mb({}, path=path) == 8192
    assert machine.gpu_card_mb({"GPUS": "0"}, path=path) == 49140
    assert machine.gpu_card_mb({}, path=str(tmp_path / "none")) is None


def test_a_shared_scorer_takes_a_share_slot_not_the_card(tmp_path):
    held = gpus.take(["0"], tmp_path)
    assert held is not None
    # The trainer holds the card; one scorer shares it, a second waits.
    first = gpus.share_take(["0"], tmp_path, 1)
    assert first is not None
    assert first[0] == "0"
    assert gpus.share_take(["0"], tmp_path, 1) is None
    # With two slots a card takes a second one.
    assert gpus.share_take(["0"], tmp_path, 2) is not None


def test_the_trainer_and_shared_scorers_claim_the_card_s_memory(tmp_path):
    # In a dry run on one machine whose trainer has measured its steps,
    # the trainer claims the part of the card it plans in and passes it
    # as TRAINER_GPU_MB; the held-out shards claim their share, no `gpu`
    # slot, and run through the claim's --share.
    pytest.importorskip("snakemake")
    sys.path.insert(0, str(Path(__file__).parent))
    from test_workflow_dryrun import FT, dry_run

    train = tmp_path / "runs"
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nDEVICE=cuda\n"
        "GPUS=0\nGPU_CARD_MB=8192\nGPU_SCORER_MB=2048\n"
    )
    config = {**FT, "finetune": {**FT["finetune"], "eval": "offload"}}
    for run in config.get("train_runs") or ["ft"]:
        where = train / run / "train"
        where.mkdir(parents=True, exist_ok=True)
        (where / "memory.csv").write_text(
            "series,tokens,recomputed,kept_bias,predicted,measured,cost,step\n"
            f"10,27,False,False,{2000 * MB},{2000 * MB},1,1\n"
        )
    out = dry_run(tmp_path, "finetune", config=config, quiet=False)
    assert out.returncode == 0, out.stderr + out.stdout
    blocks = {
        b.split(":", 1)[0]: b
        for b in out.stdout.split("\nrule ")[1:]
        if ":" in b
    }
    assert "gpu_mem_mb=6144" in blocks["train_segment"]
    assert "TRAINER_GPU_MB=6144" in blocks["train_segment"]
    shard = blocks["evaluate_base_shard"]
    assert "gpu_mem_mb=2048" in shard
    assert "gpu_scorers=1" in shard
    assert "gpu=0" in shard
    assert "gpus.py --share" in shard
    assert "GPU_MEM_MB=2048" in shard
