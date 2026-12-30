"""`batch_size: auto` times each candidate batch once per card and keeps it."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from nowcastfoundation.finetune import batchtune


def test_the_candidates_run_from_the_reference_batch():
    assert batchtune.CANDIDATES == (256, 512, 1024, 2048)
    assert batchtune.TIMED_STEPS == 30
    assert batchtune.FASTER == 1.10


def test_a_larger_batch_is_taken_only_when_ten_percent_faster():
    # The A40 bench: 512 is 39% faster than 256, and 1,024 slower.
    pick = batchtune.pick_batch
    assert pick({256: 331, 512: 460, 1024: 399, 2048: 380}) == 512
    # The 80 GB A100 bench: 1,024 is 50% faster.
    assert pick({256: 663, 1024: 994}) == 1024
    # 5% faster is not enough.
    assert pick({256: 100, 512: 105}) == 256
    # Each is weighed against the best so far.
    assert pick({256: 100, 512: 109, 1024: 115}) == 1024
    # A batch that could not run (no rate) is never taken.
    assert pick({256: 100, 512: None, 1024: 0.0}) == 256


def test_the_cache_is_keyed_by_card_size_limit_and_precision():
    key = batchtune.cache_key(
        "NVIDIA A40", 46_068 * 2**20, "base", 2950, "bf16"
    )
    assert key == "NVIDIA A40|45GiB|base|2950|bf16"
    other = batchtune.cache_key(
        "NVIDIA A40", 46_068 * 2**20, "tiny", 2950, "bf16"
    )
    assert other != key


def test_a_number_fixes_the_batch_and_no_cuda_takes_the_reference():
    assert batchtune.planned_batch(1024, "cuda") == 1024
    assert batchtune.planned_batch("auto", "cpu") == 256
    assert batchtune.planned_batch("auto", "mps") == 256
    # On CUDA auto is measured or read from the cache.
    assert batchtune.planned_batch("auto", "cuda:0") is None


def _measure(rates, calls):
    def measure(batch):
        calls.append(batch)
        return rates.get(batch)

    return measure


def test_the_first_run_on_a_card_measures_and_caches(tmp_path):
    cache = tmp_path / "batches.json"
    calls = []
    rates = {256: 331.0, 512: 460.0, 1024: 399.0, 2048: None}
    got = batchtune.tuned_batch(cache, "k", _measure(rates, calls))
    assert calls == [256, 512, 1024, 2048]
    assert got["batch"] == 512
    assert got["source"] == "measured"
    assert got["series_per_second"] == {
        "256": 331.0,
        "512": 460.0,
        "1024": 399.0,
        "2048": None,
    }
    saved = json.loads(cache.read_text())
    assert saved["k"]["batch"] == 512


def test_later_runs_read_the_cache_and_keep_other_keys(tmp_path):
    cache = tmp_path / "batches.json"
    cache.write_text(json.dumps({"other": {"batch": 256}}))
    batchtune.tuned_batch(cache, "k", _measure({256: 1.0, 512: 2.0}, []))
    calls = []
    got = batchtune.tuned_batch(cache, "k", _measure({256: 9.0}, calls))
    assert calls == []
    assert got["batch"] == 512
    assert got["source"] == "cache"
    assert json.loads(cache.read_text())["other"] == {"batch": 256}


def test_a_resumed_run_keeps_its_saved_batch(tmp_path):
    calls = []
    got = batchtune.tuned_batch(
        tmp_path / "batches.json",
        "k",
        _measure({256: 1.0, 512: 2.0}, calls),
        saved=1024,
    )
    assert calls == []
    assert (got["batch"], got["source"]) == (1024, "saved state")


def test_the_rates_follow_the_realised_batch():
    args = SimpleNamespace(batch_size="auto", learning_rate=1e-5, bias_lr=1e-3)
    batchtune.realise(args, 256)
    assert (args.batch_size, args.learning_rate, args.bias_lr) == (
        256,
        1e-5,
        1e-3,
    )
    args = SimpleNamespace(batch_size="auto", learning_rate=1e-5, bias_lr=1e-3)
    batchtune.realise(args, 1024)
    assert args.batch_size == 1024
    assert args.learning_rate == pytest.approx(2e-5)
    assert args.bias_lr == pytest.approx(2e-3)
    args = SimpleNamespace(
        batch_size="auto", learning_rate=1e-5, bias_lr=1e-3, delay_lr=1e-4
    )
    batchtune.realise(args, 1024)
    assert args.delay_lr == pytest.approx(2e-4)
    args.delay_lr = None
    batchtune.realise(args, 1024)
    assert args.delay_lr is None


def test_timing_skips_the_warm_up_and_counts_series_a_second():
    sizes = np.array([100] * 40)
    lengths = np.array([7] * 40)
    ran = []
    now = [0.0]

    def step(indices):
        # Each step takes a second.
        ran.append(list(indices))
        now[0] += 1.0

    rate = batchtune.time_batch(
        sizes,
        lengths,
        200,
        step,
        steps=5,
        warmup=2,
        clock=lambda: now[0],
        sync=lambda: None,
    )
    # Two blocks a step; seven steps run, the last five timed over 5 s.
    assert len(ran) == 7
    assert all(len(r) == 2 for r in ran)
    assert rate == pytest.approx(5 * 200 / 5)


def test_timing_cycles_the_blocks_when_they_run_out():
    sizes = np.array([100] * 4)
    lengths = np.array([7] * 4)
    ran = []
    clock = iter(float(t) for t in range(1000))
    batchtune.time_batch(
        sizes,
        lengths,
        200,
        ran.append,
        steps=6,
        warmup=1,
        clock=lambda: next(clock),
        sync=lambda: None,
    )
    assert len(ran) == 7


def test_a_batch_that_fails_has_no_rate():
    def step(_indices):
        raise RuntimeError("CUDA out of memory")

    got = batchtune.time_batch(
        np.array([100] * 4),
        np.array([7] * 4),
        200,
        step,
        steps=2,
        warmup=1,
        clock=lambda: 0.0,
        sync=lambda: None,
    )
    assert got is None


def test_timing_leaves_the_random_state_as_it_found_it():
    torch = pytest.importorskip("torch")

    torch.manual_seed(3)
    np.random.seed(3)  # noqa: NPY002
    with batchtune.kept_rng():
        torch.rand(5)
        np.random.rand(5)  # noqa: NPY002
    a, b = torch.rand(1), np.random.rand(1)  # noqa: NPY002
    torch.manual_seed(3)
    np.random.seed(3)  # noqa: NPY002
    assert torch.equal(a, torch.rand(1))
    assert b == np.random.rand(1)  # noqa: NPY002


def test_the_timings_are_recorded_outside_the_hash():
    from nowcastfoundation.finetune import verify

    assert "batch_tuning" in verify.NOT_HASHED


def test_the_workflow_gives_every_trainer_one_cache_under_its_root():
    from pathlib import Path

    root = Path(__file__).parents[3]
    rules = (root / "workflow/rules/finetune.smk").read_text()
    common = (root / "workflow/rules/common.smk").read_text()
    assert "--batch-cache {params.batch_cache}" in rules
    assert "BATCH_CACHE = f\"{LOCAL['ROOT']}/batches.json\"" in common
