"""Evaluation offloaded from the trainer (`finetune.stream --eval offload`)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")
pytest.importorskip("peft")

from chronos_toy import N_PLACES, tiny_model, toy_base, toy_block  # noqa: E402  # noqa: E402

from nowcastfoundation import series_bias  # noqa: E402
from nowcastfoundation.finetune import adapter as fa  # noqa: E402
from nowcastfoundation.finetune import evaluate as fe  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


@pytest.fixture
def short_context(monkeypatch):
    # The toy blocks have 48 steps of context, not the trainer's 288.
    monkeypatch.setattr(fs.ft, "CONTEXT", 48)


def blocks(n: int = 4) -> list[dict]:
    """Toy validation blocks with levels and a source each."""
    return [
        {
            **toy_block(i),
            "places": tuple(f"P{p}" for p in range(N_PLACES)),
            "levels": ["national", "leaf", "leaf"],
            "source": "daily" if i % 2 else "weekly",
        }
        for i in range(n)
    ]


def trained(bias: bool = True):
    """A tiny Chronos-3 with a LoRA adapter (and bias) moved off zero."""
    model = fa.lora_model(tiny_model(aggregation=True), bias)
    with torch.no_grad():
        for i, p in enumerate(p for p in model.parameters() if p.requires_grad):
            p.add_(0.01 * (i + 1))
    return model


def test_evaluation_mode_defaults_to_local():
    args = fs.build_parser().parse_args(
        ["sims", "out", "--validation-seeds", "1", "2"]
    )
    assert args.eval == "local"


def test_a_snapshot_is_written_whole(tmp_path):
    model = trained()
    where = tmp_path / "evals" / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100, "kinds": ["monitor"]})
    assert (where / "adapter" / "adapter_model.safetensors").exists()
    assert series_bias.adapter_has_bias(where / "adapter")
    assert json.loads((where / "request.json").read_text())["step"] == 100
    assert sorted(p.name for p in where.parent.iterdir()) == ["step-0000100"]
    # Saving again replaces it.
    fs.save_snapshot(model, where, {"step": 100, "kinds": ["by_source"]})
    assert json.loads((where / "request.json").read_text())["kinds"] == [
        "by_source"
    ]


def test_an_offloaded_step_records_its_rates_and_saves_nothing(tmp_path):
    # Only step 0 and the checkpoints are scored offloaded, so a
    # step between leaves no snapshot: its history entry is all it keeps.
    model = trained()
    optimiser = fs.make_optimiser(model, 1e-4, 1e-3)
    entry = fs.offloaded_step(model, optimiser, 200)
    assert entry["step"] == 200
    assert entry["lr"] == fs.group_rates(optimiser)
    assert "bias" in entry
    assert not (tmp_path / "evals").exists()


@pytest.mark.usefixtures("short_context")
def test_the_evaluator_scores_a_snapshot_as_the_trainer_would(
    tmp_path, monkeypatch
):
    model = trained()
    val = blocks()
    where = tmp_path / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100})
    base = toy_base("cpu")
    forwards = []
    forward = fs.forward

    def counted(*args, **kwargs):
        forwards.append(1)
        return forward(*args, **kwargs)

    monkeypatch.setattr(fs, "forward", counted)
    got = fe.evaluate(
        where / "adapter",
        base,
        val,
        ["monitor", "by_source", "checkpoint"],
        batch_size=100,
    )
    # One forward pass per batch gives every loss and the coverage.
    from chronos.chronos2.dataset import DatasetMode

    batches = len(list(fs.ByLength(val, 100, DatasetMode.VALIDATION).indices()))
    assert len(forwards) == batches
    monkeypatch.setattr(fs, "forward", forward)

    def near(a, b):
        return a == pytest.approx(b, rel=1e-5)

    assert near(
        got["eval_loss"],
        fs.validation_loss(model, val[: fs.ft.EVAL_BLOCKS], 100),
    )
    assert near(
        got["by_source"],
        fs.validation_by_source(model, val, 100, fs.ft.EVAL_BLOCKS),
    )
    assert near(got["held_out_loss"], fs.validation_loss(model, val, 100))
    parts = fs.validation_parts(model, val, 100)
    assert near(got["held_out_loss_nowcast"], parts["nowcast"])
    assert near(
        got["held_out_loss_by_level"],
        fs.validation_by_level(model, val, fs.LEVEL_BLOCKS),
    )
    assert near(
        got["held_out_loss_by_source"], fs.validation_by_source(model, val, 100)
    )
    assert near(
        got["held_out_coverage"], fe.validation_coverage(model, val, 100)
    )
    assert np.isfinite(got["eval_loss"])
    # Each total comes with its nowcast and forecast parts.
    for name in ("eval_loss", "held_out_loss"):
        assert got[f"{name}_nowcast"] + got[f"{name}_forecast"] == (
            pytest.approx(got[name], rel=1e-6)
        )


def _widths(n: int = 8) -> list[dict]:
    """Validation blocks, every other one seen only in its last 16 steps."""
    out = []
    for i, block in enumerate(blocks(n)):
        if i % 2 == 0:
            context = block["context"].copy()
            context[:, : fs.ft.CONTEXT - 16] = np.nan
            block = {**block, "context": context}
        out.append(block)
    return out


@pytest.mark.usefixtures("short_context")
def test_cpu_batches_hold_blocks_of_like_context_within_the_batch_size():
    from chronos.chronos2.dataset import DatasetMode

    val = _widths(8)
    rows = int(val[0]["context"].shape[0])
    data = fs.ByLength(val, 2 * rows, DatasetMode.VALIDATION)
    groups = fe.by_width(data)
    # Every block once, each batch of one length and at most the batch
    # size, the short contexts batched together, not padded to the long.
    assert sorted(i for g in groups for i in g) == list(range(8))
    assert all(len(g) == 2 for g in groups)
    assert all(len({i % 2 for i in g}) == 1 for g in groups)
    # A block over the batch size runs alone.
    alone = fs.ByLength(val, rows - 1, DatasetMode.VALIDATION)
    assert sorted(fe.by_width(alone)) == [[i] for i in range(8)]


@pytest.mark.usefixtures("short_context")
def test_cpu_batches_give_the_trainer_s_batches_losses():
    from chronos.chronos2.dataset import DatasetMode

    model = trained()
    val = _widths(8)
    rows = int(val[0]["context"].shape[0])
    data = fs.ByLength(val, 2 * rows, DatasetMode.VALIDATION, True)
    assert fe.by_width(data) != data.plan()
    ours = fe.validation_pass(model, val, 2 * rows)
    theirs = fe.validation_pass(model, val, 2 * rows, groups=data.plan())
    for a, b in zip(theirs, ours, strict=True):
        for part in ("loss", "nowcast", "forecast"):
            assert b[part] == pytest.approx(a[part], rel=1e-5, abs=1e-7)
        assert [r["in90"].tolist() for r in b["cover"]] == [
            r["in90"].tolist() for r in a["cover"]
        ]


@pytest.mark.usefixtures("short_context")
def test_a_batch_out_of_memory_is_split(monkeypatch):
    model = trained()
    val = blocks(4)
    want = fe.validation_pass(model, val, 100)
    forward = fs.forward

    def tight(model, batch, *args, **kwargs):
        if len(batch["target_idx_ranges"]) > 1:
            raise torch.OutOfMemoryError("too big")
        return forward(model, batch, *args, **kwargs)

    monkeypatch.setattr(fs, "forward", tight)
    got = fe.validation_pass(model, val, 100)
    for a, b in zip(want, got, strict=True):
        assert b["loss"] == pytest.approx(a["loss"], rel=1e-5)


@pytest.mark.usefixtures("short_context")
def test_half_precision_is_checked_against_fp32(monkeypatch):
    model = trained()
    val = blocks(4)
    monkeypatch.setenv("PRECISION", "fp32")
    assert fe.precision_check(model, val, 100, "cpu") is None
    monkeypatch.setenv("PRECISION", "bf16")
    got = fe.precision_check(model, val, 100, "cpu")
    assert got["precision"] == "bf16"
    assert got["blocks"] == 4
    assert got["rel"] == pytest.approx(
        abs(got["loss"] - got["loss_fp32"]) / got["loss_fp32"]
    )
    assert got["rel"] < fe.PRECISION_TOLERANCE


def test_validation_blocks_round_trip_with_their_count(tmp_path):
    val = blocks(3)
    path = tmp_path / "held-out-blocks.pkl"
    fs.save_blocks(val, path)
    got = fe.load_blocks(path, n=3)
    assert len(got) == 3
    assert np.array_equal(got[1]["context"], val[1]["context"], equal_nan=True)
    with pytest.raises(ValueError, match="3"):
        fe.load_blocks(path, n=4)


def _snapshot_run(tmp_path, monkeypatch, n_validation: int) -> Path:
    """A run with a step snapshot and its validation blocks, base stubbed."""
    monkeypatch.setattr(fa, "load_base", toy_base)
    train = tmp_path / "train"
    train.mkdir()
    val = blocks()
    fs.save_blocks(val, train / fs.VALIDATION_SET)
    where = train / "evals" / "step-0000100"
    fs.save_snapshot(
        trained(),
        where,
        {
            "step": 100,
            "kinds": ["monitor", "by_source"],
            "batch_size": 100,
            "n_validation": n_validation,
        },
    )
    return where


@pytest.mark.usefixtures("short_context")
def test_a_snapshot_is_scored_as_its_request_asks(tmp_path, monkeypatch):
    where = _snapshot_run(tmp_path, monkeypatch, n_validation=4)
    blocks = fe.load_blocks(tmp_path / "train" / fs.VALIDATION_SET, 4)
    got = fe.snapshot_result(fa.load_base("cpu"), where, blocks, "cpu")
    assert got["step"] == 100
    assert got["kinds"] == ["monitor", "by_source"]
    assert {"eval_loss", "eval_loss_nowcast", "by_source"} <= set(got)
    assert "held_out_loss" not in got
    out = tmp_path / "result.json"
    fe.write_json(out, got)
    assert json.loads(out.read_text())["step"] == 100
    assert not out.with_name(out.name + ".tmp").exists()


@pytest.mark.usefixtures("short_context")
def test_the_evaluate_rules_runner_gives_the_trainer_s_losses(
    tmp_path, monkeypatch
):
    # workflow/scripts/evaluate_offloaded.py, end to end on
    # CPU with the real evaluator, scores step 0 and a checkpoint exactly
    # as the trainer scores the same adapter.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_offloaded",
        Path(__file__).parents[3] / "workflow/scripts/evaluate_offloaded.py",
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    monkeypatch.setattr(fa, "load_base", toy_base)
    model = trained()
    val = blocks()
    train = tmp_path / "train"
    train.mkdir()
    fs.save_blocks(val, train / fs.VALIDATION_SET)
    request = {"n_validation": len(val), "batch_size": 100}
    fs.save_snapshot(
        model,
        train / "evals" / "step-0000000",
        {**request, "step": 0, "kinds": ["start"]},
    )
    fs.save_snapshot(
        model,
        train / "evals" / "step-0000200",
        {**request, "step": 200, "kinds": ["monitor"]},
    )
    where = train / "n500"
    model.save_pretrained(where / "finetuned-ckpt")
    (where / "settings.json").write_text(
        json.dumps(
            {
                "n_validation": len(val),
                "batch_size": 100,
                "steps": 200,
                "size": "tiny",
            }
        )
    )
    runner.main(["base", str(where), "--device", "cpu"])
    runner.main(["checkpoint", str(where), "--device", "cpu"])
    # Step snapshots other than step 0 are left unscored.
    assert not (train / "evals" / "step-0000200.json").exists()
    sidecar = json.loads((where / "held-out.json").read_text())
    assert sidecar["held_out_loss"] == pytest.approx(
        fs.validation_loss(model, val, 100), rel=1e-5
    )
    assert sidecar["held_out_loss_by_source"] == pytest.approx(
        fs.validation_by_source(model, val, 100), rel=1e-5
    )
    start = json.loads((train / "evals" / "step-0000000.json").read_text())
    assert sidecar["held_out_loss_start"] == start["held_out_loss"]


@pytest.mark.usefixtures("short_context")
@pytest.mark.parametrize("kind", ["start", "checkpoint"])
def test_checkpoints_and_the_start_get_interval_coverage(tmp_path, kind):
    model = trained()
    where = tmp_path / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100})
    base = toy_base("cpu")
    got = fe.evaluate(where / "adapter", base, blocks(), [kind], 100)
    cover = got["held_out_coverage"]
    for prefix in ("", "nowcast_", "forecast_", "source_daily_", "level_leaf_"):
        assert 0 <= cover[f"{prefix}cover50"] <= cover[f"{prefix}cover90"] <= 1
    # Every scored step is a nowcast step or a forecast step.
    assert cover["nowcast_n"] + cover["forecast_n"] == cover["n"] > 0
    assert cover["source_daily_n"] + cover["source_weekly_n"] == cover["n"]


@pytest.mark.usefixtures("short_context")
def test_a_checkpoint_s_7_day_check_reads_the_aggregation_head(tmp_path):
    # One 7-day check per checkpoint (rule seven_day_check), not a
    # second one inside the validation-loss evaluation: the head's
    # 7-day totals against the sums of the daily medians.
    model = trained()
    where = tmp_path / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100})
    val = blocks(4)
    got = fe.evaluate(
        where / "adapter", toy_base("cpu"), val, ["checkpoint"], 100
    )
    assert "held_out_rolling" not in got
    check = fe.seven_day_check(where / "adapter", toy_base("cpu"), val, 100)
    assert check["n"] > 0
    for key in ("ratio", "inside90", "rough", "rough_truth", "rough_ratio"):
        assert np.isfinite(check[key])


def test_a_model_without_an_aggregation_head_has_no_7_day_check(tmp_path):
    model = fa.lora_model(tiny_model(), True)
    where = tmp_path / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100})
    assert (
        fe.seven_day_check(where / "adapter", tiny_model(), blocks(2), 100)
        == {}
    )


@pytest.mark.usefixtures("short_context")
def test_the_adapter_is_merged_before_scoring(tmp_path, monkeypatch):
    # LoRA's extra low-rank products cost about an eighth of a CPU pass;
    # merged weights give the same losses.
    model = trained()
    val = blocks()
    where = tmp_path / "step-0000100"
    fs.save_snapshot(model, where, {"step": 100})
    base = toy_base("cpu")
    lora = []
    forward = fs.forward

    def watched(m, *args, **kwargs):
        lora.append(any("lora_A" in n for n, _ in m.named_modules()))
        return forward(m, *args, **kwargs)

    monkeypatch.setattr(fs, "forward", watched)
    got = fe.evaluate(where / "adapter", base, val, ["checkpoint"], 100)
    monkeypatch.setattr(fs, "forward", forward)
    assert lora
    assert not any(lora)
    assert got["held_out_loss"] == pytest.approx(
        fs.validation_loss(model, val, 100), rel=1e-5
    )


def _mixed(n: int = 4) -> list[dict]:
    """Validation blocks of two prediction lengths, interleaved."""
    out = []
    for i, block in enumerate(blocks(n)):
        if i % 2:
            block = {
                **block,
                "context": block["context"][:, :-8],
                "prediction_length": block["prediction_length"] - 8,
            }
        out.append(block)
    return out


@pytest.mark.usefixtures("short_context")
def test_predictions_come_in_the_blocks_order():
    # Batches group blocks by length; each block's quantiles must still
    # be its own, in the order given (validation forecasts, 7-day check).
    model = trained()
    val = _mixed()
    for block, got in zip(val, fe._predictions(model, val, 100), strict=True):
        assert got[0] is block
        assert got[1].shape[-1] >= block["prediction_length"]
        alone = fe._predictions(model, [block], 100)[0]
        np.testing.assert_allclose(alone[1], got[1], rtol=1e-4, atol=1e-5)


@pytest.mark.usefixtures("short_context")
def test_predictions_run_at_the_inference_precision(monkeypatch):
    model = trained()
    val = blocks(2)
    seen = []
    forward = fs.forward

    def watched(*args, **kwargs):
        seen.append(torch.is_autocast_enabled("cpu"))
        return forward(*args, **kwargs)

    monkeypatch.setattr(fs, "forward", watched)
    monkeypatch.setenv("PRECISION", "bf16")
    fe._predictions(model, val, 100)
    assert seen
    assert all(seen)


@pytest.mark.usefixtures("short_context")
def test_validation_records_name_their_own_blocks(monkeypatch):
    model = trained()
    val = _mixed(4)
    monkeypatch.setattr(fe, "validation_sample", lambda n, *_: list(range(n)))
    got = fe.validation_forecasts(model, val, 100)
    assert [r["block"] for r in got] == [0, 1, 2, 3]
    # Each record's truth is its own block's horizon.
    for r, block in zip(got, val, strict=True):
        assert len(r["rows"][0]["truth"]) == block["prediction_length"]


def test_the_evaluation_s_workers_come_from_the_environment(monkeypatch):
    monkeypatch.delenv(fe.WORKERS_ENV, raising=False)
    assert fe.evaluate_workers("cpu") == 1
    monkeypatch.setenv(fe.WORKERS_ENV, "3")
    assert fe.evaluate_workers("cpu") == 3
    # Off the CPU the pass runs in one process, which holds the device.
    assert fe.evaluate_workers("cuda") == 1
    assert fe.evaluate_workers("mps") == 1


def _approx(value):  # type: ignore[no-untyped-def]
    """Return `value` with every float compared to a relative 1e-6."""
    if isinstance(value, dict):
        return {k: _approx(v) for k, v in value.items()}
    if isinstance(value, float):
        return pytest.approx(value, rel=1e-6, abs=1e-12)
    return value


@pytest.mark.parametrize(
    "kinds", [["start"], ["checkpoint"], ["monitor", "by_source"]]
)
def test_a_split_evaluation_gives_what_one_process_does(tmp_path, kinds):
    # The batches are those one process runs, split over the workers,
    # so every loss and the coverage are the same up to float rounding:
    # a worker's torch threads differ from the coordinator's, which can
    # change the order of CPU reductions (about 1e-8 here). The workers
    # are fresh interpreters, loading the tiny Chronos-3 by name.
    val = blocks(7)
    path = tmp_path / fs.VALIDATION_SET
    fs.save_blocks(val, path)
    where = tmp_path / "step-0000100"
    fs.save_snapshot(trained(), where, {"step": 100})
    got = {}
    for n in (1, 3):
        split = fe.Split(n, path, len(val), toy_base)
        got[n] = fe.evaluate(
            where / "adapter", toy_base("cpu"), val, kinds, 2, split
        )
    assert got[3] == _approx(got[1])
    assert got[1]


@pytest.mark.parametrize(
    "kinds", [["start"], ["checkpoint"], ["monitor", "by_source"]]
)
def test_a_sharded_evaluation_gathers_to_what_one_pass_gives(tmp_path, kinds):
    # Each shard scores its share of the batches one pass runs; the
    # gathered entries give every loss and the coverage that pass does.
    val = blocks(7)
    where = tmp_path / "step-0000100"
    fs.save_snapshot(trained(), where, {"step": 100})
    adapter = where / "adapter"

    def base():  # type: ignore[no-untyped-def]
        return toy_base("cpu")

    whole = fe.evaluate(adapter, base(), val, kinds, 2)
    shards = [
        fe.shard_entries(adapter, base(), val, kinds, 2, "cpu", k, 3)
        for k in range(3)
    ]
    # Every block a pass needs is in exactly one shard.
    seen = [i for s in shards for i in s["entries"]]
    assert len(seen) == len(set(seen))
    got = fe.gather_shards(val, kinds, shards)
    assert got == _approx(whole)
    assert got


def test_a_gather_missing_a_block_fails():
    val = blocks(4)
    one = {"entries": {}, "shard": 0, "shards": 1}
    with pytest.raises(ValueError, match="no shard scored"):
        fe.gather_shards(val, ["checkpoint"], [one])


@pytest.mark.parametrize(
    "indices", [[(0, 2), (0, 2)], [(0, 2), (1, 3)], [(0, 3), (1, 3)]]
)
def test_a_gather_of_shards_from_different_sets_fails(indices):
    shards = [{"entries": {}, "shard": k, "shards": n} for k, n in indices]
    with pytest.raises(ValueError, match="not one set"):
        fe.gather_shards(blocks(4), ["checkpoint"], shards)


def test_a_gather_of_a_shard_without_its_index_fails():
    shards = [{"entries": {}, "shards": 1}]
    with pytest.raises(ValueError, match="not one set"):
        fe.gather_shards(blocks(4), ["checkpoint"], shards)


def _devices() -> list:
    """The CPU, and CUDA and Apple's GPU where this host has them."""
    return [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="no CUDA"
            ),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="no MPS"
            ),
        ),
    ]


@pytest.mark.usefixtures("short_context")
@pytest.mark.parametrize("device", _devices())
def test_the_validation_pass_keeps_fp32_row_losses_as_float64_on_any_device(
    device,
):
    # Row losses come back as float64 arrays on the host, each the fp32
    # loss upcast exactly, whatever device ran the pass (Apple's GPU has
    # no float64).
    val = blocks()
    got = fe.validation_pass(trained().to(device), val, 100, precision="fp32")
    cpu = fe.validation_pass(trained(), val, 100, precision="fp32")
    for entry, ref in zip(got, cpu, strict=True):
        for part in ("loss", "nowcast", "forecast"):
            rows = entry[part]
            assert isinstance(rows, np.ndarray)
            assert rows.dtype == np.float64
            assert np.array_equal(rows, rows.astype(np.float32))
            assert rows == pytest.approx(ref[part], rel=1e-4, abs=1e-6)


def test_a_checkpoint_s_size_comes_from_its_settings(tmp_path):
    where = tmp_path / "n100"
    (where / "finetuned-ckpt").mkdir(parents=True)
    (where / "settings.json").write_text(json.dumps({"size": "mini"}))
    assert fe.size_of(where) == "mini"
    assert fe.size_of(where / "finetuned-ckpt") == "mini"
    assert fe.size_of(tmp_path / "none") == "base"


def placed_snapshot(where: Path):
    """A trained tiny Chronos-3 scaled by place, saved as a snapshot."""
    from nowcastfoundation import place_scale

    model = trained()
    place_scale.apply(model, "place")
    fs.save_snapshot(model, where, {"step": 100})
    return model


@pytest.mark.usefixtures("short_context")
@pytest.mark.parametrize("kinds", [["start"], ["checkpoint"]])
def test_a_place_checkpoint_s_shards_give_what_score_gives(tmp_path, kinds):
    # A checkpoint trained scaled by place is scored scaled by place by
    # every path: one pass (`score`) and its shards (`shard_entries`),
    # each giving the trainer's own loss.
    val = blocks(7)
    where = tmp_path / "step-0000100"
    model = placed_snapshot(where)
    adapter = where / "adapter"
    whole, _ = fe.score(toy_base("cpu"), adapter, val, kinds, 2, "cpu")
    shards = [
        fe.shard_entries(adapter, toy_base("cpu"), val, kinds, 2, "cpu", k, 3)
        for k in range(3)
    ]
    assert fe.gather_shards(val, kinds, shards) == _approx(whole)
    assert whole["held_out_loss"] == pytest.approx(
        fs.validation_loss(model, val, 2), rel=1e-5
    )


def test_a_checkpoint_loads_with_the_scaling_it_trained_with(tmp_path):
    from nowcastfoundation import place_scale

    placed_snapshot(tmp_path / "place")
    fs.save_snapshot(trained(), tmp_path / "row", {"step": 100})
    for mode in ("place", "row"):
        model = fe.merged(toy_base("cpu"), tmp_path / mode / "adapter")
        assert place_scale.installed(model) == (mode == "place")


@pytest.mark.usefixtures("short_context")
@pytest.mark.parametrize("workers", [1, 3])
def test_the_trainer_s_backfill_scores_a_place_checkpoint_as_it_did(
    tmp_path, workers
):
    # The trainer's backfill scores through `score` and its workers
    # (`_start_worker`): the scaling applied while the adapter merges
    # gives what scaling the base model first did, bit for bit.
    from nowcastfoundation import place_scale

    val = blocks(7)
    path = tmp_path / fs.VALIDATION_SET
    fs.save_blocks(val, path)
    where = tmp_path / "step-0000100"
    placed_snapshot(where)
    adapter = where / "adapter"
    split = fe.Split(workers, path, len(val), toy_base)
    got, _ = fe.score(toy_base("cpu"), adapter, val, ["start"], 2, "cpu", split)
    first = toy_base("cpu")
    place_scale.apply(first, "place")
    want = fe.evaluate(adapter, first, val, ["start"], 2, split)
    assert got == want
