"""The real-only fine-tune: validation dates, settings and its release."""

import datetime as dt

import numpy as np
import pytest

from nowcastfoundation.backends.runtime import PRECISIONS
from nowcastfoundation.finetune import chronos as ft
from nowcastfoundation.finetune import realdata as fr
from nowcastfoundation.finetune import realtasks as rt
from nowcastfoundation.finetune import verify


def _block(data: str, cut: str, lag: int = 14) -> dict:
    # A padded block of one daily target row and one covariate row, its
    # targets the `lag` days to its cut and 28 after.
    day = dt.date.fromisoformat(cut)
    days = [
        (day + dt.timedelta(days=i)).isoformat() for i in range(1 - lag, 29)
    ]
    times = [""] * ft.CONTEXT + days
    context = np.ones((2, len(times)), dtype=np.float32)
    context[:, : ft.CONTEXT] = np.nan
    return {
        "data": data,
        "cut": cut,
        "source": "daily",
        "places": ("CD",),
        "lag": lag,
        "times": times,
        "context": context,
        "future_covariates": context[:, ft.CONTEXT :],
        "n_targets": 1,
    }


def test_the_last_german_dates_validate_and_every_other_date_trains():
    days = [f"2021-{m:02d}-{d:02d}" for m in (9, 10, 11) for d in (1, 15)]
    blocks = [_block("germany", d) for d in days]
    blocks += [_block("bdbv", "2026-10-07")]
    train, val = fr.split_blocks(blocks, validation_dates=2)
    # The last two dates validate; no date is dropped. BDBV blocks all
    # train.
    assert {b["cut"] for b in val} == {"2021-11-01", "2021-11-15"}
    assert {b["data"] for b in val} == {"germany"}
    assert {b["cut"] for b in train if b["data"] == "germany"} == set(days[:-2])
    assert len(train) + len(val) == len(blocks)
    assert {b["data"] for b in train} == {"germany", "bdbv"}


def test_training_targets_on_the_validation_targets_days_are_masked():
    days = [f"2021-{m:02d}-{d:02d}" for m in (9, 10, 11) for d in (1, 15)]
    blocks = [_block("germany", d) for d in days]
    blocks += [_block("bdbv", "2021-11-01")]
    train, val = fr.split_blocks(blocks, validation_dates=2)
    span = rt.validation_span(val)
    assert span == ("2021-10-19", "2021-12-13")
    lo, hi = span
    # Validation blocks, and every block of other data, are as given.
    for b in val + [t for t in train if t["data"] == "bdbv"]:
        given = next(
            x for x in blocks if x["cut"] == b["cut"] and x["data"] == b["data"]
        )
        np.testing.assert_array_equal(b["context"], given["context"])
    # German training targets on the span's days are masked, the rest
    # and the inputs kept.
    for b in train:
        if b["data"] != "germany":
            continue
        for j, d in enumerate(b["times"]):
            if not d:
                continue
            assert np.isnan(b["context"][0, j]) == (lo <= d <= hi)
            assert b["context"][1, j] == 1.0
    german = [b for b in train if b["data"] == "germany"]
    rt.check_masked(german, val)
    assert sum(b["masked_targets"] for b in german) == 11 + 25


def test_a_block_id_names_its_data_cut_source_places_and_lag():
    got = fr.block_id(_block("bdbv", "2026-10-07", 21))
    assert got == "bdbv:2026-10-07:daily:CD:21"


def test_a_checkpoint_hash_is_the_verified_settings_hash():
    base = {"data": "real", "steps": 1000, "note": "x"}
    settings = fr.checkpoint_settings(base, 500, "abc", 1.5)
    assert settings["data"] == "real"
    assert settings["steps"] == 500
    assert settings["lr_steps"] == 1000
    assert "n_outbreaks" not in settings
    assert settings["hash"] == verify.settings_hash(settings)
    assert fr.is_real(settings)
    assert not fr.is_real({"hash": "abc"})


def test_passes_match_the_main_run_s_series_within_a_cap():
    # As many passes over the slices as give the series the main run
    # trained on, at least one and at most the cap.
    assert fr.choose_passes(1000, 82040, 20) == 20
    assert fr.choose_passes(10000, 82040, 20) == 8
    assert fr.choose_passes(200000, 82040, 20) == 1
    # With no series to aim at, the cap is the number of passes.
    assert fr.choose_passes(1000, None, 20) == 20


def test_the_target_is_the_series_of_the_checkpoint_given(tmp_path):
    import json

    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"series": 5_400_000, "steps": 91234}))
    assert fr.target_series(settings, None) == 5_400_000
    assert fr.target_series(None, 1_000) == 1_000
    assert fr.target_series(None, None) is None
    assert not hasattr(fr, "TARGET_STEPS")


def test_a_resumed_segment_keeps_the_batch_it_was_trained_at(tmp_path):
    import json

    prev = tmp_path / "n125" / "state"
    prev.mkdir(parents=True)
    (prev.parent / "settings.json").write_text(json.dumps({"batch_size": 512}))
    assert fr.prev_batch(prev) == 512
    assert fr.prev_batch(None) is None


def test_checkpoints_are_fractions_of_the_passes():
    # Prefixes are thousandths of the whole training, 1/8, 1/4, 1/2, all.
    got = fr.checkpoint_steps(8000, [125, 250, 500, 1000])
    assert got == {125: 1000, 250: 2000, 500: 4000, 1000: 8000}


def test_each_pass_takes_every_block_once():
    import numpy as np

    sizes = np.array([10, 20, 30, 40, 50, 60])
    lengths = np.array([16, 16, 32, 32, 16, 32])
    plans = fr.pass_plans(lengths, sizes, 64, seed=1, passes=3)
    assert len(plans) == 3
    for plan in plans:
        used = sorted(i for _, idx in plan for i in idx)
        assert used == list(range(6))
    # Each pass is shuffled with its own seed.
    assert plans[0] != plans[1] or plans[1] != plans[2]


def test_until_must_be_a_checkpoint():
    fr.check_until(500, [250, 500, 1000])
    with pytest.raises(ValueError, match="not a checkpoint"):
        fr.check_until(300, [250, 500, 1000])


def test_the_real_trainer_takes_a_training_precision():
    # As the simulation trainer: fp32 unless given, the workflow passing
    # `finetune.precision` (auto by default) when it is not fp32.
    base = ["out", "--blocks", "b.npz", "--until", "1000"]
    assert fr.build_parser().parse_args(base).precision == "fp32"
    for precision in PRECISIONS:
        args = fr.build_parser().parse_args([*base, "--precision", precision])
        assert args.precision == precision
    with pytest.raises(SystemExit):
        fr.build_parser().parse_args([*base, "--precision", "fp8"])


def test_the_real_blocks_take_the_limit_of_the_trainer_s_card_and_size(
    monkeypatch,
):
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import realtasks as rt

    monkeypatch.setattr(ft, "gpu_memory", lambda _: None)
    monkeypatch.setenv("REAL_TRAIN_CARD_MB", "46068")
    monkeypatch.setenv("REAL_TRAIN_SIZE", "base")
    a40 = 46068 * 2**20
    assert rt.block_limit("auto") == ft.auto_block_limit(a40, size="base")
    monkeypatch.setenv("REAL_TRAIN_SIZE", "tiny")
    assert rt.block_limit("auto") == ft.auto_block_limit(a40, size="tiny")
    # On the card itself, its own memory.
    monkeypatch.setattr(ft, "gpu_memory", lambda _: 80 * 2**30)
    assert rt.block_limit("auto") == ft.auto_block_limit(
        80 * 2**30, size="tiny"
    )
    # No card known: the no-GPU limit; a number is kept.
    monkeypatch.setattr(ft, "gpu_memory", lambda _: None)
    monkeypatch.delenv("REAL_TRAIN_CARD_MB")
    assert rt.block_limit("auto") == int(
        ft.workflow_finetune("block_limit_no_gpu")
    )
    assert rt.block_limit("900") == 900


def test_the_real_trainer_stops_on_a_block_its_card_cannot_hold():
    import numpy as np
    import pytest

    fr.check_fits(np.array([100, 2950]), 2950)
    fr.check_fits(np.array([100, 9000]), None)
    with pytest.raises(SystemExit, match=r"5600 series.*2950.*GPU_CARD_MB"):
        fr.check_fits(np.array([100, 5600]), 2950)


def test_the_real_block_rules_name_the_trainer_s_card_and_size():
    from pathlib import Path

    rules = (
        Path(__file__).parents[3] / "workflow/rules/realdata.smk"
    ).read_text()
    for name in ("germany", "bdbv", "sierra_leone"):
        block = rules.split(f"rule realdata_blocks_{name}:", 1)[1]
        block = block.split("\nrule ", 1)[0]
        assert "REAL_TRAIN_CARD_MB={params.card_mb}" in block, name
        assert "REAL_TRAIN_SIZE={params.size}" in block, name
