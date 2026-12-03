# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The trainer's checks of its simulation batches."""

import re
import time
from pathlib import Path

import pandas as pd
import pytest

from nowcastfoundation.finetune import stream as fs


def write_batch(where: Path, seed: int, sims: list[str]) -> None:
    """Write a batch whose counts and settings hold `sims`."""
    pd.DataFrame({"outbreak": sims}).to_csv(
        where / f"settings-{seed}.csv", index=False
    )
    pd.DataFrame({"outbreak": [f"{s}-1" for s in sims]}).to_csv(
        where / f"counts-{seed}.csv.gz", index=False
    )


def linked_run(tmp_path: Path) -> tuple[Path, Path]:
    """Return a round's sims and a run's, which links the round's batch 1."""
    round_sims = tmp_path / "rounds" / "r33" / "sims"
    (round_sims / "logs").mkdir(parents=True)
    run_sims = tmp_path / "runs" / "a" / "sims"
    run_sims.mkdir(parents=True)
    write_batch(round_sims, 1, ["1-0001"])
    for name in ("counts-1.csv.gz", "settings-1.csv"):
        (run_sims / name).symlink_to(round_sims / name)
    return round_sims, run_sims


def test_a_failed_python_batch_in_its_round_stops_the_wait(tmp_path):
    round_sims, run_sims = linked_run(tmp_path)
    (round_sims / "logs" / "2.log").write_text(
        "Traceback (most recent call last):\n  ...\nValueError: x\n"
    )
    with pytest.raises(RuntimeError, match="batch 2 failed"):
        fs.check_wait(run_sims, [1, 2], since=time.time())


def test_a_failed_batch_in_its_own_folder_stops_the_wait(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "5.log").write_text("Error\nExecution halted\n")
    with pytest.raises(RuntimeError, match="batch 5 failed"):
        fs.check_wait(tmp_path, [5], since=time.time())


def test_a_look_past_the_wait_never_stops_the_trainer(tmp_path):
    # Cutting ahead looks at batches the segment does not wait for.
    round_sims, run_sims = linked_run(tmp_path)
    (round_sims / "logs" / "2.log").write_text(
        "Traceback (most recent call last):\nValueError: x\n"
    )
    assert fs.seed_done(run_sims, 2) is False


def test_a_batch_still_running_keeps_the_wait(tmp_path):
    round_sims, run_sims = linked_run(tmp_path)
    (round_sims / "logs" / "2.log").write_text("simulating\n")
    fs.check_wait(run_sims, [1, 2], since=time.time())


def test_a_batch_that_never_comes_times_out(tmp_path):
    since = time.time() - fs.BATCH_WAIT_S - 1
    with pytest.raises(RuntimeError, match=r"batch 7 .* not come"):
        fs.check_wait(tmp_path, [7], since=since)


def test_finished_batches_end_the_wait(tmp_path):
    _, run_sims = linked_run(tmp_path)
    fs.check_wait(run_sims, [1], since=0.0)


def test_a_linked_bad_batch_is_named_not_moved(tmp_path):
    round_sims, run_sims = linked_run(tmp_path)
    pd.DataFrame({"outbreak": ["1-0009-1"]}).to_csv(
        round_sims / "counts-1.csv.gz", index=False
    )
    with pytest.raises(RuntimeError, match=re.escape(str(round_sims))):
        fs.seed_done(run_sims, 1)
    assert (run_sims / "counts-1.csv.gz").is_symlink()
    assert not (run_sims / "bad").exists()


def test_a_released_batch_lands_whole():
    text = (
        Path(__file__).parents[3] / "workflow/rules/finetune.smk"
    ).read_text()
    block = text.split("rule fetch_batch:", 1)[1].split("\nrule ", 1)[0]
    # Downloaded into a folder of its own, checked, then moved in.
    assert '-D "$tmp"' in block
    assert block.index('gzip -t "$tmp"') < block.index('mv "$tmp"')
