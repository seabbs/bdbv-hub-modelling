"""A training run's progress within the chunk it trains.

The trainer's status counts a chunk's simulations only once the whole
chunk is trained, so a run 100 simulations a chunk shows 100 trained
for all of chunk 101-200. Its own records say how far into the chunk it
is: the timings file's open chunk, the log's plan of the chunk (its
blocks and steps) and consumed.txt (each step's blocks). The status
block shows that progress, and the next checkpoint's ETA uses it.
"""

import json
import re

import pytest
from flowlib.dashboard import page, training
from flowlib.dashboard.runs import make_run

STEP = 2790
"""The trainer's step: chunk 1-100 took 2,110 steps, 680 into 101-200."""

PLAN = (
    "2026-12-19 {t} [train] outbreaks {a}-{b}: {k} blocks, "
    "90000 series, {n} steps"
)


def _chunk():
    return {
        "chunk": "1-100",
        "first": 1,
        "last": 100,
        "steps": 2110,
        "timed_from": 0,
        "resumed_at": [],
        "wait_s": 3.6,
        "cut_s": 263.8,
        "train_s": 613.6,
        "eval_s": 1.4,
        "seconds": 882.4,
        "started": 1797721614.2,
        "ended": 1797722496.5,
    }


def _run(tmp_path, plan=True, consumed=True):
    """A run one trainer process trains to n8000, n100 saved.

    Chunk 1-100 is done; chunk 101-200 is open in the timings, planned as
    2,202 blocks in 1,101 steps, 680 steps in: 560 steps of two blocks
    and 120 of one, so 1,240 blocks.
    """
    train = tmp_path / "train"
    (train / "n100").mkdir(parents=True)
    (train / "n100" / "settings.json").write_text(
        json.dumps({"steps": 2110, "n_outbreaks": 100, "chunk": 100})
    )
    (train / "timings").mkdir()
    (train / "timings" / "n8000.json").write_text(
        json.dumps(
            {
                "segment": "n8000",
                "chunks": [_chunk()],
                "open": {
                    "chunk": "101-200",
                    "started": 1797722496.6,
                    "timed_from": 0,
                    "resumed_at": [],
                    "split": {
                        "wait_s": 0.0,
                        "cut_s": 7.4,
                        "train_s": 200.0,
                        "eval_s": 0.0,
                    },
                },
            }
        )
    )
    lines = []
    if plan:
        lines = [
            PLAN.format(t="23:06:00", a=1, b=100, k=4220, n=2110),
            "2026-12-19 23:21:36 [train] chunk time: wait 3.6 s, "
            "cut 263.8 s, train 613.6 s, eval 1.4 s",
            "2026-12-19 23:21:36 [train] checkpoint n100: hash abc, CUDA 1 GB",
            PLAN.format(t="23:21:44", a=101, b=200, k=2202, n=1101),
        ]
    lines += [
        f"2026-12-19 23:{30 + i // 60:02d}:{i % 60:02d} [train] step "
        f"{2110 + 10 * i}: loss 0.5, validation left to the evaluator"
        for i in range(1, 69)
    ]
    (train / "n8000.log").write_text("\n".join(lines) + "\n")
    if consumed:
        rows = [f"{s}\tsim-{s}:a,sim-{s}:b" for s in range(1, 2111)]
        rows += [
            f"{s}\t" + ",".join(f"sim-{s}:{k}" for k in "ab"[: 2 - (s > 2670)])
            for s in range(2111, STEP + 1)
        ]
        (train / "consumed.txt").write_text("\n".join(rows) + "\n")
    (train / "stream-status.json").write_text(
        json.dumps(
            {
                "stage": "training",
                "step": STEP,
                "outbreaks": 100,
                "segment": "n8000",
                "time": "2026-12-19 23:31:08",
            }
        )
    )
    return tmp_path


def test_the_blocks_trained_of_the_open_chunk(tmp_path):
    got = training.chunk_progress(_run(tmp_path))
    assert (got["first"], got["last"]) == (101, 200)
    assert got["kind"] == "blocks"
    assert (got["done"], got["total"]) == (1240, 2202)
    assert got["fraction"] == pytest.approx(1240 / 2202)
    assert got["trained"] == pytest.approx(100 + 100 * 1240 / 2202)
    assert not got["estimate"]
    assert training.chunk_line(100, 8000, got) == (
        "Simulations trained 100/8000 · outbreaks 101-200: "
        "1,240 of 2,202 blocks (56%)"
    )


def test_steps_of_the_plan_without_consumed_txt(tmp_path):
    got = training.chunk_progress(_run(tmp_path, consumed=False))
    assert got["kind"] == "steps"
    assert (got["done"], got["total"]) == (680, 1101)
    assert not got["estimate"]
    assert training.chunk_line(100, 8000, got).endswith(
        "outbreaks 101-200: 680 of 1,101 steps (62%)"
    )


def test_without_a_plan_the_last_chunk_s_steps_estimate_it(tmp_path):
    # The log that planned the chunk is gone: the steps into the chunk
    # against the last finished chunk's 2,110 steps, marked an estimate.
    got = training.chunk_progress(_run(tmp_path, plan=False, consumed=False))
    assert got["kind"] == "estimate"
    assert got["estimate"]
    assert got["fraction"] == pytest.approx(680 / 2110)
    line = training.chunk_line(100, 8000, got)
    assert "outbreaks 101-200: 680 steps" in line
    assert "≈ 32%" in line
    assert "estimate" in line


def test_no_open_chunk_no_progress(tmp_path):
    folder = _run(tmp_path, plan=False, consumed=False)
    (folder / "train" / "timings" / "n8000.json").unlink()
    assert training.chunk_progress(folder) is None


def test_the_status_block_shows_the_chunk_and_the_eta_uses_it(tmp_path):
    folder = _run(tmp_path)
    run = make_run("mini", folder, label="mini", live=True)
    sizes = (100, 200, 400, 8000)
    st = page.live_status(run, [], sizes)
    assert st.trained == pytest.approx(100 + 100 * 1240 / 2202)
    st.rate = 1.0
    # The steps still to n200 at the run's own steps a simulation.
    left = (200 - st.trained) * STEP / st.trained
    assert st.eta(200) == page._dur(left)
    block = page.chunk_status(st)
    assert re.sub(r"<[^>]+>", "", block).startswith(
        "Simulations trained 100/8000 · outbreaks 101-200: 1,240 of 2,202 "
        "blocks (56%)"
    )


def test_an_estimate_marks_the_eta(tmp_path):
    folder = _run(tmp_path, plan=False, consumed=False)
    run = make_run("mini", folder, label="mini", live=True)
    st = page.live_status(run, [], (100, 200, 400, 8000))
    st.rate = 1.0
    assert st.eta(200).startswith("≈ ")
