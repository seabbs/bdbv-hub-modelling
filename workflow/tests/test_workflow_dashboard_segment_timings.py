"""The checkpoint table of a run one trainer process trains throughout.

Rule train_run trains a run from its first checkpoint to its last in one
process, which writes one timings file named after its final target
(`train/timings/n8000.json`) holding every checkpoint's chunks. Each
checkpoint's row takes its chunks by simulation range, whichever file
holds them.
"""

import json
import re

from flowlib.dashboard import page

SIZES = (100, 200, 400, 800, 1600, 3200, 6400, 8000)
OPENED = 1797723163.2
"""When the open chunk, 201-300, began."""
NOW = OPENED + 400
SAVED = "2026-12-19 {t} [train] checkpoint {n}: hash abc, CUDA 0.5 GB"


def _first_chunk():
    return {
        "chunk": "1-100",
        "first": 1,
        "last": 100,
        "steps": 2110,
        "timed_from": 0,
        "resumed_at": [],
        "wait_s": 3.59,
        "cut_s": 263.8,
        "train_s": 613.6,
        "eval_s": 1.35,
        "seconds": 882.3,
        "started": 1797721614.23,
        "ended": 1797722496.5,
    }


def _second_chunk():
    return {
        "chunk": "101-200",
        "first": 101,
        "last": 200,
        "steps": 2202,
        "timed_from": 0,
        "resumed_at": [],
        "wait_s": 0.0,
        "cut_s": 7.35,
        "train_s": 658.7,
        "eval_s": 0.14,
        "seconds": 666.5,
        "started": 1797722496.6,
        "ended": 1797723163.1,
    }


def _open(chunk, started, split):
    return {
        "chunk": chunk,
        "started": started,
        "timed_from": 0,
        "resumed_at": [],
        "split": split,
    }


def _saved(train, name, steps):
    (train / name).mkdir()
    (train / name / "settings.json").write_text(
        json.dumps({"steps": steps, "chunk": 100})
    )


def _one_process(tmp_path, chunks, open_, saved):
    """A mini-finetuned run trained by one process up to n8000."""
    train = tmp_path / "train"
    train.mkdir(parents=True)
    for name, steps in saved.items():
        _saved(train, name, steps)
    (train / "timings").mkdir()
    (train / "timings" / "n8000.json").write_text(
        json.dumps(
            {
                "segment": "n8000",
                "chunks": chunks,
                "open": open_,
                "train_seconds": 1917.2,
            }
        )
    )
    lines = {"n100": "23:21:36", "n200": "23:32:43"}
    (train / "n8000.log").write_text(
        "\n".join(SAVED.format(t=lines[n], n=n) for n in saved) + "\n"
    )
    return tmp_path


def _real(tmp_path):
    # The run at about step 5,200: n100 and n200 saved, chunk 201-300
    # open.
    return _one_process(
        tmp_path,
        [_first_chunk(), _second_chunk()],
        _open(
            "201-300",
            OPENED,
            {"wait_s": 0.24, "cut_s": 7.4, "train_s": 360.7, "eval_s": 0.0},
        ),
        {"n100": 2110, "n200": 4312},
    )


def _cells(out):
    rows = re.findall(r"<tr><td>(n\d+)</td>(.*?)</tr>", out)
    return {
        name: re.findall(r"<td[^>]*>(.*?)</td>", rest) for name, rest in rows
    }


def _table(folder, step):
    status = {"segment": "n8000", "step": step, "stage": "training"}
    return _cells(page.checkpoint_timings(folder, status, sizes=SIZES, now=NOW))


def test_each_checkpoint_takes_its_chunks_from_the_one_timings_file(
    tmp_path,
):
    rows = _table(_real(tmp_path), 5200)
    assert list(rows) == ["n100", "n200", "n400"]
    # n100: chunk 1-100, 882 s from its start to its end, 267 s of it
    # waiting and cutting.
    assert rows["n100"] == [
        "1-100",
        "2,110",
        "100%",
        "15 min",
        "408",
        "15 min",
        "19 Dec 23:21",
        "not yet",
        "4 min (30%)",
    ]
    # n200: chunk 101-200 alone.
    assert rows["n200"] == [
        "101-200",
        "2,202",
        "100%",
        "11 min",
        "540",
        "11 min",
        "19 Dec 23:32",
        "not yet",
        "8 s (1%)",
    ]


def test_the_training_row_is_the_next_checkpoint_from_the_open_chunk(
    tmp_path,
):
    n400 = _table(_real(tmp_path), 5200)["n400"]
    # The trainer's 5,200 steps less n200's 4,312, all in the open
    # chunk, timed so far in 368 s; 400 s since the chunk began.
    assert n400[:4] == ["201-400", "888", "100%", "6 min"]
    assert n400[5] == "7 min"
    assert n400[6] == "training"
    assert n400[8] == "39 s (10%)"


def test_the_row_training_when_only_n100_is_saved(tmp_path):
    # As the dashboard first showed it, at step 2,790: chunk 1-100 done
    # and saved as n100, chunk 101-200 open.
    folder = _one_process(
        tmp_path,
        [_first_chunk()],
        _open(
            "101-200",
            1797722496.6,
            {"wait_s": 0.0, "cut_s": 7.35, "train_s": 200.0, "eval_s": 0.0},
        ),
        {"n100": 2110},
    )
    rows = _table(folder, 2790)
    assert list(rows) == ["n100", "n200"]
    assert rows["n100"][:3] == ["1-100", "2,110", "100%"]
    assert rows["n100"][3] == "15 min"
    assert rows["n200"][:3] == ["101-200", "680", "100%"]
    assert rows["n200"][6] == "training"


def test_steps_timed_never_exceed_all_the_steps(tmp_path):
    # The open chunk's saved time lags the trainer's step: its steps
    # are the trainer's, so never more than the checkpoint's.
    for step in (4400, 5200, 9000):
        rows = _table(_real(tmp_path / str(step)), step)
        for cells in rows.values():
            assert int(cells[2].rstrip("%")) <= 100
