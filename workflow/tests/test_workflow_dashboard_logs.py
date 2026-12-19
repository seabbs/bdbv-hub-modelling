"""The dashboard reads a training run's log, checkpoints and process."""

import json
import os
import time
from datetime import datetime

from flowlib.dashboard import logs

LINE = (
    "2026-11-16 16:50:01 [train] step {step}: loss {loss}, held-out "
    "(first 100) {held}"
)
SOURCES = ", by source 3day 0.31, daily 0.29, weekly 0.12"


def test_steps_are_parsed_with_their_losses(tmp_path):
    path = tmp_path / "train.log"
    path.write_text(
        LINE.format(step=10, loss=0.5, held=0.4) + SOURCES + "\n"
        "noise\n" + LINE.format(step=20, loss=0.45, held=0.39) + "\n"
    )
    log = logs.Log(path)
    rows = log.rows()
    assert [r["step"] for r in rows] == [10, 20]
    assert rows[0]["loss"] == 0.5


def test_steps_logged_with_their_validation_loss_are_parsed(tmp_path):
    # The trainer logs its validation loss; older logs say held-out.
    path = tmp_path / "train.log"
    path.write_text(
        LINE.format(step=10, loss=0.5, held=0.4)
        + SOURCES
        + "\n"
        + LINE.replace("held-out", "validation").format(
            step=20, loss=0.45, held=0.39
        )
        + SOURCES
        + "\n"
    )
    rows = logs.Log(path).rows()
    assert [r["step"] for r in rows] == [10, 20]
    assert [r["loss"] for r in rows] == [0.5, 0.45]


def test_only_whole_lines_are_read_and_new_ones_appended(tmp_path):
    path = tmp_path / "train.log"
    path.write_text(LINE.format(step=10, loss=0.5, held=0.4) + "\n" + "2026")
    log = logs.Log(path)
    assert [r["step"] for r in log.rows()] == [10]
    with path.open("a") as f:
        f.write("-11-16 16:51:00 [train] step 20: loss 0.4, held-out (x) 0.3\n")
    assert [r["step"] for r in log.rows()] == [10, 20]


def test_a_rewritten_log_is_read_again(tmp_path):
    path = tmp_path / "train.log"
    path.write_text(LINE.format(step=10, loss=0.5, held=0.4) + "\n" * 5)
    log = logs.Log(path)
    log.rows()
    path.write_text(LINE.format(step=5, loss=0.6, held=0.5) + "\n")
    assert [r["step"] for r in log.rows()] == [5]


def test_a_missing_log_has_no_rows(tmp_path):
    assert logs.Log(tmp_path / "none.log").rows() == []


def test_checkpoints_are_listed_by_size(tmp_path):
    for n in (1000, 250):
        d = tmp_path / "train" / f"n{n}"
        d.mkdir(parents=True)
        (d / "settings.json").write_text(json.dumps({"hash": f"h{n}"}))
    got = logs.checkpoints(tmp_path)
    assert [(name, s["hash"]) for name, s, _ in got] == [
        ("n250", "h250"),
        ("n1000", "h1000"),
    ]


def test_prefixes_are_the_saved_folders_with_the_default(tmp_path):
    (tmp_path / "train" / "n750").mkdir(parents=True)
    got = logs.prefixes(tmp_path, default=(250, 1000))
    assert got == [250, 750, 1000]


def _status(folder, stage, age_s):
    path = folder / "train" / "stream-status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": stage}))
    when = time.time() - age_s
    os.utime(path, (when, when))


def test_a_fresh_stream_status_means_alive(tmp_path):
    _status(tmp_path, "training", 60)
    text, alive = logs.trainer_state(tmp_path)
    assert alive is True
    assert "status" in text


def test_a_stale_status_means_dead(tmp_path):
    _status(tmp_path, "training", 3600)
    assert logs.trainer_state(tmp_path)[1] is False


def test_a_stopped_run_is_neither_alive_nor_dead(tmp_path):
    for stage in ("finished", "stopped at n500"):
        _status(tmp_path, stage, 3600)
        text, alive = logs.trainer_state(tmp_path)
        assert alive is None
        assert stage in text


def test_a_run_reads_every_segment_log(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "n100.log").write_text(
        LINE.format(step=10, loss=0.5, held=0.4) + "\n"
    )
    (tmp_path / "train" / "n250.log").write_text(
        LINE.format(step=20, loss=0.45, held=0.39) + "\n"
    )
    log = logs.RunLog(tmp_path)
    assert [r["step"] for r in log.rows()] == [10, 20]
    # A new segment's log is found as soon as it is written.
    (tmp_path / "train" / "n500.log").write_text(
        LINE.format(step=30, loss=0.4, held=0.38) + "\n"
    )
    assert [r["step"] for r in log.rows()] == [10, 20, 30]


def test_a_segment_log_reached_by_two_names_is_read_once(tmp_path):
    (tmp_path / "train").mkdir()
    seg = tmp_path / "train" / "n2000.log"
    seg.write_text(LINE.format(step=20, loss=0.45, held=0.39) + "\n")
    (tmp_path / "train" / "n02000.log").symlink_to(seg)
    assert [r["step"] for r in logs.RunLog(tmp_path).rows()] == [20]


BIASED = (
    ", bias down +0.012 [-0.034, +0.051], delays -0.200 [-0.410, +0.010], "
    "up +1.000 [+0.500, +1.500], 812 s; 3.1 GB"
)


def test_a_step_s_bias_means_and_ranges_are_read(tmp_path):
    path = tmp_path / "train.log"
    path.write_text(
        LINE.format(step=100, loss=0.5, held=0.4)
        + SOURCES
        + BIASED
        + "\n"
        + LINE.format(step=200, loss=0.5, held=0.4)
        + BIASED
        + "\n"
        + LINE.format(step=300, loss=0.5, held=0.4)
        + ", 9 s\n"
    )
    rows = logs.Log(path).rows()
    want = {
        "down": {"mean": 0.012, "min": -0.034, "max": 0.051},
        "delays": {"mean": -0.2, "min": -0.41, "max": 0.01},
        "up": {"mean": 1.0, "min": 0.5, "max": 1.5},
    }
    assert rows[0]["bias"] == want
    assert rows[1]["bias"] == want
    assert rows[2]["bias"] == {}


def test_planned_chunks_are_read_newest_last(tmp_path):
    path = tmp_path / "n500.log"
    chunk = (
        "2026-11-16 16:50:01 [train] outbreaks {a}-{b}: 9 blocks, "
        "99 series, {n} steps\n"
    )
    path.write_text(
        chunk.format(a=1, b=250, n=1500)
        + chunk.format(a=251, b=500, n=1400)
        + chunk.format(a=251, b=500, n=1450)
    )
    assert logs.Log(path).chunks() == {0: (250, 1500), 250: (500, 1450)}


def test_the_last_line_is_the_newest_segment_log_s_last_line(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "n250.log").write_text(
        LINE.format(step=20, loss=0.4, held=0.3) + "\n"
    )
    # The segment running now: no step line yet, only its own lines.
    (tmp_path / "train" / "n500.log").write_text(
        "2026-11-19 10:01:02 [train] resumed at step 1500, outbreaks 251-\n"
        "2026-11-19 10:05:09 [train] outbreaks 251-500: 9 blocks, "
        "99 series, 1400 steps\n\n"
    )
    t, text = logs.RunLog(tmp_path).last_line()
    assert text.startswith("outbreaks 251-500: 9 blocks")
    want = datetime(2026, 11, 19, 10, 5, 9).timestamp()
    assert t == want


def test_a_run_with_no_logs_has_no_last_line(tmp_path):
    assert logs.RunLog(tmp_path).last_line() is None


def test_an_offloaded_checkpoint_lists_its_validation_losses(tmp_path):
    d = tmp_path / "train" / "n250"
    d.mkdir(parents=True)
    (d / "settings.json").write_text(json.dumps({"hash": "h"}))
    (d / "held-out.json").write_text(json.dumps({"held_out_loss": 0.2}))
    ((_name, settings, _t),) = logs.checkpoints(tmp_path)
    assert settings == {"hash": "h", "held_out_loss": 0.2}


def _batches(folder, seeds, have):
    (folder / "seeds.txt").write_text("".join(f"{s}\n" for s in seeds))
    (folder / "sims").mkdir(exist_ok=True)
    for s in have:
        rows = "".join(f"{s}-{i:04d}\n" for i in range(20))
        (folder / "sims" / f"settings-{s}.csv").write_text("outbreak\n" + rows)


def test_a_segment_waits_on_the_batches_it_needs_that_are_missing(tmp_path):
    # Segment n800 takes 40 batches of 20 and one spare; 33431 failed and
    # batches past the segment are not its concern.
    seeds = list(range(33400, 33500))
    have = [s for s in seeds[:60] if s != 33431]
    _batches(tmp_path, seeds, have)
    assert logs.waiting_batches(tmp_path, 800) == [33431]
    assert logs.waiting_batches(tmp_path, 400) == []
    # Missing batches count as full ones.
    few = tmp_path / "few"
    few.mkdir()
    _batches(few, seeds, seeds[:10])
    assert logs.waiting_batches(few, 400) == list(range(33410, 33421))
    # A run with no seed list waits on nothing it can name.
    assert logs.waiting_batches(tmp_path / "none", 400) == []


def test_a_run_reads_only_its_segment_logs(tmp_path):
    (tmp_path / "train").mkdir()
    for old in ("train.log", "train-launcher.log"):
        (tmp_path / old).write_text(
            LINE.format(step=10, loss=0.5, held=0.4) + "\n"
        )
    (tmp_path / "train" / "n250.log").write_text(
        LINE.format(step=20, loss=0.45, held=0.39) + "\n"
    )
    assert [r["step"] for r in logs.RunLog(tmp_path).rows()] == [20]


def test_a_pid_file_says_nothing_about_the_trainer(tmp_path):
    # Only the stream status counts: nothing writes trainer.pid.
    (tmp_path / "trainer.pid").write_text(f"{os.getpid()}\n")
    assert logs.trainer_state(tmp_path) == ("unknown", None)


def _stale_status(tmp_path, stage):
    path = tmp_path / "train" / "stream-status.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"stage": stage}))
    old = time.time() - 30 * 60
    os.utime(path, (old, old))
    return path


def test_a_trainer_cutting_blocks_with_a_quiet_status_is_cutting(
    tmp_path, monkeypatch
):
    _stale_status(tmp_path, "cutting blocks of outbreaks 101-200")
    monkeypatch.setattr(logs, "trainer_pids", lambda _train: [41])
    monkeypatch.setattr(logs, "child_count", lambda _pid: 3)
    text, alive = logs.trainer_state(tmp_path)
    assert alive is True
    assert text.startswith("cutting")
    assert "3 worker processes" in text
    assert "DEAD" not in text


def test_a_trainer_whose_process_is_gone_is_dead(tmp_path, monkeypatch):
    _stale_status(tmp_path, "cutting blocks of outbreaks 101-200")
    monkeypatch.setattr(logs, "trainer_pids", lambda _train: [])
    assert logs.trainer_state(tmp_path) == ("DEAD (no trainer process)", False)


def test_trainer_pids_match_the_run_s_train_folder(tmp_path):
    train = tmp_path / "runs" / "finetuned" / "train"
    proc = tmp_path / "proc"
    for pid, args in (
        (11, ["python", "/v/bin/finetune-stream", "/r/sims", str(train)]),
        (12, ["python", "/v/bin/finetune-stream", "/r/sims", "/other/train"]),
        (13, ["bash", "-c", f"tee -a {train}/n200.log"]),
    ):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "cmdline").write_bytes(
            b"\0".join(a.encode() for a in args) + b"\0"
        )
    assert logs.trainer_pids(train, proc) == [11]


def test_child_count_reads_parent_pids(tmp_path):
    proc = tmp_path / "proc"
    for pid, ppid in ((20, 1), (21, 20), (22, 20), (23, 21)):
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "stat").write_text(f"{pid} (python3 x) S {ppid} 0 0")
    assert logs.child_count(20, proc) == 2
