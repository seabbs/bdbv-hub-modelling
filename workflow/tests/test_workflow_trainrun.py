"""A run's trainer as one job, in parts (flowlib.trainrun)."""

import json
import subprocess
import sys
from pathlib import Path

from flowlib import markers, trainrun

ROOT = Path(__file__).parents[2]


def test_a_part_trains_the_segments_left_in_order():
    prev = {100: None, 200: 100, 400: 200}
    saved = {100}
    got = trainrun.segments([400, 100, 200], prev, lambda n: n in saved)
    assert got == [(200, 100), (400, 200)]
    assert trainrun.outbreaks(200, 100) == 100
    assert trainrun.outbreaks(100, None) == 100


def test_a_part_starts_a_segment_only_if_it_ends_before_the_limit():
    # The first segment of a part always starts.
    assert trainrun.fits(None, 10_000, 0)
    # 2 s an outbreak, 1.25 times: 400 outbreaks need 1000 s.
    assert trainrun.fits(2.0, 400, 1000)
    assert not trainrun.fits(2.0, 400, 999)
    # The slowest rate the part has seen.
    assert trainrun.slowest(None, 300, 100) == 3
    assert trainrun.slowest(3, 200, 100) == 3
    assert trainrun.slowest(3, 800, 200) == 4


def test_the_run_plans_the_next_part_while_a_segment_is_left(tmp_path):
    train = tmp_path / "train"
    assert trainrun.next_part(train, [True, False]) == 1
    trainrun.record(trainrun.part_file(train, 1), 1, [100], "time")
    assert json.loads(Path(trainrun.part_file(train, 1)).read_text()) == {
        "part": 1,
        "trained": [100],
        "stopped": "time",
    }
    assert trainrun.parts_done(train) == 1
    assert trainrun.next_part(train, [True, False]) == 2
    assert trainrun.next_part(train, [True, True]) is None
    assert trainrun.next_part(train, []) is None


def _checkpoint(train, n, done=None):
    where = train / f"n{n}"
    (where / "finetuned-ckpt").mkdir(parents=True)
    (where / "finetuned-ckpt" / "adapter_model.safetensors").write_text("w")
    (where / "settings.json").write_text(json.dumps({"hash": "abc"}))
    (where / "state").mkdir()
    (where / "state" / "state.json").write_text(
        json.dumps({"done": n if done is None else done})
    )


def test_a_checkpoint_lands_once_saved_whole_with_its_state(tmp_path):
    train = tmp_path / "train"
    assert not trainrun.landed(train, 100)
    _checkpoint(train, 100, done=50)
    assert not trainrun.landed(train, 100)
    (train / "n100" / "state" / "state.json").write_text('{"done": 100}')
    assert trainrun.landed(train, 100)
    # The same check as the marker cleanup's.
    assert markers.checkpoint_problem(train / "n100", "100") is None


def _mark(incomplete, path):
    import base64

    name = base64.urlsafe_b64encode(str(path).encode()).decode()
    incomplete.mkdir(parents=True, exist_ok=True)
    (incomplete / name).write_text("")


def test_a_part_is_queued_while_snakemake_marks_its_output(tmp_path):
    # Any run's part: runs train one after another, so one run's
    # checkpoints wait while another's trainer is queued or running.
    train = tmp_path / "runs" / "a" / "train"
    incomplete = tmp_path / ".snakemake" / "incomplete"
    assert not trainrun.queued(incomplete)
    _mark(incomplete, train / "n100" / "settings.json")
    _mark(incomplete, tmp_path / "trainer" / "part-1.json")
    assert not trainrun.queued(incomplete)
    _mark(incomplete, trainrun.part_file(tmp_path / "runs" / "b" / "train", 2))
    assert trainrun.queued(incomplete)


def test_a_wait_ends_when_the_checkpoint_lands_or_the_trainer_is_gone():
    now = [0.0]

    def sleep(s):
        now[0] += s

    looks = iter([False, False, True])
    assert trainrun.wait(
        lambda: next(looks), lambda: True, poll=60, grace=900,
        clock=lambda: now[0], sleep=sleep,
    )  # fmt: skip
    # Gone for the grace period, never landed: give up.
    now[0] = 0.0
    assert not trainrun.wait(
        lambda: False, lambda: False, poll=60, grace=900,
        clock=lambda: now[0], sleep=sleep,
    )  # fmt: skip
    assert now[0] == 900
    # A trainer between parts, gone for less than the grace: waits on.
    now[0] = 0.0
    alive = iter([False] * 5 + [True] + [False] * 100)
    landed = iter([False] * 10 + [True])
    assert trainrun.wait(
        lambda: next(landed), lambda: next(alive), poll=60, grace=900,
        clock=lambda: now[0], sleep=sleep,
    )  # fmt: skip


def test_the_await_command_waits_for_its_checkpoint(tmp_path):
    train = tmp_path / "train"
    _checkpoint(train, 100)
    got = subprocess.run(
        [sys.executable, "workflow/flowlib/trainrun.py", "await", str(train),
         "100", str(tmp_path / "incomplete")],
        cwd=ROOT, capture_output=True, text=True,
    )  # fmt: skip
    assert got.returncode == 0, got.stderr
    assert "n100 landed" in got.stdout
