"""Backfilling the validation-loss evaluation of checkpoints that lack it.

After the final checkpoint the trainer scores, on its GPU, each saved
checkpoint without validation losses, newest first.
"""

import json

import pytest

from nowcastfoundation import sidecar
from nowcastfoundation.finetune import evaluate as fe
from nowcastfoundation.finetune import stream as fs


def _saved(train, n, **settings):
    (train / f"n{n}").mkdir(parents=True)
    (train / f"n{n}" / "settings.json").write_text(json.dumps(settings))


def test_pending_checkpoints_are_the_unscored_saved_ones_newest_first(tmp_path):
    _saved(tmp_path, 100)
    _saved(tmp_path, 200)
    (tmp_path / "n200" / sidecar.SIDECAR).write_text("{}")
    _saved(tmp_path, 400)
    _saved(tmp_path, 800, held_out_loss=0.3)
    # n1600 is not saved.
    got = fs.pending_checkpoints(tmp_path, [100, 200, 400, 800, 1600])
    assert got == [tmp_path / "n400", tmp_path / "n100"]


def test_the_start_loss_is_step_zero_s_or_an_earlier_checkpoint_s(tmp_path):
    assert sidecar.start_loss(tmp_path) is None
    _saved(tmp_path, 100, held_out_loss_start=0.9)
    assert sidecar.start_loss(tmp_path) == 0.9
    (tmp_path / "evals").mkdir()
    (tmp_path / "evals" / "step-0000000.json").write_text(
        json.dumps({"held_out_loss": 0.8})
    )
    assert sidecar.start_loss(tmp_path) == 0.8


def test_a_checkpoint_s_sidecar_holds_its_losses_and_the_start(
    tmp_path, monkeypatch
):
    _saved(tmp_path, 400)
    monkeypatch.setattr(
        fe, "score", lambda *_a, **_k: ({"held_out_loss": 0.5}, 12.0)
    )
    with pytest.raises(ValueError, match="no base model loss"):
        fe.write_checkpoint_sidecar(tmp_path / "n400", None, [], "cuda")
    _saved(tmp_path, 100, held_out_loss_start=0.9)
    got = fe.write_checkpoint_sidecar(tmp_path / "n400", None, [], "cuda")
    written = json.loads((tmp_path / "n400" / sidecar.SIDECAR).read_text())
    assert got == written
    assert written == {
        "held_out_loss_start": 0.9,
        "held_out_loss": 0.5,
        "device": "cuda",
        "seconds": 12.0,
    }


def test_step_zero_is_scored_only_when_the_run_has_no_start_loss(
    tmp_path, monkeypatch
):
    scored = []

    def result(_base, snap, *_args, **_kwargs):
        scored.append(snap)
        return {"held_out_loss": 0.7, "kinds": ["start"], "seconds": 1.0}

    monkeypatch.setattr(fe, "snapshot_result", result)
    monkeypatch.setattr(fs, "free_memory", lambda: None)

    def start(train):
        fs.backfill_start(train, None, [], "cpu", lambda **_: None)

    # Evaluated in the trainer: no snapshot, nothing to score.
    start(tmp_path)
    assert not scored
    snap = tmp_path / "evals" / "step-0000000"
    snap.mkdir(parents=True)
    _saved(tmp_path, 100, held_out_loss_start=0.9)
    start(tmp_path)
    assert not scored
    # Offloaded and not yet scored by the evaluator: scored here.
    other = tmp_path / "offloaded"
    (other / "evals" / "step-0000000").mkdir(parents=True)
    start(other)
    assert scored == [other / "evals" / "step-0000000"]
    assert sidecar.start_loss(other) == 0.7
