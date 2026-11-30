"""The reported checkpoint: the lowest held-out loss of a run's checkpoints."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nowcastfoundation import selection
from nowcastfoundation.sidecar import SIDECAR


def _checkpoint(train: Path, n: int, loss: float | None, **extra) -> Path:
    where = train / f"n{n}"
    where.mkdir(parents=True)
    settings = {"hash": f"h{n}", "steps": 10 * n, "n_outbreaks": n, **extra}
    if loss is not None:
        settings["held_out_loss"] = loss
    (where / "settings.json").write_text(json.dumps(settings))
    return where


def test_the_lowest_held_out_loss_is_reported(tmp_path):
    for n, loss in [(100, 0.5), (200, 0.3), (400, 0.4)]:
        _checkpoint(tmp_path, n, loss)
    record = selection.select(tmp_path, [100, 200, 400])
    assert record is not None
    assert record["n"] == 200
    assert record["checkpoint"] == "n200"
    assert record["hash"] == "h200"
    assert record["steps"] == 2000
    assert record["held_out_loss"] == 0.3
    assert record["losses"] == {"100": 0.5, "200": 0.3, "400": 0.4}
    assert record["rule"] == selection.RULE


def test_a_tie_keeps_the_earlier_checkpoint(tmp_path):
    # As Chronos-2's trainer keeps the best: a later one must be lower.
    for n in (100, 200):
        _checkpoint(tmp_path, n, 0.3)
    assert selection.select(tmp_path, [100, 200])["n"] == 100


def test_an_offloaded_checkpoint_s_loss_is_its_sidecar_s(tmp_path):
    _checkpoint(tmp_path, 100, 0.5)
    where = _checkpoint(tmp_path, 200, None)
    (where / SIDECAR).write_text(json.dumps({"held_out_loss": 0.2}))
    assert selection.select(tmp_path, [100, 200])["n"] == 200


def test_nothing_is_chosen_before_every_checkpoint_has_a_loss(tmp_path):
    _checkpoint(tmp_path, 100, 0.5)
    _checkpoint(tmp_path, 200, None)
    assert selection.select(tmp_path, [100, 200, 400]) is None
    assert selection.select(tmp_path, [100, 200]) is None


def test_real_or_german_scores_never_choose(tmp_path):
    # Only the held-out loss counts: a German score in the settings that
    # would favour the other checkpoint is ignored.
    _checkpoint(tmp_path, 100, 0.5, germany_rel_wis=0.1)
    _checkpoint(tmp_path, 200, 0.4, germany_rel_wis=0.9)
    assert selection.select(tmp_path, [100, 200])["n"] == 200


def test_the_record_names_the_folder_the_release_takes(tmp_path):
    for n, loss in [(100, 0.5), (200, 0.3)]:
        _checkpoint(tmp_path, n, loss)
    record = selection.write_selection(tmp_path, [100, 200])
    saved = json.loads((tmp_path / selection.SELECTION_FILE).read_text())
    assert saved == record
    assert selection.read_selection(tmp_path) == record
    assert selection.selected_dir(tmp_path) == tmp_path / "n200"


def test_a_selection_needs_every_loss(tmp_path):
    _checkpoint(tmp_path, 100, None)
    with pytest.raises(ValueError, match="held-out loss"):
        selection.write_selection(tmp_path, [100])
    assert not (tmp_path / selection.SELECTION_FILE).exists()


def test_no_record_no_folder(tmp_path):
    assert selection.read_selection(tmp_path) is None
    with pytest.raises(FileNotFoundError, match="select"):
        selection.selected_dir(tmp_path)


def test_the_command_line_writes_and_names_the_selection(tmp_path):
    for n, loss in [(100, 0.5), (200, 0.3)]:
        _checkpoint(tmp_path, n, loss)
    out = tmp_path / "chosen.json"
    run = [sys.executable, "-m", "nowcastfoundation.selection"]
    subprocess.run(
        [*run, str(tmp_path), "100", "200", "--out", str(out)], check=True
    )
    assert json.loads(out.read_text())["n"] == 200
    (tmp_path / selection.SELECTION_FILE).write_text(out.read_text())
    got = subprocess.run(
        [*run, str(tmp_path), "--dir"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert got.stdout.strip() == str(tmp_path / "n200")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_loss_counts_as_missing(tmp_path, bad):
    # A NaN loss would otherwise be chosen and -inf would always win.
    assert selection.choose({250: bad, 500: 0.4, 1000: 0.3}) is None
    _checkpoint(tmp_path, 250, bad)
    _checkpoint(tmp_path, 500, 0.4)
    assert selection.held_out_losses(tmp_path, [250, 500])[250] is None
    assert selection.select(tmp_path, [250, 500]) is None
    with pytest.raises(ValueError, match="n250"):
        selection.write_selection(tmp_path, [250, 500])
    assert not (tmp_path / selection.SELECTION_FILE).exists()


def test_the_selection_record_is_strict_json(tmp_path):
    for n, loss in [(100, 0.5), (200, 0.3)]:
        _checkpoint(tmp_path, n, loss)
    selection.write_selection(tmp_path, [100, 200])
    text = (tmp_path / selection.SELECTION_FILE).read_text()

    def refuse(name):
        raise ValueError(name)

    assert json.loads(text, parse_constant=refuse)["n"] == 200
