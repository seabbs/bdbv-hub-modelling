"""A checkpoint's hash recomputes from the commit it records."""

import inspect
import json
from pathlib import Path

import pytest

from nowcastfoundation import forecaster as foundation
from nowcastfoundation.finetune.verify import (
    function_source,
    problems,
)

FOUNDATION = Path(foundation.__file__)


def test_function_source_is_what_inspect_hashes():
    text = FOUNDATION.read_text()
    for f in (foundation.hub_triangle, foundation.layout_block):
        assert function_source(text, f.__name__) == inspect.getsource(f)


@pytest.fixture
def checkpoint(tmp_path):
    import hashlib

    files = {"scripts/a.py": b"a = 1\n", "src/b.py": b"b = 2\n"}
    code = {p: hashlib.sha256(v).hexdigest() for p, v in files.items()}
    settings = {"code_sha256": code, "n_outbreaks": 10}
    text = json.dumps(settings, sort_keys=True).encode()
    settings["hash"] = hashlib.sha256(text).hexdigest()[:12]
    settings["code_commit"] = "abc"
    settings["held_out_loss"] = 0.1
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    return tmp_path, files


def test_a_checkpoint_that_matches_its_commit_has_no_problems(checkpoint):
    where, files = checkpoint
    assert problems(where, lambda _, path: files[path]) == []


def test_changed_code_at_the_commit_is_a_problem(checkpoint):
    where, files = checkpoint
    files = {**files, "src/b.py": b"b = 3\n"}
    found = problems(where, lambda _, path: files[path])
    assert any("src/b.py" in p for p in found)


def test_a_changed_setting_breaks_the_hash(checkpoint):
    where, files = checkpoint
    settings = json.loads((where / "settings.json").read_text())
    settings["n_outbreaks"] = 11
    (where / "settings.json").write_text(json.dumps(settings))
    found = problems(where, lambda _, path: files[path])
    assert any("hash" in p for p in found)


def test_real_validation_results_are_outside_the_hash(checkpoint):
    where, files = checkpoint
    settings = json.loads((where / "settings.json").read_text())
    settings["real_validation_loss"] = 0.2
    settings["real_validation_sha256"] = "abc"
    (where / "settings.json").write_text(json.dumps(settings))
    assert problems(where, lambda _, path: files[path]) == []


def test_loss_parts_are_outside_the_hash(checkpoint):
    where, files = checkpoint
    settings = json.loads((where / "settings.json").read_text())
    for name in ("held_out_loss", "real_validation_loss"):
        settings[f"{name}_nowcast"] = 0.04
        settings[f"{name}_forecast"] = 0.06
    (where / "settings.json").write_text(json.dumps(settings))
    assert problems(where, lambda _, path: files[path]) == []


def test_code_paths_point_names_at_moved_files(checkpoint):
    where, files = checkpoint
    settings = json.loads((where / "settings.json").read_text())
    moved = {"scripts/a.py": "workflow/a.py", "src/b.py": "packages/x/b.py"}
    settings["code_paths"] = moved
    (where / "settings.json").write_text(json.dumps(settings))
    at = {moved[p]: v for p, v in files.items()}
    assert problems(where, lambda _, path: at[path]) == []


def test_foundation_functions_are_read_from_code_paths(tmp_path):
    import hashlib

    src = "def hub_triangle():\n    return 1\n"
    code = {"foundation.hub_triangle": hashlib.sha256(src.encode()).hexdigest()}
    settings = {"code_sha256": code}
    text = json.dumps(settings, sort_keys=True).encode()
    settings["hash"] = hashlib.sha256(text).hexdigest()[:12]
    settings["code_paths"] = {"foundation": "packages/f/foundation.py"}
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    files = {"packages/f/foundation.py": src.encode()}
    assert problems(tmp_path, lambda _, path: files[path]) == []


def test_a_checkpoint_s_code_is_the_trainer_s_stage_value():
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs
    from nowcastutils import stages

    variant = fs.code_variant(True, ft.GRID_FILE)
    assert variant.startswith("bias-grid-")
    assert fs.code_variant(False, ft.GRID_FILE).startswith("plain-grid-")
    assert fs.code_value(True, ft.GRID_FILE) == stages.stage_value(
        "trainer", ft.ROOT, variant
    )


def test_another_grid_moves_the_code_key(tmp_path):
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs

    other = tmp_path / "grid.yaml"
    other.write_text(ft.GRID_FILE.read_text() + "\n# another\n")
    assert fs.code_value(True, other) != fs.code_value(True, ft.GRID_FILE)


@pytest.fixture
def keyed(tmp_path):
    """A checkpoint keyed by its trainer's stage, as the trainer saves it."""
    import contextlib

    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs
    from nowcastfoundation.finetune.verify import settings_hash

    variant = fs.code_variant(False, ft.GRID_FILE)
    settings = {"code_sha256": fs.code_value(False, ft.GRID_FILE), "n": 1}
    settings["hash"] = settings_hash(settings)
    settings |= {"code_commit": "abc", "code_variant": variant}
    (tmp_path / "settings.json").write_text(json.dumps(settings))

    @contextlib.contextmanager
    def here(_commit):
        yield ft.ROOT

    return tmp_path, here


def test_a_checkpoint_keyed_by_its_stage_recomputes_from_its_commit(keyed):
    where, here = keyed
    assert problems(where, tree=here) == []


def test_a_stage_key_from_other_code_is_a_problem(keyed):
    where, here = keyed
    settings = json.loads((where / "settings.json").read_text())
    settings["code_sha256"] = "000000000000"
    from nowcastfoundation.finetune.verify import settings_hash

    settings["hash"] = settings_hash(settings)
    (where / "settings.json").write_text(json.dumps(settings))
    assert any("not the code hashed" in p for p in problems(where, tree=here))


def _no_git(_commit):
    raise FileNotFoundError("[Errno 2] No such file or directory: 'git'")


def _passed(monkeypatch, commit, clean="1"):
    # The code state the submit read with git and passed to each job
    # (workflow/flowlib/codestate.py), as on a compute node with no git.
    from nowcastfoundation.finetune import chronos as ft

    monkeypatch.setenv("BDBV_CODE_COMMIT", commit)
    monkeypatch.setenv("BDBV_CODE_CHECKOUT", str(ft.ROOT.resolve()))
    monkeypatch.setenv("BDBV_CODE_CLEAN", clean)


def test_a_checkpoint_of_the_passed_clean_commit_verifies_without_git(
    keyed, monkeypatch
):
    # Unicorn's compute nodes have no git, and the controller verifies
    # there: a checkpoint trained at the commit the checkout is, with no
    # tracked file changed, is verified against the checkout's code.
    from nowcastfoundation.finetune import verify

    where, _ = keyed
    _passed(monkeypatch, "abc")
    monkeypatch.setattr(verify, "git_tree", _no_git)
    assert verify.problems(where) == []


def test_a_changed_checkout_is_not_taken_for_its_commit(keyed, monkeypatch):
    from nowcastfoundation.finetune import verify

    where, _ = keyed
    _passed(monkeypatch, "abc", clean="0")
    monkeypatch.setattr(verify, "git_tree", _no_git)
    assert any("no git" in p for p in verify.problems(where))


def test_a_checkpoint_of_another_commit_says_to_verify_where_git_is(
    keyed, monkeypatch
):
    from nowcastfoundation.finetune import verify

    where, _ = keyed
    _passed(monkeypatch, "def")
    monkeypatch.setattr(verify, "git_tree", _no_git)
    found = verify.problems(where)
    assert any("no git" in p and "abc" in p for p in found)
