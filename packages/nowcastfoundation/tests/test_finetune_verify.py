"""A checkpoint's hash recomputes from the commit it records."""

import inspect
import json
import os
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


def test_the_code_names_are_the_files_paths():
    from nowcastfoundation.finetune import chronos as ft

    assert set(ft.CODE) == {
        *ft.SIMULATOR,
        "packages/nowcastfoundation/src/nowcastfoundation/finetune/chronos.py",
        "packages/nowcastfoundation/src/nowcastfoundation/finetune/__init__.py",
        # The truth at T the targets take.
        "packages/nowcastutils/src/nowcastutils/truth.py",
    }
    assert all(name == path for name, path in ft.CODE.items())
    root = Path(__file__).parents[3]
    for path in (*ft.CODE.values(), ft.FOUNDATION_PATH, ft.TRAINER):
        assert (root / path).exists(), path


def test_the_trainer_is_hashed_under_its_own_path():
    from nowcastfoundation.finetune import chronos as ft
    from nowcastfoundation.finetune import stream as fs

    assert fs.code_paths(bias=False)[ft.TRAINER] == ft.TRAINER
    assert Path(fs.__file__).resolve() == (ft.ROOT / ft.TRAINER).resolve()


def test_the_simulator_hashes_the_workflow_grid_until_a_run_sets_its_own(
    monkeypatch, tmp_path
):
    import shutil

    from nowcastfoundation.finetune import chronos as ft

    grid = "packages/nowcastfoundation/config/finetune/grid.yaml"
    assert ft.SIMULATOR[0] == ft.workflow_grid_file() == grid
    monkeypatch.setattr(ft, "SIMULATOR", ft.SIMULATOR)
    monkeypatch.setattr(ft, "CODE", ft.CODE)
    # use_grid sets the run's parents globally: put them back after.
    monkeypatch.setattr(ft, "PARENTS", ft.PARENTS)
    ft.use_grid(ft.GRID_FILE)
    assert ft.SIMULATOR[0] == grid
    assert ft.CODE[grid] == grid
    # Another grid file is hashed under its path from the repository.
    other = tmp_path / "other.yaml"
    shutil.copy(ft.GRID_FILE, other)
    ft.use_grid(other)
    name = os.path.relpath(other.resolve(), ft.ROOT.resolve())
    assert ft.SIMULATOR[0] == name
    assert ft.CODE[name] == name
    assert grid not in ft.CODE


def test_the_simulator_hashes_its_grid_and_python():
    """The globs give the simulator's files, each named by its path."""
    from nowcastfoundation.finetune import chronos as ft

    python = {
        f"{folder}/{name}.py"
        for folder, names in (
            (
                "packages/nowcastfoundation/src/nowcastfoundation/simulator",
                ("__init__", "__main__", "batch", "bench", "draws"),
            ),
            (
                "packages/nowcastrenewal/src/nowcastrenewal/latent",
                (
                    "__init__",
                    "imports",
                    "infections",
                    "mixing",
                    "rt",
                    "simulate",
                    "start",
                ),
            ),
            (
                "packages/nowcastrenewal/src/nowcastrenewal/components",
                (
                    "__init__",
                    "draws",
                    "hazards",
                    "mixing",
                    "noise",
                    "pmfs",
                    "reference",
                    "renewal",
                    "smooth",
                    "temporal",
                    "walks",
                ),
            ),
            (
                "packages/nowcastrenewal/src/nowcastrenewal/reporting",
                (
                    "__init__",
                    "ascertainment",
                    "delays",
                    "effects",
                    "expectation",
                    "observation",
                    "revisions",
                    "simulate",
                    "structure",
                    "triangle",
                ),
            ),
            (
                "packages/nowcastrenewal/src/nowcastrenewal/simulation",
                ("__init__", "outbreak"),
            ),
        )
        for name in names
    }
    first = {
        "packages/nowcastfoundation/config/finetune/grid.yaml",
        *python,
    }
    names = set(
        ft.code_files(
            ft.simulator_files(
                "packages/nowcastfoundation/config/finetune/grid.yaml"
            )
        )
    )
    trainer = {
        "packages/nowcastfoundation/src/nowcastfoundation/finetune/chronos.py",
        "packages/nowcastfoundation/src/nowcastfoundation/finetune/__init__.py",
        "packages/nowcastutils/src/nowcastutils/truth.py",
    }
    assert names - trainer == first


def test_simulator_files_hold_every_module_the_simulator_imports():
    """A simulator edit re-keys the sims: each module it loads is hashed."""
    import subprocess
    import sys

    from nowcastfoundation.finetune import chronos as ft

    code = (
        "import sys, nowcastfoundation.simulator.batch, "
        "nowcastrenewal.simulation.outbreak\n"
        "for m in sorted(sys.modules):\n"
        "    f = getattr(sys.modules[m], '__file__', None)\n"
        "    if f: print(f)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    ).stdout.split()
    root = ft.ROOT.resolve()
    # The package's own `__init__` holds only its version.
    ours = {
        Path(f).resolve().relative_to(root).as_posix()
        for f in out
        if Path(f).resolve().is_relative_to(root)
        and "/nowcastrenewal/" in f
        and not f.endswith("src/nowcastrenewal/__init__.py")
    }
    hashed = set(ft.simulator_files(ft.DEFAULT_GRID_FILE))
    assert ours - hashed == set()


def test_code_files_hash_the_same_from_any_directory(tmp_path, monkeypatch):
    from nowcastfoundation.finetune import chronos as ft

    name = next(iter(ft.CODE))
    here = ft.code_sha256(ft.CODE[name])
    monkeypatch.chdir(tmp_path)
    assert ft.code_sha256(ft.CODE[name]) == here
