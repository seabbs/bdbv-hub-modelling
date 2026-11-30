"""Previewing the paper from the Site build's inputs (fetch_build.py)."""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

PAPER = Path(__file__).parents[1]
ROOT = PAPER.parent
FETCH = PAPER / "scripts" / "fetch_build.py"


def _bundle(path: Path, files: dict[str, str]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_fetch_unpacks_the_bundle_into_build(tmp_path: Path) -> None:
    bundle = _bundle(
        tmp_path / "paper-build.tar.gz",
        {
            "build/results.yml": "a: 1\n",
            "build/figures/main/x.png": "png",
        },
    )
    paper = tmp_path / "paper"
    (paper / "build").mkdir(parents=True)
    (paper / "build" / "stale.txt").write_text("old")
    out = subprocess.run(
        [
            sys.executable,
            str(FETCH),
            "--url",
            bundle.as_uri(),
            "--paper",
            str(paper),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert (paper / "build" / "results.yml").read_text() == "a: 1\n"
    assert (paper / "build" / "figures" / "main" / "x.png").is_file()
    # The bundle replaces the folder whole.
    assert not (paper / "build" / "stale.txt").exists()


def test_fetch_refuses_paths_outside_build(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bad.tar.gz", {"../escape.txt": "x"})
    paper = tmp_path / "paper"
    paper.mkdir()
    out = subprocess.run(
        [
            sys.executable,
            str(FETCH),
            "--url",
            bundle.as_uri(),
            "--paper",
            str(paper),
        ],
        capture_output=True,
        text=True,
    )
    assert out.returncode != 0
    assert not (tmp_path / "escape.txt").exists()


def test_the_preview_task_fetches_then_previews() -> None:
    tasks = yaml.safe_load((PAPER / "Taskfile.yml").read_text())["tasks"]
    cmds = [str(c) for c in tasks["preview"]["cmds"]]
    assert "scripts/fetch_build.py" in cmds[0]
    assert cmds[-1].startswith("quarto preview main.qmd")


def test_pages_publishes_the_build_it_rendered() -> None:
    pages = yaml.safe_load((ROOT / ".github/workflows/pages.yml").read_text())
    job = pages["jobs"]["paper-build"]
    assert job["needs"] == "build"
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert "gh release upload paper-build" in run
    assert "--clobber" in run


def _fetch(
    bundle: Path, paper: Path, **env: str
) -> subprocess.CompletedProcess:
    import os

    return subprocess.run(
        [sys.executable, str(FETCH), "--url", bundle.as_uri(),
         "--paper", str(paper)],
        capture_output=True, text=True, env={**os.environ, **env},
    )  # fmt: skip


def test_a_local_build_is_kept_unless_the_release_is_asked_for(
    tmp_path: Path,
) -> None:
    # A local paper run's build is the local output: preview reads it, and
    # takes the Site build only with BDBV_OUTPUT_SOURCE=release.
    bundle = _bundle(
        tmp_path / "paper-build.tar.gz", {"build/results.yml": "site: 1\n"}
    )
    paper = tmp_path / "paper"
    (paper / "build").mkdir(parents=True)
    (paper / "build" / "results.yml").write_text("mine: 1\n")
    out = _fetch(bundle, paper)
    assert out.returncode == 0, out.stderr
    assert (paper / "build" / "results.yml").read_text() == "mine: 1\n"
    out = _fetch(bundle, paper, BDBV_OUTPUT_SOURCE="release")
    assert out.returncode == 0, out.stderr
    assert (paper / "build" / "results.yml").read_text() == "site: 1\n"


def test_local_only_never_downloads_the_build(tmp_path: Path) -> None:
    paper = tmp_path / "paper"
    paper.mkdir()
    out = _fetch(tmp_path / "missing.tar.gz", paper, BDBV_OUTPUT_SOURCE="local")
    assert out.returncode != 0
    assert "local" in out.stderr


def test_fetch_build_reads_the_endpoints_source_setting() -> None:
    # It runs without the project's packages (`uv run --no-project`), so
    # it keeps its own copy of the setting's name and default.
    import runpy

    from nowcastutils import endpoints

    script = runpy.run_path(str(FETCH))
    assert script["SOURCE_ENV"] == endpoints.SOURCE_ENV
    assert script["DEFAULT_SOURCE"] == endpoints.DEFAULT_SOURCE
