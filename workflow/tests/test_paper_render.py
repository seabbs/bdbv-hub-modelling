"""`paper_run.py --render`: the one command that runs and renders the paper."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "workflow" / "scripts" / "paper_run.py"
# The workflow helpers it imports, CORES among the machine's settings.
FLOWLIB = ROOT / "workflow" / "flowlib"

# Stand-ins that log each call to $CALLS.
STUB = """#!/bin/sh
echo "$(basename "$0") $*" >> "$CALLS"
exit 0
"""

OUTPUTS = (
    "main.html",
    "main.pdf",
    "si.html",
    "si.pdf",
    "main_files/a.js",
    "si_files/b.js",
    "figures/f.svg",
    "figures/f.pdf",
    "figures/shot.png",
    "build/figures/g.png",
)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A tree with the runner, stand-in tools and rendered outputs."""
    (tmp_path / "workflow" / "scripts").mkdir(parents=True)
    shutil.copy(RUNNER, tmp_path / "workflow" / "scripts" / "paper_run.py")
    shutil.copytree(
        FLOWLIB,
        tmp_path / "workflow" / "flowlib",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in OUTPUTS:
        path = tmp_path / "paper" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("uv", "git", "quarto"):
        (bin_dir / tool).write_text(STUB)
        (bin_dir / tool).chmod(0o755)
    # uv also logs the token its steps get; gh hands out one.
    (bin_dir / "uv").write_text(
        STUB.replace("exit 0", 'echo "token=$GITHUB_TOKEN" >> "$CALLS"\nexit 0')
    )
    (bin_dir / "gh").write_text("#!/bin/sh\necho gh-token\n")
    (bin_dir / "gh").chmod(0o755)
    return tmp_path


def _run(
    repo: Path, *args: str, cores: str | None = None
) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PATH": f"{repo / 'bin'}:{os.environ['PATH']}",
        "CALLS": str(repo / "calls.log"),
        # A machine with the monitor off, whatever this one's config.
        "LOCAL_CONFIG": str(repo / "local.env"),
        "MONITOR_URL": "",
    }
    for name in ("CORES", "GITHUB_TOKEN", "GH_TOKEN"):
        env.pop(name, None)
    if cores is not None:
        env["CORES"] = cores
    return subprocess.run(
        [
            sys.executable,
            str(repo / "workflow" / "scripts" / "paper_run.py"),
            "--render",
            *args,
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
    )


def _calls(repo: Path) -> list[str]:
    return (repo / "calls.log").read_text().splitlines()


def test_development_run_renders_without_the_fit_store(repo: Path) -> None:
    out = _run(repo)
    assert out.returncode == 0, out.stderr
    calls = _calls(repo)
    # The paper reads our forecasts from the hub and the round releases.
    assert not any("fit-store" in c for c in calls)
    snake = next(i for i, c in enumerate(calls) if "snakemake" in c)
    assert calls[snake] == (
        "uv run --group paper --group chronos snakemake -s workflow/Snakefile "
        "render "
        "--config render=development --cores 4 --resources heavy=1 "
        "--rerun-triggers mtime --show-failed-logs"
    )


def test_paper_target_and_cores_are_passed(repo: Path) -> None:
    out = _run(repo, "paper", cores="2")
    assert out.returncode == 0, out.stderr
    (snake,) = [c for c in _calls(repo) if "snakemake" in c]
    assert "--config render=paper --cores 2 " in snake


def test_pages_reads_its_own_config(repo: Path) -> None:
    # Pages leaves out what the workflow's hosts make (paper/workflow/
    # pages.yaml); `task paper` reads the paper config alone.
    out = _run(repo, "development", "--pages")
    assert out.returncode == 0, out.stderr
    calls = _calls(repo)
    (snake,) = [c for c in calls if "snakemake" in c]
    assert (
        "--configfile paper/workflow/pages.yaml output/paper-stored/pages.yaml"
        in snake
    )
    assert "--config render=development " in snake
    # The host's published outputs are fetched first, as inputs.
    (fetch,) = [c for c in calls if "paperpipe.stored fetch" in c]
    assert calls.index(fetch) < calls.index(snake)
    assert "--overlay output/paper-stored/pages.yaml" in fetch


def test_an_unknown_target_fails(repo: Path) -> None:
    out = _run(repo, "final")
    assert out.returncode != 0
    assert "development or paper" in out.stderr


def test_the_rendered_paper_is_copied_into_the_docs(repo: Path) -> None:
    assert _run(repo).returncode == 0
    docs = repo / "docs" / "paper"
    for name in ("main.html", "si.pdf", "main_files/a.js", "si_files/b.js"):
        assert (docs / name).is_file()
    assert (docs / "figures" / "f.svg").is_file()
    assert (docs / "figures" / "f.pdf").is_file()
    assert (docs / "figures" / "shot.png").is_file()
    assert (docs / "build" / "figures" / "g.png").is_file()


def test_pages_and_the_taskfile_run_the_script() -> None:
    pages = yaml.safe_load((ROOT / ".github/workflows/pages.yml").read_text())
    steps = [s for job in pages["jobs"].values() for s in job.get("steps", [])]
    (paper,) = [
        s
        for s in steps
        if s.get("name") == "Run the paper workflow and render the paper"
    ]
    assert "paper_run.py --render development --pages" in paper["run"]
    # The script path is from the repository root.
    assert "working-directory" not in paper
    assert "snakemake" not in paper["run"]
    tasks = yaml.safe_load((ROOT / "Taskfile.yml").read_text())["tasks"]
    # `task paper` runs the same script, niced and reported on this machine
    # (workflow/scripts/paper_run.py).
    cmds = [str(c) for c in tasks["paper"]["cmds"]]
    assert any("workflow/scripts/paper_run.py" in c for c in cmds)
    runner = (ROOT / "workflow" / "scripts" / "paper_run.py").read_text()
    assert '"--render"' in runner


def test_the_steps_get_a_github_token(repo: Path) -> None:
    # CI passes one; locally it is gh's, so the hub data downloads are not
    # rate limited.
    assert _run(repo).returncode == 0
    assert "token=gh-token" in _calls(repo)
