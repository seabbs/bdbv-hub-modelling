"""The public entry point from a pip install, with the published adapter.

The packages are installed as pip installs them, in a folder with no
checkout around it, and a separate Python reads them from there.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("chronos.chronos3")

ROOT = Path(__file__).parents[3]

PACKAGES = (
    "nowcastutils",
    "nowcasteval",
    "nowcastbaselines",
    "nowcastrenewal",
    "nowcastfoundation",
)
"""The package and those it needs of the workspace."""

SCRIPT = """
import json
import runpy

import nowcastfoundation
from nowcastfoundation.backends import chronos3

ns = runpy.run_path({example!r}, run_name="example")
out = ns["forecast"]
print(
    json.dumps(
        {{
            "file": nowcastfoundation.__file__,
            "checkpoint": out.attrs["checkpoint"],
            "values": out["value"].tolist(),
            "steps": sorted(set(out["step"].tolist())),
        }}
    )
)
"""


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The packages' wheels, installed in a folder of their own."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is not on the path")
    out = tmp_path_factory.mktemp("installed") / "site"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(out),
            "--no-deps",
            *(str(ROOT / "packages" / name) for name in PACKAGES),
        ],
        check=True,
        capture_output=True,
        cwd=out.parent,
    )
    return out


@pytest.mark.slow
@pytest.mark.network
def test_the_docs_example_runs_from_an_install(site: Path) -> None:
    """The tiny adapter on the Hub nowcasts the example's triangle."""
    env = {k: v for k, v in os.environ.items() if k != "DEVICE"}
    example = ROOT / "docs" / "examples" / "chronos_ft.py"
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(example=str(example))],
        env={**env, "PYTHONPATH": str(site)},
        cwd=site.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.splitlines()[-1])
    assert Path(got["file"]).is_relative_to(site)
    assert got["checkpoint"] == "slots-e6100d40e726"
    # Three rows still being reported and two ahead, at three levels.
    assert got["steps"] == [-2, -1, 0, 1, 2]
    assert len(got["values"]) == 5 * 3
    assert all(0 <= v < 1000 for v in got["values"])
