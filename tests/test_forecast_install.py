"""The packages a forecast needs install with pip on Python 3.12."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import yaml

from nowcastutils import codekey

ROOT = Path(__file__).resolve().parents[1]
FORECAST = {"nowcastutils", "nowcastbaselines", "nowcastfoundation"}
"""The workspace packages a published checkpoint's forecast needs."""


def _project(folder: Path) -> dict:
    return tomllib.loads((folder / "pyproject.toml").read_text())["project"]


def _names(deps: list[str]) -> set[str]:
    return {re.split(r"[\[<>=@; ]", d, maxsplit=1)[0] for d in deps}


def test_a_forecast_s_packages_are_its_base_dependencies() -> None:
    workspace = {p.parent.name for p in ROOT.glob("packages/*/pyproject.toml")}
    needed: set[str] = set()
    todo = ["nowcastfoundation"]
    while todo:
        name = todo.pop()
        needed.add(name)
        deps = _names(_project(ROOT / "packages" / name)["dependencies"])
        assert "pyrenew" not in deps
        todo += sorted((deps & workspace) - needed)
    assert needed == FORECAST


def test_a_forecast_imports_only_those_packages() -> None:
    # Imports inside functions included.
    files = codekey.module_files(["nowcastfoundation.checkpoints"])
    found = {Path(f).relative_to(codekey.PACKAGES).parts[0] for f in files}
    assert found == FORECAST


def test_those_packages_take_python_3_12_and_the_workspace_3_13() -> None:
    for path in ROOT.glob("packages/*/pyproject.toml"):
        name = path.parent.name
        if name == "bdbvsubmission":  # its own project, outside the workspace
            continue
        want = ">=3.12" if name in FORECAST else ">=3.13"
        assert _project(path.parent)["requires-python"] == want, name
    assert _project(ROOT)["requires-python"] == ">=3.13"
    assert (ROOT / ".python-version").read_text().strip() == "3.13"
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    assert lock["requires-python"] == ">=3.13"
    # Ruff reads them as 3.12, so syntax newer than that fails the lint.
    ruff = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["ruff"]
    assert ruff["per-file-target-version"] == {
        f"packages/{name}/**": "py312" for name in sorted(FORECAST)
    }


def test_what_simulates_and_trains_is_an_extra_the_workspace_installs() -> None:
    project = _project(ROOT / "packages" / "nowcastfoundation")
    train = project["optional-dependencies"]["train"]
    assert sorted(train) == ["nowcasteval", "nowcastrenewal[model]"]
    users = [ROOT, *(p.parent for p in ROOT.glob("packages/*/pyproject.toml"))]
    for folder in users:
        for dep in _project(folder).get("dependencies", []):
            if dep.startswith("nowcastfoundation"):
                assert dep == "nowcastfoundation[train]", folder


def test_a_change_to_an_extra_s_package_runs_the_jobs_that_import_it() -> None:
    sys.path.insert(0, str(ROOT / ".github" / "scripts"))
    from legs import legs

    seen = legs(["packages/nowcastrenewal/src/nowcastrenewal/pmfs.py"])
    assert "nowcastfoundation" in seen


def test_ci_installs_them_with_pip_on_3_12_and_forecasts() -> None:
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    job = yaml.safe_load(text)["jobs"]["forecast-install"]
    assert job["needs"] == "plan"
    assert "forecast-install" in job["if"]
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert "--python 3.12" in runs
    assert "-m pip install" in runs
    assert "forecast_install.py" in runs
    for name in FORECAST:
        assert f"./packages/{name}" in runs
    for name in ("nowcastrenewal", "nowcasteval"):
        assert name not in runs
