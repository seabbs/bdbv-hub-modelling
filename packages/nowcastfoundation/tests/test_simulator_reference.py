"""The simulator gives the same simulations as a reference commit.

A refactor of the simulator (`nowcastrenewal`'s latent, reporting and
simulation code, `nowcastfoundation.simulator` and the grid file) must
leave every simulation of a seed unchanged, or the recorded rounds no
longer match the code. This test simulates the seeds of
`sim_reference.SEEDS`, which together draw every level of every grid
factor, with the working tree and with a reference commit, on this
machine and in this environment, and checks the counts, the latent
paths and the settings are the same, text for text.

The reference is `SIM_REFERENCE` (any git ref) if set, else the
merge-base of `HEAD` and `main`: the code a branch started from. Its
packages are taken with `git archive` and put first on `PYTHONPATH`, so
it runs with the same dependencies as the working tree. Its output is
cached by commit in the pytest cache, so a rerun simulates the working
tree only.

The test is skipped when the simulator's files are the same in the
working tree and the reference, and when the two simulators' versions
(`simulation.outbreak.SIMULATOR_VERSION`, 1 before it existed) differ:
a new version changes the simulations on purpose. It is marked slow:
run it with
`task nowcastfoundation:sim-reference`.

JAX results are not the same across platforms, so the comparison is
only ever between two runs on one machine.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from sim_reference import SEEDS, VOLATILE, WEEKS

pytestmark = pytest.mark.slow

ROOT = Path(__file__).parents[3]
RUNNER = Path(__file__).with_name("sim_reference.py")
GRID = Path("packages/nowcastfoundation/config/finetune/grid.yaml")

SIMULATOR_PATHS = (
    "packages/nowcastrenewal/src",
    "packages/nowcastfoundation/src/nowcastfoundation/simulator",
    "packages/nowcastfoundation/config/finetune",
)
"""What the simulations depend on in the repository."""


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _reference_sha() -> str | None:
    """The reference commit, or None if it cannot be found."""
    ref = os.environ.get("SIM_REFERENCE")
    try:
        if ref:
            return _git("rev-parse", "--verify", f"{ref}^{{commit}}")
        for main in ("main", "origin/main"):
            try:
                return _git("merge-base", "HEAD", main)
            except subprocess.CalledProcessError:
                continue
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return None


def _version(source: str) -> int:
    """Return the `SIMULATOR_VERSION` an outbreak module sets, else 1."""
    found = re.search(r"^SIMULATOR_VERSION = (\d+)", source, re.MULTILINE)
    return int(found.group(1)) if found else 1


def _versions(sha: str) -> tuple[int, int]:
    """Return the reference's and the working tree's simulator versions."""
    path = "packages/nowcastrenewal/src/nowcastrenewal/simulation/outbreak.py"
    try:
        old = _git("show", f"{sha}:{path}")
    except subprocess.CalledProcessError:
        old = ""
    return _version(old), _version((ROOT / path).read_text())


def _changed(sha: str) -> bool:
    """Whether the working tree's simulator files differ from `sha`'s."""
    tracked = subprocess.run(
        ["git", "diff", "--quiet", sha, "--", *SIMULATOR_PATHS], cwd=ROOT
    )
    untracked = _git(
        "ls-files", "--others", "--exclude-standard", "--", *SIMULATOR_PATHS
    )
    return tracked.returncode != 0 or any(
        p.endswith((".py", ".yaml")) for p in untracked.splitlines()
    )


def _extract(sha: str, dest: Path) -> None:
    """Write `sha`'s packages folder into `dest`."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", sha, "packages"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def _simulate(out: Path, packages: Path | None) -> None:
    """Run the seeds with the working tree, or with `packages` first."""
    env = dict(os.environ)
    root = ROOT if packages is None else packages.parent
    if packages is not None:
        src = [str(p) for p in sorted(packages.glob("*/src"))]
        env["PYTHONPATH"] = os.pathsep.join(
            src + [p for p in [env.get("PYTHONPATH")] if p]
        )
    out.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            str(root / GRID),
            str(out),
            str(WEEKS),
            *map(str, SEEDS),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        side = "working tree" if packages is None else "reference"
        raise AssertionError(
            f"the simulator failed ({side}):\n{result.stderr[-4000:]}"
        )


def _check_imports_from(packages: Path) -> None:
    """Fail unless the reference run imports the reference's code."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        str(p) for p in sorted(packages.glob("*/src"))
    )
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            "import nowcastrenewal, nowcastfoundation.simulator as s;"
            "print(nowcastrenewal.__file__); print(s.__file__)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert all(Path(f).is_relative_to(packages) for f in found), found


@pytest.fixture(scope="module")
def outputs(pytestconfig: pytest.Config, tmp_path_factory) -> tuple[Path, Path]:
    """The reference's and the working tree's batches."""
    sha = _reference_sha()
    if sha is None:
        pytest.skip("no reference commit (set SIM_REFERENCE or fetch main)")
    if not _changed(sha):
        pytest.skip(f"the simulator is unchanged since {sha[:12]}")
    old, new = _versions(sha)
    if old != new:
        pytest.skip(
            f"simulator version {new} here, {old} at {sha[:12]}: "
            "the simulations differ on purpose"
        )
    key = hashlib.sha256(
        f"{sha} {WEEKS} {SEEDS} {sys.version}".encode()
    ).hexdigest()[:16]
    cache = pytestconfig.cache.mkdir("simulator-reference") / key
    if not (cache / "done").exists():
        shutil.rmtree(cache, ignore_errors=True)
        tree = tmp_path_factory.mktemp("reference")
        _extract(sha, tree)
        _check_imports_from(tree / "packages")
        _simulate(cache, tree / "packages")
    current = tmp_path_factory.mktemp("current")
    _simulate(current, None)
    return cache, current


def _text(path: Path) -> str:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return f.read()


def _first_difference(ref: pd.DataFrame, new: pd.DataFrame) -> str:
    """Describe where two tables first differ."""
    if list(ref.columns) != list(new.columns):
        only_ref = sorted(set(ref) - set(new))
        only_new = sorted(set(new) - set(ref))
        if not only_ref and not only_new:
            return "the columns are in a different order"
        return (
            f"columns differ: only in the reference {only_ref}, "
            f"only in the working tree {only_new}"
        )
    if len(ref) != len(new):
        return f"rows: {len(ref)} in the reference, {len(new)} here"
    diff = ref.ne(new)
    cols = [c for c in ref.columns if diff[c].any()]
    row = int(diff.any(axis=1).to_numpy().argmax())
    shown = {c: (ref[c].iloc[row], new[c].iloc[row]) for c in cols[:6]}
    return f"columns {cols} differ; first at row {row}: {shown}"


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _settings(path: Path) -> pd.DataFrame:
    rows = _read(path)
    drop = [c for c in rows if c in VOLATILE or c.endswith("_version")]
    return rows.drop(columns=drop)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("name", ["counts", "latent"])
def test_a_seed_gives_the_reference_rows(outputs, seed: int, name: str) -> None:
    ref_dir, new_dir = outputs
    file = f"{name}-{seed}.csv.gz"
    ref, new = ref_dir / file, new_dir / file
    if _text(ref) != _text(new):
        pytest.fail(f"{file}: {_first_difference(_read(ref), _read(new))}")


@pytest.mark.parametrize("seed", SEEDS)
def test_a_seed_gives_the_reference_settings(outputs, seed: int) -> None:
    ref_dir, new_dir = outputs
    file = f"settings-{seed}.csv"
    ref, new = _settings(ref_dir / file), _settings(new_dir / file)
    if not ref.equals(new):
        pytest.fail(f"{file}: {_first_difference(ref, new)}")


@pytest.mark.parametrize("seed", SEEDS)
def test_a_seed_gives_the_reference_failed_tries(outputs, seed: int) -> None:
    ref_dir, new_dir = outputs
    file = f"failures-{seed}.csv"
    ref, new = ref_dir / file, new_dir / file
    assert ref.exists() == new.exists(), f"{file} is written on one side only"
    if ref.exists() and not _read(ref).equals(_read(new)):
        pytest.fail(f"{file}: {_first_difference(_read(ref), _read(new))}")
