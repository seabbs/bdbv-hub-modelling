"""The code a run's jobs run: checked where git is, passed to each job.

The Snakemake run that plans the jobs (the login node on a cluster)
reads the checkout's commit with git once per invocation, and whether
the simulator and its grid are as committed. Each job gets the result
in its environment (`NAMES`), so a node without git runs none:

- `BDBV_CODE_COMMIT`: HEAD, which the trainer records as its commit
  (nowcastfoundation.finetune.stream.code_commit).
- `BDBV_CODE_CHECKOUT`: the checkout checked. A job on another
  checkout (a COMPUTE=ssh worker) checks its own.
- `BDBV_CODE_CLEAN`: 1 when no tracked file differs from HEAD.
- `BDBV_SIM_CODE`: the identifier of the simulator and its grid as on
  disk (`code_id`), when both are as committed; empty otherwise.

A simulation batch runs only the committed simulator: it refuses to run
when the simulator differed from HEAD at the check, or when its files
differ now from those the check saw (`check_simulator`).

    python3 workflow/flowlib/codestate.py simulator GRID   # a batch's check
    eval "$(python3 workflow/flowlib/codestate.py env)"    # a standalone job

A standalone Slurm job (workflow/scripts/bench_trainer.sh) takes the
state the same way (`job_env`): that passed for its checkout, as `sbatch`
passes on the submitting shell's environment, else read with git, else
it stops before running anything.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import simulator

COMMIT = "BDBV_CODE_COMMIT"
CHECKOUT = "BDBV_CODE_CHECKOUT"
CLEAN = "BDBV_CODE_CLEAN"
SIM = "BDBV_SIM_CODE"
NAMES = (COMMIT, CHECKOUT, CLEAN, SIM)
"""The environment variables a job gets the check in."""

ENGINE = simulator.ENGINE
"""The simulator's code, which a batch must run as committed."""

ROOT = Path(__file__).parents[2]

Run = Callable[..., subprocess.CompletedProcess]


@dataclass(frozen=True)
class CodeState:
    """The checkout's commit, and whether its code is as committed."""

    commit: str
    checkout: str
    clean: bool
    sim: str
    """The simulator and grid's `code_id`; empty unless committed."""

    def env(self) -> dict[str, str]:
        """Return the state as a job's environment (`NAMES`)."""
        return {
            COMMIT: self.commit,
            CHECKOUT: self.checkout,
            CLEAN: "1" if self.clean else "0",
            SIM: self.sim,
        }


def code_id(root: Path | str, paths: Iterable[str]) -> str:
    """Return the identifier of `paths` under `root` as they are on disk.

    The SHA-256 of each file's path and bytes, in order: a folder's
    Python files in path order, a file itself.
    """
    root = Path(root)
    h = hashlib.sha256()
    for rel in paths:
        where = root / rel
        files = sorted(where.rglob("*.py")) if where.is_dir() else [where]
        for path in files:
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def of(
    checkout: Path | str,
    grid: str,
    engine: Iterable[str] = ENGINE,
    run: Run = subprocess.run,
) -> CodeState | None:
    """Return the checkout's code state, read with git; None without git.

    None too where `checkout` is not a git checkout.
    """
    root = Path(checkout).resolve()
    paths = [*engine, grid]

    def git(*args: str) -> subprocess.CompletedProcess:
        return run(
            ["git", "-C", str(root), *args], capture_output=True, text=True
        )

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode:
            return None
        sim_dirty = git("diff", "--quiet", "HEAD", "--", *paths).returncode
        dirty = git("diff", "--quiet", "HEAD").returncode
    except OSError:
        return None
    return CodeState(
        commit=head.stdout.strip(),
        checkout=str(root),
        clean=not dirty,
        sim="" if sim_dirty else code_id(root, paths),
    )


def from_env(
    environ: Mapping[str, str], checkout: Path | str
) -> CodeState | None:
    """Return the state passed in `environ` for `checkout`, if any."""
    if not environ.get(COMMIT):
        return None
    if environ.get(CHECKOUT) != str(Path(checkout).resolve()):
        return None
    return CodeState(
        commit=environ[COMMIT],
        checkout=environ[CHECKOUT],
        clean=environ.get(CLEAN) == "1",
        sim=environ.get(SIM, ""),
    )


def resolve(
    main: bool,
    checkout: Path | str,
    grid: str,
    environ: Mapping[str, str] | None = None,
    engine: Iterable[str] = ENGINE,
    run: Run = subprocess.run,
) -> CodeState | None:
    """Return the code state a Snakemake process plans or runs jobs with.

    The run that plans the jobs (`main`) checks with git every time, so
    a state left in the environment never stands in for the check. A
    job takes the state the planning run passed for its checkout, and
    checks with git only where none was passed (a worker's own
    checkout). A planning run on a node without git (the controller as a
    Slurm job, `task workflow:submit`) takes the state the submit command
    read with git just before, as a job does.
    """
    env = os.environ if environ is None else environ
    passed = from_env(env, checkout)
    if not main and passed is not None:
        return passed
    found = of(checkout, grid, engine=engine, run=run)
    return found if found is not None else passed


def check_simulator(
    checkout: Path | str,
    grid: str,
    environ: Mapping[str, str],
    engine: Iterable[str] = ENGINE,
) -> str | None:
    """Return why a batch must not run, or None when it may.

    With no git: the state the planning run passed (`resolve`) must say
    the simulator and grid were committed, and their files must be the
    ones it saw.
    """
    state = from_env(environ, checkout)
    if state is None:
        return (
            "no code state for this checkout: start the workflow where git "
            "runs (task workflow:<target>), which checks the code once and "
            f"passes {COMMIT} and {SIM} to each job"
        )
    if not state.sim:
        return "the simulator or its grid differs from HEAD"
    if code_id(checkout, [*engine, grid]) != state.sim:
        return (
            "the simulator or its grid changed since the workflow checked "
            f"it at {state.commit[:12]}"
        )
    return None


def job_env(
    checkout: Path | str,
    grid: str,
    environ: Mapping[str, str],
    engine: Iterable[str] = ENGINE,
    run: Run = subprocess.run,
) -> dict[str, str]:
    """Return a standalone job's code state as its environment (`NAMES`).

    That passed in `environ` for `checkout`, else read with git.

    Raises
    ------
    SystemExit
        Where neither: a node without git, run without the state.
    """
    passed = from_env(environ, checkout)
    if passed is not None:
        return passed.env()
    found = of(checkout, grid, engine=engine, run=run)
    if found is None:
        raise SystemExit(
            f"git does not run here and no {COMMIT} for {checkout} was "
            "passed: submit the job from a checkout where git runs (sbatch "
            "passes the state on), or run "
            f'eval "$(python3 workflow/flowlib/codestate.py env)" there first'
        )
    return found.env()


def main(
    argv: list[str] | None = None,
    environ: Mapping[str, str] | None = None,
    checkout: Path | str = ROOT,
) -> int:
    """Run a batch's check, `simulator GRID`, or print a job's state.

    `simulator GRID` exits 1 naming the problem; `env` prints the job's
    state (`job_env`) as shell `export` lines.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    if args == ["env"]:
        from flowlib import doctor

        state = job_env(checkout, doctor.grid_file(), env)
        for name in NAMES:
            print(f"export {name}={shlex.quote(state[name])}")
        return 0
    if len(args) != 2 or args[0] != "simulator":
        print("usage: codestate.py simulator GRID | env", file=sys.stderr)
        return 2
    problem = check_simulator(ROOT, args[1], env)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
