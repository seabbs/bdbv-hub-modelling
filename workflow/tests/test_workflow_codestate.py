"""The code check runs where git is; jobs read its result and need no git."""

import subprocess
from pathlib import Path

import pytest
from flowlib import codestate, simulator

ROOT = Path(__file__).parents[2]
STREAM = (
    ROOT / "packages/nowcastfoundation/src/nowcastfoundation/finetune/stream.py"
)


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A checkout with a simulator package and a grid, committed."""
    (tmp_path / "sim").mkdir()
    (tmp_path / "sim" / "model.py").write_text("x = 1\n")
    (tmp_path / "grid.yaml").write_text("draws: 1\n")
    (tmp_path / "other.py").write_text("y = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(
        tmp_path,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@t",
        "commit",
        "-q",
        "-m",
        "c",
    )
    return tmp_path


def _no_git(*args, **kwargs):  # noqa: ARG001
    raise AssertionError(f"git was run: {args}")


def test_the_state_names_the_commit_and_the_committed_simulator(repo):
    state = codestate.of(repo, "grid.yaml", engine=("sim",))
    assert state is not None
    assert state.commit == _git(repo, "rev-parse", "HEAD")
    assert state.clean
    assert state.sim == codestate.code_id(repo, ("sim", "grid.yaml"))
    env = state.env()
    assert set(env) == set(codestate.NAMES)
    assert env[codestate.CHECKOUT] == str(repo.resolve())


def test_an_edited_simulator_or_grid_is_not_committed(repo):
    (repo / "sim" / "model.py").write_text("x = 2\n")
    state = codestate.of(repo, "grid.yaml", engine=("sim",))
    assert state.sim == ""
    assert not state.clean
    (repo / "sim" / "model.py").write_text("x = 1\n")
    (repo / "grid.yaml").write_text("draws: 2\n")
    assert codestate.of(repo, "grid.yaml", engine=("sim",)).sim == ""


def test_other_edits_leave_the_simulator_committed(repo):
    (repo / "other.py").write_text("y = 2\n")
    state = codestate.of(repo, "grid.yaml", engine=("sim",))
    assert state.sim
    assert not state.clean


def test_without_git_there_is_no_state(repo):
    def missing(*args, **kwargs):  # noqa: ARG001
        raise FileNotFoundError("git")

    assert codestate.of(repo, "grid.yaml", run=missing) is None


def test_a_batch_runs_the_committed_simulator_without_git(repo):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    assert (
        codestate.check_simulator(repo, "grid.yaml", env, engine=("sim",))
        is None
    )


def test_a_batch_refuses_a_simulator_that_differs_from_the_commit(repo):
    (repo / "sim" / "model.py").write_text("x = 2\n")
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    got = codestate.check_simulator(repo, "grid.yaml", env, engine=("sim",))
    assert "differs from HEAD" in got


def test_a_batch_refuses_a_simulator_edited_since_the_check(repo):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    (repo / "sim" / "model.py").write_text("x = 2\n")
    got = codestate.check_simulator(repo, "grid.yaml", env, engine=("sim",))
    assert "changed since" in got


def test_a_batch_refuses_to_run_with_no_state(repo):
    got = codestate.check_simulator(repo, "grid.yaml", {}, engine=("sim",))
    assert "no code state" in got
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    env[codestate.CHECKOUT] = "/elsewhere"
    got = codestate.check_simulator(repo, "grid.yaml", env, engine=("sim",))
    assert "no code state" in got


def test_a_job_takes_the_state_the_submit_host_passed_without_git(repo):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    got = codestate.resolve(
        main=False, checkout=repo, grid="grid.yaml", environ=env, run=_no_git
    )
    assert got.env() == env


def test_the_submit_host_always_checks_afresh(repo):
    stale = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    stale[codestate.COMMIT] = "0" * 40
    got = codestate.resolve(
        main=True,
        checkout=repo,
        grid="grid.yaml",
        environ=stale,
        engine=("sim",),
    )
    assert got.commit == _git(repo, "rev-parse", "HEAD")


def test_a_controller_job_without_git_takes_the_submitted_state(repo):
    # `task workflow:submit` reads the state with git on the login node
    # and submits the controller with it; the controller's node has none.
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()

    def missing(*args, **kwargs):  # noqa: ARG001
        raise FileNotFoundError("git")

    got = codestate.resolve(
        main=True, checkout=repo, grid="grid.yaml", environ=env, run=missing
    )
    assert got.env() == env
    assert (
        codestate.resolve(
            main=True, checkout=repo, grid="grid.yaml", environ={}, run=missing
        )
        is None
    )


def test_a_job_on_another_checkout_checks_its_own(repo, tmp_path_factory):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    env[codestate.CHECKOUT] = str(tmp_path_factory.mktemp("other"))
    got = codestate.resolve(
        main=False,
        checkout=repo,
        grid="grid.yaml",
        environ=env,
        engine=("sim",),
    )
    assert got.checkout == str(repo.resolve())


def test_the_simulator_check_covers_the_whole_simulator():
    assert codestate.ENGINE == simulator.ENGINE


def test_the_trainer_reads_the_commit_the_workflow_passes():
    # nowcastfoundation.finetune.stream.code_commit names them as text, so
    # the trainer's code key reaches no workflow module.
    source = STREAM.read_text()
    assert f'"{codestate.COMMIT}"' in source
    assert f'"{codestate.CHECKOUT}"' in source


def test_a_standalone_job_takes_the_state_passed_for_its_checkout(repo):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    got = codestate.job_env(repo, "grid.yaml", env, run=_no_git)
    assert got == env


def test_a_standalone_job_reads_the_state_with_git_where_none_was_passed(
    repo,
):
    got = codestate.job_env(repo, "grid.yaml", {}, engine=("sim",))
    assert got[codestate.COMMIT] == _git(repo, "rev-parse", "HEAD")
    assert got[codestate.CHECKOUT] == str(repo.resolve())


def test_a_standalone_job_without_git_or_a_passed_state_fails_clearly(repo):
    def no_git(*args, **kwargs):  # noqa: ARG001
        raise FileNotFoundError("git")

    with pytest.raises(SystemExit, match="BDBV_CODE_COMMIT"):
        codestate.job_env(repo, "grid.yaml", {}, engine=("sim",), run=no_git)


def test_the_env_command_prints_the_state_as_shell_exports(repo, capsys):
    env = codestate.of(repo, "grid.yaml", engine=("sim",)).env()
    assert codestate.main(["env"], environ=env, checkout=repo) == 0
    out = capsys.readouterr().out
    assert f"export {codestate.COMMIT}={env[codestate.COMMIT]}" in out
    assert out.count("export ") == len(codestate.NAMES)


def test_the_trainer_bench_takes_the_code_state_before_it_trains():
    script = (ROOT / "workflow/scripts/bench_trainer.sh").read_text()
    state = script.index('codestate.py" env')
    assert state < script.index("finetune-stream")
    # Under sbatch the script runs from Slurm's copy: the checkout is
    # where it was submitted from.
    assert "SLURM_SUBMIT_DIR" in script
