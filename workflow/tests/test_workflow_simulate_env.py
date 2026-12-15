"""The simulator runs as the committed Python, with JAX on one thread."""

import os
import re
import subprocess

import pytest
from flowlib import simulator
from test_workflow_dryrun import dry_run

GRID = "packages/nowcastfoundation/config/finetune/grid.yaml"


def test_the_grid_identifier_is_read_from_the_grid(tmp_path):
    assert re.fullmatch(r"[0-9a-f]{12}", simulator.grid_id(GRID))
    other = tmp_path / "x.yaml"
    other.write_text("max_triangle_cells: 1\n")
    assert simulator.grid_id(other) != simulator.grid_id(GRID)


def test_a_batch_runs_the_python_simulator_with_no_r(tmp_path):
    batch = tmp_path / "rounds" / "r4" / "sims" / "counts-30400.csv.gz"
    out = dry_run(tmp_path, str(batch), extra=["-p", "--quiet", "host"])
    assert out.returncode == 0, out.stderr
    flat = " ".join(out.stdout.split("rule simulate_batch", 1)[1].split())
    assert f"-m nowcastfoundation.simulator {GRID}" in flat
    assert "JAX_PLATFORMS=cpu" in flat
    for r in ("Rscript", "ENW_LIB", "RSCRIPT"):
        assert r not in flat, r
    # The whole simulator, the joint model included, must be committed:
    # checked where the workflow starts, which has git, and on the node
    # against that check, with no git (flowlib.codestate).
    assert f"workflow/flowlib/codestate.py simulator {GRID}" in flat
    assert "git " not in flat
    assert "nowcastfoundation/r" not in " ".join(simulator.ENGINE)


def test_a_batch_starts_when_the_scheduler_starts_it(tmp_path):
    # No room wait, nice or prefix: sim_slots and the machine's resources
    # decide when a batch runs.
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n"
    )
    batch = tmp_path / "rounds" / "r4" / "sims" / "counts-30400.csv.gz"
    out = dry_run(tmp_path, str(batch), extra=["-p", "--quiet", "host"])
    assert out.returncode == 0, out.stderr
    command = " ".join(out.stdout.split("rule simulate_batch", 1)[1].split())
    for gone in ("wait_for_room", "nice -n"):
        assert gone not in command, gone


def test_the_compile_cache_env_names_the_folder():
    env = simulator.jax_cache_env("/x/jax-cache")
    assert "JAX_COMPILATION_CACHE_DIR=/x/jax-cache" in env
    # JAX's own cap scans the folder on every write: left off.
    assert "MAX_SIZE" not in env
    # Every compile is cached, however small or quick.
    assert "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0" in env
    assert "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0" in env
    assert simulator.jax_cache_env("") == ""


def test_batches_share_a_compile_cache_under_root(tmp_path):
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n"
    )
    batch = tmp_path / "rounds" / "r4" / "sims" / "counts-30400.csv.gz"
    out = dry_run(tmp_path, str(batch), extra=["-p", "--quiet", "host"])
    assert out.returncode == 0, out.stderr
    command = " ".join(out.stdout.split("rule simulate_batch", 1)[1].split())
    assert f"JAX_COMPILATION_CACHE_DIR={tmp_path}/jax-cache" in command
    assert f'trim_jax_cache.sh "{tmp_path}/jax-cache" 2' in command


def test_an_empty_cache_setting_turns_the_cache_off(tmp_path):
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\nJAX_CACHE=\n"
    )
    batch = tmp_path / "rounds" / "r4" / "sims" / "counts-30400.csv.gz"
    out = dry_run(tmp_path, str(batch), extra=["-p", "--quiet", "host"])
    assert out.returncode == 0, out.stderr
    assert "JAX_COMPILATION_CACHE_DIR" not in out.stdout


def _cache(folder, kb):
    folder.mkdir()
    (folder / "a-cache").write_bytes(b"x" * kb * 1024)
    (folder / "a-atime").write_bytes(b"t")
    (folder / "keep.txt").write_text("not JAX's")


def _trim(folder, gb):
    return subprocess.run(
        ["workflow/scripts/trim_jax_cache.sh", str(folder), gb], check=True
    )


def test_a_cache_over_its_size_is_emptied_of_jax_entries(tmp_path):
    folder = tmp_path / "jax-cache"
    _cache(folder, 2000)
    _trim(folder, "0.001")
    assert sorted(p.name for p in folder.iterdir()) == ["keep.txt"]


def test_a_cache_under_its_size_is_kept(tmp_path):
    folder = tmp_path / "jax-cache"
    _cache(folder, 10)
    _trim(folder, "1")
    assert len(list(folder.iterdir())) == 3
    # No folder yet, or none set: nothing to do.
    _trim(tmp_path / "missing", "1")
    _trim("", "1")


def test_benchmarks_share_a_compile_cache_of_their_own(tmp_path):
    (tmp_path / "local.env").write_text(
        f"ROOT={tmp_path}\nHOST_NAME=test-host\n"
    )
    bench = tmp_path / "rounds" / "bench" / "simulator-cpu-n4-s1.json"
    out = dry_run(tmp_path, str(bench), extra=["-p", "--quiet", "host"])
    assert out.returncode == 0, out.stderr
    command = " ".join(
        out.stdout.split("rule simulator_benchmark", 1)[1].split()
    )
    folder = f"jax-cache-cpu-{simulator.engine_id()}"
    cache = tmp_path / "rounds" / "bench" / folder
    assert f"JAX_COMPILATION_CACHE_DIR={cache}" in command
    assert f"{tmp_path}/jax-cache " not in command


def test_the_engine_identifier_is_read_from_the_code():
    assert re.fullmatch(r"[0-9a-f]{12}", simulator.engine_id())
    assert simulator.engine_id() == simulator.engine_id()


def test_a_batch_claims_its_peak_memory(tmp_path):
    # A batch peaks at 2.7 to 5.4 GB on archie, so the scheduler holds
    # its memory back rather than start more batches than fit.
    batch = tmp_path / "rounds" / "r4" / "sims" / "counts-30400.csv.gz"
    out = dry_run(tmp_path, str(batch), quiet=False)
    assert out.returncode == 0, out.stderr
    job = out.stdout.split("rule simulate_batch", 1)[1].split("\n\n", 1)[0]
    assert re.search(r"mem_mb=5500\b", job), job


def _vanishing(tmp_path, tool):
    # `tool` as it acts when another batch empties the cache mid-scan:
    # it names a file gone and exits non-zero.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / tool
    fake.write_text(
        "#!/bin/sh\n"
        f"echo \"{tool}: cannot access 'jax-cache/b-cache': "
        'No such file or directory" >&2\nexit 1\n'
    )
    fake.chmod(0o755)
    return {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"}


@pytest.mark.parametrize("tool", ["du", "find"])
def test_files_vanishing_mid_trim_do_not_fail_the_batch(tmp_path, tool):
    # Batches share the cache: one empties it while another measures or
    # empties it. On a cluster this failed 80 batches at once.
    folder = tmp_path / "jax-cache"
    _cache(folder, 2000)
    got = subprocess.run(
        ["workflow/scripts/trim_jax_cache.sh", str(folder), "0.001"],
        env=_vanishing(tmp_path, tool),
        capture_output=True,
        text=True,
    )
    assert got.returncode == 0, got.stderr
    if tool == "du":
        # A size not measured removes nothing this time.
        assert len(list(folder.iterdir())) == 3
