"""A trainer that fails exits at once, and its cutting workers with it.

On a cluster a job ends only when its shell does, and its shell waits for
every process writing to the trainer's log pipe. A trainer that stops
with cuts still queued, or that is killed for its memory, must leave no
worker behind: otherwise the job holds its GPU, idle, until its time
limit.
"""

import subprocess
import sys
import textwrap
import time

from nowcastfoundation.finetune import stream as fs

FAILS = textwrap.dedent(
    """
    import time
    from nowcastfoundation.finetune import stream as fs

    def body(root=None):
        pool = fs.cut_pool(1)
        for _ in range(20):
            pool.submit(time.sleep, 30)
        time.sleep(1)
        raise RuntimeError("CUDA out of memory")

    fs._main = body
    fs.main()
    """
)

KILLED = textwrap.dedent(
    """
    import os, signal, time
    from nowcastfoundation.finetune import stream as fs

    if __name__ == "__main__":
        pool = fs.cut_pool(1)
        pool.submit(time.sleep, 300)
        time.sleep(5)
        print("TRAINER KILLED", flush=True)
        os.kill(os.getpid(), signal.SIGKILL)
    """
)


def _timed(args, timeout):
    start = time.monotonic()
    got = subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, check=False
    )
    return got, time.monotonic() - start


def test_a_failing_trainer_exits_without_waiting_for_its_queued_cuts():
    got, took = _timed([sys.executable, "-c", FAILS], timeout=120)
    assert got.returncode != 0
    assert "CUDA out of memory" in got.stderr
    # The 20 queued cuts would take ten minutes.
    assert took < 30


def test_a_killed_trainer_leaves_no_worker_holding_its_log_pipe(tmp_path):
    script = tmp_path / "killed.py"
    script.write_text(KILLED)
    # As the rule runs it: the trainer's output piped to its log.
    got, took = _timed(
        ["sh", "-c", f"'{sys.executable}' '{script}' 2>&1 | cat"], timeout=120
    )
    assert "TRAINER KILLED" in got.stdout
    # Its worker's 300 s task would otherwise hold the pipe open.
    assert took < 60


def _worker_state():
    from nowcastfoundation.finetune import chronos as ft

    names = (
        "MAX_SERIES", "SOURCES", "UNIVARIATE_SHARE", "LOSS_HORIZON_DAYS",
        "QUIET_MIN_CASES", "BLOCK_LIMIT", "LAYOUT", "RELEASE_LAYER", "CUTS",
        "ACTIVE_VIEW_SHARE", "ACTIVE_VIEW_SHARE_FIT", "AGE_GROUPED_SHARE",
        "AGE_VIEW_SHARE", "GRID_FILE",
    )  # fmt: skip
    return (
        tuple(repr(getattr(ft, n, None)) for n in names),
        fs.DRAWS_PER_PASS,
        fs.SUBSET_SEED,
    )


def test_the_trainer_s_workers_cut_with_the_settings_they_always_had():
    # The only change to training: its cutting workers come from
    # `cut_pool`, which runs `init_worker` with the same settings, so
    # they cut the same blocks.
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from nowcastfoundation.finetune import chronos as ft

    initargs = (
        7, ("sim",), 0.25, 3, 11, ft.GRID_FILE, 28, 5, 900, "ragged",
        None, 4, 0.1, 0.2,
    )  # fmt: skip
    plain = ProcessPoolExecutor(
        1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=fs.init_worker,
        initargs=initargs,
    )
    pool = fs.cut_pool(1, initargs)
    try:
        assert pool.submit(_worker_state).result(timeout=120) == plain.submit(
            _worker_state
        ).result(timeout=120)
    finally:
        plain.shutdown()
        fs.stop_pools()
