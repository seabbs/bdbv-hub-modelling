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
