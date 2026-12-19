"""On Slurm, every local rule a pass selects runs at once.

The controller's local rules run in Snakemake's local thread pool, which
has `--cores` + 5 workers (5 without `--cores`, as on Slurm, where
`local-cores` is not read). A checkpoint's wait (`await_segment`) holds
its worker until the trainer saves the checkpoint, so `--cores` must
leave a worker for every wait at once.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import compute

pytest.importorskip("snakemake")

REPO = Path(__file__).parents[2]

RUNS, SEGMENTS = 2, 9

SNAKEFILE = f"""
rule all:
    input:
        expand("n{{n}}.txt", n=range({RUNS * SEGMENTS})),

# A checkpoint's wait: it ends once every wait has started.
rule await_segment:
    output:
        "n{{n}}.txt",
    localrule: True
    threads: 0
    shell:
        "touch started-{{wildcards.n}}; "
        "for k in $(seq 150); do "
        "[ $(ls started-* | wc -l) -ge {RUNS * SEGMENTS} ] && break; "
        "sleep 0.1; done; "
        "ls started-* | wc -l > {{output}}"
"""


def _cores(args):
    return args[args.index("--cores") : args.index("--cores") + 2]


def test_a_slurm_run_sizes_the_local_pool():
    args = compute.slurm_args({"COMPUTE": "slurm"})
    assert "--cores" in args
    assert int(_cores(args)[1]) >= compute.LOCAL_JOBS


def test_the_local_pool_holds_every_run_s_waits_at_once():
    cfg = yaml.safe_load((REPO / "workflow" / "config.yaml").read_text())
    prefixes = len(cfg["finetune"]["prefixes"])
    runs = len(cfg["runs"])
    # Every checkpoint of every run waiting at once, and a few local
    # rules besides.
    assert runs * prefixes + 8 <= compute.LOCAL_JOBS


@pytest.mark.slow
def test_two_runs_nine_segments_all_wait_at_once(tmp_path):
    (tmp_path / "Snakefile").write_text(SNAKEFILE)
    args = compute.slurm_args({"COMPUTE": "slurm"})
    got = subprocess.run(
        [
            sys.executable, "-m", "snakemake",
            "--executor", "cluster-generic",
            "--cluster-generic-submit-cmd", "false",
            "--jobs", "1",
            *_cores(args),
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=120,
        env={**os.environ},
    )  # fmt: skip
    assert got.returncode == 0, got.stderr
    seen = {int((tmp_path / f"n{n}.txt").read_text()) for n in range(18)}
    assert seen == {RUNS * SEGMENTS}
