"""A GPU job logs how busy its card was, pass by pass."""

import time

import pandas as pd

from nowcastutils import gpulog


def test_a_pass_s_row_summarises_the_card_samples_since_the_last():
    samples = iter([(10, 4000), (90, 30000), (50, 20000), (0, 1000)])
    log = gpulog.GpuLog(read=lambda: next(samples, None), every=0)
    log.sample()
    log.sample()
    row = log.row(label="a", dates=5, seconds=12.5)
    assert row["util_mean"] == 50
    assert row["util_max"] == 90
    assert row["card_mb_max"] == 30000
    assert row["samples"] == 2
    assert (row["label"], row["dates"], row["seconds"]) == ("a", 5, 12.5)
    # The next pass starts afresh.
    log.sample()
    assert log.row()["util_max"] == 50


def test_a_card_that_cannot_be_read_gives_empty_rows():
    log = gpulog.GpuLog(read=lambda: None, every=0)
    log.sample()
    row = log.row()
    assert row["samples"] == 0
    assert row["util_mean"] is None


def test_rows_append_to_one_csv_with_fixed_columns(tmp_path):
    path = tmp_path / "gpu.csv"
    gpulog.append(path, {"label": "a", "util_mean": 1.0, "other": "x"})
    gpulog.append(path, {"label": "b", "reserved_mb": 5.0})
    got = pd.read_csv(path)
    assert list(got.columns) == list(gpulog.COLUMNS)
    assert list(got["label"]) == ["a", "b"]


def test_the_sampler_runs_in_the_background():
    seen = []

    def read():
        seen.append(1)
        return (1, 1)

    log = gpulog.GpuLog(read=read, every=0.01)
    with log:
        time.sleep(0.1)
    assert len(seen) >= 2
    assert log.row()["samples"] >= 2


def test_a_card_is_read_from_nvidia_smi_s_line(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    got = gpulog.parse_smi("37, 21504\n")
    assert got == (37.0, 21504.0)
    assert gpulog.parse_smi("") is None
    assert gpulog.parse_smi("[N/A], 3\n") is None


def test_a_job_wrapped_logs_a_row_and_keeps_its_exit_code(tmp_path):
    import subprocess
    import sys

    out = tmp_path / "gpu.csv"
    got = subprocess.run(
        [
            sys.executable,
            gpulog.__file__,
            "wrap",
            str(out),
            "rule=x,n=1",
            "--",
            "CODE=3",
            sys.executable,
            "-c",
            "import os; raise SystemExit(int(os.environ['CODE']))",
        ],
        check=False,
    )
    assert got.returncode == 3
    row = pd.read_csv(out).iloc[0]
    assert row["label"] == "rule=x,n=1"
    assert row["seconds"] >= 0
