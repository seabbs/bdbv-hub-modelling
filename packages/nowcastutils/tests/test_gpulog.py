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
    assert got is not None
    assert (got["util"], got["mb"]) == (37.0, 21504.0)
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


OLD_COLUMNS = (
    "label",
    "dates",
    "seconds",
    "samples",
    "util_mean",
    "util_max",
    "card_mb_max",
    "reserved_mb",
    "allocated_peak_mb",
)
"""The columns logs were written with before clocks and power."""

FULL = (
    "90, 30000, 1740, 7250, 280.5, 300.00, 71, 0x0000000000000004, 4, 16, "
    "00000000:41:00.0\n"
)
"""`nvidia-smi`'s line with every field `QUERY` asks for."""


def test_the_new_columns_follow_the_old_ones():
    assert gpulog.COLUMNS[: len(OLD_COLUMNS)] == OLD_COLUMNS


def test_a_full_line_gives_clocks_power_throttling_and_the_link():
    got = gpulog.parse_smi(FULL)
    assert got == {
        "util": 90.0,
        "mb": 30000.0,
        "sm_mhz": 1740.0,
        "mem_mhz": 7250.0,
        "power_w": 280.5,
        "power_limit_w": 300.0,
        "temp_c": 71.0,
        "throttle": 4,
        "pcie_gen": 4.0,
        "pcie_width": 16.0,
        "gpu": "00000000:41:00.0",
    }


def test_fields_the_card_does_not_give_stay_empty():
    got = gpulog.parse_smi(
        "37, 21504, [N/A], 7250, [Not Supported], [N/A], 60, [N/A], 4, 16, "
        "00000000:41:00.0\n"
    )
    assert got is not None
    assert (got["util"], got["mb"], got["mem_mhz"]) == (37.0, 21504.0, 7250)
    for key in ("sm_mhz", "power_w", "power_limit_w", "throttle"):
        assert got[key] is None
    # Without utilisation and memory the line is no sample.
    assert gpulog.parse_smi("[N/A], 3, 1, 1, 1, 1, 1, 0x0, 4, 16, x\n") is None


def test_a_row_summarises_clocks_power_and_throttling():
    lines = iter(
        [
            FULL,
            FULL.replace("1740", "1200")
            .replace("280.5", "299.5")
            .replace("0x0000000000000004", "0x0000000000000024"),
            FULL.replace("0x0000000000000004", "0x0000000000000001"),
            FULL.replace(", 4, 16,", ", 1, 8,")
            .replace("71", "65")
            .replace("0x0000000000000004", "0x0000000000000000"),
        ]
    )
    log = gpulog.GpuLog(read=lambda: gpulog.parse_smi(next(lines)), every=0)
    for _ in range(4):
        log.sample()
    row = log.row(label="a")
    assert row["sm_mhz_mean"] == (1740 * 3 + 1200) / 4
    assert row["sm_mhz_max"] == 1740
    assert row["mem_mhz_mean"] == 7250
    assert row["power_w_mean"] == (280.5 * 3 + 299.5) / 4
    assert row["power_w_max"] == 299.5
    assert row["power_limit_w"] == 300
    assert row["temp_c_max"] == 71
    # Idle (0x1) is no throttling; a power cap (0x4) and a software
    # thermal slowdown (0x20) are.
    assert row["throttled_share"] == 0.5
    assert row["throttle_reasons"] == "sw_power_cap|sw_thermal_slowdown"
    # The link as wide and fast as it went.
    assert (row["pcie_gen"], row["pcie_width"]) == (4, 16)
    assert row["gpu"] == "00000000:41:00.0"
    assert row["host"] == gpulog.socket.gethostname()


def test_a_card_read_without_clocks_leaves_their_columns_empty():
    log = gpulog.GpuLog(read=lambda: (37.0, 21504.0), every=0)
    log.sample()
    row = log.row()
    assert row["util_mean"] == 37
    new = [c for c in gpulog.COLUMNS if c not in OLD_COLUMNS]
    assert all(row[c] is None for c in new if c != "host")
    assert row["host"]


def test_a_driver_that_refuses_the_full_query_gives_the_old_sample(
    monkeypatch,
):
    import subprocess

    asked = []

    def run(args, **_kwargs):
        query = next(a for a in args if a.startswith("--query-gpu="))
        asked.append(query)
        full = "clocks.sm" in query
        return subprocess.CompletedProcess(
            args, 6 if full else 0, "" if full else "37, 21504\n", ""
        )

    monkeypatch.setattr(gpulog.subprocess, "run", run)
    monkeypatch.setattr(gpulog, "_query", None)
    got = gpulog.read_card()
    assert got is not None
    assert (got["util"], got["mb"]) == (37.0, 21504.0)
    assert got["sm_mhz"] is None
    # The query that worked is kept for the samples after.
    asked.clear()
    gpulog.read_card()
    assert len(asked) == 1


def test_a_row_appended_to_an_old_log_keeps_it_readable(tmp_path):
    path = tmp_path / "gpu-jobs.csv"
    path.write_text(",".join(OLD_COLUMNS) + "\na,5,1.5,2,40,50,100,,\n")
    gpulog.append(path, {"label": "b", "util_mean": 60.0, "host": "c21"})
    got = pd.read_csv(path)
    assert list(got.columns) == list(gpulog.COLUMNS)
    assert list(got["label"]) == ["a", "b"]
    assert got["util_mean"].tolist() == [40.0, 60.0]
    assert pd.isna(got["host"].iloc[0])
    assert got["host"].iloc[1] == "c21"
    # Read by its old columns, as the readers before did.
    old = pd.read_csv(path, usecols=list(OLD_COLUMNS))
    assert len(old) == 2
