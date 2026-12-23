"""The attention biases' GPU check (`workflow/scripts/check_biases.sh`)."""

import json
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "workflow" / "scripts" / "check_biases.sh"


@pytest.fixture
def check():
    return runpy.run_path(str(SCRIPT.with_suffix(".py")))


def _timed(run, losses):
    run.mkdir()
    (run / "run.log").write_text(
        "[W] memory allocation failed with OOM on device 0\n"
        "t [train] worst-block check: 2,190 series, peak 13.78 GB\n"
    )
    bench = {"losses": losses, "steps_per_min": 41.26, "series_per_s": 400.2}
    (run / "bench.json").write_text(json.dumps(bench))
    (run / "memory.csv").write_text(
        "series,tokens,recomputed,predicted,measured,cost,step\n"
        "428,4,False,1,8000000000,1,1\n"
        "1395,12,True,1,4000000000,1,2\n"
    )


def test_a_timed_run_reports_its_rate_and_memory(tmp_path, check):
    _timed(tmp_path / "base", [1.0, 3.0])
    assert check["main"]([str(tmp_path), "speed", "base"]) == 0
    got = json.loads((tmp_path / "results.jsonl").read_text())
    assert got["steps_per_min"] == 41.3
    assert got["peak_gb"] == 8.0
    assert got["recomputed"] == 1
    assert got["largest_held"] == 428
    assert got["out_of_memory"] == 1
    assert got["costliest_steps"] == [
        "worst-block check: 2,190 series, peak 13.78 GB"
    ]


def test_a_loss_not_finite_or_a_missing_run_fails_and_is_recorded(
    tmp_path, check
):
    _timed(tmp_path / "base", [1.0, float("nan")])
    assert check["main"]([str(tmp_path), "speed", "base"]) == 1
    assert check["main"]([str(tmp_path), "speed", "absent"]) == 1
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    first, second = (json.loads(line) for line in lines)
    assert not first["ok"]
    assert "FileNotFoundError" in second["error"]


def test_the_check_s_parts_end_within_its_time_limit():
    script = SCRIPT.read_text()
    trained = [
        int(line.split()[2].removesuffix("m"))
        for line in script.splitlines()
        if line.startswith("train ")
    ]
    checks = sum(line.startswith("check ") for line in script.splitlines())
    assert len(trained) == 4
    assert "--time=02:00:00" in script
    assert "limit 5m" in script
    assert sum(trained) + 5 * checks < 120
