"""The trainer's speed settings: none changes the steps or the hash."""

import gc
import subprocess
import sys
import textwrap
import weakref

import pytest

torch = pytest.importorskip("torch")

from nowcastfoundation.finetune import speed  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def test_the_cache_is_kept_between_steps_unless_set():
    # Emptied every step, a base Chronos-3 step on an A40 trained 310
    # series a second, and kept, 354 at the same peak memory. Memory that
    # runs out empties it before the step runs again (`free_memory`).
    assert speed.cache_every({}) == 0
    assert speed.cache_every({speed.CACHE_ENV: ""}) == 0
    assert speed.cache_every({speed.CACHE_ENV: "1"}) == 1
    assert speed.cache_every({speed.CACHE_ENV: "50"}) == 50
    assert speed.cache_every({speed.CACHE_ENV: "0"}) == 0


@pytest.mark.parametrize("text", ["-1", "often"])
def test_a_cache_cadence_that_is_not_a_count_is_refused(text):
    with pytest.raises(ValueError, match=speed.CACHE_ENV):
        speed.cache_every({speed.CACHE_ENV: text})


def test_the_cache_is_emptied_on_steps_its_cadence_divides():
    assert [s for s in range(1, 7) if speed.frees_cache(s, 1)] == [
        1, 2, 3, 4, 5, 6,
    ]  # fmt: skip
    assert [s for s in range(1, 7) if speed.frees_cache(s, 3)] == [3, 6]
    assert not any(speed.frees_cache(s, 0) for s in range(1, 7))


def test_free_memory_without_the_cache_leaves_it(monkeypatch):
    emptied = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(1))
    fs.free_memory(cache=False)
    assert emptied == []
    fs.free_memory()
    assert emptied == [1]


def test_no_profile_unless_asked(tmp_path):
    assert speed.StepProfile.from_env(tmp_path, "cpu", {}, name="n1") is None
    env = {speed.PROFILE_ENV: "0"}
    assert speed.StepProfile.from_env(tmp_path, "cpu", env, name="n1") is None


def test_a_profile_covers_its_steps_after_the_warm_up(tmp_path):
    env = {speed.PROFILE_ENV: "2"}
    profile = speed.StepProfile.from_env(
        tmp_path, "cpu", env, warmup=1, name="n100-step0"
    )
    assert profile is not None
    x = torch.randn(64, 64)
    for _ in range(6):
        (x @ x).sum()
        profile.step()
    assert profile.done
    table = (tmp_path / speed.PROFILE_DIR / "n100-step0-steps.txt").read_text()
    assert "2 steps" in table
    assert "cpu" in table
    assert "aten::mm" in table
    assert (tmp_path / speed.PROFILE_DIR / "n100-step0-trace.json").exists()


def test_each_segment_and_start_writes_a_profile_of_its_own(tmp_path):
    env = {speed.PROFILE_ENV: "1"}
    x = torch.randn(8, 8)
    for name in ("n100-step0", "n200-step3391"):
        profile = speed.StepProfile.from_env(
            tmp_path, "cpu", env, warmup=0, name=name
        )
        for _ in range(3):
            (x @ x).sum()
            profile.step()
    written = sorted(p.name for p in (tmp_path / speed.PROFILE_DIR).iterdir())
    assert written == [
        "n100-step0-steps.txt",
        "n100-step0-trace.json",
        "n200-step3391-steps.txt",
        "n200-step3391-trace.json",
    ]


def test_a_profile_cut_short_writes_the_steps_it_recorded(tmp_path):
    env = {speed.PROFILE_ENV: "20"}
    profile = speed.StepProfile.from_env(
        tmp_path, "cpu", env, warmup=1, name="n100-step0"
    )
    x = torch.randn(64, 64)
    for _ in range(4):
        (x @ x).sum()
        profile.step()
    profile.close()
    profile.close()
    assert profile.done
    table = (tmp_path / speed.PROFILE_DIR / "n100-step0-steps.txt").read_text()
    assert "2 of 20 steps" in table


def test_a_process_ending_mid_profile_exits_cleanly(tmp_path):
    # The profiler left recording at exit aborted the process.
    code = textwrap.dedent(
        f"""
        import torch
        from pathlib import Path
        from nowcastfoundation.finetune import speed
        profile = speed.StepProfile.from_env(
            Path({str(tmp_path)!r}), "cpu", {{speed.PROFILE_ENV: "20"}},
            warmup=1, name="n100-step0",
        )
        x = torch.randn(64, 64)
        for _ in range(4):
            (x @ x).sum()
            profile.step()
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert (tmp_path / speed.PROFILE_DIR / "n100-step0-steps.txt").exists()


def test_a_trainer_profile_is_named_by_its_segment_and_first_step():
    assert fs.profile_name(800, 0) == "n800-step0"
    assert fs.profile_name(8000, 3391) == "n8000-step3391"


def test_a_written_profile_keeps_none_of_its_events(tmp_path):
    # The trainer collects garbage after every step (`stream.free_memory`),
    # which walks every object alive: events kept would slow each later step.
    env = {speed.PROFILE_ENV: "2"}
    profile = speed.StepProfile.from_env(
        tmp_path, "cpu", env, warmup=1, name="steps"
    )
    assert profile is not None
    events = weakref.ref(profile.profiler)
    for _ in range(6):
        profile.step()
    assert profile.done
    gc.collect()
    assert events() is None


def test_the_device_line_names_the_cpu():
    line = speed.describe_device("cpu")
    assert line.startswith("cpu")
    assert "threads" in line
    assert f"torch {torch.__version__}" in line


def test_the_device_line_names_a_cuda_card(monkeypatch):
    class Props:
        total_memory = 80 * 2**30
        multi_processor_count = 108

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA A100")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: Props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 0))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    line = speed.describe_device("cuda")
    assert "NVIDIA A100" in line
    assert "80 GB" in line
    assert "compute capability 8.0" in line
    assert "bf16" in line


def test_no_bench_unless_asked(tmp_path):
    assert speed.StepBench.from_env(tmp_path, {}) is None
    assert speed.StepBench.from_env(tmp_path, {speed.BENCH_ENV: "0"}) is None


def test_a_bench_times_its_steps_after_the_warm_up_and_then_stops(tmp_path):
    import json

    env = {speed.BENCH_ENV: "3"}
    bench = speed.StepBench.from_env(tmp_path, env, warmup=2)
    assert bench is not None
    stops = [bench.step(torch.tensor(0.5 + s), 10 * s) for s in range(1, 6)]
    assert stops == [False, False, False, False, True]
    got = json.loads((tmp_path / speed.BENCH_FILE).read_text())
    assert got["steps"] == 3
    assert got["warmup"] == 2
    assert got["losses"] == [1.5, 2.5, 3.5, 4.5, 5.5]
    assert got["series"] == [10, 20, 30, 40, 50]
    assert got["seconds"] > 0
    assert got["steps_per_min"] == pytest.approx(3 * 60 / got["seconds"])
    assert got["series_per_s"] == pytest.approx(120 / got["seconds"])


def test_a_written_profile_leaves_no_events_for_each_step_s_gc(tmp_path):
    # Kept, a base Chronos-3 profile's events made every later step's
    # garbage collection seconds long.
    import gc

    x = torch.randn(8, 8)
    gc.collect()
    before = len(gc.get_objects())
    profile = speed.StepProfile(tmp_path, "cpu", steps=3, warmup=0)
    for _ in range(5):
        for _ in range(2000):
            x.mul(2).add(1)
        profile.step()
    assert profile.finished()
    gc.collect()
    assert len(gc.get_objects()) < before + 100_000


def test_the_device_line_names_the_cpu_threads_beside_a_cuda_card(monkeypatch):
    class Props:
        total_memory = 48 * 2**30
        multi_processor_count = 84

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA A40")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: Props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (8, 6))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    line = speed.describe_device("cuda")
    assert f"{speed.cpu_cores()} CPU cores" in line
    assert f"{torch.get_num_threads()} torch threads" in line


def test_a_bench_records_each_step_s_seconds(tmp_path):
    import json

    bench = speed.StepBench(tmp_path, steps=2, warmup=1)
    for _ in range(3):
        bench.step(0.5, 10)
    got = json.loads((tmp_path / speed.BENCH_FILE).read_text())
    assert len(got["step_seconds"]) == 3
    assert all(s >= 0 for s in got["step_seconds"])


def test_a_profile_names_the_trainer_s_phases(tmp_path):
    import json

    profile = speed.StepProfile(tmp_path, "cpu", steps=1, warmup=0)
    for _ in range(3):
        with speed.phase("records"):
            torch.ones(2).sum()
        profile.step()
    profile.close()
    trace = json.loads(next(tmp_path.glob("profile/*-trace.json")).read_text())
    names = {e.get("name") for e in trace["traceEvents"]}
    assert "bdbv.records" in names
