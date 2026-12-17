"""The trainer's speed settings: none changes the steps or the hash."""

import subprocess
import sys
import textwrap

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


def test_a_bench_records_each_step_and_its_batch_building(tmp_path):
    import json

    bench = speed.StepBench(tmp_path, steps=2, warmup=1)
    for s in range(3):
        bench.step(0.5, 10, build=0.25 * s)
    got = json.loads((tmp_path / speed.BENCH_FILE).read_text())
    assert len(got["step_seconds"]) == 3
    assert all(s >= 0 for s in got["step_seconds"])
    assert got["build_seconds"] == [0.0, 0.25, 0.5]


class Draws:
    """A dataset whose batches draw from NumPy's global generator, as
    upstream's training batches do, and which records each build."""

    def __init__(self) -> None:
        import threading

        self.threads: list[int] = []
        self.built: list[tuple[int, ...]] = []
        self.lock = threading.Lock()

    def _build_batch(self, part: list[int]) -> dict:
        import threading

        import numpy as np

        with self.lock:
            self.threads.append(threading.get_ident())
            self.built.append(tuple(part))
        return {
            "part": list(part),
            "draws": np.random.randint(0, 2**31, size=len(part)).tolist(),  # noqa: NPY002
        }


def _state_equal(a, b) -> bool:
    import numpy as np

    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def _run(batches, calls):
    """Build `calls`: each step's parts, the first the step's own."""
    got = []
    steps = [c[0] for c in calls]
    for i, parts in enumerate(calls):
        batches.follow(steps[i + 1] if i + 1 < len(steps) else None)
        got += [batches._build_batch(list(p)) for p in parts]
    batches.close()
    return got


@pytest.mark.parametrize(
    "calls",
    [
        [[(0, 1)], [(2,)], [(3, 4, 5)], [(6,)]],
        # A step run again in parts (`RunAgainError`) builds them again.
        [[(0, 1)], [(2, 3), (2,), (3,)], [(4,)], [(5, 6)]],
        [[(0,)], [(1,)], [(2, 3), (2, 3)]],
    ],
)
def test_batches_built_ahead_are_those_built_in_turn(calls):
    import numpy as np

    np.random.seed(7)  # noqa: NPY002
    inner = Draws()
    want = [inner._build_batch(list(p)) for parts in calls for p in parts]
    state = np.random.get_state()  # noqa: NPY002
    np.random.seed(7)  # noqa: NPY002
    got = _run(speed.Batches(Draws(), ahead=True), calls)
    assert got == want
    assert _state_equal(np.random.get_state(), state)  # noqa: NPY002


def test_the_next_steps_batch_is_built_on_a_thread_of_its_own():
    import threading

    inner = Draws()
    batches = speed.Batches(inner, ahead=True)
    batches.follow([1])
    batches._build_batch([0])
    for _ in range(200):
        if (1,) in inner.built:
            break
        threading.Event().wait(0.01)
    assert inner.built == [(0,), (1,)]
    batches.follow(None)
    batches._build_batch([1])
    batches.close()
    assert inner.threads[0] == threading.get_ident()
    assert inner.threads[1] != threading.get_ident()
    assert inner.built == [(0,), (1,)]


def test_without_ahead_every_batch_is_built_in_turn():
    import threading

    inner = Draws()
    got = _run(speed.Batches(inner), [[(0,)], [(1, 2)], [(3,)]])
    assert [b["part"] for b in got] == [[0], [1, 2], [3]]
    assert set(inner.threads) == {threading.get_ident()}


def test_the_seconds_a_step_waits_for_its_batches_are_counted_once():
    batches = speed.Batches(Draws())
    batches._build_batch([0])
    first = batches.seconds()
    assert first >= 0
    assert batches.seconds() == 0


def test_batches_are_built_ahead_only_when_asked():
    assert speed.prefetches({}) is False
    assert speed.prefetches({speed.PREFETCH_ENV: "0"}) is False
    assert speed.prefetches({speed.PREFETCH_ENV: "1"}) is True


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
