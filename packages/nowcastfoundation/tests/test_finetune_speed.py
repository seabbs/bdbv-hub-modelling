"""The trainer's speed settings: none changes the steps or the hash."""

import pytest

torch = pytest.importorskip("torch")

from nowcastfoundation.finetune import speed  # noqa: E402
from nowcastfoundation.finetune import stream as fs  # noqa: E402


def test_the_cache_is_emptied_every_step_unless_set():
    assert speed.cache_every({}) == 1
    assert speed.cache_every({speed.CACHE_ENV: ""}) == 1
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
    assert speed.StepProfile.from_env(tmp_path, "cpu", {}) is None
    assert (
        speed.StepProfile.from_env(tmp_path, "cpu", {speed.PROFILE_ENV: "0"})
        is None
    )


def test_a_profile_covers_its_steps_after_the_warm_up(tmp_path):
    env = {speed.PROFILE_ENV: "2"}
    profile = speed.StepProfile.from_env(tmp_path, "cpu", env, warmup=1)
    assert profile is not None
    x = torch.randn(64, 64)
    for _ in range(6):
        (x @ x).sum()
        profile.step()
    assert profile.done
    table = (tmp_path / speed.PROFILE_DIR / "steps.txt").read_text()
    assert "2 steps" in table
    assert "cpu" in table
    assert "aten::mm" in table
    assert (tmp_path / speed.PROFILE_DIR / "trace.json").exists()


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
