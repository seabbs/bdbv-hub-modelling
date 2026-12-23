"""The same app on ZeroGPU, whose decorator and flag are stood in for.

A real ZeroGPU host is not available here, so these check only how the app
asks for the GPU.
"""

import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]

STAND_IN = """
import sys, types
asked = []
def GPU(**options):
    def wrap(task):
        asked.append((task.__name__, options))
        return task
    return wrap
sys.modules["spaces"] = types.SimpleNamespace(GPU=GPU)
"""


def run(code: str, **env: str) -> str:
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=HERE,
        env={"PATH": "", "HOME": str(Path.home()), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()[-1]


def test_zerogpu_is_asked_for_time_to_match_the_dates():
    code = STAND_IN + (
        "import os, model; "
        "((name, how),) = asked; blocks = [1, 2, 3]; "
        "seconds = how['duration']('tiny', blocks, [1] * 3, True); "
        "print(name, seconds, os.environ['DEVICE'], os.environ['PRECISION'])"
    )
    out = run(code, SPACES_ZERO_GPU="true")
    assert out == "_quantiles 25 cuda fp32"


def test_plain_cpu_ignores_an_installed_spaces_package():
    code = STAND_IN + "import os, model; print(asked, os.environ['DEVICE'])"
    assert run(code) == "[] cpu"


def test_zerogpu_does_not_spend_gpu_time_on_starting():
    code = STAND_IN + (
        "import app, model; model.forecast = None; app.build(); print('built')"
    )
    assert run(code, SPACES_ZERO_GPU="true") == "built"


def test_a_model_failure_leaves_the_task_without_its_text(monkeypatch):
    # ZeroGPU prints the traceback of an error raised in its worker.
    import model

    def fail(*_):
        raise RuntimeError("secret-place 123")

    monkeypatch.setattr(model, "pipeline", fail)
    assert model._quantiles("tiny", [{}], [1], True) == "RuntimeError"


def test_a_failed_task_raises_its_type_alone(monkeypatch):
    from test_model import simulated

    import model

    monkeypatch.setattr(model, "_quantiles", lambda *_: "RuntimeError")
    with pytest.raises(model.RunError, match=r"^RuntimeError$"):
        model.forecast([simulated()], 1, "tiny")


def test_weights_are_read_on_the_cpu_and_then_placed():
    # ZeroGPU lends its card for a call alone, so nothing can be read
    # straight onto it at the start.
    code = (
        STAND_IN
        + """
import contextlib, types
import model
read, placed = [], []
now = ["none"]
@contextlib.contextmanager
def settings(device):
    now.append(device)
    yield
    now.pop()
def loaded(*_, **__):
    if now[-1] != "cpu":
        raise RuntimeError("No CUDA GPUs are available")
    read.append(now[-1])
    inner = types.SimpleNamespace(to=lambda device: placed.append(device))
    return types.SimpleNamespace(model=inner, options=None)
model.checkpoints._settings = settings
model.checkpoints.load = lambda size: types.SimpleNamespace(checkpoint=size)
model.checkpoints._pipeline = loaded
model.chronos3.load = loaded
model.replace = lambda options, **_: options
model.preload()
print(len(read), placed == ["cuda"] * 4)
"""
    )
    assert run(code, SPACES_ZERO_GPU="true") == "4 True"


def test_zerogpu_opens_on_a_result_computed_before():
    code = (
        STAND_IN
        + """
import app, model
model.forecast = app.baseline.forecast = None
page = app.build()
text = str([b.value for b in page.blocks.values() if hasattr(b, "value")])
print("98% (62 of 63)" in text, "computed earlier" in text)
"""
    )
    assert run(code, SPACES_ZERO_GPU="true") == "True True"
