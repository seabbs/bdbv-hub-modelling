"""The same app on ZeroGPU, whose decorator and flag are stood in for.

A real ZeroGPU host is not available here, so these check only how the app
asks for the GPU.
"""

import re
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
        "seconds = how['duration']('tiny', blocks, [1] * 3, [True] * 3); "
        "print(name, seconds, os.environ['DEVICE'], os.environ['PRECISION'])"
    )
    out = run(code, SPACES_ZERO_GPU="true")
    assert out == "_quantiles 25 cuda fp32"


def test_three_models_at_six_dates_ask_for_no_more_than_the_most():
    import model

    assert model.gpu_seconds("mini", [{}] * 9) == 55
    assert model.gpu_seconds("mini", [{}] * 18) == model.MOST_SECONDS == 60


def test_a_call_logs_its_time_and_nothing_of_the_data(monkeypatch, capfd):
    import numpy as np

    import model

    monkeypatch.setattr(model, "pipeline", lambda size: size)
    monkeypatch.setattr(
        model, "_predict", lambda *_: [np.full((1, 2, 7), 987654.0)]
    )
    block = {"target": np.full((1, 5), 123456.0), "places": ["P1"]}
    model._quantiles("tiny", [block] * 3, [2] * 3, [True] * 3)
    said = capfd.readouterr().out
    assert re.fullmatch(r"forecast 3 blocks, tiny: \d+\.\d\d s\n", said)


def test_plain_cpu_ignores_an_installed_spaces_package():
    code = STAND_IN + "import os, model; print(asked, os.environ['DEVICE'])"
    assert run(code) == "[] cpu"


def test_zerogpu_does_not_spend_gpu_time_on_starting():
    code = STAND_IN + (
        "import app, model; model.run = None; app.build(); print('built')"
    )
    assert run(code, SPACES_ZERO_GPU="true") == "built"


def test_a_model_failure_leaves_the_task_without_its_text(monkeypatch):
    # ZeroGPU prints the traceback of an error raised in its worker.
    import model

    def fail(*_):
        raise RuntimeError("secret-place 123")

    monkeypatch.setattr(model, "pipeline", fail)
    assert model._quantiles("tiny", [{}], [1], [True]) == "RuntimeError"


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
print(len(read), placed == ["cuda"] * 6)
"""
    )
    assert run(code, SPACES_ZERO_GPU="true") == "6 True"


def test_zerogpu_opens_on_a_result_computed_before():
    code = (
        STAND_IN
        + """
import app, model
model.run = app.baseline.forecast = None
page = app.build()
text = str([b.value for b in page.blocks.values() if hasattr(b, "value")])
print("98% (62 of 63)" in text, "computed earlier" in text)
"""
    )
    assert run(code, SPACES_ZERO_GPU="true") == "True True"


class ZeroGPUTaskException(Exception):  # noqa: N818
    """As `spaces` raises when it drops a call."""


class ZeroGPUQuotaExceeded(Exception):  # noqa: N818
    """As `spaces` raises for a visitor with no time left."""


class ZeroGPUQueueTimeout(Exception):  # noqa: N818
    """As `spaces` raises when no GPU comes free."""


@pytest.fixture
def calls(monkeypatch):
    """Give `_quantiles` a list of outcomes; record its calls and pauses."""
    import model

    made = {"calls": [], "pauses": []}

    def outcomes(*results):
        left = list(results)

        def quantiles(*given):
            made["calls"].append(given)
            out = left.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

        monkeypatch.setattr(model, "_quantiles", quantiles)
        return made

    monkeypatch.setattr(model.time, "sleep", made["pauses"].append)
    return outcomes


def test_a_call_zerogpu_drops_is_asked_for_once_more(calls):
    import model

    made = calls(ZeroGPUTaskException(), ["quantiles"])
    assert model._asked("tiny", [1], [2], True) == ["quantiles"]
    assert made["calls"] == [("tiny", [1], [2], True)] * 2
    assert made["pauses"] == [model.RETRY_AFTER]


def test_a_call_dropped_twice_is_not_asked_for_again(calls):
    import model

    made = calls(ZeroGPUTaskException(), ZeroGPUTaskException(), ["late"])
    with pytest.raises(ZeroGPUTaskException):
        model._asked("tiny")
    assert len(made["calls"]) == 2


@pytest.mark.parametrize(
    "error", [ZeroGPUQuotaExceeded, ZeroGPUQueueTimeout, RuntimeError]
)
def test_no_other_error_is_tried_again(calls, error):
    import model

    made = calls(error(), ["late"])
    with pytest.raises(error):
        model._asked("tiny")
    assert len(made["calls"]) == 1
    assert not made["pauses"]


def test_the_model_s_own_error_is_not_tried_again(calls):
    from test_model import simulated

    import model

    made = calls("RuntimeError", ["late"])
    with pytest.raises(model.RunError):
        model.forecast([simulated()], 1, "tiny")
    assert len(made["calls"]) == 1
