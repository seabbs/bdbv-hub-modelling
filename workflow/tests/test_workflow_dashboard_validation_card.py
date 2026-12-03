"""The validation card's drawing: isolated values and period-end rows."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[2] / "workflow" / "flowlib" / "dashboard"
JS = PAGE / "page" / "validation.js"


def _call(name, *args):
    script = (
        "const m=require(process.argv[1]);"
        "const a=JSON.parse(process.argv[2]);"
        f"console.log(JSON.stringify(m.{name}(...a)))"
    )
    out = subprocess.run(
        ["node", "-e", script, str(JS), json.dumps(args)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_isolated_values_are_points_and_runs_are_lines():
    xs = [-6, -5, -4, -3, -2, -1]
    got = _call("pieces", xs, [None, 4, None, 1, 2, None])
    assert got == {"lines": [[[-3, 1], [-2, 2]]], "dots": [[-5, 4]]}


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_a_period_row_draws_only_the_steps_with_a_target():
    truth = [None, None, 3, None, None, None, None, None, None, 5, None]
    assert _call("drawnSteps", truth, True) == [2, 9]
    assert _call("drawnSteps", truth, False) == list(range(len(truth)))
