"""The validation card's drawing: isolated values as points."""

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
