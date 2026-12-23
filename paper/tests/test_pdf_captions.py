"""The PDFs set captions of any length."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PAPER = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["main.qmd", "si.qmd"])
def test_a_long_caption_is_not_set_on_one_line(name: str) -> None:
    # The caption package first sets a caption on one line to see if it
    # fits, which stops LaTeX ("Dimension too large") past 5.75 m.
    header = (PAPER / name).read_text().split("---\n")[1]
    pdf = yaml.safe_load(header)["format"]["pdf"]
    assert "singlelinecheck=off" in pdf["include-in-header"]["text"]
