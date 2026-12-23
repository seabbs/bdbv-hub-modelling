"""The demo's address is the same wherever it is linked."""

import re
from pathlib import Path

import pytest

from nowcastfoundation.modelcard import DEMO

ROOT = Path(__file__).parents[1]
SPACE = re.compile(r"https://huggingface\.co/spaces/[\w.-]+/[\w.-]*\w")


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/index.md",
        "docs/foundation/index.md",
        "paper/main.qmd",
    ],
)
def test_each_page_links_the_demo_at_the_one_address(path):
    assert set(SPACE.findall((ROOT / path).read_text())) == {DEMO}


def test_the_readme_links_the_models_and_the_simulations():
    text = (ROOT / "README.md").read_text()
    for name in (
        "chronos-3-tiny-nowcast",
        "chronos-3-mini-nowcast",
        "datasets/seabbs/simulated-outbreak-reporting",
    ):
        assert name in text


def test_the_paper_says_which_sizes_the_demo_runs():
    text = (ROOT / "paper/main.qmd").read_text()
    (line,) = [x for x in text.splitlines() if DEMO in x]
    assert "tiny and mini" in line
    assert "base" in line
