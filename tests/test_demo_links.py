"""The demo's address is the same wherever it is linked."""

import re
from pathlib import Path

import pytest

DEMO = "https://huggingface.co/spaces/seabbs/chronos-3-nowcast"
PAGE = "https://samabbott.co.uk/bdbv-hub-modelling/demo/"
PITCH = "Surveillance expertise, built into a forecasting model"

ROOT = Path(__file__).parents[1]
LOOP = "assets/demo/nowcast-demo-loop.gif"
SPACE = re.compile(r"https://huggingface\.co/spaces/[\w.-]+/[\w.-]*\w")


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "docs/index.md",
        "docs/demo.md",
        "docs/foundation/index.md",
        "paper/main.qmd",
    ],
)
def test_each_page_links_the_demo_at_the_one_address(path):
    assert set(SPACE.findall((ROOT / path).read_text())) == {DEMO}


def test_the_paper_says_which_sizes_the_demo_runs():
    text = (ROOT / "paper/main.qmd").read_text()
    (line,) = [x for x in text.splitlines() if DEMO in x]
    assert "tiny and mini" in line
    assert "base" in line


@pytest.mark.parametrize("path", ["README.md", "demo/huggingface/README.md"])
def test_each_readme_ends_with_the_support_line(path):
    page = (ROOT / "demo/huggingface/app.py").read_text()
    support = page.partition('SUPPORT = """\n')[2].partition('\n"""')[0]
    assert "contact@samabbott.co.uk" in support
    assert (ROOT / path).read_text().endswith(f"## Support\n\n{support}\n")


def test_the_pitch_is_the_same_everywhere():
    demo = (ROOT / "demo/huggingface/README.md").read_text()
    assert f"**{PITCH}.**" in demo
    for path in ("README.md", "docs/index.md"):
        assert PITCH in (ROOT / path).read_text()


def test_the_readme_loop_opens_the_demo_page_and_is_small():
    text = (ROOT / "README.md").read_text()
    above = text.partition("## Quick links")[0]
    assert re.search(
        rf"\[!\[[^]]{{80,}}\]\({re.escape(LOOP)}\)\]\({re.escape(PAGE)}\)",
        above,
    )
    assert (ROOT / LOOP).stat().st_size < 3e6


def test_the_readme_says_what_the_animation_shows_without_scores():
    above = (ROOT / "README.md").read_text().partition("## Quick links")[0]
    caption = above.partition(LOOP)[2]
    assert "one simulated outbreak" in caption
    assert "one nowcast date" in caption
    assert "Fine-tuned foundation" in caption
    assert f"]({PAGE})" in caption
    assert f"]({DEMO})" in caption
    assert "|" not in caption
    assert not re.search(r"\bscores?\b", caption)
