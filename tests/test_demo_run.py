"""The command that runs the demo is the same wherever it is given."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
PAGES = ("README.md", "docs/foundation/index.md", "demo/huggingface/README.md")


def test_each_page_gives_the_same_command_without_a_clone():
    found = [
        re.findall(r'^uvx .*--from "https.*$', (ROOT / p).read_text(), re.M)
        for p in PAGES
    ]
    assert found[0]
    assert found == [found[0]] * len(PAGES)
    # torch has no build for the newest Python, which uv would pick.
    assert "-p 3.12" in found[0][0]
    folder = re.search(r"#subdirectory=([\w/]+)", found[0][0])[1]
    assert (ROOT / folder / "pyproject.toml").is_file()


def test_the_home_page_points_to_it():
    assert "#run-the-demo" in (ROOT / "docs/index.md").read_text()


def test_the_readme_links_the_models_and_the_simulations():
    text = (ROOT / "README.md").read_text()
    for name in (
        "chronos-3-tiny-nowcast",
        "chronos-3-mini-nowcast",
        "chronos-3-base-nowcast",
        "datasets/seabbs/simulated-outbreak-reporting",
    ):
        assert name in text
