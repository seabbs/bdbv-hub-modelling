"""The demo installs as one command, with what the Space installs."""

import re
import tomllib
from pathlib import Path

import app

HERE = Path(app.__file__).parent
PROJECT = tomllib.loads((HERE / "pyproject.toml").read_text())
TOOL = PROJECT["tool"]["setuptools"]


def test_every_module_of_the_page_is_installed():
    modules = {p.stem for p in HERE.glob("*.py")} - {
        "make_examples",
        "make_opening",
        "release",
    }
    assert set(TOOL["py-modules"]) == modules
    assert TOOL["package-data"] == {"examples": ["*.csv"]}


def test_the_command_serves_the_page():
    command = PROJECT["project"]["scripts"]["nowcast-demo"]
    assert command == "app:local"


def test_only_the_command_opens_a_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(
        app.gr.Blocks, "launch", lambda _, **kw: opened.append(kw)
    )
    monkeypatch.setattr(app, "warm", lambda: None)
    monkeypatch.setattr(app, "sweep", lambda _: None)
    app.main()
    app.local()
    assert [kw["inbrowser"] for kw in opened] == [False, True]


def test_it_installs_what_the_space_installs():
    files = TOOL["dynamic"]["dependencies"]["file"]
    assert files == ["requirements.txt", "requirements-gradio.txt"]
    version = re.search(
        r"^sdk_version: (\S+)$", (HERE / "README.md").read_text(), re.M
    )[1]
    pins = (HERE / "requirements-gradio.txt").read_text().splitlines()
    assert f"gradio=={version}" in pins


def test_our_packages_come_from_one_commit_without_its_history():
    pins = re.findall(
        r"^(\w+) @ (\S+)/(\w{40})\.zip#subdirectory=packages/(\w+)$",
        (HERE / "requirements.txt").read_text(),
        re.M,
    )
    assert len(pins) == 3
    assert len({commit for _, _, commit, _ in pins}) == 1
    assert all(name == folder for name, _, _, folder in pins)
