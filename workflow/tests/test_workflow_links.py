"""Relative symbolic links made the same way on Linux and macOS."""

import re
import subprocess
import sys
from pathlib import Path

from flowlib import links

REPO = Path(__file__).parents[2]
SCRIPT = REPO / "workflow" / "flowlib" / "links.py"


def _file(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_a_link_is_relative_and_resolves(tmp_path):
    target = _file(tmp_path / "rounds" / "r2" / "sims" / "counts.csv.gz")
    link = tmp_path / "runs" / "ft" / "sims" / "counts.csv.gz"
    links.relative_link(target, link)
    assert link.is_symlink()
    assert not link.readlink().is_absolute()
    assert link.resolve() == target.resolve()
    assert link.read_text() == "x"


def test_a_link_replaces_an_existing_link_or_file(tmp_path):
    old = _file(tmp_path / "old.csv", "old")
    new = _file(tmp_path / "new.csv", "new")
    link = tmp_path / "out" / "settings.csv"
    links.relative_link(old, link)
    links.relative_link(new, link)
    assert link.read_text() == "new"
    link.unlink()
    _file(link, "plain")
    links.relative_link(new, link)
    assert link.is_symlink()
    assert link.read_text() == "new"


def test_links_survive_moving_the_root(tmp_path):
    root = tmp_path / "root"
    target = _file(root / "a" / "b" / "f.txt")
    link = root / "c" / "f.txt"
    links.relative_link(target, link)
    moved = tmp_path / "moved"
    root.rename(moved)
    assert (moved / "c" / "f.txt").read_text() == "x"


def test_the_command_links_files_into_a_folder(tmp_path):
    sims = tmp_path / "sims"
    counts = _file(sims / "counts-1.csv.gz")
    settings = _file(sims / "settings-1.csv")
    to = tmp_path / "runs" / "a" / "sims"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(counts), str(settings), f"{to}/"],
        check=True,
    )
    for f in (counts, settings):
        link = to / f.name
        assert not link.readlink().is_absolute()
        assert link.resolve() == f.resolve()


def test_the_command_links_one_file_to_a_path(tmp_path):
    target = _file(tmp_path / "rounds" / "counts.csv.gz")
    link = tmp_path / "runs" / "renamed.csv.gz"
    subprocess.run(
        [sys.executable, str(SCRIPT), str(target), str(link)], check=True
    )
    assert link.resolve() == target.resolve()
    assert not link.readlink().is_absolute()


def test_no_rule_or_script_uses_gnu_only_relative_ln():
    # BSD ln (macOS) has no -r: relative links go through flowlib.links.
    gnu = re.compile(r"\bln\s+-[a-zA-Z]*r")
    files = [
        *(REPO / "workflow" / "rules").glob("*.smk"),
        REPO / "workflow" / "Snakefile",
        *(REPO / "workflow" / "scripts").rglob("*.sh"),
        *(REPO / "workflow" / "scripts").rglob("*.py"),
        *(REPO / "workflow" / "flowlib").glob("*.py"),
    ]
    found = [
        f"{f.relative_to(REPO)}:{i}"
        for f in files
        for i, line in enumerate(f.read_text().splitlines(), 1)
        if gnu.search(line) or "realpath --relative-to" in line
    ]
    assert not found, found
