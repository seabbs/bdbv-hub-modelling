"""Every figure, table and equation the papers cite prints as a number."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1]
KIND = r"(?:fig|tbl|eq|sec)-[\w-]+"
FENCE = re.compile(r"(:{3,})\s*(\{.*\})?\s*$")


def _conditions(lines: list[str]) -> list[str]:
    """Return the `when-meta` key each line is shown under, or ""."""
    out, key, width = [], "", 0
    for line in lines:
        fence = FENCE.match(line)
        if fence and (when := re.search(r'when-meta="([^"]+)"', line)):
            key, width = when[1], len(fence[1])
        elif fence and not fence[2] and len(fence[1]) == width:
            key, width = "", 0
        out.append(key)
    return out


@pytest.mark.parametrize("name", ["main.qmd", "si.qmd"])
def test_every_reference_resolves_in_its_own_document(name: str) -> None:
    # The two are rendered apart, so neither can cite the other's figures,
    # and a figure left out of a build cannot be cited where it is shown.
    lines = (PAPER / name).read_text().splitlines()
    shown = _conditions(lines)
    target = {
        ref: shown[i]
        for i, line in enumerate(lines)
        for ref in re.findall(rf"#({KIND})", line)
    }
    broken = []
    for i, line in enumerate(lines):
        for ref in re.findall(rf"@({KIND})", line):
            if target.get(ref) not in ("", shown[i]):
                broken.append((i + 1, ref))
    assert broken == []
