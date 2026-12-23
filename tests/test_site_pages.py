"""The site's pages, and the old addresses of the pages it no longer has."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


class _Loader(yaml.SafeLoader):
    """Reads mkdocs.yml, whose `!!python/name` tags are not needed here."""


_Loader.add_multi_constructor("", lambda *_: None)
CONFIG = yaml.load((ROOT / "mkdocs.yml").read_text(), _Loader)


def _pages(nav: object) -> list[str]:
    if isinstance(nav, str):
        return [nav]
    items = nav.values() if isinstance(nav, dict) else nav
    return [page for item in items for page in _pages(item)]


@pytest.mark.parametrize(
    "page",
    [
        "index.md",
        "methods/finetuned-chronos.md",
        "paper.md",
        "germany.md",
        "renewal/methods.md",
        "methods/evaluation.md",
        "packages/index.md",
        "reference/index.md",
        "setup.md",
        "getting-started.ipynb",
        "submission/rounds/index.md",
    ],
)
def test_the_site_keeps_its_used_pages(page: str) -> None:
    assert page in _pages(CONFIG["nav"])


@pytest.mark.parametrize(
    "page", ["backtest.md", "comparison.md", "nowcast.md", "pairing.md"]
)
def test_a_dropped_page_s_address_still_works(page: str) -> None:
    assert page not in _pages(CONFIG["nav"])
    assert not (DOCS / page).exists()
    (redirects,) = [
        p["redirects"]["redirect_maps"]
        for p in CONFIG["plugins"]
        if isinstance(p, dict) and "redirects" in p
    ]
    assert (DOCS / redirects[page]).is_file()


def test_every_script_the_site_loads_exists() -> None:
    for script in CONFIG["extra_javascript"]:
        if not script.startswith("https://"):
            assert (DOCS / script).is_file(), script


def test_no_page_includes_a_snippet_nothing_writes() -> None:
    # The report, the German page and the Site build write the snippets.
    writers = "".join(
        p.read_text()
        for p in (
            ROOT / "packages/bdbvhub/src/bdbvhub/reporting/report.py",
            ROOT / "packages/nowcastgermany/src/nowcastgermany/reporting.py",
            ROOT / ".github/workflows/pages.yml",
        )
    )
    for page in DOCS.rglob("*.md"):
        if DOCS / "generated" in page.parents:
            continue
        for name in re.findall(r'--8<-- "([^"]+)"', page.read_text()):
            written = name in writers or (DOCS / "examples" / name).exists()
            assert written, (page.name, name)
