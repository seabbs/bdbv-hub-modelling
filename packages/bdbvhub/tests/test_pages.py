"""bdbvhub.reporting.pages: the shared shell of the interactive reports."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from bdbvhub.reporting import pages

ROOT = Path(__file__).resolve().parents[3]


def test_a_page_has_the_theme_the_docs_style_and_its_scripts() -> None:
    doc = pages.page("Hub rounds", ["<h1>x</h1>"], pages.EXPLORER_SCRIPTS, ROOT)
    assert doc.startswith("<!doctype html>")
    assert "<title>Hub rounds</title>" in doc
    assert "--md-default-fg-color" in doc
    assert "slate" in doc
    assert "<h1>x</h1>" in doc
    # The docs scripts are inlined, the explorer's last.
    explorer = (ROOT / "docs" / "javascripts" / "explorer.js").read_text()
    assert explorer in doc
    assert doc.index(explorer) > doc.index("<h1>x</h1>")


def test_the_score_scripts_include_the_explorers() -> None:
    assert set(pages.EXPLORER_SCRIPTS) <= set(pages.SCORE_SCRIPTS)
    assert pages.SCORE_SCRIPTS[-1] == "scoresummary.js"


def test_the_data_folder_is_beside_the_page_and_starts_empty(
    tmp_path: Path,
) -> None:
    out = tmp_path / "this-round.html"
    first = pages.data_dir(out)
    (first / "old.json").write_text("{}")
    again = pages.data_dir(out)
    assert again == tmp_path / "this-round-data"
    assert list(again.iterdir()) == []


def test_a_page_is_written_whole(tmp_path: Path) -> None:
    out = tmp_path / "sub" / "page.html"
    assert pages.write_page(out, "<p>x</p>") == out
    assert out.read_text() == "<p>x</p>"
    assert not out.with_name("page.html.tmp").exists()


def test_a_page_carries_what_to_do_from_disk_and_not_its_data() -> None:
    doc = pages.page("P", [], ("toggles.js",), ROOT, serve='Run "x" & y')
    assert 'data-serve="Run &quot;x&quot; &amp; y"' in doc
    assert "data-serve=" not in pages.page("P", [], (), ROOT)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize("name", ["explorer.js", "scoresummary.js"])
@pytest.mark.parametrize(
    ("protocol", "serve", "shown"),
    [
        ("file:", "Run the command", "Run the command"),
        ("http:", "Run the command", "could not be loaded"),
        ("file:", None, "could not be loaded"),
    ],
)
def test_a_chart_opened_from_disk_says_how_to_serve_it(
    name: str, protocol: str, serve: str | None, shown: str
) -> None:
    # The real scripts, on a page of one chart whose data cannot be read.
    js = ROOT / "docs" / "javascripts"
    dataset = {} if serve is None else {"serve": serve}
    script = f"""
      global.window = global;
      global.location = {{protocol: {json.dumps(protocol)}}};
      const root = {{dataset: {{src: "x", targets: '{{"a": "x"}}'}}}};
      let start;
      global.document = {{
        body: {{dataset: {json.dumps(dataset)}}},
        querySelectorAll: () => [root],
        addEventListener: (_, f) => {{ start = f; }},
      }};
      global.fetch = () => Promise.reject(new Error("blocked"));
      require({json.dumps(str(js / "toggles.js"))});
      require({json.dumps(str(js / name))});
      start();
      setTimeout(() => console.log(root.textContent), 20);
    """
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    )
    assert shown in done.stdout


def test_the_hub_reports_name_the_command_that_serves_them() -> None:
    scripts = ROOT / "workflow" / "scripts"
    assert "task workflow:dashboard" in pages.SERVE_HUB
    for name in ("hub_rounds_report.py", "this_round_report.py"):
        assert "serve=pages.SERVE_HUB" in (scripts / name).read_text()
