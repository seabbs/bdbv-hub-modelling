"""bdbvhub.reporting.pages: the shared shell of the interactive reports."""

from __future__ import annotations

import html
import json
import re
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


def _with_data(tmp_path: Path) -> str:
    """A page holding one data file, whose text would end a script."""
    data = pages.data_dir(tmp_path / "p.html")
    (data / "x.json").write_text(json.dumps({"a": "</script>é"}))
    return pages.page("P", ["<h1>x</h1>"], ("toggles.js",), ROOT, data)


def test_a_page_holds_its_data(tmp_path: Path) -> None:
    doc = _with_data(tmp_path)
    assert doc.count('data-src="p-data/x.json"') == 1
    # Before the scripts that read it, and with no text that ends it early.
    held = re.search(r'<script [^>]*data-src="p-data/x.json">([^<]*)</', doc)
    assert held is not None
    assert held.start() < doc.index("bdbvToggles")


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_loader_reads_the_page_before_fetching(tmp_path: Path) -> None:
    doc = _with_data(tmp_path)
    held = re.search(r'data-src="p-data/x.json">([^<]*)</', doc)
    assert held is not None
    toggles = ROOT / "docs" / "javascripts" / "toggles.js"
    script = f"""
      const held = {{"p-data/x.json": {json.dumps(held[1])}}};
      global.window = global;
      global.document = {{
        querySelectorAll: () => Object.keys(held).map(k => ({{
          dataset: {{src: k}}, textContent: held[k]}})),
        addEventListener: () => {{}},
      }};
      const fetched = [];
      global.fetch = src => {{
        fetched.push(src);
        return Promise.resolve({{ok: true, json: () => ({{from: "fetch"}})}});
      }};
      require({json.dumps(str(toggles))});
      Promise.all(["p-data/x.json", "docs/y.json"].map(
        window.bdbvToggles.getJSON)).then(got =>
          console.log(JSON.stringify({{got, fetched}})));
    """
    done = subprocess.run(
        ["node", "-e", script], capture_output=True, text=True, check=True
    )
    assert json.loads(done.stdout) == {
        "got": [{"a": "</script>é"}, {"from": "fetch"}],
        "fetched": ["docs/y.json"],
    }


def test_only_a_page_without_its_data_says_to_serve_it(tmp_path: Path) -> None:
    assert "data-serve=" not in _with_data(tmp_path)
    assert f'data-serve="{html.escape(pages.SERVE)}"' in pages.page(
        "P", [], (), ROOT
    )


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
        querySelectorAll: q => q.startsWith("script") ? [] : [root],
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


def test_the_hub_reports_hold_their_data() -> None:
    for name in ("hub_rounds_report.py", "this_round_report.py"):
        text = (ROOT / "workflow" / "scripts" / name).read_text()
        assert "SCRIPTS, ROOT, data)" in text
