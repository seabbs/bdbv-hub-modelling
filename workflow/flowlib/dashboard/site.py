"""Serve the dashboard's snapshot, with the hub reports at `/hub/`.

    site.py -b HOST -d SNAPSHOT --hub HUB [--waiting ROOT] PORT

`task workflow:dashboard` runs it. `/` is the snapshot folder's files:
the fine-tuning page and the simulations at `/sims/`. `/hub/` lists the
two hub reports (`REPORTS`) the workflow builds in `<ROOT>/hub/` and
serves each with its data folder. Nothing else in that folder is served,
as it also holds other teams' files. Files are read on each request and
browsers check for a newer one, so a refresh shows the newest build.
Without a snapshot, `/` goes to `/hub/`, or with `--waiting` says that
this ROOT has none yet.

An open fine-tuning page asks every minute for the parts a newer
snapshot has changed (`/sections.json`, `parts`) and updates in place.

Links between the pages are added as they are sent, as the pages are also
read as files and published, where the others are not beside them.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import html
import json
import re
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

REPORTS = {
    "this-round": "This round's forecasts",
    "hub-rounds": "Every hub round, scored",
}
"""The hub reports' file stems and names, in order."""

STYLE = (
    "<style>body{font:15px/1.5 system-ui,sans-serif;max-width:1200px;"
    "margin:0 auto;padding:16px}:root{color-scheme:light dark}</style>"
)
"""The style of the list of reports."""

LINKS = {
    "/": {"hub/": "Hub reports"},
    "/index.html": {"hub/": "Hub reports"},
    "/sims/": {"../hub/": "Hub reports"},
    "/sims/index.html": {"../hub/": "Hub reports"},
}
"""The links added to the snapshot's pages, relative so that they hold
under the monitor's `/finetune/` and `/sims/` too."""

HUB_LINKS = {
    "../": "Fine-tuning",
    "../sims/": "Simulations",
    **{f"{stem}.html": name for stem, name in REPORTS.items()},
}
"""The links added to each hub report."""


def linked(doc: str, links: dict[str, str]) -> str:
    """Return a page with a line of links first in its body."""
    each = " · ".join(
        f'<a href="{to}">{html.escape(name)}</a>' for to, name in links.items()
    )
    line = f"<p>{each}</p>"
    return re.sub(r"<body[^>]*>", lambda m: m[0] + line, doc, count=1)


PAGE = Path(__file__).parent / "page"
"""The page's assets."""

SECTION = re.compile(
    r"<details class=sec id=([\w-]+)(?: open)?><summary><h2>.*?</h2></summary>"
)
"""The start of a section of the fine-tuning page (`page.render`)."""

BAR = re.compile(r"(?<=<span id=livebar>).*?(?=</span></div>\n)", re.S)
"""The status in its top bar."""


def live(doc: str) -> str:
    """Return the fine-tuning page asking for its changed parts as it is open.

    A snapshot is written without the script that does (`page/live.js`),
    as it is also read where nothing answers it.
    """
    if not SECTION.search(doc):
        return doc
    script = f"<script>{(PAGE / 'live.js').read_text()}</script>"
    head, end, rest = doc.rpartition("</body>")
    return head + script + end + rest


def parts(doc: str) -> dict[str, str]:
    """Return the parts of a written page that `page/live.js` updates.

    As `page.sections` gives them, read back from the page, with `page`
    for all that is outside them: when that changes the page is loaded
    again.
    """
    starts = list(SECTION.finditer(doc))
    if not starts:
        return {}
    ends = [m.start() for m in starts[1:]] + [
        doc.rindex("</details><script>") + len("</details>")
    ]
    out, rest, last = {}, [], 0
    spans = [("bar", m.start(), m.end()) for m in BAR.finditer(doc)][:1]
    for m, end in zip(starts, ends, strict=True):
        close = doc.rindex("</details>", m.end(), end)
        spans.append((m[1], m.end(), close))
    for key, start, end in spans:
        out[key] = doc[start:end]
        rest.append(doc[last:start])
        last = end
    return out | {"page": "".join([*rest, doc[last:]])}


def changed(doc: str, have: str) -> dict[str, dict[str, str]]:
    """Return each part's hash, and its html if `have` holds another.

    `have` is `key:hash`, comma separated, as `dashboard.py` takes it.
    """
    known = dict(i.split(":", 1) for i in have.split(",") if ":" in i)
    out = {}
    for key, content in parts(doc).items():
        digest = hashlib.sha256(content.encode()).hexdigest()[:16]
        out[key] = {"hash": digest}
        if known.get(key) != digest:
            out[key]["html"] = "" if key == "page" else content
    return out


def report_file(hub: Path, name: str) -> Path | None:
    """Return the file `name` under `/hub/` is, None if not served.

    A report, or a file inside its data folder once links are followed.
    """
    top, _, rest = name.partition("/")
    if not rest:
        path = hub / top
        ours = top in {f"{stem}.html" for stem in REPORTS}
        return path if ours and path.is_file() else None
    if top not in {f"{stem}-data" for stem in REPORTS}:
        return None
    folder = (hub / top).resolve()
    path = (folder / rest).resolve()
    return path if path.is_relative_to(folder) and path.is_file() else None


def index_page(hub: Path) -> str:
    """Return the list of the hub reports, with when each was built."""
    rows = []
    for stem, name in REPORTS.items():
        path = report_file(hub, f"{stem}.html")
        if path is None:
            rows.append(f"<li>{html.escape(name)}: not built yet</li>")
            continue
        built = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        rows.append(
            f'<li><a href="{stem}.html">{html.escape(name)}</a>, built '
            f"{built:%Y-%m-%d %H:%M %Z}</li>"
        )
    links = {k: v for k, v in HUB_LINKS.items() if k.startswith("../")}
    return linked(
        "<!doctype html><html lang=en><meta charset=utf-8>"
        f"<title>Hub reports</title>{STYLE}<body><h1>Hub reports</h1>"
        f"<ul>{''.join(rows)}</ul>"
        "<p><code>task workflow:hub-reports</code> builds them.</p>"
        "</body></html>",
        links,
    )


def waiting_page(root: str, links: dict[str, str]) -> str:
    """Return the page shown until `root` has a snapshot; it reloads."""
    return linked(
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta http-equiv=refresh content=60>"
        f"<title>No dashboard yet</title>{STYLE}<body>"
        "<h1>No dashboard yet</h1>"
        f"<p><code>{html.escape(root)}</code> has no dashboard yet. "
        "Its run writes one every few minutes once it has started, and "
        "this page then shows it.</p>"
        "<p><code>task workflow:status ROOT=...</code> says whether the "
        "run is queued.</p></body></html>",
        links,
    )


class Handler(SimpleHTTPRequestHandler):
    """The snapshot's files, and the hub reports under `/hub/`."""

    def __init__(
        self, *args: Any, hub: Path, waiting: str = "", **kwargs: Any
    ) -> None:
        self.hub = hub
        self.waiting = waiting
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        """Have browsers ask for a newer file on each visit."""
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _send(self, body: bytes, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _go(self, to: str) -> None:
        self.send_response(302)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        """Answer from the hub reports or the snapshot."""
        path = unquote(urlsplit(self.path).path)
        page = "text/html; charset=utf-8"
        if path == "/hub":
            self._go("hub/")
        elif path in ("/hub/", "/hub/index.html"):
            self._send(index_page(self.hub).encode(), page)
        elif path.startswith("/hub/"):
            found = report_file(self.hub, path.removeprefix("/hub/"))
            if found is None:
                self.send_error(404)
            elif found.suffix == ".html":
                doc = linked(found.read_text(), HUB_LINKS)
                self._send(doc.encode(), page)
            else:
                self._send(found.read_bytes(), self.guess_type(str(found)))
        elif path == "/sections.json":
            asked = parse_qs(urlsplit(self.path).query).get("have", [""])[0]
            file = Path(self.directory) / "index.html"
            doc = file.read_text() if file.is_file() else ""
            body = json.dumps(changed(doc, asked)).encode()
            self._send(body, "application/json")
        elif path in LINKS:
            file = Path(self.directory) / path.lstrip("/")
            file = file if file.suffix else file / "index.html"
            if file.is_file():
                doc = live(file.read_text())
                self._send(linked(doc, LINKS[path]).encode(), page)
            elif self.waiting:
                self._send(
                    waiting_page(self.waiting, LINKS[path]).encode(), page
                )
            elif path == "/":
                self._go("hub/")
            else:
                self.send_error(404)
        else:
            super().do_GET()

    def log_message(self, *_args: object) -> None:
        """Log nothing."""


def server(
    host: str, port: int, snapshot: Path, hub: Path, waiting: str = ""
) -> ThreadingHTTPServer:
    """Return the server of a snapshot folder and a hub folder.

    `waiting` names the ROOT whose first snapshot is awaited.
    """
    return ThreadingHTTPServer(
        (host, port),
        functools.partial(
            Handler, directory=str(snapshot), hub=hub, waiting=waiting
        ),
    )


def main() -> None:
    """Serve until stopped."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-b", "--bind", default="127.0.0.1")
    p.add_argument("-d", "--directory", type=Path, required=True)
    p.add_argument("--hub", type=Path, required=True)
    p.add_argument("--waiting", default="")
    p.add_argument("port", type=int)
    a = p.parse_args()
    server(a.bind, a.port, a.directory, a.hub, a.waiting).serve_forever()


if __name__ == "__main__":
    main()
