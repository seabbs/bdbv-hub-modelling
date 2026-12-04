"""The hub's data and every delay vintage, read with no GitHub API call.

GitHub's API allows 60 reads an hour without a token, shared by every
user behind one address (a cluster's login node), and one fetch took
about 40. The history comes from a clone of the hub's commits and trees
(git over HTTPS, not the API) and each file from its raw URL.
"""

import http.server
import subprocess
import threading
import urllib.parse

import pytest

from nowcastbdbv.data import tidy
from nowcastutils import web


def _git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
            "HOME": str(repo),
        },
    ).stdout.strip()


def _commit(repo, files, message):
    for path, text in files.items():
        dest = repo / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


DELAYS = "auxiliary-data/weekly-reporting-delays-by-province.csv"
ARCHIVED = (
    "auxiliary-data/archived-delay-data/"
    "weekly-reporting-delays-by-province-2026-10-17.csv"
)


def _delays(as_of):
    return f"as_of,location,onset_week,delay\n{as_of},CD-KN,2026-10-03,4\n"


@pytest.fixture
def hub(tmp_path):
    """A hub repository with three delay vintages across its history."""
    repo = tmp_path / "hub"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    latest = {p: f"{p}\n" for p in tidy._LATEST_FILES}
    _commit(repo, {**latest, DELAYS: _delays("2026-10-17")}, "first")
    _commit(repo, {DELAYS: _delays("2026-10-24")}, "second")
    _commit(repo, {"README.md": "x\n"}, "not the data")
    head = _commit(
        repo,
        {DELAYS: _delays("2026-11-01"), ARCHIVED: _delays("2026-10-17")},
        "third",
    )
    return repo, head


@pytest.fixture
def raw_server(hub):
    """Serves `/<owner>/<repo>/<sha>/<path>` from the hub's commits."""
    repo, _ = hub
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            parts = urllib.parse.unquote(self.path).lstrip("/").split("/")
            sha, path = parts[2], "/".join(parts[3:])
            got = subprocess.run(
                ["git", "-C", str(repo), "show", f"{sha}:{path}"],
                capture_output=True,
            )
            status = 200 if got.returncode == 0 else 404
            self.send_response(status)
            self.send_header("Content-Length", str(len(got.stdout)))
            self.end_headers()
            self.wfile.write(got.stdout)

        def log_message(self, *_args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()


def test_the_data_and_every_delay_vintage_come_without_the_api(
    tmp_path, hub, raw_server, monkeypatch
):
    repo, head = hub
    base, seen = raw_server
    urls = []
    fetch = web.fetch
    monkeypatch.setattr(
        web,
        "fetch",
        lambda url, *a, **k: urls.append(url) or fetch(url, *a, **k),
    )
    raw = tmp_path / "raw"
    manifest = tidy.fetch_hub_data(raw, git_url=f"file://{repo}", raw_base=base)
    assert manifest["commit"] == head
    assert sorted(manifest["delay_vintages"]) == [
        "2026-10-17",
        "2026-10-24",
        "2026-11-01",
    ]
    for path in tidy._LATEST_FILES:
        assert (raw / path).read_text() == f"{path}\n"
    assert (raw / "delays" / "2026-10-24.csv").read_text() == _delays(
        "2026-10-24"
    )
    assert urls
    assert not any("api.github.com" in u for u in urls)
    # Each file once: the same contents in several commits are read once.
    assert len(seen) == len(set(seen))
    assert len(seen) == len(tidy._LATEST_FILES) + 3


def test_a_second_fetch_takes_the_new_commits_only(tmp_path, hub, raw_server):
    repo, _ = hub
    base, _seen = raw_server
    raw = tmp_path / "raw"
    tidy.fetch_hub_data(raw, git_url=f"file://{repo}", raw_base=base)
    head = _commit(repo, {DELAYS: _delays("2026-11-08")}, "fourth")
    manifest = tidy.fetch_hub_data(raw, git_url=f"file://{repo}", raw_base=base)
    assert manifest["commit"] == head
    assert "2026-11-08" in manifest["delay_vintages"]
