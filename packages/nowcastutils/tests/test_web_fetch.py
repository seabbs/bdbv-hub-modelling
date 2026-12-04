"""Downloads wait out GitHub's rate limits rather than fail at once.

A cluster's login node shares one address among its users, so GitHub's
limits run out there; a fetch waits as long as GitHub asks, if that is
short, and otherwise stops saying when the limit resets.
"""

import http.server
import threading
import time
import urllib.error

import pytest

from nowcastutils import web


class _Server:
    """A local HTTP server answering each GET from a queue of replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.seen.append((self.path, dict(self.headers)))
                status, headers, body = outer.replies.pop(0)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    made = []

    def make(replies):
        s = _Server(replies)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


LIMITED = b'{"message": "API rate limit exceeded"}'


def test_a_rate_limited_read_waits_as_github_asks_then_reads(server):
    s = server(
        [
            (403, {"Retry-After": "3", "X-RateLimit-Remaining": "0"}, LIMITED),
            (429, {"Retry-After": "1"}, b"slow down"),
            (200, {}, b"onset,cases\n"),
        ]
    )
    waits = []
    got = web.fetch(f"{s.url}/a.csv", sleep=waits.append)
    assert got == b"onset,cases\n"
    assert waits == [3, 1]
    assert len(s.seen) == 3


def test_without_retry_after_it_waits_for_the_reset(server):
    reset = int(time.time()) + 20
    s = server(
        [
            (
                403,
                {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)},
                LIMITED,
            ),
            (200, {}, b"ok"),
        ]
    )
    waits = []
    assert web.fetch(f"{s.url}/a", sleep=waits.append) == b"ok"
    assert 15 <= waits[0] <= 22


def test_a_reset_too_far_off_stops_with_when_and_how_to_lift_it(server):
    reset = int(time.time()) + 3000
    s = server(
        [
            (
                403,
                {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)},
                LIMITED,
            )
        ]
    )
    waits = []
    with pytest.raises(web.RateLimitError) as err:
        web.fetch(f"{s.url}/a", sleep=waits.append, max_wait=300)
    assert waits == []
    assert "GH_TOKEN" in str(err.value)
    assert time.strftime("%H:%M", time.localtime(reset)) in str(err.value)


def test_server_errors_back_off_and_run_out(server):
    s = server([(502, {}, b"bad gateway")] * 4)
    waits = []
    with pytest.raises(urllib.error.HTTPError):
        web.fetch(f"{s.url}/a", sleep=waits.append, tries=4)
    assert waits == [1, 2, 4]


def test_a_missing_file_or_plain_refusal_fails_at_once(server):
    s = server([(404, {}, b"no"), (403, {}, b"forbidden")])
    waits = []
    with pytest.raises(urllib.error.HTTPError):
        web.fetch(f"{s.url}/a", sleep=waits.append)
    with pytest.raises(urllib.error.HTTPError):
        web.fetch(f"{s.url}/b", sleep=waits.append)
    assert waits == []


def test_a_token_goes_only_to_the_github_api(server, monkeypatch):
    s = server([(200, {}, b"x")])
    monkeypatch.setenv("GITHUB_TOKEN", "t0k")
    web.fetch(f"{s.url}/a")
    assert "Authorization" not in s.seen[0][1]
    assert web.env_token() == "t0k"
    monkeypatch.delenv("GITHUB_TOKEN")
    monkeypatch.setenv("GH_TOKEN", "g0k")
    assert web.env_token() == "g0k"
    monkeypatch.delenv("GH_TOKEN")
    assert web.env_token() is None
    assert web.headers("https://api.github.com/x", "t")["Authorization"] == (
        "Bearer t"
    )
    assert "Authorization" not in web.headers(
        "https://raw.githubusercontent.com/x", "t"
    )
