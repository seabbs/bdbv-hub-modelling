"""A stand-in Zenodo deposit API on a local port, for the client's tests.

It keeps depositions, their files and published records in memory and
answers the routes `flowlib.zenodo.Client` calls, checking the token.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOKEN = "test-token"


class FakeZenodo:
    """An in-memory Zenodo, served at `url` until `close`."""

    def __init__(self) -> None:
        self.depositions: dict[int, dict[str, Any]] = {}
        self.records: dict[int, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []
        self._next = 100
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # noqa: ARG002
                return

            def _send(self, code: int, body: Any = None) -> None:
                data = b"" if body is None else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def _route(self, method: str) -> None:
                fake.calls.append((method, self.path))
                body = self._body()
                public = method == "GET" and self.path.startswith(
                    "/api/records/"
                )
                auth = self.headers.get("Authorization", "")
                if not public and auth != f"Bearer {TOKEN}":
                    self._send(401, {"message": "no token"})
                    return
                code, out = fake.answer(method, self.path, body, self.url)
                self._send(code, out)

            @property
            def url(self) -> str:
                host, port = self.server.server_address[:2]
                return f"http://{host}:{port}"

            def do_GET(self) -> None:
                self._route("GET")

            def do_POST(self) -> None:
                self._route("POST")

            def do_PUT(self) -> None:
                self._route("PUT")

            def do_DELETE(self) -> None:
                self._route("DELETE")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self.server.server_address[:2]
        self.url = f"http://{host}:{port}"
        self._thread = threading.Thread(
            target=self.server.serve_forever, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    # The API ---------------------------------------------------------------

    def _new_id(self) -> int:
        self._next += 1
        return self._next

    def _deposition(self, url: str, concept: int | None = None) -> dict:
        dep_id = self._new_id()
        dep = {
            "id": dep_id,
            "conceptrecid": str(concept or self._new_id()),
            "submitted": False,
            "metadata": {},
            "files": [],
            "links": {
                "bucket": f"{url}/api/files/bucket-{dep_id}",
                "html": f"{url}/deposit/{dep_id}",
            },
        }
        self.depositions[dep_id] = dep
        return dep

    def publish_record(self, version: str) -> int:
        """Add a published record with `version`; return its id."""
        dep = self._deposition(self.url)
        dep["metadata"] = {"version": version}
        return self._publish(dep)

    def _publish(self, dep: dict) -> int:
        dep["submitted"] = True
        rec_id = dep["id"]
        concept = dep["conceptrecid"]
        self.records[rec_id] = {
            "id": rec_id,
            "conceptrecid": concept,
            "doi": f"10.5072/zenodo.{rec_id}",
            "conceptdoi": f"10.5072/zenodo.{concept}",
            "metadata": dict(dep["metadata"]),
            "files": [{"key": f["filename"]} for f in dep["files"]],
        }
        return rec_id

    def answer(
        self, method: str, path: str, body: bytes, url: str
    ) -> tuple[int, Any]:
        if method == "POST" and path == "/api/deposit/depositions":
            return 201, self._deposition(url)
        m = re.fullmatch(r"/api/records/(\d+)", path)
        if method == "GET" and m:
            rec = self.records.get(int(m[1]))
            return (200, rec) if rec else (404, {"message": "missing"})
        m = re.fullmatch(r"/api/files/bucket-(\d+)/(.+)", path)
        if method == "PUT" and m:
            dep = self.depositions[int(m[1])]
            dep["files"] = [f for f in dep["files"] if f["filename"] != m[2]]
            dep["files"].append(
                {
                    "id": f"f{len(dep['files'])}-{m[2]}",
                    "filename": m[2],
                    "size": len(body),
                    "data": body.decode("latin-1"),
                }
            )
            return 201, {"key": m[2], "size": len(body)}
        m = re.fullmatch(r"/api/deposit/depositions/(\d+)(/.*)?", path)
        if not m or int(m[1]) not in self.depositions:
            return 404, {"message": "missing"}
        dep, rest = self.depositions[int(m[1])], m[2] or ""
        if method == "GET" and rest == "":
            return 200, dep
        if method == "GET" and rest == "/files":
            return 200, [
                {"id": f["id"], "filename": f["filename"]} for f in dep["files"]
            ]
        if method == "DELETE" and rest.startswith("/files/"):
            fid = rest.removeprefix("/files/")
            dep["files"] = [f for f in dep["files"] if f["id"] != fid]
            return 204, None
        if method == "PUT" and rest == "":
            if dep["submitted"]:
                return 400, {"message": "published"}
            dep["metadata"] = json.loads(body)["metadata"]
            return 200, dep
        if method == "POST" and rest == "/actions/publish":
            rec_id = self._publish(dep)
            return 202, {**self.records[rec_id], "record_id": rec_id}
        if method == "POST" and rest == "/actions/newversion":
            if not dep["submitted"]:
                return 400, {"message": "not published"}
            draft = self._deposition(url, int(dep["conceptrecid"]))
            draft["files"] = [dict(f) for f in dep["files"]]
            draft["metadata"] = dict(dep["metadata"])
            new = {
                **dep,
                "links": {
                    **dep["links"],
                    "latest_draft": (
                        f"{url}/api/deposit/depositions/{draft['id']}"
                    ),
                },
            }
            return 201, new
        return 405, {"message": f"{method} {path}"}
