"""Serve the fine-tuning and simulations dashboards, or write one once.

    dashboard.py [--run NAME ...] [--ref SPEC ...] [--while-pid PID]
                 [--every SECONDS]
    dashboard.py --once FILE [--run NAME ...]
    dashboard.py --snapshot DIR [--run NAME ...] [--every SECONDS]
                 [--timeout SECONDS] [--alerts]
    dashboard.py --public DIR [--run NAME ...]

The runs are the workflow's (`runs` in workflow/config.yaml), or those
`--run` names; references come from its `dashboard` section and `--ref`
(see `flowlib.dashboard.context`). It listens on the machine settings'
`DASHBOARD_HOST` and `DASHBOARD_PORT` (config/local.env.example), showing
the runs under `DASHBOARD_ROOT` (default `ROOT`) at `/` and their
simulations at `/sims/` (flowlib.dashboard.sims). With `--while-pid` it
ends when that process does: a workflow run serves it so
(flowlib.dashboard.serve). `--every` sets the seconds between rebuilds
(`dashboard.refresh_every` in the config by default).

`--snapshot DIR` writes both dashboards as files instead of serving
them: `DIR/index.html`, the fine-tuning page, with each location's
nowcasts in `DIR/data/`, and `DIR/sims/`, the
simulations page with its sources and indexes; with `--every`, again
every that many seconds, each swapped in whole, and the alerts posted as
the served page does. A run writes it so on every backend
(flowlib.dashboard.serve); `task workflow:dashboard` serves the folder,
and any static server can (`python3 -m http.server -d DIR`). A single
simulation's detail needs the live server. With `--every`, each build
runs in a process of its own (`snapshot_loop`), ended after `--timeout`
seconds; each is logged on standard output with its time and outcome,
and `DIR/build.json` (`BUILD_STATUS`) holds the last one's, so a
snapshot left by a failed build says it is stale.

`--public DIR` writes the public copy once, as a snapshot: without the
parts only the live dashboard shows, with each run's newest scored
checkpoints, the nowcast dates and the rounds' simulations alone, as
`dashboard.publish` in the config says (`flowlib.dashboard.publish`).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import yaml

sys.path.insert(0, str(Path(__file__).parents[1]))

from flowlib import launch, localconfig, runs, runstatus
from flowlib.dashboard import (
    alerts,
    context,
    nowcasts,
    page,
    serve,
    sims,
    validation,
)
from flowlib.dashboard.runs import Run

CHECKOUT = Path(__file__).parents[2]
CONFIG = CHECKOUT / "workflow" / "config.yaml"
PAPER_CONFIG = CHECKOUT / "paper" / "workflow" / "config.yaml"
LOCK = threading.Lock()
CLIENT_GONE = (ConnectionError, TimeoutError)
"""How a client that left shows up: a closed tab, a reset, a timeout."""


SNAPSHOT_TIMEOUT = 7200.0
"""Seconds a snapshot build may take before it is ended (`--timeout`)."""

BUILD_STATUS = "build.json"
"""The last snapshot build's outcome, in the snapshot's folder."""


def parser() -> argparse.ArgumentParser:
    """Return the command line's parser."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--once", type=Path, metavar="FILE")
    p.add_argument("--run", action="append", default=[], metavar="NAME")
    p.add_argument("--ref", action="append", default=[], metavar="SPEC")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--while-pid", type=int, metavar="PID")
    p.add_argument("--every", type=float, metavar="SECONDS")
    p.add_argument("--snapshot", type=Path, metavar="DIR")
    p.add_argument("--public", type=Path, metavar="DIR")
    p.add_argument(
        "--timeout", type=float, default=SNAPSHOT_TIMEOUT, metavar="SECONDS"
    )
    p.add_argument("--alerts", action="store_true")
    return p


def end_with(pid: int, every: float = 30.0) -> None:
    """End this process once process `pid` has ended."""
    from flowlib.dashboard import serve

    def watch() -> None:
        while serve.alive(pid):
            time.sleep(every)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


BUILDING = (
    b"<!doctype html><html><head><meta charset=utf-8>"
    b'<meta http-equiv="refresh" content="10">'
    b"<title>Fine-tuning dashboard</title></head><body>"
    b"<p>Building the dashboard for the first time; this page reloads "
    b"itself.</p></body></html>"
)
"""The page served before the first build has finished."""


GZIP_FROM = 1024
"""Bodies of at least this many bytes go gzipped to a client that takes
gzip: the page, its parts and a location's nowcasts shrink several times
over a slow link."""


def _digest(content: str) -> str:
    return hashlib.sha1(content.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class Built:
    """One finished build: what a request reads, all made when built.

    The page as sent (`html`, and gzipped, `zipped`), its parts with each
    part's hash (`hashes`) and each dataset's nowcasts (`builts`), so a
    request only looks them up.
    """

    html: bytes
    zipped: bytes | None
    parts: dict[str, str]
    hashes: dict[str, str]
    builts: dict[str, object]

    @classmethod
    def of(
        cls, html: str, parts: dict[str, str], builts: dict[str, object]
    ) -> Built:
        """Return a build of a page, its parts and nowcasts."""
        body = html.encode()
        zipped = (
            gzip.compress(body, compresslevel=5)
            if len(body) >= GZIP_FROM
            else None
        )
        hashes = {k: _digest(v) for k, v in parts.items()}
        return cls(body, zipped, parts, hashes, builts)


EMPTY = Built(b"", None, {}, {}, {})
"""No build yet."""


class Pages:
    """The last page built, its parts and nowcasts, rebuilt in the background.

    Requests read the last finished build (`built`, swapped in whole) and
    never wait on one: a build (the nowcasts' rebuild can take minutes)
    holds `LOCK`, a request does not.
    """

    def __init__(
        self,
        ctx: page.Context,
        context_of: Callable[[], page.Context] | None = None,
    ) -> None:
        self.ctx = ctx
        # Built afresh on each refresh when set, so a new run shows.
        self.context_of = context_of
        self.built = EMPTY

    @property
    def html(self) -> bytes | None:
        """Return the last page built, None before the first."""
        return self.built.html or None

    @property
    def parts(self) -> dict[str, str]:
        """Return the last build's parts."""
        return self.built.parts

    @property
    def builts(self) -> dict[str, object]:
        """Return the last build's nowcasts by dataset."""
        return self.built.builts

    def refresh(self) -> None:
        """Build the page once and swap it in."""
        with LOCK:
            if self.context_of is not None:
                # The last build's logs and nowcasts are kept, so only new
                # lines and changed files are read.
                fresh = self.context_of()
                fresh.keep_from(self.ctx)
                self.ctx = fresh
            html, parts = page.render(self.ctx)
            builts = {
                d["key"]: self.ctx.nowcasts(d["key"]) for d in self.ctx.datasets
            }
            built = Built.of(html, parts, builts)
        self.built = built

    def rebuild(self) -> None:
        """Refresh, logging a failed build: the last good page stays."""
        try:
            self.refresh()
        except Exception:
            # The detail goes to the server's log, never to the browser.
            traceback.print_exc(file=sys.stderr)

    def start(self, every: float) -> None:
        """Rebuild every `every` seconds in a background thread."""

        def loop() -> None:
            while True:
                self.rebuild()
                time.sleep(every)

        threading.Thread(target=loop, daemon=True).start()


class _Sending(BaseHTTPRequestHandler):
    """A handler that sends whole bodies and logs nothing."""

    def _send(
        self,
        code: int,
        body: bytes,
        kind: str,
        gzipped: bytes | None = None,
    ) -> None:
        # `gzipped` is `body` gzipped already, sent as it is.
        headers = getattr(self, "headers", None) or {}
        takes = headers.get("Accept-Encoding", "")
        zipped = len(body) >= GZIP_FROM and "gzip" in takes
        if zipped:
            body = gzipped or gzip.compress(body, compresslevel=5)
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Vary", "Accept-Encoding")
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


JSON = "application/json"
HTML = "text/html; charset=utf-8"
NOT_FOUND = (404, b"{}", JSON)


def sims_answer(
    index: sims.Index, layer_of: dict[str, str], path: str
) -> tuple[int, bytes, str]:
    """Return the answer to a request under /sims/.

    The page (`/sims/`), the sources (`/sims/sources.json`), the German
    and BDBV delays (`/sims/reference.json`, empty until built), a
    source's index (`/sims/index/<source>.json`) and one simulation
    (`/sims/sim/<source>/<id>.json`).
    """
    rest = path.removeprefix("/sims")
    if rest in ("", "/", "/index.html"):
        return 200, sims.page().encode(), "text/html; charset=utf-8"
    if rest == "/sources.json":
        return 200, page._json(index.listing()).encode(), JSON
    if rest == "/reference.json":
        return 200, page._json(index.reference()).encode(), JSON
    if rest.startswith("/index/") and rest.endswith(".json"):
        body = index.encoded_data(rest[len("/index/") : -len(".json")])
        return (200, body, JSON) if body is not None else NOT_FOUND
    if rest.startswith("/sim/") and rest.endswith(".json"):
        source, _, oid = rest[len("/sim/") : -len(".json")].partition("/")
        folder = index.sources().get(source)
        found = sims.simulation(folder, oid, layer_of) if folder else None
        if found is None:
            return NOT_FOUND
        return 200, page._json(found).encode(), JSON
    return 404, b"not found", "text/plain"


def sims_handler(
    index: sims.Index, layer_of: dict[str, str]
) -> type[BaseHTTPRequestHandler]:
    """Return a request handler for the simulations alone."""

    class Handler(_Sending):
        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            try:
                if path == "/sims" or path.startswith("/sims/"):
                    self._send(*sims_answer(index, layer_of, path))
                else:
                    self._send(404, b"not found", "text/plain")
            except CLIENT_GONE:
                return

    return Handler


def validation_answer(
    run_list: Sequence[Run], path: str
) -> tuple[int, bytes, str]:
    """Return the answer to a request under /validation/.

    A run's validation forecasts' models and blocks
    (`/validation/<run>/index.json`) and one block
    (`/validation/<run>/<block>.json`), from `flowlib.dashboard.validation`.
    """
    run_key, _, name = path.removeprefix("/validation/").partition("/")
    run = next((r for r in run_list if r.key == run_key), None)
    if run is None or not name.endswith(".json"):
        return NOT_FOUND
    name = name.removesuffix(".json")
    if name == "index":
        return 200, page._json(validation.index(run)).encode(), JSON
    if not name.isdigit():
        return NOT_FOUND
    found = validation.block(run, int(name))
    if found is None:
        return NOT_FOUND
    return 200, page._json(found).encode(), JSON


def validation_handler(
    run_list: Sequence[Run],
) -> type[BaseHTTPRequestHandler]:
    """Return a request handler for the validation forecasts alone."""

    class Handler(_Sending):
        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            try:
                if path.startswith("/validation/"):
                    self._send(*validation_answer(run_list, path))
                else:
                    self._send(404, b"not found", "text/plain")
            except CLIENT_GONE:
                return

    return Handler


def handler(
    ctx: page.Context,
    pages: Pages | None = None,
    simulations: tuple[sims.Index, dict[str, str]] | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Return the request handler: the page, its parts and location data.

    They come from `pages`' last build; without `pages`, one is built now.
    With `simulations` (an index and the grid's layers) it answers
    /sims/ too (`sims_answer`).
    """
    if pages is None:
        pages = Pages(ctx)
        pages.rebuild()

    class Handler(_Sending):
        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            try:
                sims_path = path == "/sims" or path.startswith("/sims/")
                if path.startswith("/validation/"):
                    # The runs of the last build: a new run shows.
                    self._send(*validation_answer(pages.ctx.runs, path))
                elif simulations is not None and sims_path:
                    self._send(*sims_answer(*simulations, path))
                elif path == "/sections.json":
                    query = parse_qs(urlsplit(self.path).query)
                    self._sections(query.get("have", [""])[0])
                elif path.startswith("/data/"):
                    query = parse_qs(
                        urlsplit(self.path).query, keep_blank_values=True
                    )
                    self._data(path.removeprefix("/data/"), query)
                elif path in ("/", "/index.html"):
                    built = pages.built
                    if built.html:
                        self._send(200, built.html, HTML, built.zipped)
                    else:
                        self._send(200, BUILDING, HTML)
                else:
                    self._send(404, b"not found", "text/plain")
            except CLIENT_GONE:
                # The client left (a closed tab, a timeout).
                return
            except Exception:
                # The detail goes to the server's log, not the browser.
                traceback.print_exc(file=sys.stderr)
                try:
                    self._send(
                        500, b"error: see the server's log", "text/plain"
                    )
                except CLIENT_GONE:
                    return

        def _sections(self, have: str) -> None:
            # Each part's hash, with its html only where `have` (key:hash,
            # comma separated) holds another hash or none.
            known = dict(
                item.split(":", 1) for item in have.split(",") if ":" in item
            )
            built = pages.built
            out = {}
            for key, content in built.parts.items():
                digest = built.hashes[key]
                out[key] = (
                    {"hash": digest}
                    if known.get(key) == digest
                    else {"hash": digest, "html": content}
                )
            self._send(200, page._json(out).encode(), "application/json")

        def _data(self, name: str, query: Mapping[str, list[str]]) -> None:
            # /data/<dataset>/<location>.json[?models=a,b]: with `models`,
            # only those models' series and scores.
            key, _, loc = name.removesuffix(".json").partition("/")
            models = None
            if "models" in query:
                models = [m for m in query["models"][0].split(",") if m]
            if key not in {d["key"] for d in ctx.datasets} or not loc:
                self._send(404, b"{}", "application/json")
                return
            built = pages.builts.get(key)
            found = nowcasts.location(built, loc, models) if built else None
            if not found:
                self._send(404, b"{}", "application/json")
                return
            self._send(200, page._json(found).encode(), "application/json")

    return Handler


def address(local: dict[str, str]) -> tuple[str, int]:
    """Return the host and port the machine settings serve the page on."""
    return local["DASHBOARD_HOST"], int(local["DASHBOARD_PORT"])


def write_once(ctx: page.Context, out: Path) -> None:
    """Write the page to `out`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.build(ctx))
    print("wrote", out, flush=True)


def write_data(ctx: page.Context, out: Path) -> None:
    """Write each location's nowcasts under `out`, a file a model.

    `out/data/<dataset>/<location>.json` holds its truth and
    `<location>/<model>.json` one model's series and scores, so the page
    fetches the models it shows and a new checkpoint leaves the others'
    files as they are.
    """
    for ds in ctx.datasets:
        built = ctx.nowcasts(ds["key"])
        if not built:
            continue
        folder = out / "data" / ds["key"]
        folder.mkdir(parents=True, exist_ok=True)
        for loc in built["locs"]:
            if "/" in loc:
                continue
            found = nowcasts.location(built, loc)
            truth = nowcasts.only(found, ())
            (folder / f"{loc}.json").write_text(page._json(truth))
            (folder / loc).mkdir(exist_ok=True)
            for model in built["sets"]:
                own = nowcasts.only(found, (model,))
                del own["truth"], own["latest"]
                # As `page/nowcasts.js` asks for it.
                name = f"{re.sub('[/:]', '_', model)}.json"
                (folder / loc / name).write_text(page._json(own))


def write_snapshot(
    ctx: page.Context, index: sims.Index, out: Path, static: bool = False
) -> None:
    """Write both dashboards once as files under `out`.

    The fine-tuning page (`index.html`, all its parts in one file) with
    each location's nowcasts beside it (`write_data`), and the
    simulations page with the answers it reads (`sims/`): its sources, the
    reference delays and each source's index, at the paths the server
    answers, so a static server shows them. `static`: the simulations
    page says one simulation's detail is the live dashboard's
    (`sims.page`).
    """
    write_once(dataclasses.replace(ctx, data_files=True), out / "index.html")
    write_data(ctx, out)
    index.refresh()
    folder = out / "sims"
    (folder / "index").mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text(sims.page(static))
    (folder / "sources.json").write_text(page._json(index.listing()))
    (folder / "reference.json").write_text(page._json(index.reference()))
    for source in index.sources():
        body = index.encoded_data(source)
        if body is not None:
            (folder / "index" / f"{source}.json").write_bytes(body)
    print("wrote", folder, flush=True)


def swap_snapshot(ctx: page.Context, index: sims.Index, out: Path) -> None:
    """Write the snapshot beside `out`, then swap it in whole.

    A copy taken meanwhile (rsync) sees the old snapshot or the new one.
    The folders beside it are this process's own, so two writers (a
    run's and `task workflow:dashboard`'s) never remove each other's.
    """
    tag = os.getpid()
    new, old = (
        out.with_name(f"{out.name}.new-{tag}"),
        out.with_name(f"{out.name}.old-{tag}"),
    )
    for gone in (new, old):
        shutil.rmtree(gone, ignore_errors=True)
    write_snapshot(ctx, index, new)
    try:
        if out.exists():
            out.rename(old)
        new.rename(out)
    except OSError:
        # Another writer swapped its own in meanwhile: theirs stands.
        shutil.rmtree(new, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)


def snapshot_command(a: argparse.Namespace) -> list[str]:
    """Return the command line of one snapshot build of `a`'s loop.

    The same snapshot, runs, references and config, once (no `--every`),
    posting the alerts (`--alerts`, `post_alerts`), ending with the
    process the loop ends with (`--while-pid`).
    """
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--snapshot",
        str(a.snapshot),
        "--config",
        str(a.config),
        *(x for run in a.run for x in ("--run", run)),
        *(x for ref in a.ref for x in ("--ref", ref)),
        "--alerts",
    ]
    if a.while_pid:
        argv += ["--while-pid", str(a.while_pid)]
    return argv


def outcome(code: int | None, timeout: float) -> str:
    """Describe how a snapshot build ended: its exit code, None if ended."""
    if code is None:
        return f"ended after the {timeout:.0f} s timeout"
    if code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = f"signal {-code}"
        hint = (
            ", most often the job's memory limit (out of memory)"
            if -code == signal.SIGKILL
            else ""
        )
        return f"failed: killed by {name}{hint}"
    return f"failed with exit {code}; its error is above"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _record(out: Path, ok: bool, took: float, said: str) -> None:
    """Write the build's outcome in the snapshot, keeping its last success."""
    path = out / BUILD_STATUS
    try:
        last = json.loads(path.read_text()).get("last_ok")
    except (OSError, ValueError, AttributeError):
        last = None
    at = _now()
    status = {
        "ok": ok,
        "at": at,
        "seconds": round(took, 1),
        "outcome": said,
        "last_ok": at if ok else last,
    }
    if out.is_dir():
        path.write_text(json.dumps(status, indent=1) + "\n")


def snapshot_loop(
    argv: Sequence[str],
    out: Path,
    every: float,
    timeout: float = SNAPSHOT_TIMEOUT,
    rounds: int | None = None,
    log: Callable[[str], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Build the snapshot `out` every `every` seconds, each in its own process.

    `argv` is one build (`snapshot_command`). Each is logged with its
    time and outcome; one that fails (an error, or killed, as by the
    job's memory limit) or runs past `timeout` seconds (then ended) leaves
    the last snapshot in place, marked stale in its `BUILD_STATUS`, and
    the loop carries on. A build's memory is freed when it ends.
    `rounds` stops after that many builds (tests).
    """
    say = log or (lambda line: print(line, flush=True))
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    done = 0
    while rounds is None or done < rounds:
        start = time.monotonic()
        say(f"{_now()} snapshot: building {out}")
        build = subprocess.Popen(list(argv), env=env, stdin=subprocess.DEVNULL)
        try:
            code: int | None = build.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            build.kill()
            build.wait()
            code = None
        took = time.monotonic() - start
        if code == 0:
            said = f"built in {took:.0f} s"
            if every and took > every:
                said += f", longer than the {every:.0f} s between builds"
        else:
            said = f"{outcome(code, timeout)} after {took:.0f} s"
            # The build's own half-written folders (`swap_snapshot`).
            for gone in (".new", ".old"):
                shutil.rmtree(
                    out.with_name(f"{out.name}{gone}-{build.pid}"),
                    ignore_errors=True,
                )
        say(f"{_now()} snapshot: {said}")
        _record(out, code == 0, took, said)
        done += 1
        if rounds is None or done < rounds:
            sleep(every)


def listen(
    host: str, port: int, handler_class: type[BaseHTTPRequestHandler]
) -> ThreadingHTTPServer:
    """Return the server on `host:port`, or exit naming the fix if taken."""
    try:
        return ThreadingHTTPServer((host, port), handler_class)
    except OSError as err:
        raise SystemExit(
            f"cannot serve on {host}:{port} ({err.strerror}): another "
            "process holds the port. Pick a free one and set DASHBOARD_PORT "
            "(in config/local.env or the environment)."
        ) from err


def hidden_rounds(config: dict) -> set[int]:
    """Return the rounds the dashboard never shows: the grid's test round.

    It is held out for the paper (`grid_rounds.test_round`).
    """
    test = (config.get("grid_rounds") or {}).get("test_round")
    return set() if test is None else {int(test)}


def sims_index(
    config: dict, local: dict[str, str], runs: bool = True
) -> sims.Index:
    """Return the simulations' index under DASHBOARD_ROOT, not built yet.

    `runs`: the runs' simulations too, not the rounds' alone.
    """
    grid = CHECKOUT / config["simulate"]["grid_file"]
    root = serve.root(local)
    return sims.Index(
        root,
        root / "dashboard" / "sims",
        sims.layers(grid),
        hidden_rounds(config),
        sims.notes(grid),
        runs,
    )


def simulations(
    config: dict, local: dict[str, str], every: float
) -> tuple[sims.Index, dict[str, str]]:
    """Return the simulations' index, refreshed every `every` seconds.

    Of the simulations under DASHBOARD_ROOT, each batch's summary cached
    in `<DASHBOARD_ROOT>/dashboard/sims/`, with the layers of the grid
    the workflow simulates (`simulate.grid_file`). The grid's test round
    is never listed (`hidden_rounds`).
    """
    index = sims_index(config, local)

    def loop() -> None:
        while True:
            try:
                index.refresh()
            except Exception:
                traceback.print_exc(file=sys.stderr)
            time.sleep(every)

    threading.Thread(target=loop, daemon=True).start()
    return index, index.layer_of


def post_alerts(shown: Sequence[Run], local: dict[str, str]) -> None:
    """Post new alerts on the runs `shown` and the ticks.

    `flowlib.dashboard.alerts`; the alerts holding now are kept in
    `<ROOT>/status/alerts-<host>.txt`.
    """
    root = serve.root(local)
    seen = root / "status" / f"alerts-{runstatus.host(local)}.txt"
    found = [
        a for run in shown if run.folder for a in alerts.run_alerts(run.folder)
    ]
    alerts.post_new(found + alerts.host_alerts(root), local, seen)


def watch_alerts(pages: Pages, local: dict[str, str], every: float) -> None:
    """Post new alerts on the runs shown, every `every` s (`post_alerts`)."""

    def loop() -> None:
        while True:
            try:
                post_alerts(pages.ctx.runs, local)
            except Exception:
                traceback.print_exc(file=sys.stderr)
            time.sleep(every)

    threading.Thread(target=loop, daemon=True).start()


def read_config(path: Path, paper: Path = PAPER_CONFIG) -> dict:
    """Return the workflow config at `path` with the paper's beside it.

    As the workflow loads them (workflow/Snakefile), so the dashboard
    shows the paper's `live_run` as the fine-tuned model.
    """
    return runs.with_paper_config(yaml.safe_load(path.read_text()), paper)


def main() -> None:
    """Serve the dashboard or write it once."""
    a = parser().parse_args()
    config = read_config(a.config)
    localconfig.check()
    local = localconfig.read()
    # Off the trainer's cores, below it (flowlib.launch).
    launch.pin_side(local)
    if a.public:
        ctx = context.build(config, local, runs=a.run, refs=a.ref, public=True)
        index = sims_index(config, local, runs=False)
        shutil.rmtree(a.public, ignore_errors=True)
        write_snapshot(ctx, index, a.public, static=True)
        return
    if a.snapshot and a.every:
        # Each build in a process of its own (`snapshot_loop`), so this
        # one holds no build's memory; a new run under ROOT shows in the
        # next one.
        if a.while_pid:
            end_with(a.while_pid)
        snapshot_loop(snapshot_command(a), a.snapshot, a.every, a.timeout)
        return
    once = bool(a.once or a.snapshot)
    ctx = context.build(config, local, runs=a.run, refs=a.ref, once=once)
    if a.once:
        write_once(ctx, a.once)
        return
    if a.snapshot:
        if a.while_pid:
            end_with(a.while_pid)
        swap_snapshot(ctx, sims_index(config, local), a.snapshot)
        if a.alerts:
            try:
                post_alerts(ctx.runs, local)
            except Exception:
                traceback.print_exc(file=sys.stderr)
        return
    # The page and nowcasts are rebuilt in the background, so no request
    # waits on a build.
    if a.while_pid:
        end_with(a.while_pid)
    # With no --run, the runs under ROOT are found again on each refresh.
    pages = Pages(
        ctx,
        None if a.run else lambda: context.build(config, local, refs=a.ref),
    )
    every = a.every or float(config["dashboard"]["refresh_every"])
    host, port = address(local)
    # Taken before the first build, so a port in use fails at once.
    server = listen(host, port, _Sending)
    pages.start(every)
    watch_alerts(pages, local, every)
    server.RequestHandlerClass = handler(
        ctx, pages, simulations(config, local, every)
    )
    print(f"http://{host}:{port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
