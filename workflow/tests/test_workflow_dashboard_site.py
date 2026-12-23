"""The dashboard's server also serves the two hub reports, at /hub/."""

import http.client
import json
import shutil
import subprocess
import threading

import pytest
from flowlib.dashboard import site

PAGE = "<!doctype html><body data-x=1><p>{}</p></body>"


@pytest.fixture
def folders(tmp_path):
    """A snapshot, and a hub folder with other teams' files beside."""
    snapshot, hub = tmp_path / "snapshot", tmp_path / "hub"
    (snapshot / "sims").mkdir(parents=True)
    (snapshot / "index.html").write_text(PAGE.format("fine-tuning"))
    (snapshot / "sims" / "index.html").write_text(PAGE.format("sims"))
    (snapshot / "sims" / "sources.json").write_text("[]")
    for stem in site.REPORTS:
        (hub / f"{stem}-data").mkdir(parents=True)
        (hub / f"{stem}.html").write_text(PAGE.format(stem))
        (hub / f"{stem}-data" / "x.json").write_text('{"a": 1}')
    (hub / "round" / "hub-raw").mkdir(parents=True)
    (hub / "round" / "hub-raw" / "team.csv").write_text("private")
    (hub / "submissions.csv").write_text("private")
    return snapshot, hub


@pytest.fixture
def get(folders):
    """Fetch a path as sent, with no client-side tidying of `..`."""
    server = site.server("127.0.0.1", 0, *folders)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def fetch(path):
        to = http.client.HTTPConnection("127.0.0.1", server.server_port)
        to.request("GET", path)
        got = to.getresponse()
        return got.status, got.read().decode(), got.headers

    yield fetch
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("stem", ["hub-rounds", "this-round"])
def test_each_report_is_served_with_its_data(get, stem):
    status, body, _ = get(f"/hub/{stem}.html")
    assert status == 200
    assert f"<p>{stem}</p>" in body
    assert get(f"/hub/{stem}-data/x.json")[:2] == (200, '{"a": 1}')


@pytest.mark.parametrize(
    "path",
    [
        "/hub/round/hub-raw/team.csv",
        "/hub/submissions.csv",
        "/hub/round/",
        "/hub/hub-rounds-data/",
        "/hub/hub-rounds-data/../submissions.csv",
        "/hub/hub-rounds-data/%2e%2e/submissions.csv",
        "/hub/hub-rounds-data/..%2fround/hub-raw/team.csv",
        "/hub/../hub/submissions.csv",
        "/hub/other-data/x.json",
        "//hub/submissions.csv",
    ],
)
def test_nothing_else_in_the_hub_folder_is_served(get, path):
    status, body, _ = get(path)
    assert status == 404
    assert "private" not in body


def test_a_link_out_of_a_data_folder_is_not_followed(get, folders):
    _, hub = folders
    (hub / "this-round-data" / "out.csv").symlink_to(hub / "submissions.csv")
    assert get("/hub/this-round-data/out.csv")[0] == 404


def test_the_pages_link_to_each_other(get):
    # Relative, so they hold under the monitor's /finetune/ too.
    assert 'href="hub/"' in get("/")[1]
    assert 'href="../hub/"' in get("/sims/")[1]
    index = get("/hub/")[1]
    for body in (index, get("/hub/hub-rounds.html")[1]):
        for link in ("../", "../sims/", "hub-rounds.html", "this-round.html"):
            assert f'href="{link}"' in body


def test_a_refresh_shows_the_newest_build(get, folders):
    _, hub = folders
    assert get("/hub/this-round.html")[2]["Cache-Control"] == "no-cache"
    assert get("/hub/this-round-data/x.json")[2]["Cache-Control"] == "no-cache"
    (hub / "this-round.html").write_text(PAGE.format("newer"))
    assert "newer" in get("/hub/this-round.html")[1]


def test_the_hub_pages_alone_are_enough(get, folders):
    snapshot, hub = folders
    for path in sorted(snapshot.rglob("*"), reverse=True):
        path.rmdir() if path.is_dir() else path.unlink()
    status, _, headers = get("/")
    assert (status, headers["Location"]) == (302, "hub/")
    (hub / "hub-rounds.html").unlink()
    index = get("/hub/")[1]
    assert "not built yet" in index
    assert get("/hub/hub-rounds.html")[0] == 404
    assert get("/hub/this-round.html")[0] == 200
    assert get("/hub")[2]["Location"] == "hub/"


def test_the_rest_of_the_snapshot_is_served_as_before(get):
    assert get("/sims/sources.json")[:2] == (200, "[]")
    assert get("/missing.json")[0] == 404


def test_the_monitor_passes_the_hub_reports_on(folders):
    flask = pytest.importorskip("flask")
    from flowlib import monitor_server

    up = site.server("127.0.0.1", 0, *folders)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    try:
        app = flask.Flask("test")
        monitor_server.add_finetune(
            app,
            {
                "DASHBOARD_HOST": "127.0.0.1",
                "DASHBOARD_PORT": str(up.server_port),
            },
        )
        client = app.test_client()
        for path in ("/hub", "/hub/"):
            got = client.get(path)
            assert got.status_code == 308
            assert got.headers["Location"].endswith("/finetune/hub/")
        got = client.get("/finetune/hub/this-round.html")
        assert "<p>this-round</p>" in got.get_data(as_text=True)
    finally:
        up.shutdown()
        up.server_close()
    assert 'href="/hub/"' in monitor_server.LINK


def test_a_root_with_no_snapshot_yet_says_so(folders):
    snapshot, hub = folders
    server = site.server("127.0.0.1", 0, snapshot, hub, "h:/r/<new>")
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def body(path):
        to = http.client.HTTPConnection("127.0.0.1", server.server_port)
        to.request("GET", path)
        got = to.getresponse()
        assert got.status == 200
        return got.read().decode()

    try:
        assert "fine-tuning" in body("/")
        (snapshot / "index.html").unlink()
        (snapshot / "sims" / "index.html").unlink()
        for path, to in (("/", "hub/"), ("/sims/", "../hub/")):
            page = body(path)
            assert "h:/r/&lt;new&gt;" in page
            assert "http-equiv=refresh" in page
            assert f'href="{to}"' in page
    finally:
        server.shutdown()
        server.server_close()


SECTIONS = (
    "<!doctype html><body><header><span id=livebar>{bar}</span></div>\n"
    "<div id=selbar></div>"
    '<script type="application/json" id=seldata>{runs}</script></header>\n'
    "<details class=sec id=status open><summary><h2>Status</h2></summary>"
    "<details><summary>x</summary>{status}</details></details>\n"
    "<details class=sec id=loss><summary><h2>Loss</h2></summary>loss"
    "</details><script>code</script></body></html>"
)


def _built(folders, bar="b", runs="r", status="s"):
    page = SECTIONS.format(bar=bar, runs=runs, status=status)
    (folders[0] / "index.html").write_text(page)


def _changed(get, have):
    asked = ",".join(f"{k}:{v}" for k, v in have.items())
    got = json.loads(get(f"/sections.json?have={asked}")[1])
    return {k: v["hash"] for k, v in got.items()}, {
        k: v["html"] for k, v in got.items() if "html" in v
    }


def test_an_open_page_gets_the_parts_a_new_copy_changed(get, folders):
    _built(folders)
    assert "sections.json?have=" in get("/")[1]
    have, parts = _changed(get, {})
    assert parts == {
        "bar": "b",
        "status": "<details><summary>x</summary>s</details>",
        "loss": "loss",
        "runs": "r",
    }
    assert _changed(get, have) == (have, {})
    _built(folders, status="s2")
    now, parts = _changed(get, have)
    assert parts == {"status": "<details><summary>x</summary>s2</details>"}
    _built(folders, status="s2", runs="r2")
    assert _changed(get, now)[1] == {"runs": "r2"}


def test_a_page_without_parts_or_a_copy_has_none_to_send(get, folders):
    (folders[0] / "index.html").unlink()
    assert _changed(get, {}) == ({}, {})


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
@pytest.mark.parametrize(
    ("sent", "said"),
    [('{"runs":["new"]}', ["init new", "ftsel"]), ("{broken", [])],
)
def test_a_run_added_since_joins_the_selector_of_an_open_page(sent, said):
    script = """
    const said=[],held={textContent:"old"};let poll,n=0;
    global.window={ftSel:{init:d=>said.push("init "+d.runs)},
      dispatchEvent:e=>said.push(e.type)};
    global.document={getElementById:()=>held};
    global.setInterval=f=>{poll=f};
    global.fetch=()=>Promise.resolve({json:()=>(
      {runs:{hash:String(n++),html:process.argv[2]}})});
    require(process.argv[1]);
    setTimeout(()=>{poll();setTimeout(()=>console.log(
      JSON.stringify([said,held.textContent])),20)},20);
    """
    got = subprocess.run(
        ["node", "-e", script, str(site.PAGE / "live.js"), sent],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(got.stdout) == [said, sent if said else "old"]
