"""The dashboards a run writes as files, on every backend alike."""

import json
import socket
import sys
from pathlib import Path

import pytest
from flowlib.dashboard import serve, sims

pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))

import dashboard
from test_workflow_dashboard_page import _machine
from test_workflow_dashboard_sims import (
    LAYERS,
    root,  # noqa: F401
)

SCRIPT = Path("workflow/scripts/dashboard.py")


@pytest.mark.parametrize("compute", [None, "single", "ssh", "slurm"])
def test_every_run_writes_snapshots_and_serves_nothing(compute):
    local = {"ROOT": "/r", **({"COMPUTE": compute} if compute else {})}
    argv = serve.command(local, SCRIPT, driver=7)
    assert argv[:3] == ["nice", "-n", "19"]
    every = argv[argv.index("--every") + 1]
    assert float(every) == serve.SNAPSHOT_EVERY == 300
    assert argv[argv.index("--while-pid") + 1] == "7"
    snap = argv[argv.index("--snapshot") + 1]
    assert snap == "/r/reports/dashboard-snapshot"


def test_a_run_s_own_snapshot_has_a_folder_of_its_own():
    local = {"ROOT": "/r"}
    assert serve.snapshot_dir(local) == Path("/r/reports/dashboard-snapshot")
    assert serve.snapshot_dir(local, "tiny") == Path(
        "/r/reports/dashboard-snapshot-tiny"
    )


def test_the_refresh_can_be_slowed_on_the_command_line():
    a = dashboard.parser().parse_args(["--every", "900"])
    assert a.every == 900
    assert dashboard.parser().parse_args([]).every is None


def test_a_snapshot_writes_both_dashboards_as_files(root, tmp_path):  # noqa: F811
    ctx = _machine(tmp_path)
    index = sims.Index(root, tmp_path / "cache", LAYERS)
    out = tmp_path / "snapshot"
    dashboard.write_snapshot(ctx, index, out)
    assert "Fine-tuning dashboard" in (out / "index.html").read_text()
    assert (out / "sims" / "index.html").is_file()
    listing = json.loads((out / "sims" / "sources.json").read_text())
    assert listing
    for source in listing:
        assert (out / "sims" / "index" / f"{source['key']}.json").is_file()
    assert (out / "sims" / "reference.json").is_file()


def test_a_snapshot_is_swapped_in_whole(root, tmp_path):  # noqa: F811
    ctx = _machine(tmp_path)
    index = sims.Index(root, tmp_path / "cache", LAYERS)
    out = tmp_path / "snapshot"
    out.mkdir()
    (out / "stale.txt").write_text("old")
    dashboard.swap_snapshot(ctx, index, out)
    assert (out / "index.html").is_file()
    assert not (out / "stale.txt").exists()
    assert [p.name for p in tmp_path.glob("snapshot.*")] == []


def test_two_writers_never_remove_each_other_s_work(root, tmp_path):  # noqa: F811
    # A run's writer and `task workflow:dashboard` may write at once.
    ctx = _machine(tmp_path)
    index = sims.Index(root, tmp_path / "cache", LAYERS)
    out = tmp_path / "snapshot"
    other = out.with_name("snapshot.new-999999999")
    other.mkdir()
    dashboard.swap_snapshot(ctx, index, out)
    assert other.is_dir()
    assert (out / "index.html").is_file()


def test_a_snapshot_posts_the_alerts_a_served_page_did(
    monkeypatch, tmp_path
):
    ctx = _machine(tmp_path)
    posted = []
    monkeypatch.setattr(
        dashboard.alerts, "run_alerts", lambda _folder: ["stalled"]
    )
    monkeypatch.setattr(dashboard.alerts, "host_alerts", lambda _root: [])
    monkeypatch.setattr(
        dashboard.alerts,
        "post_new",
        lambda found, _local, seen: posted.append((found, seen)),
    )
    local = {"ROOT": str(tmp_path), "HOST_NAME": "h"}
    dashboard.post_alerts(ctx.runs, local)
    ((found, seen),) = posted
    assert "stalled" in found
    assert seen == tmp_path / "status" / "alerts-h.txt"


def test_a_port_in_use_is_named_with_the_fix():
    taken = socket.socket()
    taken.bind(("127.0.0.1", 0))
    taken.listen()
    port = taken.getsockname()[1]
    try:
        with pytest.raises(SystemExit) as err:
            dashboard.listen("127.0.0.1", port, dashboard._Sending)
        assert "DASHBOARD_PORT" in str(err.value)
    finally:
        taken.close()
