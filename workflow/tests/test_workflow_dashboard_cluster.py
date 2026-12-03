"""The dashboards on a cluster: served light from the login node, or
written once as files to copy back."""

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


def test_on_a_cluster_the_run_writes_snapshots_and_serves_nothing():
    local = {"ROOT": "/r", "COMPUTE": "slurm"}
    argv = serve.command(local, SCRIPT, driver=7)
    assert argv[:3] == ["nice", "-n", "19"]
    every = argv[argv.index("--every") + 1]
    assert float(every) >= serve.CLUSTER_EVERY
    assert argv[argv.index("--while-pid") + 1] == "7"
    snap = argv[argv.index("--snapshot") + 1]
    assert snap == "/r/reports/dashboard-snapshot"


def test_on_one_machine_the_server_runs_as_it_did():
    argv = serve.command({"ROOT": "/r"}, SCRIPT, driver=7)
    assert argv[0] == sys.executable
    assert "--every" not in argv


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
    assert not out.with_name("snapshot.new").exists()
    assert not out.with_name("snapshot.old").exists()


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
