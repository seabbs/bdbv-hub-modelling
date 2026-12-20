"""The dashboard's public copy: light, static and with nothing private."""

import dataclasses
import json
import sys
import tarfile
from pathlib import Path

import pytest
from dashboard_helpers import saved_run
from flowlib.dashboard import context, nowcasts, page, publish, sims

pytest.importorskip("matplotlib")

sys.path.insert(0, str(Path(__file__).parents[2] / "workflow" / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))

import dashboard
from test_workflow_dashboard_nowcasts import PAGE, _quantiles, _setup
from test_workflow_dashboard_page import _machine
from test_workflow_dashboard_sims import (
    LAYERS,
    root,  # noqa: F401
)


def test_the_public_page_leaves_out_the_live_only_parts(tmp_path):
    live = page.build(_machine(tmp_path))
    assert "id=status" in live and "id=mailbox" in live
    ctx = dataclasses.replace(_machine(tmp_path), public=True)
    html = page.build(ctx)
    for part in ("status", "workflow", "mailbox"):
        assert f"id={part}" not in html
    assert "slots n250 published" not in html
    assert "id=nowcasts" in html
    assert "Snapshot of" in html


def test_every_keeps_one_nowcast_date_in_every(tmp_path):
    days = [f"2022-01-{d:02d}" for d in range(1, 15)]
    for day in days:
        _quantiles(tmp_path / "reference" / f"{day}.csv.gz", "foundation_zeroshot")
    rs, refs = _setup()
    built = nowcasts.build(tmp_path, rs, refs, levels=PAGE, every=7)
    kept = sorted(built["series"]["DE"]["zero"]["7day"]["daily"])
    assert len(kept) == 2
    assert all(nowcasts.shown_date(d, 7) for d in kept)
    assert built == nowcasts.cached_build(
        tmp_path, rs, refs, {}, levels=PAGE, every=7
    )


def test_a_public_copy_keeps_each_run_s_newest_checkpoints(tmp_path):
    run = saved_run(tmp_path / "a", "a", ("aaaaaa", "bbbbbb", "cccccc"))
    assert context.older_checkpoints([run], 1) == {"aaaaaa", "bbbbbb"}
    assert context.older_checkpoints([run], 2) == {"aaaaaa"}
    assert context.older_checkpoints([run], 0) == set()


def test_the_public_settings_come_from_the_dashboard_config():
    got = context.publish_settings(
        {"dashboard": {"publish": {"checkpoints": 2, "every": {"germany": 7}}}}
    )
    assert got == {"checkpoints": 2, "every": {"germany": 7}}
    assert context.publish_settings({"dashboard": {}}) == {
        "checkpoints": 0,
        "every": {},
    }


def test_rounds_only_leaves_out_the_runs_simulations(root, tmp_path):  # noqa: F811
    assert list(sims.sources(root, runs=False)) == ["r1"]
    index = sims.Index(root, tmp_path / "cache", LAYERS, runs=False)
    assert [s["key"] for s in index.listing()] == ["r1"]


def test_the_static_simulations_page_says_where_detail_is():
    assert "simsStatic=true" in sims.page(static=True)
    assert "simsStatic=true" not in sims.page()


def test_a_public_snapshot_passes_the_check(root, tmp_path):  # noqa: F811
    ctx = dataclasses.replace(_machine(tmp_path), public=True)
    index = sims.Index(root, tmp_path / "cache", LAYERS, runs=False)
    out = tmp_path / "public"
    dashboard.write_snapshot(ctx, index, out, static=True)
    assert "simsStatic=true" in (out / "sims" / "index.html").read_text()
    assert publish.problems(out, forbid=[str(tmp_path)]) == []


def test_the_live_snapshot_fails_the_check(root, tmp_path):  # noqa: F811
    ctx = _machine(tmp_path)
    index = sims.Index(root, tmp_path / "cache", LAYERS)
    out = tmp_path / "snapshot"
    dashboard.write_snapshot(ctx, index, out)
    found = publish.problems(out)
    assert any("live-only" in p for p in found)


def _folder(tmp_path, text="<p>fine</p>"):
    out = tmp_path / "copy"
    (out / "sims" / "index").mkdir(parents=True)
    (out / "index.html").write_text(text)
    return out


@pytest.mark.parametrize(
    "text",
    [
        "/home/someone/runs",
        "/Users/someone/code",
        "/scratch/x",
        "/gpfs/data",
        "write to someone@example.org",
        "2026-12-20T162848.770493.snakemake.log",
        "<details class=sec id=status open>",
        "<details class=sec id=workflow open>",
        "sbatch --job-name x",
        "SLURM_JOB_ID=123",
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    ],
)
def test_private_or_live_text_fails_the_check(tmp_path, text):
    assert publish.problems(_folder(tmp_path, f"<p>{text}</p>"))


def test_named_private_words_fail_the_check(tmp_path):
    out = _folder(tmp_path, "<p>served from loginbox</p>")
    assert publish.problems(out, forbid=["loginbox"])
    assert not publish.problems(out, forbid=["otherhost"])
    assert not publish.problems(out, forbid=[""])


def test_the_test_round_s_simulations_fail_the_check(tmp_path):
    out = _folder(tmp_path)
    index = out / "sims" / "index"
    (index / "r73.json").write_text(json.dumps({"ids": ["37300-0001"]}))
    assert not publish.problems(out, test_seeds=range(37400, 37440))
    (index / "r74.json").write_text(json.dumps({"ids": []}))
    assert publish.problems(out, test_seeds=range(37400, 37440))
    (index / "r74.json").unlink()
    (index / "finetuned.json").write_text(json.dumps({"ids": ["37401-0003"]}))
    assert publish.problems(out, test_seeds=range(37400, 37440))


def test_a_held_out_nowcast_date_fails_the_check(tmp_path):
    out = _folder(tmp_path)
    folder = out / "data" / "germany"
    folder.mkdir(parents=True)
    series = {"m": {"7day": {"daily": {"2022-02-09": {}}}}}
    (folder / "DE.json").write_text(json.dumps({"series": series}))
    held = {"germany": "2022-02-10"}
    assert not publish.problems(out, held_out=held)
    series["m"]["7day"]["daily"]["2022-02-10"] = {}
    (folder / "DE.json").write_text(json.dumps({"series": series}))
    assert publish.problems(out, held_out=held)


def test_the_archive_holds_the_folder_as_dashboard(tmp_path):
    out = _folder(tmp_path)
    archive = publish.archive(out, tmp_path / "dashboard.tar.gz")
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    assert "dashboard/index.html" in names


def test_the_upload_makes_the_release_once_then_replaces_its_asset():
    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        missing = cmd[:3] == ["gh", "release", "view"]
        return type("Done", (), {"returncode": 1 if missing else 0})()

    publish.upload(Path("d.tar.gz"), "o/r", run=run)
    assert [c[2] for c in calls] == ["view", "create", "upload"]
    assert calls[1][3] == publish.RELEASE
    assert "--clobber" in calls[2]
    calls.clear()
    publish.upload(Path("d.tar.gz"), "o/r", run=lambda c, **_: calls.append(c)
                   or type("Done", (), {"returncode": 0})())
    assert [c[2] for c in calls] == ["view", "upload"]
