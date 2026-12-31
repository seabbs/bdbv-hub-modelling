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
    logs = tmp_path / "snakemake-log"
    logs.mkdir()
    live = page.build(
        dataclasses.replace(_machine(tmp_path / "live"), snakemake_logs=logs)
    )
    for part in ("status", "workflow", "mailbox"):
        assert f"id={part}" in live
    ctx = dataclasses.replace(
        _machine(tmp_path / "public"), public=True, snakemake_logs=logs
    )
    html = page.build(ctx)
    for part in ("workflow", "mailbox"):
        assert f"id={part}" not in html
    assert "slots n250 published" not in html
    assert "id=nowcasts" in html
    assert "Snapshot of" in html
    assert "class=bt" in html


def test_the_public_status_has_no_log_text_or_trainer_details(tmp_path):
    log = "2026-11-16 16:59:00 [INFO] reading /home/someone/runs"
    pages = {}
    for name, public in (("live", False), ("public", True)):
        ctx = _machine(tmp_path / name)
        with (tmp_path / name / "run/train/n250.log").open("a") as f:
            f.write(log + "\n")
        pages[name] = page.sections(dataclasses.replace(ctx, public=public))[
            "status"
        ]
    assert "/home/someone" in pages["live"]
    assert "Trainer status" in pages["live"]
    assert "/home/someone" not in pages["public"]
    assert "Trainer status" not in pages["public"]
    for tile in ("Step", "Next checkpoint", "Last log line"):
        assert tile in pages["public"]


def test_every_keeps_one_nowcast_date_in_every(tmp_path):
    days = [f"2022-01-{d:02d}" for d in range(1, 15)]
    for day in days:
        _quantiles(
            tmp_path / "reference" / f"{day}.csv.gz", "foundation_zeroshot"
        )
    rs, refs = _setup()
    built = nowcasts.build(tmp_path, rs, refs, levels=PAGE, every=7)
    kept = sorted(built["series"]["DE"]["zero"]["7day"]["daily"])
    assert len(kept) == 2
    assert all(nowcasts.shown_date(d, 7) for d in kept)
    assert built == nowcasts.cached_build(
        tmp_path, rs, refs, {}, levels=PAGE, every=7
    )


def test_a_public_copy_keeps_each_run_s_newest_scored_checkpoints(tmp_path):
    folder = tmp_path / "a"
    run = saved_run(folder, "a", ("aaaaaa", "bbbbbb", "cccccc", "dddddd"))
    units = ("germany-days", "ebola-hub")
    # The newest is saved but not scored: it takes no other's place.
    for unit, n in (
        ("germany-days", 1),
        ("germany-days", 2),
        ("ebola-hub", 3),
    ):
        (folder / "scores" / unit / f"n{n}").mkdir(parents=True)
    kept = {"cccccc", "dddddd"}
    every = {"aaaaaa", "bbbbbb", "cccccc", "dddddd"}
    assert every - context.older_checkpoints([run], 1, units) == kept
    assert context.older_checkpoints([run], 2, units) == {"aaaaaa"}
    assert context.older_checkpoints([run], 3, units) == set()
    assert context.older_checkpoints([run], 0, units) == set()


def test_a_snapshot_writes_each_model_s_nowcasts_to_its_own_file(
    root,  # noqa: F811
    tmp_path,
):
    ctx = dataclasses.replace(_machine(tmp_path), public=True)
    index = sims.Index(root, tmp_path / "cache", LAYERS, runs=False)
    out = tmp_path / "public"
    dashboard.write_snapshot(ctx, index, out, static=True)
    built = ctx.nowcasts("germany")
    loc = built["locs"][0]
    folder = out / "data" / "germany"
    place = json.loads((folder / f"{loc}.json").read_text())
    assert place["truth"]
    assert place["series"] == {}
    files = {p.stem for p in (folder / loc).glob("*.json")}
    assert files == set(built["sets"])
    for model in files:
        got = json.loads((folder / loc / f"{model}.json").read_text())
        assert set(got["series"]) <= {model}
    page_ = (out / "index.html").read_text()
    assert '"files":true' in page_.replace(" ", "")


def test_a_model_s_file_has_no_colon_or_slash(tmp_path, monkeypatch):
    ctx = _machine(tmp_path)
    built = ctx.nowcasts("germany")
    odd = dict(built, sets=["model:a/b"])
    monkeypatch.setattr(page.Context, "nowcasts", lambda self, key: odd)
    dashboard.write_data(ctx, tmp_path / "out")
    names = {p.name for p in (tmp_path / "out").rglob("*_*.json")}
    assert names == {"model_a_b.json"}


def test_the_check_reads_each_model_s_file(tmp_path):
    (tmp_path / "index.html").write_text("<p>page</p>")
    d = tmp_path / "data" / "germany" / "DE"
    d.mkdir(parents=True)
    (d / "rw.json").write_text(json.dumps({"series": {"2022-03-01": 1}}))
    found = publish.problems(tmp_path, held_out={"germany": "2022-02-10"})
    assert found == [
        "data/germany/DE/rw.json: held-out nowcast dates "
        "(2022-03-01 to 2022-03-01)"
    ]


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
    test = {"test_round": 74, "test_seeds": range(37400, 37440)}
    assert not publish.problems(out, **test)
    (index / "r74.json").write_text(json.dumps({"ids": []}))
    assert publish.problems(out, **test)
    (index / "r74.json").unlink()
    (index / "finetuned.json").write_text(json.dumps({"ids": ["37401-0003"]}))
    assert publish.problems(out, **test)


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
    assert [c[2] for c in calls] == ["view", "create", "upload", "run"]
    assert calls[1][3] == publish.RELEASE
    assert "--clobber" in calls[2]
    calls.clear()
    publish.upload(
        Path("d.tar.gz"),
        "o/r",
        run=lambda c, **_: (
            calls.append(c) or type("Done", (), {"returncode": 0})()
        ),
    )
    assert [c[2] for c in calls] == ["view", "upload", "run"]


def test_the_check_reads_the_held_out_parts_from_the_config():
    got = publish.settings()
    assert got["held_out"] == {"germany": "2022-02-10"}
    assert got["test_round"] == 86
    assert 38600 in got["test_seeds"]
    assert 38500 not in got["test_seeds"]


def test_the_cluster_writes_the_public_copy_under_its_reports():
    import hpc

    got = hpc.public_command("/r/reports/dashboard-public")
    assert "--public /r/reports/dashboard-public" in got
    assert got.startswith("nice -n 19 uv run --group paper python ")
    rsync = hpc.rsync_snapshot("h", "/r", Path("here"), "dashboard-public")
    assert rsync[-2] == "h:/r/reports/dashboard-public/"


def _publish_run(calls, fail=()):
    def run(cmd, **_):
        calls.append(cmd)
        bad = any(word in " ".join(map(str, cmd)) for word in fail)
        return type("Done", (), {"returncode": 1 if bad else 0, "stdout": ""})()

    return run


def test_publish_builds_copies_checks_then_uploads(tmp_path, monkeypatch):
    import hpc

    calls, uploads = [], []
    monkeypatch.setattr(hpc, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(
        hpc.localconfig, "read", lambda: {"CLUSTER": "h:co", "ROOT": "/mine"}
    )
    monkeypatch.setattr(hpc, "remote_value", lambda *_: "/theirs")
    monkeypatch.setattr(hpc, "remote_names", lambda *_: ["someone", "login1"])
    monkeypatch.setattr(hpc.publish, "archive", lambda _f, o: Path(o))
    monkeypatch.setattr(hpc.publish, "upload", lambda _p, r: uploads.append(r))
    assert hpc.publish_dashboard(run=_publish_run(calls), repo="o/r") == 0
    kinds = [" ".join(map(str, c)) for c in calls]
    assert "--public /theirs/reports/dashboard-public" in kinds[0]
    assert kinds[1].startswith("rsync")
    assert "publish.py check" in kinds[2]
    for word in ("h", "co", "/theirs", "/mine", "someone", "login1"):
        assert f"--forbid={word}" in calls[2]
    assert uploads == ["o/r"]


def test_a_failed_check_uploads_nothing(tmp_path, monkeypatch):
    import hpc

    calls, uploads = [], []
    monkeypatch.setattr(hpc, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(hpc.localconfig, "read", lambda: {"ROOT": "/mine"})
    monkeypatch.setattr(hpc.publish, "upload", lambda _p, r: uploads.append(r))
    run = _publish_run(calls, fail=("publish.py",))
    assert hpc.publish_dashboard(run=run, repo="o/r") == 1
    assert "--public" in " ".join(map(str, calls[0]))
    assert uploads == []


def test_a_dry_run_packs_but_uploads_nothing(tmp_path, monkeypatch):
    import hpc

    uploads = []
    monkeypatch.setattr(hpc, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(hpc.localconfig, "read", lambda: {"ROOT": "/mine"})
    monkeypatch.setattr(hpc.publish, "archive", lambda _f, o: Path(o))
    monkeypatch.setattr(hpc.publish, "upload", lambda _p, r: uploads.append(r))
    run = _publish_run([])
    assert hpc.publish_dashboard(run=run, repo="o/r", dry_run=True) == 0
    assert uploads == []


def test_a_named_copy_is_uploaded_under_its_name(tmp_path, monkeypatch):
    import hpc

    uploads = []
    monkeypatch.setattr(hpc, "PUBLIC", tmp_path / "public")
    monkeypatch.setattr(
        hpc.localconfig,
        "read",
        lambda: {"ROOT": "/mine", "DASHBOARD_NAME": "north"},
    )
    monkeypatch.setattr(hpc.publish, "archive", lambda _f, o: Path(o))
    monkeypatch.setattr(
        hpc.publish, "upload", lambda p, _r: uploads.append(p.name)
    )
    assert hpc.publish_dashboard(run=_publish_run([]), repo="o/r") == 0
    assert uploads == ["dashboard-north.tar.gz"]


def test_an_unnamed_copy_keeps_the_plain_asset():
    assert publish.asset() == "dashboard.tar.gz"


@pytest.mark.parametrize("name", ["North", "a/b", "..", "-x", "data", "sims"])
def test_a_name_that_cannot_be_a_page_is_refused(name):
    with pytest.raises(SystemExit, match="DASHBOARD_NAME"):
        publish.asset(name)


def test_the_site_serves_each_copy_that_passes_its_check(tmp_path):
    assets, out = tmp_path / "assets", tmp_path / "site"
    assets.mkdir()
    for name, text in (("", "mine"), ("north", "theirs"), ("bad", "job_id")):
        folder = _folder(tmp_path / f"copy{name}")
        (folder / "index.html").write_text(text)
        publish.archive(folder, assets / publish.asset(name))
    (assets / "dashboard-broken.tar.gz").write_text("not a tar")
    wrong = publish.unpack(assets, out)
    assert (out / "index.html").read_text() == "mine"
    assert (out / "north" / "index.html").read_text() == "theirs"
    assert not (out / "bad").exists()
    assert not (out / "broken").exists()
    assert [w.split(":")[0] for w in wrong] == [
        "dashboard-bad.tar.gz",
        "dashboard-broken.tar.gz",
    ]


def test_named_copies_alone_get_a_page_that_links_them(tmp_path):
    assets, out = tmp_path / "assets", tmp_path / "site"
    assets.mkdir()
    for name in ("north", "south"):
        folder = _folder(tmp_path / f"copy{name}")
        publish.archive(folder, assets / publish.asset(name))
    assert publish.unpack(assets, out) == []
    front = (out / "index.html").read_text()
    assert front.index('href="north/"') < front.index('href="south/"')
    assert "updated " in front


def test_it_publishes_until_the_run_ends_and_once_more():
    import publish_every

    stages = iter([True, None, True, False])
    codes = iter([0, 1, 0, 0])
    copies, slept = [], []

    def one():
        copies.append(1)
        return next(codes)

    code = publish_every.follow(60, one, lambda: next(stages), slept.append)
    assert code == 0
    assert len(copies) == 4
    assert slept == [3600] * 3


def test_copies_too_close_together_are_refused():
    import publish_every

    with pytest.raises(SystemExit):
        publish_every.main(["--every", "5"])
