"""Reading the round releases local first (#1295, #1305)."""

import json
import logging
import subprocess
import zipfile
from pathlib import Path

import pytest

from paperpipe import rounds


def _zip(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("hub/x.txt", "x")
    return path


class _Gh:
    """A stand-in for `gh`: release tags and their downloads."""

    def __init__(self, tags: list[str], assets: set[str]):
        self.tags, self.assets, self.downloads = tags, assets, []

    def __call__(self, cmd, **_kwargs):
        if cmd[:3] == ["gh", "release", "list"]:
            out = json.dumps([{"tagName": t} for t in self.tags])
            return subprocess.CompletedProcess(cmd, 0, out, "")
        if cmd[:3] == ["gh", "release", "download"]:
            tag, dest = cmd[3], Path(cmd[cmd.index("-O") + 1])
            if tag not in self.assets:
                return subprocess.CompletedProcess(cmd, 1, "", "not found")
            self.downloads.append(tag)
            _zip(dest)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)


def _root(tmp_path, monkeypatch):
    """The local root, as the environment names it."""
    root = tmp_path / "endpoints"
    monkeypatch.setenv("BDBV_LOCAL_ROOT", str(root))
    return root


def test_round_archives_read_the_local_copy_first(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    _zip(root / "round-2026-11-07" / "hub.zip")
    # A round staged here but never released is read too.
    _zip(root / "round-2026-11-28" / "hub.zip")
    gh = _Gh(
        ["round-2026-11-07", "round-2026-11-14", "round-2026-11-21", "v1"],
        {"round-2026-11-07", "round-2026-11-14"},
    )
    got = rounds.round_archives("o/r", "hub.zip", run=gh)
    assert sorted(got) == [
        "round-2026-11-07",
        "round-2026-11-14",
        "round-2026-11-28",
    ]
    assert got["round-2026-11-07"] == root / "round-2026-11-07" / "hub.zip"
    # Only the round with no local copy is downloaded; the one without
    # the asset is left out, and nothing is uploaded.
    assert gh.downloads == ["round-2026-11-14"]


def test_round_archives_warn_of_a_round_left_out(tmp_path, monkeypatch, caplog):
    _root(tmp_path, monkeypatch)
    gh = _Gh(["round-2026-11-21"], set())
    with caplog.at_level(logging.WARNING, logger="paperpipe.rounds"):
        got = rounds.round_archives("o/r", "hub.zip", run=gh)
    assert got == {}
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    assert "round-2026-11-21" in record.getMessage()
    assert "left out" in record.getMessage()


def test_round_archives_in_local_mode_never_call_gh(tmp_path, monkeypatch):
    root = _root(tmp_path, monkeypatch)
    _zip(root / "round-2026-11-07" / "hub.zip")

    def no_gh(cmd, **_kwargs):
        raise AssertionError(cmd)

    got = rounds.round_archives("o/r", "hub.zip", run=no_gh, mode="local")
    assert list(got) == ["round-2026-11-07"]


def test_the_round_releases_step_reads_the_archives(tmp_path, monkeypatch):
    from paperpipe.__main__ import main

    seen = {}

    def archives(repo, asset, **_kwargs):
        seen["repo"], seen["asset"] = repo, asset
        return {}

    monkeypatch.setattr(rounds, "round_archives", archives)
    ledger = tmp_path / "s.csv"
    ledger.write_text("reference_date,hub_id,status,model\n")
    out = tmp_path / "r.csv.gz"
    main(
        [
            "round-releases",
            "--repo",
            "o/r",
            "--asset",
            "hub.zip",
            "--ledger",
            str(ledger),
            "--out",
            str(out),
        ]
    )
    assert seen == {"repo": "o/r", "asset": "hub.zip"}
    assert out.exists()


@pytest.mark.parametrize("tag", ["round-2026-11-07"])
def test_release_samples_take_archives_by_tag(tag, tmp_path):
    from paperdata import ebola

    ledger = tmp_path / "s.csv"
    ledger.write_text("reference_date,hub_id,status,model\n")
    # An archive with no samples gives none.
    got = ebola.release_samples({tag: _zip(tmp_path / "a.zip")}, ledger)
    assert got.empty
