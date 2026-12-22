"""The HPC's base forecast of a round, read from the round's release.

It is an asset of the round's checkpoint release. Only the forecast at the
base key of this code, data and release, made without error, is put in
the fetched store.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bdbvhub.store import round_forecast, store

ORIGIN, KEY = "2026-12-20", "0123456789abcdef"
TAG = "foundation-hub-submission-2026-12-26"
PIN = f"{ORIGIN}={TAG}"
NAME = f"foundation-forecast-{ORIGIN}-{KEY}.json.gz"


def _stored(tag: str = TAG, **meta: Any) -> store.StoredFit:
    record = {"tag": tag, "hash": "h", "size": "base", "sha256": {}}
    files = {
        store.CHECKPOINT_FILE: base64.b64encode(
            json.dumps(record).encode()
        ).decode()
    }
    about = {
        "model": "foundation",
        "origin": ORIGIN,
        "key": KEY,
        "status": "ok",
        **meta,
    }
    empty = pd.DataFrame()
    return store.StoredFit(about, empty, empty, empty, files)


def _gh(assets: dict[str, Path], calls: list[list[str]], fails: int = 0) -> Any:
    """A `gh` whose release `TAG` holds `assets`, failing `fails` times."""
    left = [fails]

    def run(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if left[0]:
            left[0] -= 1
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 502")
        if cmd[2] == "view":
            out = json.dumps({"assets": [{"name": n} for n in assets]})
            return subprocess.CompletedProcess(cmd, 0, out, "")
        shutil.copyfile(
            assets[cmd[cmd.index("-p") + 1]], cmd[cmd.index("-O") + 1]
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return run


def _asset(tmp_path: Path, stored: store.StoredFit) -> Path:
    """`stored` as a file named for `KEY`, whatever its meta says."""
    made = store.write_fit(tmp_path / "made", stored)
    return Path(shutil.copyfile(made, tmp_path / NAME))


def _add(tmp_path: Path, run: Any) -> tuple[bool, Path]:
    got = round_forecast.add(
        tmp_path / "store", PIN, KEY, run=run, sleep=lambda _: None
    )
    return got, store.store_path(tmp_path / "store", "foundation", ORIGIN, KEY)


def test_the_round_s_forecast_is_put_in_the_store(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    asset = _asset(tmp_path, _stored())
    added, path = _add(tmp_path, _gh({NAME: asset}, calls))
    assert added
    assert path.read_bytes() == asset.read_bytes()
    assert all(c[:2] == ["gh", "release"] for c in calls)
    assert {c[2] for c in calls} == {"view", "download"}


def test_a_failed_request_is_tried_again(tmp_path: Path) -> None:
    asset = _asset(tmp_path, _stored())
    added, _ = _add(tmp_path, _gh({NAME: asset}, [], fails=2))
    assert added


def test_github_out_of_reach_leaves_the_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    added, path = _add(tmp_path, _gh({}, [], fails=99))
    assert not added
    assert not path.exists()
    assert "::warning::" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("stored", "why"),
    [
        (_stored(status="failed", error="out of memory"), "failed"),
        (_stored(key="f" * 16), "key"),
        (_stored(origin="2026-12-13"), "origin"),
        (_stored(model="renewal"), "model"),
        (_stored(tag="checkpoint-finetuned"), "checkpoint-finetuned"),
    ],
)
def test_any_other_file_is_ignored_and_says_why(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stored: store.StoredFit,
    why: str,
) -> None:
    added, path = _add(tmp_path, _gh({NAME: _asset(tmp_path, stored)}, []))
    assert not added
    assert not path.exists()
    out = capsys.readouterr().out
    assert "::warning::" in out
    assert why in out


def test_a_file_that_cannot_be_read_is_ignored(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / NAME
    bad.write_bytes(b"not gzip")
    added, path = _add(tmp_path, _gh({NAME: bad}, []))
    assert not added
    assert not path.exists()
    assert "cannot be read" in capsys.readouterr().out


def test_a_forecast_of_other_code_or_data_is_named_and_not_downloaded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[list[str]] = []
    other = NAME.replace(KEY, "f" * 16)
    added, _ = _add(tmp_path, _gh({other: tmp_path / other}, calls))
    assert not added
    assert [c[2] for c in calls] == ["view"]
    out = capsys.readouterr().out
    assert other in out
    assert KEY in out


def test_the_key_is_the_base_key_round_size_looks_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The key of the round's release at base, whatever size is set, so a
    # forecast put at it is the one `round_size` finds.
    from nowcastfoundation.backends import chronos3 as backend3
    from nowcastfoundation.forecaster import FINETUNED_ENV

    @dataclasses.dataclass
    class Model:
        name: str
        size: str
        release: str

    def build(name: str, _sampler: Any) -> Model:
        import os

        return Model(
            name, backend3.size_setting(), os.environ.get(FINETUNED_ENV, "")
        )

    @dataclasses.dataclass
    class Task:
        vintage: str

    monkeypatch.setattr(store, "build_model", build)
    monkeypatch.setenv(backend3.SIZE_ENV, "tiny")
    monkeypatch.setenv(FINETUNED_ENV, "small")
    monkeypatch.delenv(store.ROUND_ENV, raising=False)
    tasks: Any = {ORIGIN: Task(ORIGIN)}
    key = round_forecast.base_key(tasks, PIN, {}, "c")
    assert key == store.fit_key(
        Model("foundation", "base", TAG),  # type: ignore[arg-type]
        tasks[ORIGIN],
        "c",
    )
    root = tmp_path / "store"
    monkeypatch.setenv(store.ROUND_ENV, PIN)
    assert store.round_size(root, tasks, ORIGIN, {}, "c") == "tiny"
    store.write_fit(root, _stored(key=key))
    assert store.round_size(root, tasks, ORIGIN, {}, "c") == "base"


@pytest.mark.parametrize("pin", ["", ORIGIN, f"={TAG}", f"{ORIGIN}=other"])
def test_a_pin_must_name_an_origin_and_a_round_release(pin: str) -> None:
    with pytest.raises(ValueError, match="origin"):
        round_forecast.split_pin(pin)
