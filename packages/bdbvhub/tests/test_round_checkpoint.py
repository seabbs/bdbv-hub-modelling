"""The fine-tuned submission's forecast, made once by the fit store.

At the open round's origin the fit store fits `foundation` with the
round's own checkpoint release (`store.ROUND_ENV`), fits its copula in
the same forecast, and keeps the checkpoint and the copula beside the
forecast. The submission reads that stored forecast (`fit-store unpack
--current-only`, `nowcast --stored`) and never forecasts.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import hashlib
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import pytest

from bdbvhub.cli import main
from bdbvhub.store import store
from nowcastbdbv.data.zones import load_zone_data
from nowcasteval.backtest import BacktestConfig
from nowcastfoundation import forecaster as foundation
from nowcastfoundation.backends import chronos3 as backend3
from nowcastfoundation.forecaster import FoundationModel
from nowcastutils.base import NATIONAL, ForecastTask

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "tests" / "fixtures" / "data"
ROUND = "2026-12-19"
TAG = f"{foundation.HUB_RELEASE_PREFIX}{ROUND}"
SAME = f"{foundation.HUB_RELEASE_PREFIX}2027-01-02"
"""A round's release of the main run's checkpoint."""
FIT = {"rho": 0.72, "s": 0.21, "n_origins": 7}


@pytest.fixture
def tasks(
    target: pd.DataFrame,
    delays: pd.DataFrame,
    daily: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, ForecastTask]:
    return store.origin_tasks(
        target, delays, config, daily, load_zone_data(DATA)
    )


def _release(where: Path, spec: str, adapter: bytes) -> None:
    """Write a fake checkpoint release of `spec` at `where`."""
    if where.exists():
        return
    where.mkdir(parents=True)
    files = {
        "adapter_model.safetensors": adapter,
        "adapter_config.json": b"{}",
        "settings.json": json.dumps({"hash": spec}).encode(),
    }
    for name, data in files.items():
        (where / name).write_bytes(data)
    (where / "sha256sums.txt").write_text(
        "".join(
            f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()
        )
    )


@pytest.fixture
def releases(fake_checkpoint: str) -> Path:
    """The round's release of its own checkpoint, `SAME`, and the small
    run's release, `checkpoint-<FALLBACK_SIZE>-finetuned`."""
    root = Path(urlparse(foundation.FINETUNED_URL).path)
    _release(root / TAG, "roundround01", b"round")
    small = (
        f"{foundation.RUN_RELEASE_PREFIX}{store.FALLBACK_SIZE}"
        f"{foundation.SIZE_RUN_SUFFIX}"
    )
    _release(root / small, "smallsmall01", b"small")
    if not (root / SAME).exists():
        shutil.copytree(root / f"checkpoint-{fake_checkpoint}", root / SAME)
    foundation.resolve_checkpoint.cache_clear()
    return root


@dataclasses.dataclass
class Tuned:
    """A stand-in for `foundation`: its checkpoint, a flat forecast."""

    checkpoint: Any = dataclasses.field(
        default_factory=foundation.finetuned_checkpoint
    )
    name: str = "foundation"
    size: str = dataclasses.field(default_factory=backend3.size_setting)
    copula_fit: dict[str, Any] | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    calls: list[str] = dataclasses.field(
        default_factory=list, repr=False, compare=False
    )

    def forecast(self, task: ForecastTask) -> pd.DataFrame:
        from nowcastutils import base

        self.copula_fit = dict(FIT)
        return base._REGISTRY["flat"].factory().forecast(task)


def _make() -> FoundationModel:
    # Typed as Chronos-3's builders are, so `own_national` holds.
    return Tuned()  # type: ignore[return-value]


@pytest.fixture
def tuned(flat_model: str, monkeypatch: pytest.MonkeyPatch) -> str:
    # `Tuned` forecasts as the registered stand-in, `flat_model`.
    del flat_model
    from nowcastutils import base

    monkeypatch.setitem(
        base._REGISTRY,
        "foundation",
        base.ModelSpec("foundation", _make, "Stand-in.", fitted=True),
    )
    monkeypatch.setattr(store, "code_digest", lambda *_: "c")
    return "foundation"


def _file(stored: store.StoredFit, name: str) -> Any:
    return json.loads(base64.b64decode(stored.files[name]))


@pytest.mark.usefixtures("releases")
def test_the_open_round_s_origin_keys_the_round_s_checkpoint(
    tuned: str, tasks: dict[str, ForecastTask], monkeypatch: pytest.MonkeyPatch
) -> None:
    newest = sorted(tasks)[-1]
    keys = store.current_keys(tasks, [tuned], {}, "c")
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={TAG}")
    pinned = store.current_keys(tasks, [tuned], {}, "c")
    assert pinned[(tuned, newest)] != keys[(tuned, newest)]
    # Every other origin keeps the main run's checkpoint.
    assert {k: v for k, v in pinned.items() if k[1] != newest} == {
        k: v for k, v in keys.items() if k[1] != newest
    }
    with store.round_pin(tuned, newest):
        assert store.build_model(tuned, {}).checkpoint.tag == TAG
    with store.round_pin(tuned, sorted(tasks)[0]):
        assert store.build_model(tuned, {}).checkpoint.tag != TAG
    # The pin is the run's again afterwards.
    assert os.environ[foundation.FINETUNED_ENV] == "latest"
    # A round's release of the main run's checkpoint keeps the key.
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={SAME}")
    assert store.current_keys(tasks, [tuned], {}, "c") == keys


@pytest.mark.usefixtures("releases")
def test_only_the_submitted_model_is_pinned(
    flat_model: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    newest = sorted(tasks)[-1]
    keys = store.current_keys(tasks, [flat_model], {}, "c")
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={TAG}")
    assert store.current_keys(tasks, [flat_model], {}, "c") == keys
    assert store.ROUND_MODELS == ("foundation",)


@pytest.mark.usefixtures("releases")
def test_the_stored_forecast_keeps_its_checkpoint_and_copula(
    tuned: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from bdbvhub.submission.fitting import COPULA_FILE, STORED_FORECASTS

    newest = sorted(tasks)[-1]
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={TAG}")
    keys = store.current_keys(tasks, [tuned], {}, "c")
    with store.round_pin(tuned, newest):
        stored = store.forecast_fit(tuned, tasks[newest], {}, "c")
    assert stored.meta["status"] == "ok"
    assert stored.meta["key"] == keys[(tuned, newest)]
    checkpoint = _file(stored, store.CHECKPOINT_FILE)
    assert checkpoint["tag"] == TAG
    assert checkpoint["hash"] == "roundround01"
    assert checkpoint["size"] == backend3.SIZE
    assert set(checkpoint["sha256"]) == set(foundation.ADAPTER_FILES)
    assert _file(stored, COPULA_FILE) == FIT
    root = tmp_path / "store"
    store.write_fit(root, stored)
    out = tmp_path / "fit"
    state, _ = store.unpack(root, keys, tuned, newest, out, current_only=True)
    assert state == "ok"
    rows = pd.read_csv(out / STORED_FORECASTS)
    assert NATIONAL in set(rows["location"])
    assert json.loads((out / store.CHECKPOINT_FILE).read_text()) == checkpoint
    assert json.loads((out / COPULA_FILE).read_text()) == FIT


@pytest.mark.usefixtures("releases")
def test_another_checkpoint_s_forecast_is_never_unpacked(
    tuned: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    newest = sorted(tasks)[-1]
    root = tmp_path / "store"
    # The main run's checkpoint's forecast, stored before the round's
    # release.
    store.write_fit(root, store.forecast_fit(tuned, tasks[newest], {}, "c"))
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={TAG}")
    keys = store.current_keys(tasks, [tuned], {}, "c")
    out = tmp_path / "fit"
    state, found = store.unpack(
        root, keys, tuned, newest, out, current_only=True
    )
    assert (state, found) == ("missing", None)
    assert not out.exists()
    # Without --current-only the older forecast stands in, as for the
    # docs.
    assert store.unpack(root, keys, tuned, newest, out)[0] == "ok"


@pytest.fixture
def in_root(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        "bdbvhub.submission.hub.run_date",
        lambda *_: dt.date(2026, 8, 1),
    )
    old = Path.cwd()
    os.chdir(ROOT)
    yield
    os.chdir(old)


def _written(out: Path) -> pd.DataFrame:
    (path,) = out.rglob("*.csv")
    return pd.read_csv(path)


@pytest.mark.usefixtures("in_root", "releases")
def test_the_submission_writes_the_stored_forecast_and_never_forecasts(
    tuned: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    origin, ref = "2026-10-24", "2026-10-31"
    monkeypatch.setenv(store.ROUND_ENV, f"{origin}={TAG}")
    root = tmp_path / "store"
    pair = ["--model", tuned, "--origin", origin]
    assert main(["fit-store", "fit", "--store", str(root), *pair]) == 0
    fit_dir = tmp_path / "fit"
    unpack = [
        "fit-store", "unpack", "--store", str(root), *pair,
        "--current-only", "--out", str(fit_dir),
    ]  # fmt: skip
    assert main(unpack) == 0

    def boom(*_: object) -> None:
        raise AssertionError("the submission forecast")

    monkeypatch.setattr(Tuned, "forecast", boom)
    sub = tmp_path / "sub"
    nowcast = [
        "nowcast", "--model", tuned, "--stored", str(fit_dir),
        "--vintage", origin, "--reference-date", ref, "--out", str(sub),
    ]  # fmt: skip
    assert main(nowcast) == 0
    table = _written(sub)
    assert NATIONAL in set(table["location"])
    assert set(table["reference_date"]) == {ref}
    checkpoint = json.loads((sub / "checkpoint.json").read_text())
    assert checkpoint["tag"] == TAG
    # Which checkpoint made it, base or the small one, with its hash.
    assert checkpoint["size"] == backend3.SIZE
    assert checkpoint["hash"] == "roundround01"
    assert set(checkpoint["sha256"]) == set(foundation.ADAPTER_FILES)
    source = json.loads((sub / "copula-source.json").read_text())
    assert source["source"] == "store"
    assert source["fit"] == FIT
    assert source["checkpoint"] == TAG
    assert source["vintage"] == origin
    # Under another round's pin the stored forecast is of another
    # checkpoint, so none is unpacked (exit 3).
    monkeypatch.setenv(store.ROUND_ENV, f"{origin}={SAME}")
    assert main([*unpack[:-1], str(tmp_path / "other")]) == 3


@pytest.mark.usefixtures("releases")
def test_a_small_size_never_loads_the_round_s_release(
    tuned: str, tasks: dict[str, ForecastTask], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The round's release is the HPC's base checkpoint: at a small size
    # the model loads its own run's checkpoint at every origin.
    newest = sorted(tasks)[-1]
    monkeypatch.setenv(backend3.SIZE_ENV, store.FALLBACK_SIZE)
    keys = store.current_keys(tasks, [tuned], {}, "c")
    monkeypatch.setenv(store.ROUND_ENV, f"{newest}={TAG}")
    assert store.current_keys(tasks, [tuned], {}, "c") == keys
    with store.round_pin(tuned, newest):
        assert store.build_model(tuned, {}).checkpoint.tag != TAG


def test_the_fallback_size_is_a_small_size() -> None:
    assert store.FALLBACK_SIZE in ("tiny", "mini")


@pytest.mark.usefixtures("releases")
def test_the_round_falls_back_to_the_small_size_only_without_base(
    tuned: str,
    tasks: dict[str, ForecastTask],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    newest = sorted(tasks)[-1]
    root = tmp_path / "store"
    pin = f"{newest}={TAG}"

    def size() -> str:
        return store.round_size(root, tasks, newest, {}, "c")

    def stored_at(at: str, round_pin: str = pin) -> store.StoredFit:
        monkeypatch.setenv(backend3.SIZE_ENV, at)
        monkeypatch.setenv(store.ROUND_ENV, round_pin)
        with store.round_pin(tuned, newest):
            made = store.forecast_fit(tuned, tasks[newest], {}, "c")
        assert made.meta["status"] == "ok"
        # The submission's own size setting does not change the answer.
        monkeypatch.setenv(backend3.SIZE_ENV, store.FALLBACK_SIZE)
        return made

    # Nothing stored: the small size.
    monkeypatch.setenv(store.ROUND_ENV, pin)
    assert size() == store.FALLBACK_SIZE
    # The small forecast alone, as CI's fit store makes it: still small.
    store.write_fit(root, stored_at(store.FALLBACK_SIZE))
    assert size() == store.FALLBACK_SIZE
    # A base forecast of another checkpoint than the round's: small.
    store.write_fit(root, stored_at(backend3.SIZE, ""))
    monkeypatch.setenv(store.ROUND_ENV, pin)
    assert size() == store.FALLBACK_SIZE
    # A failed base forecast of the round's checkpoint: small.
    base = stored_at(backend3.SIZE)
    store.write_fit(root, store.failed(base.meta, RuntimeError("oom")))
    assert size() == store.FALLBACK_SIZE
    # The HPC's base forecast of the round's checkpoint: base.
    store.write_fit(root, base)
    assert size() == backend3.SIZE
    # With no round release there is no base forecast of the round.
    monkeypatch.setenv(store.ROUND_ENV, "")
    assert size() == store.FALLBACK_SIZE


@pytest.mark.usefixtures("releases")
def test_round_size_prints_the_size_to_submit_at(
    tuned: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    origin = "2026-10-24"
    root = tmp_path / "store"
    monkeypatch.setenv(store.ROUND_ENV, f"{origin}={TAG}")
    args = ["fit-store", "round-size", "--store", str(root)]
    args += ["--origin", origin]
    assert main(args) == 0
    assert capsys.readouterr().out.strip() == store.FALLBACK_SIZE
    monkeypatch.setenv(backend3.SIZE_ENV, backend3.SIZE)
    fit = ["fit-store", "fit", "--store", str(root), "--model", tuned]
    assert main([*fit, "--origin", origin]) == 0
    capsys.readouterr()
    monkeypatch.setenv(backend3.SIZE_ENV, store.FALLBACK_SIZE)
    assert main(args) == 0
    assert capsys.readouterr().out.strip() == backend3.SIZE


def test_the_code_of_a_stored_forecast_keys_only_its_models() -> None:
    walk = store._fit_functions(ROOT, "randomwalk")
    tuned = store._fit_functions(ROOT, "foundation")
    assert len(tuned) > len(walk)
    assert walk == store._fit_functions(ROOT)
