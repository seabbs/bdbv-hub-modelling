"""The fine-tuned model's copula fitted ahead (`chronos-copula`) and read
by the round's nowcast (`nowcast --copula`)."""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from bdbvhub.cli import main

ROOT = Path(__file__).resolve().parents[3]
FIT = {"rho": 0.3, "s": 0.5, "n_origins": 7}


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


def _fitted(seen: list) -> object:
    def fit_copula(model, task):  # type: ignore[no-untyped-def]
        seen.append((model.name, str(task.vintage), str(task.reference_date)))
        return dict(FIT)

    return fit_copula


@pytest.mark.slow
@pytest.mark.usefixtures("in_root", "fake_checkpoint")
def test_the_copula_is_fitted_ahead_and_read_by_the_nowcast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nowcastfoundation import forecaster as foundation

    seen: list = []
    monkeypatch.setattr(foundation, "fit_copula", _fitted(seen))
    monkeypatch.setenv(foundation.QUANTILE_CACHE_ENV, str(tmp_path / "q"))
    out = tmp_path / "copula"
    args = ["--model", "foundation", "--vintage", "2026-10-24"]
    assert main(["chronos-copula", *args, "--out", str(out)]) == 0
    record = json.loads((out / "copula.json").read_text())
    ((name, vintage, reference),) = seen
    assert (name, vintage) == ("foundation", "2026-10-24")
    assert record["fit"] == FIT
    assert record["model"] == "foundation"
    assert record["vintage"] == vintage
    assert record["reference_date"] == reference
    assert set(record["sha256"]) == set(foundation.ADAPTER_FILES)
    # The checkpoint's quantile folder, which the fit store keeps.
    code, weights = record["quantiles"].split("/")
    assert len(code) == len(weights) == 16

    # The nowcast of that task draws by the stored fit and forecasts no
    # earlier release.
    def zeros(groups, horizon, n, _seed, coupling=None, **_):  # type: ignore[no-untyped-def]
        assert coupling == FIT
        return [
            np.zeros((n, np.atleast_2d(g["target"]).shape[0], horizon))
            for g in groups
        ]

    def refitted(*_):  # type: ignore[no-untyped-def]
        raise AssertionError("an earlier release was forecast")

    monkeypatch.setattr(foundation, "chronos_sampler", zeros)
    monkeypatch.setattr(foundation.FoundationModel, "_past_blocks", refitted)
    sub = tmp_path / "ft"
    copula = ["--copula", str(out / "copula.json")]
    assert main(["nowcast", *args, *copula, "--out", str(sub)]) == 0
    assert json.loads((sub / "copula.json").read_text()) == FIT
