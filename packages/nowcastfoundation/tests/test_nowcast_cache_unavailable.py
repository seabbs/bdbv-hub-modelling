"""A nowcast that cannot be made is kept as such in the nowcast cache.

The CPU jobs that fit the baselinenowcast models' nowcasts before a GPU
job forecasts (`FoundationModel.prime_nowcast`) keep a task the model
cannot take as a marker beside the nowcasts, so the GPU job skips it with
the same error rather than fitting it again on its own CPUs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nowcastfoundation import forecaster as fc
from nowcastutils.base import ModelUnavailableError


def test_an_unavailable_nowcast_is_not_fitted_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(fc.BASELINENOWCAST_CACHE_ENV, str(tmp_path))
    monkeypatch.setattr(fc, "nowcast_key", lambda *_a: "k")
    fits: list[str] = []

    def draws(_tri, _places, _task, stream):
        fits.append(stream)
        raise ModelUnavailableError("no walk spread")

    monkeypatch.setattr(fc, "baselinenowcast_draws", draws)
    fc.clear_nowcasts()
    with pytest.raises(ModelUnavailableError, match="no walk spread"):
        fc.cached_nowcast(None, (), None, "m", prime=True)
    assert fits == ["m"]
    assert [p.name for p in tmp_path.iterdir()] == ["k.unavailable"]
    # Another process reads the marker: the same error, no fit.
    with pytest.raises(ModelUnavailableError, match="no walk spread"):
        fc.cached_nowcast(None, (), None, "m")
    assert fits == ["m"]


def test_with_no_cache_folder_an_unavailable_nowcast_keeps_no_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(fc.BASELINENOWCAST_CACHE_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fc, "nowcast_key", lambda *_a: "k")

    def draws(*_a):
        raise ModelUnavailableError("no walk spread")

    monkeypatch.setattr(fc, "baselinenowcast_draws", draws)
    for _ in range(2):
        with pytest.raises(ModelUnavailableError):
            fc.cached_nowcast(None, (), None, "m")
    assert list(tmp_path.iterdir()) == []
