"""A batch drops its compiled programs before they fill the memory maps."""

from __future__ import annotations

import pytest

from nowcastfoundation.simulator import batch


@pytest.fixture
def cleared(monkeypatch):
    """Count the times JAX's compiled programs are dropped."""
    calls: list[int] = []
    monkeypatch.setattr("jax.clear_caches", lambda: calls.append(1))
    return calls


def _host(tmp_path, monkeypatch, maps: int, limit: int) -> None:
    (tmp_path / "maps").write_text("a line\n" * maps)
    (tmp_path / "limit").write_text(f"{limit}\n")
    monkeypatch.setattr(batch, "MAPS", tmp_path / "maps")
    monkeypatch.setattr(batch, "MAP_LIMIT", tmp_path / "limit")


@pytest.mark.parametrize(("maps", "times"), [(49, 0), (51, 1)])
def test_programs_are_dropped_past_half_the_limit(
    tmp_path, monkeypatch, cleared, maps, times
):
    _host(tmp_path, monkeypatch, maps, 100)
    batch._free_programs()
    assert len(cleared) == times


def test_a_host_without_the_limit_keeps_them(tmp_path, monkeypatch, cleared):
    monkeypatch.setattr(batch, "MAPS", tmp_path / "none")
    monkeypatch.setattr(batch, "MAP_LIMIT", tmp_path / "none")
    batch._free_programs()
    assert not cleared


def test_a_batch_checks_before_each_simulation(monkeypatch):
    seen: list[int] = []
    monkeypatch.setattr(batch, "_free_programs", lambda: seen.append(1))
    monkeypatch.setattr(batch, "generator", _stop)
    with pytest.raises(RuntimeError, match="reached"):
        batch._run_joint(_Fake(), [_Fake()])
    assert seen == [1]


class _Fake:
    grid: dict = {}
    seed = 1
    key = (1,)


def _stop(*_):
    raise RuntimeError("reached")
