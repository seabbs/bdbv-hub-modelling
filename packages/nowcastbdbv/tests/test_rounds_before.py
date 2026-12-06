"""The development backtest forecasts only the rounds before a cut."""

from types import SimpleNamespace

import pytest

from nowcastbdbv import backtest as bdbv_bt


def _tasks(*vintages: str) -> list[SimpleNamespace]:
    return [SimpleNamespace(vintage=v) for v in vintages]


def test_only_the_releases_of_earlier_rounds_are_kept() -> None:
    # 2026-11-24 (a Tuesday) feeds round 2026-11-29, before the cut; the
    # Wednesday after, 2026-11-25, feeds round 2026-12-06, from it.
    tasks = _tasks("2026-11-18", "2026-11-24", "2026-11-25", "2026-12-02")
    kept = bdbv_bt.rounds_before(tasks, "2026-12-05")
    assert [t.vintage for t in kept] == ["2026-11-18", "2026-11-24"]


def test_without_a_cut_every_release_is_kept() -> None:
    tasks = _tasks("2026-11-18", "2026-12-02")
    assert bdbv_bt.rounds_before(tasks, None) == tasks


def test_the_development_backtest_forecasts_only_earlier_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _tasks("2026-11-18", "2026-11-25")
    monkeypatch.setattr(bdbv_bt, "development_tasks", lambda *_a, **_k: tasks)
    ran: list[str] = []

    def run(models, tasks, fits, learnt):
        ran.extend(t.vintage for t in tasks)

    monkeypatch.setattr(bdbv_bt, "run_forecasts", run)
    bdbv_bt.run_development([], None, None, None, before="2026-12-05")
    assert ran == ["2026-11-18"]
    ran.clear()
    bdbv_bt.run_development([], None, None, None)
    assert ran == ["2026-11-18", "2026-11-25"]
