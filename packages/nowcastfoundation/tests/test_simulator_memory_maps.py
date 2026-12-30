"""A batch drops its compiled programs before they fill the memory maps."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from nowcastfoundation.simulator import batch


def test_programs_are_dropped_before_each_simulation(monkeypatch):
    seen: list[str] = []

    def simulate(*_, **__):
        seen.append("simulated")
        raise ValueError("drawn again")

    monkeypatch.setattr("jax.clear_caches", lambda: seen.append("dropped"))
    monkeypatch.setattr(
        "nowcastrenewal.simulation.outbreak.simulate_outbreak", simulate
    )
    monkeypatch.setattr(batch, "_strata", lambda _: pd.DataFrame())
    grid = {"factors": {"trajectory": ["flat"]}}
    job = SimpleNamespace(key=(1,), design={}, vals={})
    batch._run_joint(SimpleNamespace(grid=grid, seed=1, draws=1), [job, job])
    assert seen == ["dropped", "simulated"] * 2
