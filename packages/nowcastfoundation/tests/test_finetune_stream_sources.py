"""Validation loss of the fine-tune by source."""

import pytest

from nowcastfoundation.finetune import stream as fs


def test_validation_loss_is_reported_by_source(monkeypatch):
    blocks = [
        {"source": s, "value": v}
        for s, v in [
            ("weekly", 1.0),
            ("daily", 2.0),
            ("weekly", 3.0),
            ("3day", 4.0),
            ("weekly", 5.0),
        ]
    ]

    def mean_value(_model, blocks, _batch_size):
        return sum(b["value"] for b in blocks) / len(blocks)

    monkeypatch.setattr(fs, "validation_loss", mean_value)
    assert fs.validation_by_source(None, blocks, 8) == {
        "3day": 4.0,
        "daily": 2.0,
        "weekly": 3.0,
    }
    # The first `n` blocks of each source.
    assert fs.validation_by_source(None, blocks, 8, n=2)["weekly"] == 2.0


def test_layouts_are_drawn_at_their_shares(monkeypatch):
    import numpy as np

    monkeypatch.setattr(fs.ft, "SOURCES", tuple(fs.ft.SOURCE_SHARES))
    assert set(fs.ft.SOURCE_SHARES) == {"daily", "weekly", "3day"}
    # The shares are scaled to sum to one over the sources a run takes.
    total = sum(fs.ft.SOURCE_SHARES.values())
    rng = np.random.default_rng(0)
    draws = [f"1-0001-{i:02d}" for i in range(10)]
    picks = [s for _ in range(200) for _, s, _ in fs.snapshots(draws, rng)]
    for source, share in fs.ft.SOURCE_SHARES.items():
        assert picks.count(source) / len(picks) == pytest.approx(
            share / total, abs=0.01
        )


@pytest.mark.parametrize(
    "sources", [("daily", "weekly", "3day"), ("weekly", "daily"), ("3day",)]
)
def test_settings_record_every_runs_sources(sources):
    # Each run's settings name its sources, whichever they are, so the
    # settings hash and the model card's expected input follow them.
    assert fs.source_settings(sources) == {"sources": list(sources)}
