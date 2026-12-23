"""The handler Hugging Face Inference Endpoints runs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("torch")

from nowcastfoundation.endpoint import handler


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = {"size": "tiny", "hash": "abc", "series_bias": {"per": "x"}}
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    seen = SimpleNamespace(asked=None, given=None)

    def held(repo: str, revision: str) -> SimpleNamespace:
        seen.asked = (repo, revision)
        return SimpleNamespace(hash=revision)

    def forecast(triangles, **options):
        seen.given = (triangles, options)
        day = pd.Timestamp("2026-08-15")
        return pd.DataFrame(
            {"place": ["A"], "reference": [day], "value": [3.0]}
        )

    monkeypatch.setattr(handler.forecaster, "hub_checkpoint", held)
    monkeypatch.setattr(
        handler.forecaster, "finetuned_adapter", lambda _: tmp_path
    )
    monkeypatch.setattr(handler.checkpoints, "forecast_triangle", forecast)
    return handler.EndpointHandler(str(tmp_path)), seen


def test_it_loads_the_checkpoint_it_is_published_with(served) -> None:
    _, seen = served
    assert seen.asked == ("seabbs/chronos-3-tiny-nowcast", "slots-abc")


def test_a_request_is_read_as_a_triangle_and_answered_as_json(served) -> None:
    serve, seen = served
    request = {
        "inputs": {
            "dates": ["2026-08-01", "2026-08-08"],
            "counts": {"A": [[4, 2], [5, None]]},
        },
        "parameters": {"horizon": 1, "quantile_levels": [0.5]},
    }
    answer = serve(json.loads(json.dumps(request)))
    triangles, options = seen.given
    assert triangles["A"].iloc[0].tolist() == [4, 2]
    assert pd.isna(triangles["A"].iloc[1, 1])
    assert (options["horizon"], options["quantile_levels"]) == (1, [0.5])
    assert json.loads(json.dumps(answer)) == [
        {"place": "A", "reference": "2026-08-15", "value": 3.0}
    ]
