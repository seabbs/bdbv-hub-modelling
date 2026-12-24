"""Serve this model on Hugging Face Inference Endpoints.

A request gives a reporting triangle, a row for each date and a column for
each reporting delay, with null where a count is not in yet:

    {"inputs": {"dates": ["2026-08-01", "2026-08-08", ...],
                "counts": {"Place": [[40, 30, 20, 10], ..., [44, null, ...]]}},
     "parameters": {"horizon": 2, "quantile_levels": [0.1, 0.5, 0.9]}}

The answer has a row for each place, date and quantile level. The model is
loaded with `nowcastfoundation`, as PEFT alone drops its attention biases.
"""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from nowcastfoundation import checkpoints, forecaster


class EndpointHandler:
    """Nowcast and forecast reporting triangles with the model beside this."""

    def __init__(self, path: str = "") -> None:
        import torch

        settings = json.loads((Path(path) / "settings.json").read_text())
        repo = f"seabbs/chronos-3-{settings['size']}-nowcast"
        held = forecaster.hub_checkpoint(
            repo, forecaster.checkpoint_spec(settings)
        )
        self.model = checkpoints.FineTunedChronos(
            held, forecaster.finetuned_adapter(held)
        )
        self.device = os.environ.get("DEVICE") or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def __call__(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """Answer one request."""
        given = data["inputs"]
        options = data.get("parameters") or {}
        dates = pd.to_datetime(given["dates"])
        triangles = {
            place: pd.DataFrame(rows, index=dates, dtype=float)
            for place, rows in given["counts"].items()
        }
        out = checkpoints.forecast_triangle(
            triangles,
            horizon=options.get("horizon", 0),
            model=self.model,
            quantile_levels=options.get("quantile_levels"),
            device=self.device,
        )
        out["reference"] = out["reference"].dt.strftime("%Y-%m-%d")
        rows: list[dict[str, Any]] = json.loads(out.to_json(orient="records"))
        return rows
