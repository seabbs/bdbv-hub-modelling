"""The German report's nowcast panels from a run's scored checkpoints."""

import csv
import gzip
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "german_report.py"
SEVEN = ("0.025", "0.1", "0.25", "0.5", "0.75", "0.9", "0.975")


def _script():
    spec = importlib.util.spec_from_file_location("german_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _quantiles(path, model):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["model", "location", "target_end_date", "quantile", "value"]
    cols += ["truth", "truth_vintage"]
    with gzip.open(path, "wt") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for i, q in enumerate(SEVEN):
            w.writerow(
                {
                    "model": model,
                    "location": "DE",
                    "target_end_date": "2022-02-01",
                    "quantile": q,
                    "value": 8.0 + i,
                    "truth": 10.0,
                    "truth_vintage": "2022-03-01",
                }
            )


def test_each_checkpoint_folder_is_drawn_as_its_own_run(tmp_path):
    report = _script()
    units = tmp_path / "germany-days"
    _quantiles(units / "n10" / "2022-01-25.csv.gz", "foundation")
    names = {"n10": "smoke n10"}
    body, _ = report.fans({"n10": units / "n10"}, tmp_path / "out", names)
    assert "No forecasts to draw" not in body
    data = json.loads(
        (tmp_path / "out" / "data" / "germany" / "DE.json").read_text()
    )
    assert "n10" in data["series"]


def test_the_baseline_label_keeps_only_the_baseline_s_rows():
    # A smaller size's report reads randomwalknowcast from base's
    # reference unit, whose zero-shot rows are base's, not the run's.
    import pandas as pd

    gr = _script()
    s = pd.DataFrame({"model": ["randomwalknowcast", "foundation_zeroshot"]})
    assert gr.label_rows(s, gr.BASELINE)["model"].tolist() == [gr.BASELINE]
    assert gr.label_rows(s, gr.ZERO_SHOT)["model"].tolist() == list(s["model"])


def test_a_checkpoint_trained_on_the_dates_says_so(tmp_path):
    report = _script()
    units = tmp_path / "germany-days"
    _quantiles(units / "n10" / "2022-01-25.csv.gz", "foundation")
    names = {"n10": "smoke n10, trained on these dates"}
    body, _ = report.fans({"n10": units / "n10"}, tmp_path / "out", names)
    # Its bars take the note, apart from its name and size.
    assert '"note": "trained on these dates"' in body.replace('":"', '": "')
    assert "smoke n10 n10" in body
