from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from bdbvhub.reporting import report

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = Path(__file__).parent / "fixtures"
# nowcast-scores.csv and zone-scores.csv there are score tables without
# samples. Their `log_crps` column is a stand-in set equal to `log_wis`,
# added when the pages moved to CRPS, not a computed score: read it only
# as test input.
"""Score tables for the page tests. They keep no samples, so their
`log_crps` column is a stand-in copied from `log_wis`, not a CRPS score:
read it only as page input."""


def test_release_scores_horizon_is_weeks_from_the_reference_date(
    tmp_path: Path,
) -> None:
    pd.DataFrame(
        {
            "origin": "2026-10-17",
            "target_end_date": ["2026-10-10", "2026-10-17", "2026-10-24"],
        }
    ).to_csv(tmp_path / "nowcast-scores.csv", index=False)
    scores = report._with_horizon(pd.read_csv(tmp_path / "nowcast-scores.csv"))
    assert scores["horizon"].tolist() == [-2, -1, 0]
    assert set(scores["vintage"]) == {"2026-10-17"}


def test_each_deploy_s_scores_reach_the_score_history(tmp_path: Path) -> None:
    # The score history reads these files from every deploy.
    from nowcasteval import score_history

    res, fig = tmp_path / "results", tmp_path / "figures"
    res.mkdir()
    for name in ("nowcast-scores", "zone-scores"):
        shutil.copy(FIXTURES / f"{name}.csv", res)
    energy = pd.DataFrame(
        columns=["model", "target", "origin", "truth_vintage", "scale"]
    )
    for name in ("nowcast-energy", "zone-energy"):
        energy.to_csv(res / f"{name}.csv", index=False)
    real = pd.DataFrame({"location": ["CD"], "location_name": ["DRC"]})
    names = ["randomwalk", "randomwalknowcast"]
    report._score_summaries(fig, res, real, names)
    deploys = list(score_history.current_deploys(fig, "a" * 40, "2026-12-01"))
    assert "latest" in {d[3] for d in deploys}
    history = score_history.history(deploys)
    assert set(names) <= set(history["model"])
