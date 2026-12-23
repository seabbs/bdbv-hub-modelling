"""The docs site's settings (`docs/site.toml`): the score baseline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bdbvhub.compare import load_comparison_config
from bdbvhub.reporting import report
from bdbvhub.reporting.site import load_site_config, site_baseline, site_models
from nowcastbdbv import zones
from nowcasteval import plots

ROOT = Path(__file__).parents[3]


def test_the_site_scores_against_randomwalknowcast() -> None:
    assert load_site_config().baseline == "randomwalknowcast"
    assert site_baseline() == "randomwalknowcast"


def test_a_site_config_sets_the_baseline(tmp_path: Path) -> None:
    path = tmp_path / "site.toml"
    path.write_text('[scores]\nbaseline = "renewal"\n')
    assert load_site_config(path).baseline == "renewal"


def test_axis_labels_name_the_baseline() -> None:
    assert plots._metric_label("relative_crps", site_baseline()) == (
        "CRPS relative to randomwalknowcast"
    )
    assert plots._metric_label("crps", None) == "Mean CRPS"
    with pytest.raises(ValueError, match="needs the baseline"):
        plots._metric_label("relative_crps", None)


def test_comparisons_and_zones_use_randomwalknowcast() -> None:
    assert load_comparison_config().baseline == "randomwalknowcast"
    assert zones.ZONE_BASELINE == "randomwalknowcast"


def test_the_site_shows_one_chronos_model() -> None:
    from bdbvhub.reporting.site import site_models

    names = [
        "randomwalk",
        "renewal",
        "foundation",
        "foundation_zeroshot",
        "foundation_zeroshot_complete",
        # A Chronos model added later is hidden too.
        "foundation_de",
    ]
    assert site_models(names) == [
        "randomwalk",
        "renewal",
        "foundation",
    ]


def test_a_site_config_sets_the_shown_models(tmp_path: Path) -> None:
    path = tmp_path / "site.toml"
    path.write_text(
        '[scores]\nbaseline = "randomwalk"\n'
        '[models]\nhide = ["renewal*"]\nshow = ["renewalsp"]\n'
    )
    cfg = load_site_config(path)
    assert cfg.shows("renewalsp")
    assert not cfg.shows("renewal")
    assert cfg.shows("randomwalk")


def test_the_pages_list_only_shown_models() -> None:
    assert "foundation_zeroshot" not in report._page_models()
    assert "randomwalknowcast" in report._page_models()


def test_hidden_models_leave_the_germany_page(tmp_path: Path) -> None:
    from nowcastgermany import reporting as germany

    pd.DataFrame(
        {
            "model": ["foundation_zeroshot", "foundation"],
            "origin": ["2021-12-01", "2021-12-01"],
        }
    ).to_csv(tmp_path / "scores.csv.gz", index=False)
    got = germany._read(tmp_path, ("scores.csv.gz",), site_models)
    assert got is not None
    assert list(got["model"]) == ["foundation"]
