"""The nowcast figures overlay every model on one series a panel."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from nowcasteval.labels import model_label

from paperfigs.dummy import dummy_study
from paperfigs.overlay import (
    INTERVAL,
    forecast_quantiles,
    nowcast_overlay,
    overlay_quantiles,
)
from paperfigs.rows import OURS
from paperfigs.truth import rolling_truth


@pytest.fixture(scope="module")
def germany():
    fc, obs = dummy_study("germany", seed=1, n_samples=5)
    return fc, obs, rolling_truth(obs, delay_days=40)


def _rows(fc: pd.DataFrame, n: int = 2):
    origins = [pd.Timestamp(o) for o in sorted(fc["origin_date"].unique())[:n]]
    return [(o, "DE", "all", f"{o:%-d %b %Y}") for o in origins]


def _panels(fig):
    return [ax for ax in fig.axes if str(ax.get_gid()).startswith("panel:")]


def test_each_panel_overlays_every_model_on_one_series(germany) -> None:
    fc, obs, truth = germany
    fig = nowcast_overlay(fc, obs, truth, OURS, _rows(fc), sharey=True)
    panels = _panels(fig)
    assert len(panels) == 2
    for ax in panels:
        gids = [str(line.get_gid()) for line in ax.lines]
        medians = [g.split(":", 1)[1] for g in gids if g.startswith("median:")]
        # One median per model, in the fixed order, on the same axes as
        # the truth and the data as of the origin.
        assert medians == list(OURS)
        assert gids.count("truth") == 1
        assert gids.count("data") == 1
    plt.close(fig)


def test_models_are_named_once_in_a_key_and_nowhere_else(germany) -> None:
    fc, obs, truth = germany
    fig = nowcast_overlay(fc, obs, truth, OURS, _rows(fc))
    names = [model_label(m) for m in OURS]
    assert len(fig.legends) == 1
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    assert key[2:] == names
    assert fig._suptitle is None
    for ax in _panels(fig):
        assert ax.get_title() == ""
        assert ax.get_legend() is None
        texts = {t.get_text() for t in ax.texts}
        assert not texts & set(names)
    plt.close(fig)


def test_the_key_fits_the_width_of_the_page(germany) -> None:
    fc, obs, truth = germany
    fig = nowcast_overlay(fc, obs, truth, OURS, _rows(fc))
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= fig.bbox.x1
    plt.close(fig)


def test_panels_are_lettered_and_labelled_by_origin_or_place(germany) -> None:
    fc, obs, truth = germany
    rows = [*_rows(fc), (_rows(fc)[0][0], "DE", "80+", "DE, 80+")]
    fig = nowcast_overlay(fc, obs, truth, OURS, rows, ncol=2)
    panels = _panels(fig)
    assert len(panels) == 3
    for ax, letter, row in zip(panels, "ABC", rows, strict=True):
        assert [t.get_text() for t in ax.texts] == [letter, row[3]]
    plt.close(fig)


def test_models_without_forecasts_are_left_out_of_a_panel(germany) -> None:
    fc, obs, truth = germany
    fig = nowcast_overlay(
        fc.loc[fc["model"] != "foundation"], obs, truth, OURS, _rows(fc, 1)
    )
    gids = {str(line.get_gid()) for line in _panels(fig)[0].lines}
    assert "median:foundation" not in gids
    assert "median:randomwalknowcast" in gids
    plt.close(fig)


def test_quantiles_are_the_median_and_the_90_percent_interval(germany) -> None:
    fc, _, _ = germany
    origin = fc["origin_date"].min()
    one = fc.loc[
        (fc["model"] == "randomwalknowcast")
        & (fc["location"] == "DE")
        & (fc["stratum"] == "all")
        & (fc["origin_date"] == origin)
    ]
    q = overlay_quantiles(one)
    assert INTERVAL == (0.05, 0.95)
    assert list(q.columns) == ["lower", "median", "upper"]
    assert (q["lower"] <= q["median"]).all()
    assert (q["median"] <= q["upper"]).all()
    assert overlay_quantiles(one.iloc[:0]).empty


def test_overlay_fits_the_journals_page_and_type(germany) -> None:
    fc, obs, truth = germany
    fig = nowcast_overlay(fc, obs, truth, OURS, _rows(fc, 3), sharey=True)
    assert fig.get_figwidth() == 7.5
    assert fig.get_figheight() <= 8.75
    sizes = {
        t.get_fontsize()
        for t in fig.findobj(plt.Text)
        if t.get_text().strip() and t.get_visible()
    }
    assert min(sizes) >= 8
    assert max(sizes) <= 12
    plt.close(fig)


def test_forecast_quantiles_takes_any_named_levels(germany) -> None:
    fc, _, _ = germany
    one = fc.loc[
        (fc["model"] == "randomwalknowcast")
        & (fc["location"] == "DE")
        & (fc["stratum"] == "all")
        & (fc["origin_date"] == fc["origin_date"].min())
    ]
    levels = {"median": 0.5, "lo": 0.25, "hi": 0.75}
    q = forecast_quantiles(one, levels)
    assert list(q.columns) == list(levels)
    assert (q["lo"] <= q["median"]).all()
    assert (q["median"] <= q["hi"]).all()
    pd.testing.assert_series_equal(
        q["median"], overlay_quantiles(one)["median"]
    )
    assert list(forecast_quantiles(one.iloc[:0], levels).columns) == list(
        levels
    )
