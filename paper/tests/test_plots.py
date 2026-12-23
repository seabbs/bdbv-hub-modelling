import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from paperfigs.dummy import DUMMY_CELLS, dummy_factors, dummy_study
from paperfigs.plots import (
    si_scores_by_factor,
    si_scores_by_location_horizon,
    si_wis_over_time,
)
from paperfigs.schema import STUDIES
from paperfigs.scores import score_forecasts
from paperfigs.style import bar_style, model_order, model_style, point_style


@pytest.fixture(scope="module", params=STUDIES)
def study(request):
    fc, obs = dummy_study(request.param, seed=1, n_samples=20)
    return fc, obs, score_forecasts(fc)


def test_model_style_is_fixed_whatever_else_is_shown() -> None:
    a = model_style("randomwalknowcast", ["randomwalknowcast", "x"])
    b = model_style("randomwalknowcast", ["hub_team_a", "randomwalknowcast"])
    assert a == b


def test_baselines_have_their_own_colours() -> None:
    colours = {
        model_style(m, [])[0]
        for m in ("randomwalk", "randomwalknowcast", "KIT-frozen_baseline")
    }
    assert len(colours) == 3


def test_fine_tuned_and_zero_shot_differ_in_colour_and_dash() -> None:
    # Bars show no dashes, so the main models differ in colour.
    ft = model_style("foundation", [])
    zs = model_style("foundation_zeroshot", [])
    assert ft[0] != zs[0]
    assert ft[1] != zs[1]


def test_unknown_models_get_distinct_styles() -> None:
    models = ["new_a", "new_b"]
    assert model_style("new_a", models) != model_style("new_b", models)


def test_si_figures_render(study) -> None:
    _, _, scores = study
    n_loc = len(scores[["location", "stratum"]].drop_duplicates())
    fig = si_scores_by_location_horizon(scores)
    assert sum(ax.get_visible() for ax in fig.axes) == n_loc
    assert _key_fits(fig)
    plt.close(fig)
    fig = si_wis_over_time(scores)
    assert len(fig.axes) == 2
    assert _key_fits(fig)
    plt.close(fig)


def _key_fits(fig) -> bool:
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    return box.x0 >= 0 and box.x1 <= fig.bbox.x1


def test_si_factor_figure_keeps_every_factor() -> None:
    fc, _ = dummy_study("synthetic", seed=1, n_samples=20)
    scores = score_forecasts(fc)
    factors = dummy_factors(fc, seed=1)
    # Rank delay_q98 exactly as delay_mean, so delay_mean is redundant.
    factors["delay_q98"] = factors["delay_mean"] * 10
    fig = si_scores_by_factor(scores, factors)
    # The SI keeps every grid factor and both delays.
    n = len(DUMMY_CELLS) + 2
    assert len([ax for ax in fig.axes if ax.get_title()]) == n
    assert _key_fits(fig)
    plt.close(fig)


def test_chronos_variants_have_distinct_styles() -> None:
    names = [
        "foundation_zeroshot_complete",
        "foundation_zeroshot",
        "foundation",
    ]
    styles = [model_style(n, []) for n in names]
    assert len({c for c, _ in styles}) == 3
    # Complete data dashed, reporting triangle dotted, fine-tuned solid.
    assert [d for _, d in styles] == ["dashed", "dotted", "solid"]
    # Bars are filled with the model's colour, never hatched.
    bars = [bar_style(n, []) for n in names]
    assert all("hatch" not in b for b in bars)
    assert [b["color"] for b in bars] == [c for c, _ in styles]
    points = [tuple(sorted(point_style(n, []).items())) for n in names]
    assert len(set(points)) == 3
    assert model_order(list(reversed(names))) == names


@pytest.fixture(scope="module")
def germany():
    fc, obs = dummy_study("germany", seed=1, n_samples=5)
    return fc, obs, score_forecasts(fc), pd.Timestamp("2022-02-10")


def _texts(fig) -> str:
    return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)


def test_si_figures_split_by_half(germany) -> None:
    _, _, scores, split = germany
    fig = si_wis_over_time(scores, split=split)
    assert "development | held out" in _texts(fig)
    plt.close(fig)
    one = si_scores_by_location_horizon(scores, split=split)
    none = si_scores_by_location_horizon(scores)
    assert len(one.axes[0].lines) > len(none.axes[0].lines)
    plt.close(one)
    plt.close(none)


@pytest.fixture(scope="module")
def gappy():
    fc, obs = dummy_study("ebola", seed=1, n_samples=5)
    origins = sorted(fc["origin_date"].unique())
    drop = (fc["model"] == "randomwalknowcast") & fc["origin_date"].isin(
        origins[:6]
    )
    fc = fc.loc[~drop]
    return fc, obs, score_forecasts(fc), origins[:6]


def test_missing_origins_break_lines_over_time(gappy) -> None:
    _, _, scores, dropped = gappy
    fig = si_wis_over_time(scores)
    ax = fig.axes[0]
    line = next(ln for ln in ax.get_lines() if ln.get_color() == "#eb6834")
    y = np.asarray(line.get_ydata(), dtype=float)
    assert np.isnan(y).sum() >= len(dropped)
    plt.close(fig)


def test_place_dots_have_a_row_per_place() -> None:
    from paperfigs.plots import si_place_dots

    fc, _ = dummy_study("germany", seed=1, n_samples=5)
    scores = score_forecasts(fc)
    fig = si_place_dots(scores, ["randomwalknowcast", "hub_ensemble"])
    ax = fig.axes[0]
    places = {(loc, st) for loc, st in fc[["location", "stratum"]].to_numpy()}
    assert len(ax.get_yticks()) == len(places)
    plt.close(fig)


def test_rows_of_a_target_keep_that_target_only() -> None:
    from paperfigs.plots import rows_of_target

    df = pd.DataFrame(
        {"model": ["a", "a", "hub"], "target": ["daily", "7day", "7day"]}
    )
    assert list(rows_of_target(df, "daily")["model"]) == ["a"]
    assert len(rows_of_target(df, None)) == 3
    # Tables with no target column hold the hub's target only.
    plain = df.drop(columns="target")
    assert rows_of_target(plain, "daily").empty
    assert len(rows_of_target(plain, "7day")) == 3


def test_germany_has_a_daily_target_si_figure() -> None:
    from paperpipe.outputs import FIGURES

    assert "si-results-daily" in FIGURES["germany"]["si"]


def test_wis_parts_stack_and_fill_as_the_shared_map() -> None:
    # The paper draws WIS parts as the dashboard does: stacked in
    # labels.WIS_PART_STACK order, dispersion solid and the other two
    # hatched opposite ways.
    from nowcasteval.labels import WIS_PART_FILLS, WIS_PART_STACK

    from paperfigs import rows

    handles = rows._part_handles()
    assert [h.get_label().lower() for h in handles] == list(WIS_PART_STACK)
    hatches = {h.get_label().lower(): h.get_hatch() for h in handles}
    assert hatches["dispersion"] is None
    assert hatches["overprediction"] != hatches["underprediction"]
    assert all(
        (hatches[p] is None) == (WIS_PART_FILLS[p] == "solid")
        for p in WIS_PART_STACK
    )
