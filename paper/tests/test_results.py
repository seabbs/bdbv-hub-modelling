"""Results figures: forecasts against the truth over the model comparison."""

from __future__ import annotations

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.text import Text
from nowcasteval.labels import model_label

from paperfigs.dummy import dummy_study
from paperfigs.results import (
    HEIGHT_IN,
    SCORE_PANELS,
    Shown,
    hub_results,
    ours_results,
    pick_shown,
)
from paperfigs.rows import CHUNKS, OURS, hub_models
from paperfigs.scores import score_forecasts
from paperfigs.style import TYPE, WIDTH_IN, theme
from paperfigs.truth import rolling_truth

SPLITS = {
    "synthetic": None,
    "germany": pd.Timestamp("2022-02-10"),
    "ebola": pd.Timestamp("2025-12-06"),
}
DELAY = {"synthetic": 28, "germany": 40, "ebola": 42}
NATIONAL = {"germany": "DE", "ebola": "CD"}


def _study(study: str) -> dict:
    fc, obs = dummy_study(study, seed=2, n_samples=20)
    truth = rolling_truth(obs, delay_days=DELAY[study])
    return {
        "forecasts": fc,
        "observations": obs,
        "truth": truth,
        "scores": score_forecasts(fc),
    }


@pytest.fixture(scope="module", params=["synthetic", "germany", "ebola"])
def case(request):
    study = request.param
    data = _study(study)
    shown = pick_shown(
        data["forecasts"],
        study=study,
        split=SPLITS[study],
        national=NATIONAL.get(study),
        seed=1,
    )
    return study, data, shown


@pytest.fixture(scope="module")
def ebola_crps():
    data = _study("ebola")
    data["scores"] = score_forecasts(data["forecasts"], samples="crps")
    return data


def _ours(case, **kwargs):
    study, data, shown = case
    with theme():
        return ours_results(
            data["scores"],
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
            split=SPLITS[study],
            **kwargs,
        )


def _gids(fig, prefix: str) -> list[str]:
    return [
        str(ax.get_gid())
        for ax in fig.axes
        if str(ax.get_gid()).startswith(prefix)
    ]


def _axis(fig, gid: str):
    return next(ax for ax in fig.axes if ax.get_gid() == gid)


def _texts(fig) -> list[Text]:
    return [
        t for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()
    ]


def _assert_plos(fig) -> None:
    """No titles, PLOS width and height, and text at the paper's sizes."""
    width, height = fig.get_size_inches()
    assert width == pytest.approx(WIDTH_IN)
    assert height <= HEIGHT_IN
    assert fig._suptitle is None
    assert all(ax.get_title() == "" for ax in fig.axes)
    sizes = {round(t.get_fontsize(), 1) for t in _texts(fig)}
    assert sizes <= {TYPE["text"], TYPE["letter"]}


def test_pick_shown_gives_each_chunk_its_series(case) -> None:
    study, data, shown = case
    first, second = CHUNKS[study]
    assert set(shown) == {first, second}
    assert shown[first]
    for chunk, rows in shown.items():
        for row in rows:
            assert isinstance(row, Shown)
            assert row.origins
            fc = data["forecasts"]
            at = fc.loc[
                (fc["location"] == row.location)
                & (fc["stratum"] == row.stratum)
                & fc["origin_date"].isin(row.origins)
            ]
            assert not at.empty, chunk
    if study in NATIONAL:
        assert shown[first][0].location == NATIONAL[study]
    if SPLITS[study] is not None:
        assert all(
            o < SPLITS[study] for row in shown[first] for o in row.origins
        )
        assert all(
            o >= SPLITS[study] for row in shown[second] for o in row.origins
        )


def test_ours_draws_a_forecast_panel_per_model_and_series(case) -> None:
    _, _, shown = case
    fig = _ours(case)
    for chunk, rows in shown.items():
        for r in range(len(rows)):
            for model in OURS:
                ax = _axis(fig, f"forecast:{chunk}:{r}:{model}")
                gids = [str(c.get_gid()) for c in ax.get_children()]
                assert gids.count("truth") == 1
                assert any(g.startswith("median:") for g in gids)
                assert any(g.startswith("interval:") for g in gids)
    plt.close(fig)


def test_ours_has_the_comparison_panels_for_both_chunks(case) -> None:
    study, _, _ = case
    fig = _ours(case)
    for chunk in CHUNKS[study]:
        for key in SCORE_PANELS:
            assert f"score:{chunk}:{key}" in _gids(fig, "score:")
    _assert_plos(fig)
    plt.close(fig)


def test_ours_names_each_model_once_and_has_no_titles(case) -> None:
    fig = _ours(case)
    words = [t.get_text().replace("\n", " ") for t in _texts(fig)]
    for model in OURS:
        assert words.count(model_label(model)) == 1
    assert len(fig.legends) == 1
    key = {t.get_text() for t in fig.legends[0].get_texts()}
    assert not key & {model_label(m) for m in OURS}
    plt.close(fig)


def test_ours_marks_both_chunks_and_leaves_an_empty_one_blank(case) -> None:
    study, data, shown = case
    first, second = CHUNKS[study]
    fig = _ours(case)
    words = [t.get_text() for t in _texts(fig)]
    assert first.capitalize() in words
    assert second.capitalize() in words
    plt.close(fig)
    # A development build has no second chunk: its panels stay, empty.
    only = {first: shown[first], second: []}
    scores = data["scores"]
    if SPLITS[study] is not None:
        scores = scores.loc[scores["origin_date"] < SPLITS[study]]
    with theme():
        fig = ours_results(
            scores,
            data["forecasts"],
            data["observations"],
            data["truth"],
            only,
            study=study,
            split=SPLITS[study],
        )
    empty = [
        _axis(fig, g)
        for g in [*_gids(fig, f"forecast:{second}"), *_gids(fig, "score:")]
        if f":{second}" in g
    ]
    assert empty
    for ax in empty:
        assert not ax.lines
        assert not ax.patches
        assert not ax.collections
    assert _gids(fig, f"forecast:{second}")
    _assert_plos(fig)
    plt.close(fig)


def test_ours_draws_trajectories_for_sample_forecasts() -> None:
    study = "ebola"
    data = _study(study)
    shown = pick_shown(
        data["forecasts"], study=study, split=None, national="CD", seed=1
    )
    with theme():
        fig = ours_results(
            data["scores"],
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
        )
    ax = _axis(fig, "forecast:development:0:randomwalknowcast")
    paths = [ln for ln in ax.lines if str(ln.get_gid()).startswith("path:")]
    assert paths
    plt.close(fig)


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_rows_name_every_model_once(study) -> None:
    data = _study(study)
    with theme():
        fig = hub_results(data["scores"], study=study, split=SPLITS[study])
    names = [t.get_text() for t in _axis(fig, "rows").get_yticklabels()]
    models = hub_models(list(data["scores"]["model"].unique()))
    assert sorted(names) == sorted(model_label(m) for m in models)
    words = [t.get_text() for t in _texts(fig)]
    for name in names:
        assert words.count(name) == 1
    for chunk in CHUNKS[study]:
        assert f"horizon:{chunk}" in _gids(fig, "horizon:")
    assert _gids(fig, "level:")
    assert len(_gids(fig, "coverage_")) == 2
    _assert_plos(fig)
    plt.close(fig)


def test_hub_marks_chunks_filled_and_open() -> None:
    data = _study("germany")
    with theme():
        fig = hub_results(
            data["scores"], study="germany", split=SPLITS["germany"]
        )
    ax = _axis(fig, "rows")
    dots = [ln for ln in ax.lines if ln.get_marker() == "o"]
    filled = [
        mpl.colors.same_color(d.get_markerfacecolor(), d.get_markeredgecolor())
        for d in dots
    ]
    assert any(filled)
    assert not all(filled)
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    assert key[:2] == ["Development", "Test"]
    plt.close(fig)


def test_hub_scores_by_the_metric_given(ebola_crps) -> None:
    with theme():
        fig = hub_results(ebola_crps["scores"], study="ebola")
    words = [t.get_text() for t in _texts(fig)]
    assert "Relative CRPS" in words
    assert not any("WIS" in w for w in words)
    plt.close(fig)


def test_hub_draws_the_ensemble_and_ours_against_the_truth(
    ebola_crps,
) -> None:
    data = ebola_crps
    drawn = ("hub_ensemble", "randomwalknowcast", "foundation")
    places = [("CD", "all", "National"), ("CD-KS", "all", "CD-KS")]
    with theme():
        fig = hub_results(
            data["scores"],
            data["forecasts"],
            data["truth"],
            study="ebola",
            split=SPLITS["ebola"],
            places=places,
            drawn=drawn,
            horizon=1,
        )
    panels = _gids(fig, "forecast:")
    # A panel per place and chunk.
    assert len(panels) == len(places) * len(CHUNKS["ebola"])
    for gid in panels:
        ax = _axis(fig, gid)
        gids = [str(c.get_gid()) for c in ax.get_children()]
        assert gids.count("truth") == 1
        for model in drawn:
            assert f"median:{model}" in gids
        others = set(data["forecasts"]["model"]) - set(drawn)
        assert not any(f"median:{m}" in gids for m in others)
    # The drawn models are told apart by the colour of their row names.
    ticks = {
        t.get_text(): t.get_color()
        for t in _axis(fig, "rows").get_yticklabels()
    }
    colours = {ticks[model_label(m)] for m in drawn}
    assert len(colours) == len(drawn)
    _assert_plos(fig)
    plt.close(fig)


def test_hub_without_scores_keeps_its_panels() -> None:
    data = _study("ebola")
    with theme():
        fig = hub_results(data["scores"].iloc[:0], study="ebola")
    assert _gids(fig, "horizon:")
    _assert_plos(fig)
    plt.close(fig)


# --------------------------------------------------------------------------
# In the pipeline and the paper


def _pipeline(study: str, **kwargs):
    from pathlib import Path

    import yaml

    from paperpipe.outputs import _figures

    config = yaml.safe_load(
        (Path(__file__).parents[1] / "workflow/config.yaml").read_text()
    )
    data = _study(study)
    places = data["forecasts"]["location"].unique()
    locations = pd.DataFrame({"location": places, "delay_days": DELAY[study]})
    with theme():
        return _figures(
            study,
            data["forecasts"],
            data["observations"],
            data["scores"],
            locations,
            SPLITS[study],
            data["truth"],
            config["nowcasts"],
            "randomwalknowcast",
            **kwargs,
        )


def test_the_pipeline_draws_forecasts_in_the_german_results() -> None:
    figs = _pipeline("germany")
    assert _gids(figs["results"], "forecast:development")
    assert _gids(figs["results"], "forecast:test")
    assert _gids(figs["results"], "score:test")
    assert _gids(figs["hub"], "horizon:")
    assert _gids(figs["hub"], "level:")
    for fig in figs.values():
        plt.close(fig)


def test_the_pipeline_scores_the_ebola_hub_figure_by_the_fair_crps(
    ebola_crps,
) -> None:
    figs = _pipeline("ebola", crps_scores=ebola_crps["scores"])
    hub = figs["hub"]
    words = [t.get_text() for t in _texts(hub)]
    assert "Relative CRPS" in words
    # The hub's ensemble and ours are drawn against the truth.
    assert _gids(hub, "forecast:")
    # The main figure is on the fair CRPS, so the SI has no second one.
    assert "si-hub-crps" not in figs
    assert "si-hub-energy" in figs
    for fig in figs.values():
        plt.close(fig)


def test_the_main_text_has_no_tables_and_the_si_has_them() -> None:
    from pathlib import Path

    paper = Path(__file__).parents[1]
    main = (paper / "main.qmd").read_text()
    si = (paper / "si.qmd").read_text()
    assert "#tbl-" not in main
    assert "@tbl-" not in main
    assert "include build/tables" not in main
    for study in ("synthetic", "germany", "ebola"):
        assert si.count(f"{{#tbl-{study}-breakdown}}") == 1
        include = f"{{{{< include build/tables/main/{study}-breakdown.md >}}}}"
        assert si.count(include) == 1


def test_the_summary_says_how_many_dates_have_truth(tmp_path) -> None:
    from paperpipe.outputs import score_tables
    from paperpipe.summary import study_summary

    data = _study("ebola")
    places = data["forecasts"]["location"].unique()
    locations = pd.DataFrame({"location": places, "delay_days": 42})
    main = tmp_path / "main"
    score_tables("ebola", data["scores"], locations, main, tmp_path / "si")
    scored = pd.read_csv(main / "ebola-scored.csv")
    n = data["scores"]["target_date"].nunique()
    assert scored["target_dates"].tolist() == [n]
    meta = {"study": "ebola", "source": "dummy"}
    table = pd.read_csv(main / "ebola-scores.csv")
    assert study_summary(meta, table, dates=scored)["truth_dates"] == n
    assert study_summary(meta, table)["truth_dates"] == "pending"


def test_pick_shown_prefers_simulations_every_model_forecast() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    fc = fc.loc[fc["model"].isin(["randomwalknowcast", "foundation"])]
    sims = sorted(fc["location"].unique())
    # Only two simulations have both models' forecasts.
    partial = fc["location"].isin(sims[2:]) & (fc["model"] == "foundation")
    shown = pick_shown(fc.loc[~partial], study="synthetic", seed=3, n_series=2)
    assert {row.location for row in shown["validation"]} == set(sims[:2])


# --------------------------------------------------------------------------
# One cut-off per synthetic panel


def test_pick_shown_gives_a_synthetic_row_one_cut_off() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    shown = pick_shown(fc, study="synthetic", seed=1)
    rows = [row for part in shown.values() for row in part]
    assert rows
    assert all(len(row.origins) == 1 for row in rows)
    labels = [row.label for part in shown.values() for row in part]
    assert len(set(labels)) == len(labels)


def test_pick_shown_fills_rows_from_simulations_every_model_forecast() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    fc = fc.loc[fc["model"].isin(["randomwalknowcast", "foundation"])]
    fc = fc.loc[fc["location"].isin(["sim01", "sim02"])]
    # Only one simulation has both models' forecasts.
    partial = (fc["location"] == "sim02") & (fc["model"] == "foundation")
    shown = pick_shown(fc.loc[~partial], study="synthetic", seed=3)
    rows = [row for part in shown.values() for row in part]
    assert len(rows) == 3
    assert {row.location for row in rows} == {"sim01"}
    assert len({row.origins for row in rows}) == 3


def test_synthetic_panels_run_from_eight_weeks_before_the_cut_off(
    case,
) -> None:
    study = case[0]
    if study != "synthetic":
        pytest.skip("the case studies are drawn on dates")
    fig = _ours(case)
    panels = [_axis(fig, g) for g in _gids(fig, "forecast:")]
    panels = [ax for ax in panels if ax.lines]
    assert panels
    limits = {tuple(round(v, 6) for v in ax.get_xlim()) for ax in panels}
    assert len(limits) == 1
    low, high = limits.pop()
    assert -9 < low <= -8
    assert 3 <= high < 4
    starts = []
    for ax in panels:
        truth = next(ln for ln in ax.lines if ln.get_gid() == "truth")
        starts.append(min(truth.get_xdata()))
        # Each panel has one cut-off.
        assert [ln.get_gid() for ln in ax.lines].count("origin") == 1
    # The truth starts before the forecasts (week -4) where there is any.
    assert min(starts) <= -5
    words = [t.get_text() for t in _texts(fig)]
    assert "Weeks from the cut-off" in words
    plt.close(fig)


def test_forecast_axes_follow_intervals_not_single_trajectories() -> None:
    study = "ebola"
    fc, obs = dummy_study(study, seed=2, n_samples=40)
    truth = rolling_truth(obs, delay_days=DELAY[study])
    # One trajectory of every forecast runs far above the rest.
    spike = fc["sample_id"] == fc["sample_id"].max()
    fc = fc.assign(value=fc["value"].where(~spike, fc["value"] * 1e3))
    shown = pick_shown(fc, study=study, national="CD", seed=1)
    with theme():
        fig = ours_results(
            score_forecasts(fc), fc, obs, truth, shown, study=study
        )
    ax = _axis(fig, "forecast:development:0:randomwalknowcast")
    paths = [ln for ln in ax.lines if str(ln.get_gid()).startswith("path:")]
    origins = [ln.get_gid() for ln in ax.lines].count("origin")
    assert len(paths) == 10 * origins
    upper = max(
        float(p.vertices[:, 1].max())
        for c in ax.collections
        if str(c.get_gid()).startswith("interval:")
        for p in c.get_paths()
    )
    assert ax.get_ylim()[1] <= 1.1 * upper
    plt.close(fig)


# --------------------------------------------------------------------------
# The hub figure's key and axes


def test_hub_key_names_only_the_chunks_drawn(ebola_crps) -> None:
    with theme():
        fig = hub_results(ebola_crps["scores"], study="ebola")
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Development" in key
    assert "Test" not in key
    plt.close(fig)


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_ticks_are_labelled_round_ratios_and_nominal_levels(study) -> None:
    data = _study(study)
    with theme():
        fig = hub_results(data["scores"], study=study, split=SPLITS[study])
    fig.canvas.draw()
    ratios = [_axis(fig, g) for g in ["rows", *_gids(fig, "level:")]]
    assert len({tuple(ax.get_xlim()) for ax in ratios}) == 1
    for ax in ratios:
        assert ax.get_xscale() == "log"
        low, high = ax.get_xlim()
        ticks = [t for t in ax.get_xticks() if low <= t <= high]
        assert 1.0 in ticks
        assert set(ticks) <= {
            0.01,
            0.02,
            0.05,
            0.1,
            0.2,
            0.5,
            1,
            2,
            5,
            10,
            20,
            50,
            100,
        }
        assert not ax.xaxis.get_minorticklocs().size
    for gid in _gids(fig, "coverage_"):
        ax = _axis(fig, gid)
        nominal = float(gid.split("_")[1]) / 100
        assert list(ax.get_xticks()) == [0.0, nominal]
        assert ax.get_xlim()[0] <= 0.0
        assert ax.get_xlim()[1] >= 1.0
    for ax in [*ratios, *[_axis(fig, g) for g in _gids(fig, "coverage_")]]:
        low, high = ax.get_xlim()
        for tick in ax.xaxis.get_major_ticks():
            if low <= tick.get_loc() <= high:
                assert tick.label1.get_visible()
                assert tick.label1.get_text()
    plt.close(fig)


def test_the_summary_says_which_horizons_are_scored(tmp_path) -> None:
    from paperpipe.outputs import score_tables
    from paperpipe.summary import study_summary

    data = _study("ebola")
    scores = data["scores"].loc[data["scores"]["horizon"].isin([-3, -2])]
    places = data["forecasts"]["location"].unique()
    locations = pd.DataFrame({"location": places, "delay_days": 42})
    main = tmp_path / "main"
    score_tables("ebola", scores, locations, main, tmp_path / "si")
    scored = pd.read_csv(main / "ebola-scored.csv")
    meta = {"study": "ebola", "source": "dummy"}
    table = pd.read_csv(main / "ebola-scores.csv")
    summary = study_summary(meta, table, dates=scored)
    assert summary["scored_horizons"] == "\N{MINUS SIGN}3 to \N{MINUS SIGN}2"
    assert study_summary(meta, table)["scored_horizons"] == "pending"


def test_pick_shown_draws_a_lower_series_every_model_forecast() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    fc = fc.loc[fc["model"].isin(["randomwalknowcast", "foundation"])]
    # One simulation with a national series and a place, where one model
    # forecast only the place.
    names = {"sim01": "s1_CD", "sim02": "s1_CD-01"}
    fc = fc.loc[fc["location"].isin(list(names))]
    fc = fc.assign(location=fc["location"].map(names))
    gap = (fc["location"] == "s1_CD") & (fc["model"] == "foundation")
    shown = pick_shown(fc.loc[~gap], study="synthetic", seed=1, n_series=1)
    (row,) = [row for part in shown.values() for row in part]
    assert row.location == "s1_CD-01"
    assert row.label == "Simulation 1 (place)"
    # With every model's national forecast, the national series is drawn.
    shown = pick_shown(fc, study="synthetic", seed=1, n_series=1)
    (row,) = [row for part in shown.values() for row in part]
    assert row.location == "s1_CD"
    assert row.label == "Simulation 1"
