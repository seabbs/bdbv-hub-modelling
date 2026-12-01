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
    PARTS,
    Shown,
    horizon_part,
    hub_results,
    ours_results,
    pick_shown,
    shared_origins,
)
from paperfigs.rows import CHUNKS, HUB_OURS, OURS, REFERENCE, hub_models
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


def _ahead(scores: pd.DataFrame, models) -> pd.DataFrame:
    """Add forecasts a week past the nowcast date for `models`."""
    late = scores.loc[
        scores["model"].isin(list(models)) & (scores["horizon"] == -7)
    ]
    late = late.assign(
        horizon=7, target_date=late["target_date"] + pd.Timedelta(days=14)
    )
    return pd.concat([scores, late], ignore_index=True)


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


def test_ours_draws_every_model_in_one_panel_per_series(case) -> None:
    study, _, shown = case
    fig = _ours(case)
    # Ebola rounds overlap: only two models' intervals are shaded there.
    banded = ("foundation", REFERENCE) if study == "ebola" else OURS
    for chunk, rows in shown.items():
        for r, row in enumerate(rows):
            ax = _axis(fig, f"forecast:{chunk}:{r}")
            gids = [str(c.get_gid()) for c in ax.get_children()]
            assert gids.count("truth") == 1
            # Every forecast date is on the one time series.
            assert gids.count("origin") == len(row.origins)
            for model in OURS:
                assert gids.count(f"median:{model}") == len(row.origins)
                shaded = any(g.startswith(f"interval:{model}:") for g in gids)
                assert shaded == (model in banded)
            # Medians and intervals only: no sample trajectories.
            assert not any(g.startswith("path:") for g in gids)
    plt.close(fig)


def test_ours_tells_overlaid_models_apart_by_colour_and_dash(case) -> None:
    _, _, shown = case
    fig = _ours(case)
    chunk = next(c for c, rows in shown.items() if rows)
    ax = _axis(fig, f"forecast:{chunk}:0")

    def style(line) -> tuple[str, str]:
        dashes = str(line._unscaled_dash_pattern)
        return mpl.colors.to_hex(line.get_color()), dashes

    drawn = {
        ln.get_gid(): style(ln)
        for ln in ax.lines
        if str(ln.get_gid()).startswith("median:")
    }
    assert len(set(drawn.values())) == len(OURS)
    names = {model_label(m) for m in OURS}
    key = {
        t.get_text(): style(h)
        for h, t in zip(
            fig.legends[0].legend_handles,
            fig.legends[0].get_texts(),
            strict=True,
        )
        if t.get_text() in names
    }
    for model in OURS:
        assert key[model_label(model)] == drawn[f"median:{model}"]
    # Intervals stay light so overlapping models can be read.
    alphas = [
        c.get_alpha()
        for c in ax.collections
        if str(c.get_gid()).startswith("interval:")
    ]
    assert alphas
    assert max(alphas) <= 0.3
    plt.close(fig)


def test_scores_are_split_into_nowcast_and_forecast_horizons() -> None:
    days = pd.DataFrame({"horizon": [-28, 0, 1, 24]})
    weeks = pd.DataFrame({"horizon": [-4, -1, 0, 3]})
    late = ["nowcast", "nowcast", "forecast", "forecast"]
    # Daily horizons up to the nowcast date are nowcasts.
    assert horizon_part(days, "germany").tolist() == late
    assert horizon_part(days, "synthetic").tolist() == late
    # An Ebola round's own week is a forecast.
    assert horizon_part(weeks, "ebola").tolist() == late
    assert PARTS == ("overall", "nowcast", "forecast")


def test_ours_gives_each_score_overall_and_by_part(case) -> None:
    study, data, _ = case
    fig = _ours(case)
    chunk = CHUNKS[study][0]
    scored = {"overall", *horizon_part(data["scores"], study)}
    words = [t.get_text() for t in _texts(fig)]
    for part in PARTS:
        # Named once over the scores and once over the coverage.
        assert words.count(part.capitalize()) == 2
        for metric in ("score", "coverage"):
            gid = f"{metric}:{chunk}:{part}"
            if (metric, part) == ("score", "overall"):
                gid = f"rows:{chunk}"
            ax = _axis(fig, gid)
            # A part without scores keeps its place, empty.
            assert bool(ax.patches) == (part in scored)
    hz = _axis(fig, f"horizon:{chunk}")
    marks = [ln for ln in hz.lines if ln.get_gid() == "split"]
    assert len(marks) == (len(scored) == 3)
    plt.close(fig)


def test_ours_names_the_model_on_each_row_of_scores(case) -> None:
    study, _, _ = case
    fig = _ours(case)
    scored = [c.split(":")[1] for c in _gids(fig, "rows:")]
    assert CHUNKS[study][0] in scored
    for chunk in scored:
        ax = _axis(fig, f"rows:{chunk}")
        names = [t.get_text() for t in ax.get_yticklabels()]
        assert sorted(names) == sorted(model_label(m) for m in OURS)
        # Its bars are in the colour of its name.
        colour = {
            t.get_text(): mpl.colors.to_hex(t.get_color())
            for t in ax.get_yticklabels()
        }
        edges = {
            names[round(p.get_y() + p.get_height() / 2)]: mpl.colors.to_hex(
                p.get_edgecolor()
            )
            for p in ax.patches
        }
        assert edges == colour
        # The relative WIS is written beside each bar.
        beside = {
            names[round(t.xy[1])]: t.get_text()
            for t in ax.texts
            if t.get_gid() in ("relative", "off-scale")
        }
        assert beside[model_label(REFERENCE)] == "1.00"
        assert set(beside) == set(names)
    plt.close(fig)


def test_ours_scores_german_horizons_past_the_nowcast_date() -> None:
    study = "germany"
    data = _study(study)
    shown = pick_shown(
        data["forecasts"], study=study, split=SPLITS[study], national="DE"
    )
    with theme():
        fig = ours_results(
            _ahead(data["scores"], OURS),
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
            split=SPLITS[study],
        )
    for metric in ("score", "coverage"):
        assert _axis(fig, f"{metric}:development:forecast").patches
    hz = _axis(fig, "horizon:development")
    assert [ln for ln in hz.lines if ln.get_gid() == "split"]
    plt.close(fig)


def test_ours_cuts_a_bar_far_beyond_the_other_models() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    poor = sc["model"] == "foundation_zeroshot"
    cols = ["score", "dispersion", "overprediction", "underprediction"]
    sc = sc.assign(**{c: sc[c].where(~poor, sc[c] * 500) for c in cols})
    shown = pick_shown(
        data["forecasts"], study=study, split=SPLITS[study], national="DE"
    )
    with theme():
        fig = ours_results(
            sc,
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
            split=SPLITS[study],
        )
    ax = _axis(fig, "rows:development")
    # The poor model's value is written at the edge of the scale.
    (cut,) = [t for t in ax.texts if t.get_gid() == "off-scale"]
    assert float(cut.get_text()) > ax.get_xlim()[1]
    plt.close(fig)


def test_ours_has_the_comparison_panels_for_both_chunks(case) -> None:
    study, _, _ = case
    fig = _ours(case)
    for chunk in CHUNKS[study]:
        # The first column carries a scored chunk's row names.
        first = {f"rows:{chunk}", f"score:{chunk}:overall"}
        assert first & set(_gids(fig, ""))
        for part in PARTS[1:]:
            assert f"score:{chunk}:{part}" in _gids(fig, "score:")
        for part in PARTS:
            assert f"coverage:{chunk}:{part}" in _gids(fig, "coverage:")
        assert f"horizon:{chunk}" in _gids(fig, "horizon:")
    _assert_plos(fig)
    plt.close(fig)


def test_ours_keys_each_model_once_and_has_no_titles(case) -> None:
    fig = _ours(case)
    # In the figure's one legend.
    assert len(fig.legends) == 1
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    for model in OURS:
        assert key.count(model_label(model)) == 1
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
    gids = sorted(g for g in _gids(fig, "") if f":{second}" in g)
    assert gids == sorted(
        [
            *[f"forecast:{second}:{r}" for r in range(len(shown[first]))],
            f"horizon:{second}",
            *[
                f"{m}:{second}:{p}"
                for m in ("score", "coverage")
                for p in PARTS
            ],
        ]
    )
    empty = [_axis(fig, g) for g in gids]
    for ax in empty:
        assert not ax.lines
        assert not ax.patches
        assert not ax.collections
    assert _gids(fig, f"forecast:{second}")
    _assert_plos(fig)
    plt.close(fig)


def _hub(study: str, data: dict | None = None, **kwargs):
    data = data or _study(study)
    with theme():
        return hub_results(
            data["scores"], study=study, split=SPLITS[study], **kwargs
        )


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_names_every_model_in_each_chunks_rows(study) -> None:
    data = _study(study)
    fig = _hub(study, data)
    models = hub_models(list(data["scores"]["model"].unique()))
    # The German hub's models only nowcast: one Overall column.
    parts = PARTS[:1] if study == "germany" else PARTS
    orders = []
    for chunk in CHUNKS[study]:
        ax = _axis(fig, f"rows:{chunk}")
        names = [t.get_text() for t in ax.get_yticklabels()]
        assert sorted(names) == sorted(model_label(m) for m in models)
        orders.append(names)
        for part in parts[1:]:
            assert f"score:{chunk}:{part}" in _gids(fig, "score:")
        for part in parts:
            assert f"coverage:{chunk}:{part}" in _gids(fig, "coverage:")
    # The chunks' rows are in one order.
    assert orders[0] == orders[1]
    words = [t.get_text() for t in _texts(fig)]
    for chunk in CHUNKS[study]:
        assert chunk.capitalize() in words
    for part in PARTS:
        assert words.count(part.capitalize()) == 2 * (part in parts)
    _assert_plos(fig)
    plt.close(fig)


def test_hub_draws_wis_as_stacked_bars_with_the_relative_wis_beside() -> None:
    study = "germany"
    data = _study(study)
    fig = _hub(study, data)
    ax = _axis(fig, "rows:development")
    models = hub_models(list(data["scores"]["model"].unique()))
    # Three WIS parts a model, told apart by their fill.
    assert len(ax.patches) == 3 * len(models)
    assert len({p.get_hatch() for p in ax.patches}) == 3
    names = [t.get_text() for t in ax.get_yticklabels()]
    beside = {
        names[round(t.xy[1])]: t.get_text()
        for t in ax.texts
        if t.get_gid() in ("relative", "off-scale")
    }
    assert set(beside) == set(names)
    assert beside[model_label(REFERENCE)] == "1.00"
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    for part in ("Underprediction", "Dispersion", "Overprediction"):
        assert part in key
    plt.close(fig)


def test_hub_coverage_is_interval_bars_against_the_nominal_levels() -> None:
    fig = _hub("germany")
    ax = _axis(fig, "coverage:development:overall")
    assert ax.get_xlim() == (0, 1)
    # Ticks at 0, 0.5 and 1 stay apart in a narrow column; the
    # nominal levels are the dashed lines.
    assert list(ax.get_xticks()) == [0.0, 0.5, 1.0]
    nominal = sorted(
        float(ln.get_xdata()[0])
        for ln in ax.lines
        if ln.get_linestyle() == "--"
    )
    assert nominal == [0.5, 0.95]
    models = hub_models(list(_study("germany")["scores"]["model"].unique()))
    # A wide and a narrow interval bar a model.
    assert len(ax.patches) == 2 * len(models)
    plt.close(fig)


def _beside(ax) -> dict[str, str]:
    names = [t.get_text() for t in ax.get_yticklabels()]
    return {
        names[round(t.xy[1])]: t.get_text()
        for t in ax.texts
        if t.get_gid() in ("relative", "off-scale")
    }


def _drawn(fig) -> tuple:
    """The numbers beside the development bars, and every bar's extent."""
    rows = _axis(fig, "rows:development")
    cover = _axis(fig, "coverage:development:overall")
    bars = [
        [tuple(round(v, 9) for v in p.get_bbox().extents) for p in ax.patches]
        for ax in (rows, cover)
    ]
    return _beside(rows), bars


def test_the_german_hub_figure_scores_the_hubs_horizons_alone() -> None:
    # The German hub's models only nowcast: one column, no empty panels.
    study = "germany"
    data = _study(study)
    fig = _hub(study, data)
    for metric in ("score", "coverage"):
        for part in PARTS[1:]:
            assert f"{metric}:development:{part}" not in _gids(fig, metric)
    scored = _drawn(fig)
    plt.close(fig)
    # Our forecasts past the nowcast date are not scored against the hub.
    ahead = _ahead(data["scores"], HUB_OURS)
    fig = _hub(study, data | {"scores": ahead})
    assert _drawn(fig) == scored
    plt.close(fig)
    # The Ebola hub forecasts ahead.
    fig = _hub("ebola")
    assert _axis(fig, "score:development:forecast").patches
    plt.close(fig)


def test_hub_marks_our_models_held_out_of_a_chunk() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    ours = sc["model"].isin(HUB_OURS) & (sc["origin_date"] >= SPLITS[study])
    fig = _hub(study, data | {"scores": sc.loc[~ours]})
    held = [m for m in HUB_OURS if m in set(sc["model"])]
    assert held
    for gid in ("rows:test", "coverage:test:overall"):
        ax = _axis(fig, gid)
        marked = [
            str(p.get_gid()).split(":", 1)[1]
            for p in ax.patches
            if str(p.get_gid()).startswith("heldout:")
        ]
        assert sorted(marked) == sorted(held)
    test = _axis(fig, "rows:test")
    dev = _axis(fig, "rows:development")
    grey = {
        t.get_text(): mpl.colors.to_hex(t.get_color())
        for t in test.get_yticklabels()
    }
    own = {
        t.get_text(): mpl.colors.to_hex(t.get_color())
        for t in dev.get_yticklabels()
    }
    for model in held:
        assert grey[model_label(model)] != own[model_label(model)]
    assert len({grey[model_label(m)] for m in held}) == 1
    # The hub's models are still scored there, without a relative WIS.
    bars = [p for p in test.patches if not str(p.get_gid()).startswith("held")]
    assert bars
    assert not [t for t in test.texts if t.get_gid() == "relative"]
    assert not [
        p for p in dev.patches if str(p.get_gid()).startswith("heldout:")
    ]
    key = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "Held out" in key
    plt.close(fig)


def test_hub_cuts_a_bar_far_beyond_the_others() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    poor = sc["model"] == "hub_team_c"
    cols = ["score", "dispersion", "overprediction", "underprediction"]
    sc = sc.assign(**{c: sc[c].where(~poor, sc[c] * 100) for c in cols})
    fig = _hub(study, data | {"scores": sc})
    ax = _axis(fig, "rows:development")
    (cut,) = [t for t in ax.texts if t.get_gid() == "off-scale"]
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert names[round(cut.xy[1])] == "hub_team_c"
    assert float(cut.get_text()) > 50
    plt.close(fig)


def test_hub_scores_by_the_metric_given(ebola_crps) -> None:
    fig = _hub("ebola", ebola_crps)
    words = [t.get_text() for t in _texts(fig)]
    assert "Relative CRPS" in words
    assert not any("WIS" in w for w in words)
    # Pairwise relative skill: plain bars against 1, the ensemble a row.
    ax = _axis(fig, "rows:development")
    assert [ln for ln in ax.lines if ln.get_gid() == "reference"]
    assert {p.get_hatch() for p in ax.patches} == {None}
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert "Hub ensemble" in names
    plt.close(fig)


def test_hub_without_scores_keeps_its_panels() -> None:
    data = _study("ebola")
    fig = _hub("ebola", data | {"scores": data["scores"].iloc[:0]})
    for chunk in CHUNKS["ebola"]:
        assert f"score:{chunk}:overall" in _gids(fig, "score:")
    _assert_plos(fig)
    plt.close(fig)


def test_shared_origins_keeps_the_dates_the_models_share() -> None:
    days = pd.to_datetime(["2026-11-07", "2026-11-14", "2026-11-21"])
    fc = pd.DataFrame(
        {
            "model": ["a"] * 3 + [REFERENCE] * 3,
            "origin_date": [*days, *days],
        }
    )
    late = fc.loc[(fc["model"] == REFERENCE) | (fc["origin_date"] > days[0])]
    assert set(shared_origins(late)["origin_date"]) == set(days[1:])
    # A model with one round would leave one date: the reference's stay.
    one = fc.loc[(fc["model"] == REFERENCE) | (fc["origin_date"] == days[2])]
    assert set(shared_origins(one)["origin_date"]) == set(days)


def test_pick_shown_draws_two_rounds_whose_forecasts_overlap() -> None:
    fc, _ = dummy_study("ebola", seed=2, n_samples=5)
    rounds = sorted(fc["origin_date"].unique())[:4]
    fc = fc.loc[fc["origin_date"].isin(rounds)]
    # One model joined at the last but one round.
    late = (fc["model"] == "foundation") & (fc["origin_date"] < rounds[2])
    shown = pick_shown(fc.loc[~late], study="ebola", national="CD")
    origins = shown["development"][0].origins
    # The latest round every model forecast, and the one furthest from it.
    assert origins == (pd.Timestamp(rounds[0]), pd.Timestamp(rounds[3]))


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
    assert _gids(figs["hub"], "coverage:development")
    assert _gids(figs["hub"], "coverage:test")
    # The hub's ensemble and ours are drawn against the truth.
    assert _gids(figs["hub"], "forecast:development")
    assert _gids(figs["hub"], "forecast:test")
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
# One panel per simulation, with several cut-offs


def test_pick_shown_gives_a_simulation_one_row_of_cut_offs_apart() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    shown = pick_shown(fc, study="synthetic", seed=1)
    rows = [row for part in shown.values() for row in part]
    assert rows
    assert len({row.location for row in rows}) == len(rows)
    assert any(len(row.origins) > 1 for row in rows)
    days = fc["target_date"] - fc["origin_date"]
    span = days.max() - days.min()
    for row in rows:
        gaps = pd.Series(sorted(row.origins)).diff().dropna()
        # Their forecasts do not overlap.
        assert (gaps > span).all()
    labels = [row.label for row in rows]
    assert len(set(labels)) == len(labels)


def test_pick_shown_draws_the_cut_offs_every_model_forecast() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    fc = fc.loc[fc["model"].isin(["randomwalknowcast", "foundation"])]
    fc = fc.loc[fc["location"] == "sim01"]
    first = fc["origin_date"].min()
    # One model did not forecast the first cut-off.
    gap = (fc["origin_date"] == first) & (fc["model"] == "foundation")
    shown = pick_shown(fc.loc[~gap], study="synthetic", seed=3)
    (row,) = [row for part in shown.values() for row in part]
    assert first not in row.origins
    assert row.origins


def test_synthetic_panels_run_from_eight_weeks_before_the_first_cut_off(
    case,
) -> None:
    study, data, shown = case
    if study != "synthetic":
        pytest.skip("the case studies are drawn on dates")
    fig = _ours(case)
    fc = data["forecasts"]
    ahead = (fc["target_date"] - fc["origin_date"]).max().days / 7
    assert any(shown.values())
    for chunk, rows in shown.items():
        for r, row in enumerate(rows):
            ax = _axis(fig, f"forecast:{chunk}:{r}")
            low, high = ax.get_xlim()
            last = (max(row.origins) - min(row.origins)).days / 7
            # Weeks from the first cut-off, not the whole simulation.
            assert -9 < low <= -8
            assert last + ahead <= high < last + ahead + 1
            cuts = sorted(
                float(ln.get_xdata()[0])
                for ln in ax.lines
                if ln.get_gid() == "origin"
            )
            assert cuts[0] == 0
            assert cuts[-1] == pytest.approx(last)
            truth = next(ln for ln in ax.lines if ln.get_gid() == "truth")
            assert min(truth.get_xdata()) >= -8
    words = [t.get_text() for t in _texts(fig)]
    assert "Weeks from the first cut-off" in words
    plt.close(fig)


def test_forecast_axes_follow_the_truth_not_wide_intervals() -> None:
    study = "ebola"
    fc, obs = dummy_study(study, seed=2, n_samples=40)
    truth = rolling_truth(obs, delay_days=DELAY[study])
    # One model's upper draws run far above the rest.
    wide = (fc["model"] == "foundation") & (fc["sample_id"] > 30)
    fc = fc.assign(value=fc["value"].where(~wide, fc["value"] * 1e3))
    shown = pick_shown(fc, study=study, national="CD", seed=1)
    with theme():
        fig = ours_results(
            score_forecasts(fc), fc, obs, truth, shown, study=study
        )
    ax = _axis(fig, "forecast:development:0")
    seen = max(
        float(max(ln.get_ydata()))
        for ln in ax.lines
        if ln.get_gid() in ("truth", "data", "latest")
    )
    assert ax.get_ylim()[1] <= 2.5 * seen
    plt.close(fig)


def test_chunks_are_columns_and_an_empty_one_is_narrow() -> None:
    study = "germany"
    data = _study(study)
    shown = pick_shown(
        data["forecasts"], study=study, split=SPLITS[study], national="DE"
    )
    kwargs = {"study": study, "split": SPLITS[study]}
    args = (data["forecasts"], data["observations"], data["truth"])
    with theme():
        both = ours_results(data["scores"], *args, shown, **kwargs)
        only = ours_results(
            data["scores"], *args, {**shown, "test": []}, **kwargs
        )
    dev = _axis(both, "forecast:development:0").get_position()
    test = _axis(both, "forecast:test:0").get_position()
    # Side by side, on one count axis.
    assert test.x0 > dev.x1
    assert test.y0 == pytest.approx(dev.y0)
    assert _axis(both, "forecast:test:0").get_ylim() == (
        _axis(both, "forecast:development:0").get_ylim()
    )
    wide = _axis(only, "forecast:development:0").get_position()
    grey = _axis(only, "forecast:test:0").get_position()
    assert grey.width < 0.3 * wide.width
    assert wide.width > dev.width
    for fig in (both, only):
        plt.close(fig)


# --------------------------------------------------------------------------
# The German hub figure draws forecasts


def test_hub_overlays_the_ensemble_and_ours_at_several_dates() -> None:
    study = "germany"
    data = _study(study)
    drawn = ("hub_ensemble", "randomwalknowcast", "foundation")
    pool = data["forecasts"].loc[data["forecasts"]["model"].isin(drawn)]
    shown = pick_shown(pool, study=study, split=SPLITS[study], national="DE")
    fig = _hub(
        study,
        data,
        forecasts=data["forecasts"],
        truth=data["truth"],
        shown=shown,
        drawn=drawn,
        observations=data["observations"],
    )
    ticks = {
        t.get_text(): mpl.colors.to_hex(t.get_color())
        for t in _axis(fig, "rows:development").get_yticklabels()
    }
    for chunk, rows in shown.items():
        assert rows
        for r, row in enumerate(rows):
            assert len(row.origins) > 1
            ax = _axis(fig, f"forecast:{chunk}:{r}")
            gids = [str(c.get_gid()) for c in ax.get_children()]
            assert gids.count("truth") == 1
            for model in drawn:
                assert gids.count(f"median:{model}") == len(row.origins)
            others = set(data["forecasts"]["model"]) - set(drawn)
            assert not any(f"median:{m}" in gids for m in others)
            assert not any(g.startswith("path:") for g in gids)
            # Each model in the colour of its row name.
            for ln in ax.lines:
                gid = str(ln.get_gid())
                if gid.startswith("median:"):
                    name = model_label(gid.split(":", 1)[1])
                    assert mpl.colors.to_hex(ln.get_color()) == ticks[name]
    assert len({ticks[model_label(m)] for m in drawn}) == len(drawn)
    # The score panels stay below.
    assert _gids(fig, "rows:")
    assert _gids(fig, "coverage:")
    _assert_plos(fig)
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


def test_the_legend_fits_the_width_of_the_page(case) -> None:
    fig = _ours(case)
    fig.canvas.draw()
    box = fig.legends[0].get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= fig.bbox.x1
    plt.close(fig)


def test_the_hub_figures_draw_an_ensemble_and_only_ours_in_their_rows() -> None:
    from pathlib import Path

    import yaml

    config = yaml.safe_load(
        (Path(__file__).parents[1] / "workflow/config.yaml").read_text()
    )
    drawn = config["nowcasts"]["hub_drawn"]
    assert set(drawn) == {"germany", "ebola"}
    for models in drawn.values():
        ensemble, *ours = models
        assert ensemble not in HUB_OURS
        # A model of ours that is drawn has a row to be named by.
        assert set(ours) <= set(HUB_OURS)
