"""Results figures: forecasts against the truth over the model comparison."""

from __future__ import annotations

import itertools

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.text import Text
from nowcasteval.labels import NEUTRAL, model_label

from paperfigs.dummy import dummy_study
from paperfigs.overlay import forecast_quantiles
from paperfigs.results import (
    _UNITS,
    COUNT_SCALE,
    HEIGHT_IN,
    PARTS,
    SCORE_PANELS,
    Shown,
    _stand_ins,
    horizon_part,
    hub_results,
    ours_results,
    pick_shown,
    shared_origins,
)
from paperfigs.rows import (
    CHUNKS,
    HUB_OURS,
    OURS,
    REFERENCE,
    hub_models,
    hub_rows,
    location_level,
    row_colour,
)
from paperfigs.scores import (
    STUDY_COVERAGE,
    common_rows,
    pairwise_scores,
    relative_scores,
    score_forecasts,
)
from paperfigs.style import INK, TYPE, WIDTH_IN, theme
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


def _letters(fig) -> list[str]:
    words = [t.get_text() for t in _texts(fig)]
    return [w for w in words if len(w) == 1 and w.isalpha()]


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


def _model_key(fig):
    """The figure's legend of models and lines, not a row's key."""
    return next(k for k in fig.legends if k.get_gid() != "group-key")


def _group_key(fig) -> list[str]:
    (key,) = [k for k in fig.legends if k.get_gid() == "group-key"]
    return [t.get_text() for t in key.get_texts()]


def _bars(ax, prefix: str = "bar:") -> dict[str, object]:
    return {
        str(p.get_gid()): p
        for p in ax.patches
        if str(p.get_gid()).startswith(prefix)
    }


def _stand_in_axes(fig) -> list[str]:
    return [
        str(ax.get_gid())
        for ax in fig.axes
        if ax.patch.get_gid() == "placeholder"
        or any(p.get_gid() == "placeholder" for p in ax.patches)
    ]


def _development(case, **kwargs):
    """The figure of a development build: nothing for the second chunk."""
    study, data, shown = case
    first, second = CHUNKS[study]
    scores = data["scores"]
    if SPLITS[study] is not None:
        scores = scores.loc[scores["origin_date"] < SPLITS[study]]
    with theme():
        return ours_results(
            scores,
            data["forecasts"],
            data["observations"],
            data["truth"],
            {first: shown[first], second: []},
            study=study,
            split=SPLITS[study],
            **kwargs,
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
    study = case[0]
    names = {model_label(m, study) for m in OURS}
    legend = _model_key(fig)
    key = {
        t.get_text(): style(h)
        for h, t in zip(legend.legend_handles, legend.get_texts(), strict=True)
        if t.get_text() in names
    }
    for model in OURS:
        assert key[model_label(model, study)] == drawn[f"median:{model}"]
    # Each model is keyed once.
    words = [t.get_text() for t in legend.get_texts()]
    for model in OURS:
        assert words.count(model_label(model, study)) == 1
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


# --------------------------------------------------------------------------
# The score panels: one row of four, a bar per part in each model's row


def test_ours_has_four_score_panels_sharing_the_model_names(case) -> None:
    study, _, _ = case
    fig = _ours(case)
    assert SCORE_PANELS == ("natural", "log", "coverage", "bias")
    axes = [_axis(fig, f"score:{panel}") for panel in SCORE_PANELS]
    # Side by side, in one row.
    boxes = [ax.get_position() for ax in axes]
    assert all(b.y0 == pytest.approx(boxes[0].y0) for b in boxes)
    assert all(a.x1 < b.x0 for a, b in itertools.pairwise(boxes))
    # The model names once, at the left: a group of rows per chunk.
    names = [t.get_text() for t in axes[0].get_yticklabels()]
    assert names == [model_label(m, study) for m in OURS] * len(CHUNKS[study])
    for ax in axes[1:]:
        assert not any(t.get_text() for t in ax.get_yticklabels())
    _assert_plos(fig)
    plt.close(fig)


def test_ours_groups_a_bar_per_part_of_the_horizons_in_each_row(case) -> None:
    study, data, _ = case
    fig = _ours(case)
    chunk = CHUNKS[study][0]
    scored = {"overall", *horizon_part(data["scores"], study)}
    for panel in SCORE_PANELS:
        bars = _bars(_axis(fig, f"score:{panel}"))
        for model in OURS:
            for part in PARTS:
                gid = f"bar:{chunk}:{part}:{model}"
                # A part without scores leaves its slot empty.
                assert (gid in bars) == (part in scored), gid
        mine = [
            bars[f"bar:{chunk}:{part}:{REFERENCE}"]
            for part in PARTS
            if part in scored
        ]
        # Side by side within the row, told apart by shade.
        tops = [p.get_y() for p in mine]
        assert tops == sorted(tops)
        assert len(set(tops)) == len(tops)
        shades = {mpl.colors.to_hex(p.get_facecolor()) for p in mine}
        assert len(shades) == len(mine)
    # The shades are keyed beside the panels that use them.
    assert _group_key(fig) == [p.capitalize() for p in PARTS]
    plt.close(fig)


def test_relative_wis_is_drawn_on_the_natural_and_the_log_scale(case) -> None:
    study, data, _ = case
    fig = _ours(case)
    chunk = CHUNKS[study][0]
    sc = data["scores"]
    if SPLITS[study] is not None:
        sc = sc.loc[sc["origin_date"] < SPLITS[study]]
    rel = relative_scores(
        sc.loc[sc["model"].isin(OURS)], baseline=REFERENCE
    ).set_index("model")
    for panel, column in (("natural", "rel_score"), ("log", "rel_log_score")):
        ax = _axis(fig, f"score:{panel}")
        assert ax.get_xscale() == "log"
        low, high = ax.get_xlim()
        assert low < 1 < high
        bars = _bars(ax)
        for model in OURS:
            bar = bars[f"bar:{chunk}:overall:{model}"]
            # From 1 to the model's relative WIS.
            assert bar.get_x() == pytest.approx(1)
            end = bar.get_x() + bar.get_width()
            assert end == pytest.approx(rel.loc[model, column])
    labels = {p: _axis(fig, f"score:{p}").get_xlabel() for p in SCORE_PANELS}
    assert labels["natural"] == "Relative WIS\n(log axis)"
    assert labels["log"] == "Relative WIS of\nlog counts (log axis)"
    plt.close(fig)


def test_coverage_is_a_bar_in_an_outline_against_the_nominal_levels(
    case,
) -> None:
    study, _, _ = case
    fig = _ours(case)
    ax = _axis(fig, "score:coverage")
    assert ax.get_xlim() == (0, 1)
    assert [round(t, 1) for t in ax.get_xticks()] == [0, 0.2, 0.4, 0.6, 0.8, 1]
    narrow, wide = sorted(STUDY_COVERAGE[study])
    nominal = sorted(
        float(ln.get_xdata()[0])
        for ln in ax.lines
        if ln.get_linestyle() == "--"
    )
    assert nominal == [narrow, wide]
    chunk = CHUNKS[study][0]
    inner = _bars(ax)[f"bar:{chunk}:overall:{REFERENCE}"]
    outer = _bars(ax, "outline:")[f"outline:{chunk}:overall:{REFERENCE}"]
    assert outer.get_width() >= inner.get_width()
    assert mpl.colors.to_rgba(outer.get_facecolor())[3] == 0
    assert f"{narrow:.0%}" in ax.get_xlabel()
    assert f"{wide:.0%}" in ax.get_xlabel()
    plt.close(fig)


def test_bias_is_a_panel_from_minus_one_to_one(case) -> None:
    study, data, _ = case
    fig = _ours(case)
    ax = _axis(fig, "score:bias")
    assert ax.get_xlim() == (-1, 1)
    assert list(ax.get_xticks()) == [-1, -0.5, 0, 0.5, 1]
    zero = [ln for ln in ax.lines if ln.get_linestyle() == "--"]
    assert [float(ln.get_xdata()[0]) for ln in zero] == [0.0]
    chunk = CHUNKS[study][0]
    sc = data["scores"]
    if SPLITS[study] is not None:
        sc = sc.loc[sc["origin_date"] < SPLITS[study]]
    mean = sc.groupby("model")["bias"].mean()
    bars = _bars(ax)
    for model in OURS:
        bar = bars[f"bar:{chunk}:overall:{model}"]
        assert bar.get_x() + bar.get_width() == pytest.approx(mean[model])
    assert ax.get_xlabel() == "Forecast bias"
    plt.close(fig)


def test_no_number_is_written_on_a_bar_and_a_far_bar_gets_an_arrow() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    poor = sc["model"] == "foundation_zeroshot"
    sc = sc.assign(score=sc["score"].where(~poor, sc["score"] * 5000))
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
    for panel in SCORE_PANELS:
        texts = _axis(fig, f"score:{panel}").texts
        assert [t.get_gid() for t in texts] == ["letter"]
    ax = _axis(fig, "score:natural")
    arrows = [ln for ln in ax.lines if ln.get_gid() == "off-axis"]
    assert arrows
    high = ax.get_xlim()[1]
    assert all(float(ln.get_xdata()[0]) == high for ln in arrows)
    # The bar stops at the axis's edge.
    bar = _bars(ax)["bar:development:overall:foundation_zeroshot"]
    assert bar.get_x() + bar.get_width() == pytest.approx(high)
    # Labelled ticks at round ratios, so values can be read off.
    assert {1.0, 2.0, 10.0} <= set(ax.get_xticks())
    assert not _axis(fig, "score:log").findobj(
        lambda a: a.get_gid() == "off-axis"
    )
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
    for panel in SCORE_PANELS:
        bars = _bars(_axis(fig, f"score:{panel}"))
        assert f"bar:development:forecast:{REFERENCE}" in bars
    hz = _axis(fig, "horizon:value:development")
    assert [ln for ln in hz.lines if ln.get_gid() == "split"]
    plt.close(fig)


def test_ours_draws_relative_wis_by_horizon_on_both_scales(case) -> None:
    study, data, _ = case
    fig = _ours(case)
    chunk = CHUNKS[study][0]
    scored = set(horizon_part(data["scores"], study))
    for column in ("value", "value_log"):
        ax = _axis(fig, f"horizon:{column}:{chunk}")
        assert ax.get_yscale() == "log"
        lines = {str(ln.get_gid()) for ln in ax.lines}
        assert {f"line:{m}" for m in OURS} <= lines
        assert ("split" in lines) == (len(scored) == 2)
        assert "Horizon" in ax.get_xlabel()
        # The other chunk's panel is beside it.
        other = _axis(fig, f"horizon:{column}:{CHUNKS[study][1]}")
        assert other.get_position().x0 > ax.get_position().x1
    natural = _axis(fig, f"horizon:value:{chunk}").get_ylabel()
    logged = _axis(fig, f"horizon:value_log:{chunk}").get_ylabel()
    assert natural == "Relative WIS"
    assert "log counts" in logged
    plt.close(fig)


def test_a_model_without_scores_keeps_a_row_marked_pending(case) -> None:
    study, data, shown = case
    models = [*OURS, "renewalbvd"]
    with theme():
        fig = ours_results(
            data["scores"],
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
            split=SPLITS[study],
            models=models,
        )
    for panel in SCORE_PANELS:
        ax = _axis(fig, f"score:{panel}")
        marks = _bars(ax, "pending:renewalbvd")
        assert marks
        assert not _bars(ax, f"pending:{REFERENCE}")
    names = _axis(fig, "score:natural").get_yticklabels()
    grey = {
        mpl.colors.to_hex(t.get_color())
        for t in names
        if t.get_text() == model_label("renewalbvd")
    }
    assert grey == {mpl.colors.to_hex(INK["muted"])}
    _assert_plos(fig)
    plt.close(fig)


# --------------------------------------------------------------------------
# No panel subtitles: letters, axis labels and keys only


def test_ours_has_letters_and_axis_labels_but_no_headings(case) -> None:
    study, _, _ = case
    fig = _ours(case)
    # Row groups (Ebola's forecast types) are named on the axis.
    words = [
        t.get_text()
        for t in _texts(fig)
        if not str(t.get_gid()).startswith("group:")
    ]
    assert sorted(_letters(fig)) == list("ABCDEFG")
    for heading in (
        *[c.capitalize() for c in CHUNKS[study]],
        "Relative WIS by horizon",
        "Coverage",
    ):
        assert heading not in words
    # The parts are named in the key alone.
    for part in PARTS:
        assert words.count(part.capitalize()) == 1
    # Every axis that needs one has a label with its unit.
    assert _UNITS[study] in words
    for panel in SCORE_PANELS:
        assert _axis(fig, f"score:{panel}").get_xlabel()
    _assert_plos(fig)
    plt.close(fig)


def test_the_legend_fits_the_width_of_the_page(case) -> None:
    fig = _ours(case)
    fig.canvas.draw()
    box = _model_key(fig).get_window_extent()
    assert box.x0 >= 0
    assert box.x1 <= fig.bbox.x1
    plt.close(fig)


# --------------------------------------------------------------------------
# The held-out chunk: the same room, a stand-in in development builds only


def test_chunks_are_columns_of_the_same_width(case) -> None:
    study, _, shown = case
    first, second = CHUNKS[study]
    for fig in (_ours(case), _development(case)):
        left = _axis(fig, f"forecast:{first}:0").get_position()
        right = _axis(fig, f"forecast:{second}:0").get_position()
        assert right.x0 > left.x1
        assert right.y0 == pytest.approx(left.y0)
        assert right.width == pytest.approx(left.width)
        assert right.height == pytest.approx(left.height)
        plt.close(fig)
    assert shown[first]


def test_a_development_build_draws_the_test_part_as_a_stand_in(case) -> None:
    study, _, shown = case
    first, second = CHUNKS[study]
    fig = _development(case)
    marked = _stand_in_axes(fig)
    for r in range(len(shown[first])):
        gid = f"forecast:{second}:{r}"
        assert gid in marked
        # Drawn from the development data, in greys.
        ax, source = _axis(fig, gid), _axis(fig, f"forecast:{first}:{r}")
        assert len(ax.lines) == len(source.lines)
        for ln in ax.lines:
            if str(ln.get_gid()).startswith("median:"):
                r_, g_, b_ = mpl.colors.to_rgb(ln.get_color())
                assert r_ == pytest.approx(g_) == pytest.approx(b_)
    for panel in SCORE_PANELS:
        assert f"score:{panel}" in marked
        bars = _bars(_axis(fig, f"score:{panel}"))
        mine = [g for g in bars if g.startswith(f"bar:{second}:")]
        assert len(mine) == len(
            [g for g in bars if g.startswith(f"bar:{first}:")]
        )
        for gid in mine:
            r_, g_, b_ = mpl.colors.to_rgb(bars[gid].get_facecolor())
            assert r_ == pytest.approx(g_) == pytest.approx(b_)
    for column in ("value", "value_log"):
        assert f"horizon:{column}:{second}" in marked
        assert f"horizon:{column}:{first}" not in marked
    # Styling alone marks it: no note is written in the figure.
    words = " ".join(t.get_text().lower() for t in _texts(fig))
    assert "placeholder" not in words
    assert "stand-in" not in words
    _assert_plos(fig)
    plt.close(fig)


def test_the_paper_run_never_draws_a_stand_in(case) -> None:
    study, _, _ = case
    second = CHUNKS[study][1]
    fig = _development(case, held_out_run=True)
    assert not _stand_in_axes(fig)
    if study != "synthetic":
        # Without the held-out part its panels are blank, not filled in.
        ax = _axis(fig, f"forecast:{second}:0")
        assert not ax.lines
        assert not ax.collections
        bars = _bars(_axis(fig, "score:natural"))
        assert not [g for g in bars if g.startswith(f"bar:{second}:")]
        assert not _axis(fig, f"horizon:value:{second}").lines
    plt.close(fig)


def test_the_stand_in_rule_is_for_development_builds_alone() -> None:
    for study, (first, second) in CHUNKS.items():
        assert _stand_ins(study, [first], held_out_run=False) == {second: first}
        assert _stand_ins(study, [first], held_out_run=True) == {}
        # A chunk with data of its own is never replaced.
        assert _stand_ins(study, [first, second], held_out_run=False) == {}
        assert _stand_ins(study, [], held_out_run=False) == {}


# --------------------------------------------------------------------------
# Forecast panel axes


def _inner(data: dict, row: Shown, models) -> tuple[float, float]:
    """The lowest and highest 50% interval bound of the models drawn."""
    fc = data["forecasts"]
    fc = fc.loc[
        (fc["location"] == row.location)
        & (fc["stratum"] == row.stratum)
        & fc["origin_date"].isin(row.origins)
        & fc["model"].isin(list(models))
    ]
    low, high = [], []
    for _, one in fc.groupby(["model", "origin_date"], observed=True):
        q = forecast_quantiles(one, {"lo": 0.25, "hi": 0.75})
        low.append(float(q["lo"].min()))
        high.append(float(q["hi"].max()))
    return min(low), max(high)


@pytest.mark.parametrize("scale", ["linear", "log"])
def test_forecast_axes_hold_every_50_interval_and_the_truth(
    case, scale
) -> None:
    _, data, shown = case
    fig = _ours(case, count_scale=scale)
    checked = 0
    for chunk, rows in shown.items():
        for r, row in enumerate(rows):
            ax = _axis(fig, f"forecast:{chunk}:{r}")
            bottom, top = ax.get_ylim()
            low, high = _inner(data, row, OURS)
            truth = next(ln for ln in ax.lines if ln.get_gid() == "truth")
            seen = [float(v) for v in truth.get_ydata()]
            # Every model's 50% interval and the truth, in full.
            assert bottom <= min([low, *seen]) + 1e-9
            assert top >= max([high, *seen])
            # And no more: wider intervals are cut at the edge.
            if scale == "linear":
                assert top <= 1.05 * max([high, *seen])
            checked += 1
    assert checked
    plt.close(fig)


def test_the_axes_show_the_most_uncertain_models_50_interval() -> None:
    study = "ebola"
    fc, obs = dummy_study(study, seed=2, n_samples=40)
    truth = rolling_truth(obs, delay_days=DELAY[study])
    # One model's upper draws run far above the rest: its 95% interval
    # is cut, its 50% interval is not.
    wide = (fc["model"] == "foundation") & (fc["sample_id"] > 36)
    fc = fc.assign(value=fc["value"].where(~wide, fc["value"] * 1e3))
    shown = pick_shown(fc, study=study, national="CD", seed=1)
    with theme():
        fig = ours_results(
            score_forecasts(fc), fc, obs, truth, shown, study=study
        )
    row = shown["retrospective"][0]
    ax = _axis(fig, "forecast:retrospective:0")
    _, high = _inner({"forecasts": fc}, row, OURS)
    assert high <= ax.get_ylim()[1] < 10 * high
    plt.close(fig)


def test_count_axes_are_linear_unless_asked_for_log(case) -> None:
    study, _, shown = case
    chunk = CHUNKS[study][0]
    assert COUNT_SCALE == "linear"
    fig = _ours(case)
    ax = _axis(fig, f"forecast:{chunk}:0")
    assert ax.get_yscale() == "linear"
    assert ax.get_ylim()[0] == 0
    assert 4 <= len([t for t in ax.get_yticks() if t <= ax.get_ylim()[1]]) <= 7
    plt.close(fig)
    fig = _ours(case, count_scale="log")
    ax = _axis(fig, f"forecast:{chunk}:0")
    assert ax.get_yscale() == "function"
    low, high = ax.get_ylim()
    ticks = [float(t) for t in ax.get_yticks()]
    # At least three labelled counts on the axis.
    assert ticks == sorted(ticks)
    assert sum(low <= t <= high for t in ticks) >= 3
    _assert_plos(fig)
    plt.close(fig)
    assert shown[chunk]


def test_a_case_studys_dates_are_ticked_at_regular_weeks() -> None:
    study = "germany"
    data = _study(study)
    shown = pick_shown(
        data["forecasts"], study=study, split=SPLITS[study], national="DE"
    )
    with theme():
        fig = ours_results(
            data["scores"],
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study=study,
            split=SPLITS[study],
        )
    last = len(shown["development"]) - 1
    ax = _axis(fig, f"forecast:development:{last}")
    ticks = ax.get_xticks()
    steps = {round(b - a) for a, b in itertools.pairwise(ticks)}
    assert len(ticks) >= 2
    assert len(steps) == 1
    assert steps <= {14, 28, 56}
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert all(labels)
    plt.close(fig)


# --------------------------------------------------------------------------
# Against the hub


def _hub(study: str, data: dict | None = None, **kwargs):
    data = data or _study(study)
    with theme():
        return hub_results(
            data["scores"], study=study, split=SPLITS[study], **kwargs
        )


def _hub_groups(data: dict, study: str) -> list[str]:
    levels = location_level(data["scores"].assign(study=study))
    order = ("national", "states", "provinces", "zones", "age groups")
    return [lv for lv in order if lv in set(levels)]


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_names_every_model_in_each_chunks_rows(study) -> None:
    data = _study(study)
    fig = _hub(study, data)
    models = hub_models(list(data["scores"]["model"].unique()))
    ax = _axis(fig, "score:natural")
    names = [t.get_text() for t in ax.get_yticklabels()]
    n = len(models)
    assert len(names) == n * len(CHUNKS[study])
    assert sorted(names[:n]) == sorted(model_label(m, study) for m in models)
    # The chunks' rows are in one order.
    assert names[:n] == names[n:]
    for panel in SCORE_PANELS:
        assert _axis(fig, f"score:{panel}")
    # Row groups (Ebola's forecast types) are named on the axis.
    words = [
        t.get_text()
        for t in _texts(fig)
        if not str(t.get_gid()).startswith("group:")
    ]
    for chunk in CHUNKS[study]:
        assert chunk.capitalize() not in words
    for part in PARTS:
        assert part.capitalize() not in words
    _assert_plos(fig)
    plt.close(fig)


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_scores_each_level_on_its_own(study) -> None:
    data = _study(study)
    fig = _hub(study, data)
    groups = _hub_groups(data, study)
    assert len(groups) > 1
    assert _group_key(fig) == [g.capitalize() for g in groups]
    chunk = CHUNKS[study][0]
    sc = hub_rows(data["scores"])
    sc = sc.loc[sc["origin_date"] < SPLITS[study]]
    if study == "germany":
        sc = sc.loc[horizon_part(sc, study) == "nowcast"]
    level = location_level(sc.assign(study=study))
    for group in groups:
        rows = sc.loc[level == group]
        if study == "germany":
            # As the hub: the forecasts every model made at that level.
            rows = common_rows(rows)[0]
            rel = relative_scores(rows, baseline=REFERENCE)
            rel = rel.set_index("model")[["rel_score", "rel_log_score"]]
        else:
            rel = pairwise_scores(rows, baseline=REFERENCE)
            rel = rel.set_index("model")[["pair_score", "pair_log_score"]]
        for panel, column in zip(("natural", "log"), rel.columns, strict=True):
            ax = _axis(fig, f"score:{panel}")
            low, high = ax.get_xlim()
            bars = _bars(ax)
            for model, value in rel[column].dropna().items():
                bar = bars[f"bar:{chunk}:{group}:{model}"]
                end = bar.get_x() + bar.get_width()
                assert end == pytest.approx(min(max(value, low), high))
    plt.close(fig)


def test_a_model_without_forecasts_at_a_level_has_an_empty_slot() -> None:
    study = "ebola"
    data = _study(study)
    sc = data["scores"]
    level = location_level(sc.assign(study=study))
    team = next(
        m
        for m in hub_models(list(sc["model"].unique()))
        if (m not in HUB_OURS and m != "hub_ensemble")
    )
    lower = next(g for g in _hub_groups(data, study) if g != "national")
    gone = (sc["model"] == team) & (level == lower)
    fig = _hub(study, data | {"scores": sc.loc[~gone]})
    ax = _axis(fig, "score:natural")
    bars = _bars(ax)
    assert f"bar:retrospective:{lower}:{team}" not in bars
    assert f"bar:retrospective:national:{team}" in bars
    # Its row stays.
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert model_label(team) in names
    plt.close(fig)


def test_the_german_hub_figure_scores_the_hubs_horizons_alone() -> None:
    study = "germany"
    data = _study(study)

    def extents(fig) -> list:
        return [
            sorted(
                (g, tuple(round(v, 9) for v in p.get_bbox().extents))
                for g, p in _bars(_axis(fig, f"score:{panel}")).items()
            )
            for panel in SCORE_PANELS
        ]

    fig = _hub(study, data)
    scored = extents(fig)
    plt.close(fig)
    # Our forecasts past the nowcast date are not scored against the hub.
    ahead = _ahead(data["scores"], HUB_OURS)
    fig = _hub(study, data | {"scores": ahead})
    assert extents(fig) == scored
    plt.close(fig)


def test_hub_marks_our_models_held_out_of_a_chunk() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    ours = sc["model"].isin(HUB_OURS) & (sc["origin_date"] >= SPLITS[study])
    fig = _hub(study, data | {"scores": sc.loc[~ours]})
    held = [m for m in HUB_OURS if m in set(sc["model"])]
    assert held
    n = len(hub_models(list(sc["model"].unique())))
    for panel in SCORE_PANELS:
        ax = _axis(fig, f"score:{panel}")
        marked = _bars(ax, "heldout:")
        assert sorted(g.split(":", 1)[1] for g in marked) == sorted(held)
        # In the test rows alone.
        assert all(p.get_y() > n - 1 for p in marked.values())
    ax = _axis(fig, "score:natural")
    ticks = ax.get_yticklabels()
    own = {t.get_text(): mpl.colors.to_hex(t.get_color()) for t in ticks[:n]}
    grey = {t.get_text(): mpl.colors.to_hex(t.get_color()) for t in ticks[n:]}
    for model in held:
        assert grey[model_label(model)] != own[model_label(model)]
    assert len({grey[model_label(m)] for m in held}) == 1
    # The hub's models are still scored there: coverage and bias.
    bars = _bars(_axis(fig, "score:coverage"))
    assert [g for g in bars if g.startswith("bar:test:")]
    # The hub's own scores are real: nothing is a stand-in.
    assert not _stand_in_axes(fig)
    plt.close(fig)


def test_hub_draws_a_stand_in_for_the_test_part_in_development() -> None:
    study = "germany"
    data = _study(study)
    sc = data["scores"]
    dev = sc.loc[sc["origin_date"] < SPLITS[study]]
    fig = _hub(study, data | {"scores": dev})
    marked = _stand_in_axes(fig)
    for panel in SCORE_PANELS:
        assert f"score:{panel}" in marked
        bars = _bars(_axis(fig, f"score:{panel}"))
        assert [g for g in bars if g.startswith("bar:test:")]
    assert "horizon:value:test" in marked
    plt.close(fig)
    fig = _hub(study, data | {"scores": dev}, held_out_run=True)
    assert not _stand_in_axes(fig)
    plt.close(fig)


def test_hub_scores_by_the_metric_given(ebola_crps) -> None:
    fig = _hub("ebola", ebola_crps)
    natural = _axis(fig, "score:natural")
    assert natural.get_xlabel() == "Pairwise relative\nCRPS (log axis)"
    logged = _axis(fig, "score:log").get_xlabel()
    assert logged == "Pairwise relative\nCRPS of log counts\n(log axis)"
    words = [t.get_text() for t in _texts(fig)]
    assert not any("WIS" in w for w in words)
    names = [t.get_text() for t in natural.get_yticklabels()]
    assert "Hub ensemble" in names
    _assert_plos(fig)
    plt.close(fig)


@pytest.mark.parametrize("study", ["germany", "ebola"])
def test_hub_draws_the_relative_score_by_horizon_beside_its_rows(study) -> None:
    data = _study(study)
    sc = data["scores"]
    teams = [
        m for m in hub_models(list(sc["model"].unique())) if m not in HUB_OURS
    ]
    fig = _hub(study, data, drawn=("hub_ensemble", REFERENCE, "foundation"))
    rows = _axis(fig, "score:bias").get_position()
    for chunk in CHUNKS[study]:
        for column in ("value", "value_log"):
            ax = _axis(fig, f"horizon:{column}:{chunk}")
            assert ax.get_position().x0 > rows.x1
            assert ax.get_yscale() == "log"
            lines = {
                str(ln.get_gid()).split(":", 1)[1]: ln
                for ln in ax.lines
                if str(ln.get_gid()).startswith("line:")
            }
            assert REFERENCE in lines
            # Ours in colour, the hub's teams grey, the ensemble heaviest.
            grey = {
                mpl.colors.to_hex(lines[m].get_color())
                for m in teams
                if m in lines and m != "hub_ensemble"
            }
            assert grey == {mpl.colors.to_hex(NEUTRAL)}
            assert mpl.colors.to_hex(lines[REFERENCE].get_color()) not in grey
            if "hub_ensemble" in lines:
                widths = {m: ln.get_linewidth() for m, ln in lines.items()}
                assert max(widths, key=widths.get) == "hub_ensemble"
    _assert_plos(fig)
    plt.close(fig)


def test_hub_gives_an_expected_model_a_pending_row() -> None:
    study = "ebola"
    data = _study(study)
    missing = "foundation_zeroshot_baselinenowcast"
    sc = data["scores"]
    fig = _hub(
        study,
        data | {"scores": sc.loc[sc["model"] != missing]},
        expected=[missing],
    )
    ax = _axis(fig, "score:natural")
    names = [t.get_text() for t in ax.get_yticklabels()]
    assert model_label(missing) in names
    assert _bars(ax, f"pending:{missing}")
    plt.close(fig)


def test_the_german_epinowcast_team_has_a_name_and_colour_of_its_own() -> None:
    assert "Epiforecasts" in hub_models(["Epiforecasts", "KIT"])
    assert "epinowcast" in model_label("Epiforecasts")
    order = ["Epiforecasts", "KIT", REFERENCE]
    assert row_colour("Epiforecasts", order) != NEUTRAL
    assert row_colour("KIT", order) == NEUTRAL
    assert "foundation_zeroshot_baselinenowcast" in HUB_OURS


def test_hub_without_scores_keeps_its_panels() -> None:
    data = _study("ebola")
    fig = _hub("ebola", data | {"scores": data["scores"].iloc[:0]})
    for panel in SCORE_PANELS:
        assert _axis(fig, f"score:{panel}")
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
    origins = shown["retrospective"][0].origins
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
    for fig in (figs["results"], figs["hub"]):
        assert len(_gids(fig, "score:")) == len(SCORE_PANELS)
        assert _gids(fig, "horizon:value:test")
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
    assert "CRPS" in _axis(hub, "score:natural").get_xlabel()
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


def test_pick_shown_gives_a_simulation_one_row_of_every_cut_off() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    shown = pick_shown(fc, study="synthetic", seed=1)
    rows = [row for part in shown.values() for row in part]
    assert rows
    assert len({row.location for row in rows}) == len(rows)
    for row in rows:
        mine = fc.loc[fc["location"] == row.location, "origin_date"]
        # Forecasts along the whole series, not a few of its cut-offs.
        assert list(row.origins) == sorted(mine.unique())
    assert any(len(row.origins) > 1 for row in rows)
    labels = [row.label for row in rows]
    assert len(set(labels)) == len(labels)


def test_pick_shown_draws_a_cut_off_only_some_models_forecast() -> None:
    fc, _ = dummy_study("synthetic", seed=2, n_samples=5)
    fc = fc.loc[fc["model"].isin(["randomwalknowcast", "foundation"])]
    fc = fc.loc[fc["location"] == "sim01"]
    first = fc["origin_date"].min()
    # One model did not forecast the first cut-off: it is still drawn.
    gap = (fc["origin_date"] == first) & (fc["model"] == "foundation")
    shown = pick_shown(fc.loc[~gap], study="synthetic", seed=3)
    (row,) = [row for part in shown.values() for row in part]
    assert first in row.origins


def test_a_synthetic_panel_is_cropped_to_its_cut_offs(case) -> None:
    study, data, shown = case
    if study != "synthetic":
        pytest.skip("the case studies are drawn on dates")
    fig = _ours(case)
    fc = data["forecasts"]
    days = (fc["target_date"] - fc["origin_date"]).dt.days / 7
    assert any(shown.values())
    for chunk, rows in shown.items():
        for r, row in enumerate(rows):
            ax = _axis(fig, f"forecast:{chunk}:{r}")
            low, high = ax.get_xlim()
            last = (max(row.origins) - min(row.origins)).days / 7
            # Weeks from the first cut-off, over the forecasts alone.
            assert days.min() - 1 < low <= days.min()
            assert last + days.max() <= high < last + days.max() + 1
            cuts = sorted(
                float(ln.get_xdata()[0])
                for ln in ax.lines
                if ln.get_gid() == "origin"
            )
            assert cuts[0] == 0
            assert cuts[-1] == pytest.approx(last)
            truth = next(ln for ln in ax.lines if ln.get_gid() == "truth")
            assert min(truth.get_xdata()) >= days.min()
            # Ticked every two or four weeks.
            steps = {b - a for a, b in itertools.pairwise(ax.get_xticks())}
            assert steps <= {2.0, 4.0}
    words = [t.get_text() for t in _texts(fig)]
    assert "Weeks from the first cut-off" in words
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
        for t in _axis(fig, "score:natural").get_yticklabels()[
            : len(hub_models(list(data["scores"]["model"].unique())))
        ]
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
    assert len(_gids(fig, "score:")) == len(SCORE_PANELS)
    assert sorted(_letters(fig)) == list("ABCDEFG")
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
        # A model of ours that is drawn has a row to be named by; the
        # German epinowcast team's model is drawn with them.
        assert set(ours) <= {*HUB_OURS, "Epiforecasts"}
    assert "foundation_zeroshot_baselinenowcast" in drawn["germany"]
    # Ebola draws what we submitted, with the final fine-tuned model.
    assert drawn["ebola"][1:] == [
        "randomwalknowcast_submitted",
        "renewal_submitted",
        "foundation_submitted",
        "foundation",
    ]
    assert "Epiforecasts" in drawn["germany"]
    listed = config["nowcasts"]["models"]
    # One fine-tuned model in the Ebola figures, and the zero-shot model
    # on the random walk nowcast in every study.
    for models in listed.values():
        assert "foundation_zeroshot_baselinenowcast" in models


# Ebola forecast types ----------------------------------------------------


def _submitted() -> dict:
    """Dummy Ebola rounds with our submissions: the walk throughout and
    the fine-tuned model from the split."""
    fc, obs = dummy_study("ebola", seed=2, n_samples=20)
    split = SPLITS["ebola"]
    walk = fc.loc[fc["model"] == "randomwalknowcast"]
    ft = fc.loc[(fc["model"] == "foundation") & (fc["origin_date"] >= split)]
    fc = pd.concat(
        [
            fc,
            walk.assign(model="randomwalknowcast_submitted"),
            ft.assign(model="foundation_submitted"),
        ],
        ignore_index=True,
    )
    truth = rolling_truth(obs, delay_days=DELAY["ebola"])
    return {
        "forecasts": fc,
        "observations": obs,
        "truth": truth,
        "scores": score_forecasts(fc),
    }


EBOLA_ROWS = [
    "foundation",
    "randomwalknowcast",
    "foundation_submitted",
    "randomwalknowcast_submitted",
    "foundation_zeroshot",
]


def _ebola_ours(data: dict):
    shown = pick_shown(
        data["forecasts"],
        study="ebola",
        split=SPLITS["ebola"],
        national="CD",
        seed=1,
    )
    with theme():
        return ours_results(
            data["scores"],
            data["forecasts"],
            data["observations"],
            data["truth"],
            shown,
            study="ebola",
            models=EBOLA_ROWS,
            split=SPLITS["ebola"],
        )


def _heads(fig) -> list[str]:
    return [
        t.get_text()
        for t in fig.findobj(Text)
        if str(t.get_gid()).startswith("group:")
    ]


def test_the_ebola_parts_are_retrospective_and_prospective() -> None:
    assert CHUNKS["ebola"] == ("retrospective", "prospective")
    # Neither is held out: both are shown in every run.
    from paperfigs.rows import HELD_OUT, shown_chunks

    assert HELD_OUT["ebola"] == ()
    for paper in (False, True):
        assert shown_chunks("ebola", paper) == CHUNKS["ebola"]
    assert shown_chunks("germany", False) == ("development",)
    assert shown_chunks("germany", True) == ("test",)


def test_ebola_rows_are_grouped_real_time_over_retrospective() -> None:
    fig = _ebola_ours(_submitted())
    ax = _axis(fig, "score:natural")
    names = [t.get_text() for t in ax.get_yticklabels()]
    n = len(EBOLA_ROWS)
    assert names[:n] == [
        "Synthetic reporting (submitted)",
        "Random walk nowcast (submitted)",
        "Synthetic reporting (final)",
        "Random walk nowcast",
        "Zero-shot (reporting triangle)",
    ]
    # Each part names its two groups once, real time first.
    assert _heads(fig) == ["Real time (submitted)", "Retrospective"] * 2
    _assert_plos(fig)
    plt.close(fig)


def test_ebola_fine_tuned_submitted_has_no_retrospective_scores() -> None:
    fig = _ebola_ours(_submitted())
    ax = _axis(fig, "score:natural")
    bars = _bars(ax)
    assert any(
        ":prospective:" in g and "foundation_submitted" in g for g in bars
    )
    assert not any(
        ":retrospective:" in g and g.endswith(":foundation_submitted")
        for g in bars
    )
    # The walk was submitted throughout, so it has both.
    for part in ("retrospective", "prospective"):
        assert any(
            f":{part}:" in g and g.endswith(":randomwalknowcast_submitted")
            for g in bars
        )
    plt.close(fig)


def test_ebola_forecasts_overlay_submitted_and_final_and_mark_starts() -> None:
    data = _submitted()
    fig = _ebola_ours(data)
    lines = [
        str(line.get_gid())
        for ax in fig.axes
        if str(ax.get_gid()).startswith("forecast:prospective:")
        for line in ax.lines
    ]
    assert "median:foundation" in lines
    assert "median:foundation_submitted" in lines
    starts = {
        str(line.get_gid())
        for ax in fig.axes
        if str(ax.get_gid()).startswith("forecast:")
        for line in ax.lines
        if str(line.get_gid()).startswith("start:")
    }
    # The walk's first submission is the first round, before any panel's
    # dates; the fine-tuned model's is the split, inside them.
    assert starts <= {
        "start:foundation_submitted",
        "start:randomwalknowcast_submitted",
    }
    plt.close(fig)


def test_ebola_hub_ranks_real_time_rows_apart_from_retrospective() -> None:
    data = _submitted()
    fig = _hub("ebola", data)
    ax = _axis(fig, "score:natural")
    names = [t.get_text() for t in ax.get_yticklabels()]
    retro = {
        model_label(m, "ebola") for m in ("foundation", "randomwalknowcast")
    }
    first = names.index(next(n for n in names if n in retro))
    # Every hub team and our submissions come before our final models.
    real = {
        "Synthetic reporting (submitted)",
        "Random walk nowcast (submitted)",
    }
    assert real <= set(names[:first])
    assert set(names[first : len(names) // 2]) <= retro | {
        model_label("foundation_zeroshot_baselinenowcast")
    }
    assert _heads(fig)[:2] == ["Real time (submitted)", "Retrospective"]
    plt.close(fig)


def _first_round_untruthed() -> dict:
    """`_submitted` as on 2 Dec 2026: the fine-tuned model submitted to the
    first prospective round only, which has no truth, so nothing from the
    split on is scored."""
    data = _submitted()
    split = SPLITS["ebola"]
    fc = data["forecasts"]
    first = fc.loc[fc["origin_date"] >= split, "origin_date"].min()
    sent = fc["model"] == "foundation_submitted"
    fc = fc.loc[~sent | (fc["origin_date"] == first)]
    fc = fc.loc[fc["origin_date"] <= first]
    sc = data["scores"]
    return data | {
        "forecasts": fc.reset_index(drop=True),
        "scores": sc.loc[sc["origin_date"] < split],
    }


_DRAWN_EBOLA = [
    "hub_ensemble",
    "randomwalknowcast_submitted",
    "foundation_submitted",
    "foundation",
]


def _ebola_hub_drawn(data: dict):
    pool = data["forecasts"].loc[data["forecasts"]["model"].isin(_DRAWN_EBOLA)]
    split = SPLITS["ebola"]
    shown = pick_shown(
        shared_origins(pool, study="ebola", split=split),
        study="ebola",
        split=split,
        national="CD",
        seed=1,
    )
    with theme():
        return hub_results(
            data["scores"],
            data["forecasts"],
            data["truth"],
            study="ebola",
            split=split,
            shown=shown,
            drawn=_DRAWN_EBOLA,
            observations=data["observations"],
            expected=EBOLA_ROWS,
        )


@pytest.mark.parametrize("figure", ["ours", "hub"])
def test_ebola_rows_without_truth_yet_keep_a_pending_band(figure) -> None:
    data = _first_round_untruthed()
    fig = _ebola_ours(data) if figure == "ours" else _ebola_hub_drawn(data)
    # The prospective round is drawn, not a stand-in.
    assert not _stand_in_axes(fig)
    ax = _axis(fig, "score:natural")
    assert not any(":prospective:" in g for g in _bars(ax))
    # Every prospective row is a grey band, the fine-tuned model as
    # submitted among them, and its name is muted.
    pending = _bars(ax, "pending:")
    assert "pending:foundation_submitted" in pending
    assert "pending:randomwalknowcast_submitted" in pending
    names = ax.get_yticklabels()
    label = model_label("foundation_submitted", "ebola")
    assert [t.get_color() for t in names if t.get_text() == label] == [
        INK["muted"],
        INK["muted"],
    ]
    plt.close(fig)


def test_ebola_hub_keeps_retrospective_dates_beside_a_one_round_model() -> None:
    data = _first_round_untruthed()
    fig = _ebola_hub_drawn(data)
    for part in ("retrospective", "prospective"):
        lines = {
            str(line.get_gid())
            for ax in fig.axes
            if str(ax.get_gid()).startswith(f"forecast:{part}:")
            for line in ax.lines
        }
        assert "median:randomwalknowcast_submitted" in lines
    assert "median:foundation_submitted" in {
        str(line.get_gid())
        for ax in fig.axes
        if str(ax.get_gid()).startswith("forecast:prospective:")
        for line in ax.lines
    }
    plt.close(fig)


def test_shared_origins_are_shared_within_each_ebola_part() -> None:
    data = _first_round_untruthed()
    fc = data["forecasts"]
    pool = fc.loc[
        fc["model"].isin(
            ["randomwalknowcast_submitted", "foundation_submitted"]
        )
    ]
    split = SPLITS["ebola"]
    kept = shared_origins(pool, study="ebola", split=split)
    origins = set(kept["origin_date"])
    # The fine-tuned model's one round does not take the earlier rounds
    # away from the walk.
    assert any(o < split for o in origins)
    assert set(pool.loc[pool["origin_date"] >= split, "origin_date"]) <= origins
