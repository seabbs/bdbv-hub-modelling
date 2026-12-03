"""Results figures: one grid, one row per model, named once at the left."""

from itertools import pairwise
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import yaml
from nowcasteval.labels import (
    MODEL_STYLES,
    NEUTRAL,
    WIS_PART_STACK,
    model_label,
)

from paperfigs.dummy import dummy_study
from paperfigs.joint import pairwise_joint, place_energy
from paperfigs.rows import (
    _SWING,
    CHUNKS,
    DEVELOPMENT,
    HELD_OUT,
    HUB_METHODS,
    HUB_OURS,
    HUB_SHARED,
    OURS,
    VARIANTS,
    group_rows,
    hub_figure,
    hub_models,
    hub_rows,
    joint_figure,
    label_chunks,
    location_level,
    ours_figure,
    round_cover,
    row_colour,
    row_group,
    row_order,
    shown_chunks,
)
from paperfigs.scores import (
    common_rows,
    pairwise_scores,
    relative_scores,
    score_forecasts,
    shared_forecasts,
)
from paperfigs.style import (
    DPI,
    FONTS,
    INK,
    WIDTH_IN,
    model_style,
    save_figure,
    theme,
)
from paperfigs.truth import attach_truth, rolling_truth
from paperpipe.outputs import DEVELOPMENT_FILES

SPLIT = pd.Timestamp("2022-02-10")
FIRST_SUBMITTED = pd.Timestamp("2025-12-06")
REFERENCE = "randomwalknowcast"


@pytest.fixture(scope="module")
def germany():
    fc, _ = dummy_study("germany", seed=2, n_samples=20)
    return score_forecasts(fc)


@pytest.fixture(scope="module")
def ebola():
    fc, _ = dummy_study("ebola", seed=3, n_samples=20)
    return score_forecasts(fc)


def _axis(fig, gid: str):
    return next(ax for ax in fig.axes if ax.get_gid() == gid)


def _names(fig) -> list[str]:
    return [t.get_text() for t in _axis(fig, "rows").get_yticklabels()]


def _markers(ax) -> list:
    return [ln for ln in ax.lines if ln.get_marker() == "o"]


def _filled(line) -> bool:
    return mpl.colors.same_color(
        line.get_markerfacecolor(), line.get_markeredgecolor()
    )


def test_each_study_has_two_time_chunks() -> None:
    assert CHUNKS == {
        "synthetic": ("validation", "test"),
        "germany": ("development", "test"),
        "ebola": ("retrospective", "prospective"),
    }
    # The first chunk is each study's development part and the second
    # its held-out part, but no Ebola round is held out.
    for study, (first, second) in CHUNKS.items():
        if study == "ebola":
            assert DEVELOPMENT[study] == (first, second)
            assert HELD_OUT[study] == ()
        else:
            assert DEVELOPMENT[study] == (first,)
            assert HELD_OUT[study] == (second,)


def test_chunks_split_at_the_date_or_follow_the_run() -> None:
    df = pd.DataFrame(
        {"origin_date": pd.to_datetime(["2022-02-09", "2022-02-10"])}
    )
    assert list(label_chunks(df, "germany", SPLIT)["chunk"]) == [
        "development",
        "test",
    ]
    assert set(label_chunks(df, "germany")["chunk"]) == {"development"}
    assert set(label_chunks(df, "synthetic")["chunk"]) == {"validation"}
    assert set(label_chunks(df, "synthetic", held_out_run=True)["chunk"]) == {
        "test"
    }
    # The Ebola rounds are retrospective before the fine-tuned model's
    # first submission and prospective from it.
    assert set(label_chunks(df, "ebola")["chunk"]) == {"retrospective"}
    assert list(label_chunks(df, "ebola", SPLIT)["chunk"]) == [
        "retrospective",
        "prospective",
    ]


def test_rows_that_name_their_chunk_keep_it() -> None:
    # A paper run's synthetic figures load the validation simulations
    # beside the test ones, each row labelled with its part.
    df = pd.DataFrame(
        {
            "origin_date": pd.to_datetime(["2022-02-09", "2022-02-10"]),
            "chunk": ["validation", "test"],
        }
    )
    got = label_chunks(df, "synthetic", held_out_run=True)
    assert list(got["chunk"]) == ["validation", "test"]


def test_main_figures_show_held_out_chunks_only_in_a_paper_run() -> None:
    for study in CHUNKS:
        assert shown_chunks(study, held_out_run=False) == DEVELOPMENT[study]
    for study in ("synthetic", "germany"):
        assert shown_chunks(study, held_out_run=True) == HELD_OUT[study]
    # The Ebola rounds before and from the first submission are two
    # markers a row in the paper run.
    assert shown_chunks("ebola", held_out_run=True) == CHUNKS["ebola"]


def test_rows_are_ranked_by_score_with_the_unscored_last() -> None:
    score = pd.Series({"a": 1.2, "b": 0.8, "c": np.nan})
    assert row_order(score, ["a", "b", "c", "d"]) == ["b", "a", "c", "d"]


def test_levels_follow_each_studys_hierarchy() -> None:
    rows = pd.DataFrame(
        {
            "study": ["germany"] * 3 + ["ebola"] * 3 + ["synthetic"] * 4,
            "location": [
                "DE",
                "DE-BY",
                "DE",
                "CD",
                "CD-KS",
                "CD-KS-01",
                "1-0001_CD",
                "1-0001_CD-01",
                "1-0001_CD-A1",
                "1-0001_CD-01-A1",
            ],
            "stratum": ["all", "all", "80+", *["all"] * 7],
        }
    )
    assert list(location_level(rows)) == [
        "national",
        "states",
        "age groups",
        "national",
        "provinces",
        "zones",
        "national",
        "places",
        "age groups",
        "places by age",
    ]


def test_our_models_are_five_rows_in_a_fixed_order() -> None:
    assert OURS == (
        "foundation",
        "randomwalknowcast",
        "foundation_zeroshot",
        "foundation_zeroshot_complete",
        "foundation_zeroshot_baselinenowcast",
    )
    # The fine-tuned model given the nowcast stays with the variants.
    assert "foundation_baselinenowcast" in VARIANTS
    assert "foundation_baselinenowcast" not in OURS


@pytest.mark.parametrize("study", ["synthetic", "germany", "ebola"])
def test_our_figure_names_each_model_once_in_the_fixed_order(study) -> None:
    fc, _ = dummy_study(study, seed=1, n_samples=20)
    fig = ours_figure(score_forecasts(fc), study=study, held_out_run=True)
    assert _names(fig) == [model_label(m, study) for m in OURS]
    named = [ax for ax in fig.axes if any(_ticks(ax))]
    assert [ax.get_gid() for ax in named] == ["rows"]
    plt.close(fig)


def _ticks(ax) -> list[str]:
    return [t.get_text() for t in ax.get_yticklabels() if t.get_text()]


def test_figures_have_no_titles_notes_or_model_legends(germany, ebola) -> None:
    figs = [
        ours_figure(germany, study="germany", split=SPLIT, held_out_run=True),
        ours_figure(germany, study="germany", chunks=["test"], style="bars"),
        hub_figure(germany, study="germany", split=SPLIT, held_out_run=True),
        hub_figure(ebola, study="ebola", held_out_run=True),
    ]
    names = {
        model_label(m) for m in set(germany["model"]) | set(ebola["model"])
    }
    for fig in figs:
        assert fig._suptitle is None
        assert not fig.texts
        for ax in fig.axes:
            assert not any(
                ax.get_title(loc=x) for x in ("left", "center", "right")
            )
        legend = {t.get_text() for lg in fig.legends for t in lg.get_texts()}
        assert not legend & names
        assert legend <= {p.capitalize() for p in WIS_PART_STACK}
        plt.close(fig)


def test_panels_are_lettered_and_labelled_by_what_they_show(germany) -> None:
    fig = ours_figure(germany, study="germany")
    labels = [
        t.get_text().replace("\n", " ")
        for t in fig.findobj(mpl.text.Annotation)
        if t.get_gid() == "panel-label"
    ]
    assert labels == [
        "Relative WIS",
        "Relative WIS (log scale)",
        "50% coverage",
        "95% coverage",
        "Bias",
        "Relative WIS by horizon",
        "Relative WIS by level",
    ]
    letters = [
        t.get_text()
        for t in fig.findobj(mpl.text.Annotation)
        if t.get_text() in set("ABCDEFGHIJ")
    ]
    assert letters == list("ABCDEFG")
    plt.close(fig)


def test_row_names_take_the_model_colour(germany) -> None:
    fig = ours_figure(germany, study="germany")
    for tick, model in zip(
        _axis(fig, "rows").get_yticklabels(), OURS, strict=True
    ):
        assert mpl.colors.same_color(
            tick.get_color(), model_style(model, OURS)[0]
        )
    plt.close(fig)


def test_a_development_build_scores_the_development_chunk_only(germany) -> None:
    fig = ours_figure(germany, study="germany", split=SPLIT)
    dev = germany.loc[germany["origin_date"] < SPLIT]
    rel = relative_scores(
        dev.loc[dev["model"].isin(OURS)], baseline=REFERENCE
    ).set_index("model")["rel_score"]
    drawn = [float(ln.get_xdata()[0]) for ln in _markers(_axis(fig, "rows"))]
    assert drawn == pytest.approx([rel[m] for m in OURS])
    plt.close(fig)


def test_each_chunk_is_a_marker_the_first_filled_the_second_open(ebola) -> None:
    fig = ours_figure(
        ebola, study="ebola", split=FIRST_SUBMITTED, held_out_run=True
    )
    marks = _markers(_axis(fig, "rows"))
    assert len(marks) == 2 * len(OURS)
    by_row: dict[float, list[bool]] = {}
    for ln in marks:
        y = float(ln.get_ydata()[0])
        by_row.setdefault(round(y), []).append((y, _filled(ln)))
    # The first chunk sits just above its row's line and the second just
    # below, so close values do not hide each other.
    assert all(
        [f for _, f in sorted(v)] == [True, False] for v in by_row.values()
    )
    assert all(abs(y - row) < 0.5 for row, v in by_row.items() for y, _ in v)
    plt.close(fig)


def test_a_figure_without_scores_keeps_its_rows_and_panels_empty(ebola) -> None:
    # The Ebola study has no prospective rounds with truth until weeks
    # after the fine-tuned model's first submission, so their figure is an
    # empty grid, never a made-up one.
    fig = ours_figure(ebola, study="ebola", chunks=["prospective"])
    assert _names(fig) == [model_label(m, "ebola") for m in OURS]
    assert len(fig.axes) >= 6
    assert not any(_markers(ax) or ax.patches for ax in fig.axes)
    plt.close(fig)
    fig = hub_figure(ebola, study="ebola", chunks=["prospective"])
    assert set(_names(fig)) == {model_label(m, "ebola") for m in HUB_OURS}
    assert not any(_markers(ax) or ax.patches for ax in fig.axes)
    plt.close(fig)


def test_bars_stack_one_chunks_relative_wis_from_its_parts(germany) -> None:
    fig = ours_figure(germany, study="germany", split=SPLIT, style="bars")
    dev = germany.loc[
        (germany["origin_date"] < SPLIT) & germany["model"].isin(OURS)
    ]
    rel = relative_scores(dev, baseline=REFERENCE).set_index("model")
    ax = _axis(fig, "rows")
    assert len(ax.patches) == 3 * len(OURS)
    ends = {}
    for bar in ax.patches:
        y = round(bar.get_y() + bar.get_height() / 2)
        ends[y] = max(ends.get(y, 0.0), bar.get_x() + bar.get_width())
    assert [ends[i] for i in range(len(OURS))] == pytest.approx(
        [rel.loc[m, "rel_score"] for m in OURS]
    )
    legend = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
    assert legend == [p.capitalize() for p in WIS_PART_STACK]
    plt.close(fig)
    with pytest.raises(ValueError, match="one chunk"):
        ours_figure(
            germany,
            study="germany",
            split=SPLIT,
            chunks=CHUNKS["germany"],
            style="bars",
        )


def test_hub_models_are_every_hub_team_with_ours_in_the_hub(germany) -> None:
    models = hub_models(germany["model"].unique())
    teams = {"hub_team_a", "hub_team_b", "hub_team_c"}
    assert teams | {"KIT-frozen_baseline", "hub_ensemble"} <= set(models)
    # The random walk nowcast, the fine-tuned model and zero-shot
    # Chronos-2 given the random walk nowcast, and the renewal model
    # where the study has it (the Ebola hub).
    assert {REFERENCE, "foundation"} <= set(models)
    assert "foundation_zeroshot_baselinenowcast" in hub_models(
        ["foundation_zeroshot_baselinenowcast", "team"]
    )
    # The hubs' own named models are hub models, with a name and a style.
    for model in HUB_SHARED:
        assert hub_models([model]) == [model]
        assert model_label(model) != model
        assert model in MODEL_STYLES
    order = ["Epiforecasts", "MedianEnsemble", "MeanEnsemble", "team"]
    assert row_colour("Epiforecasts", order) != NEUTRAL
    assert row_colour("MeanEnsemble", order) != NEUTRAL
    assert row_colour("MedianEnsemble", order) == NEUTRAL
    # What we submitted is a row; the renewal variants as issued are not.
    assert hub_models(["renewal_submitted", "renewal", "team"]) == [
        "renewal_submitted",
        "team",
    ]
    assert not {"foundation_zeroshot", "foundation_zeroshot_complete"} & set(
        models
    )


def test_hub_methods_follow_each_hub() -> None:
    assert HUB_METHODS == {"germany": "common", "ebola": "pairwise"}


def test_common_rows_keep_forecasts_every_model_made(germany) -> None:
    rows = hub_rows(germany)
    first = rows["origin_date"].min()
    gap = (rows["model"] == "hub_team_a") & (rows["origin_date"] == first)
    common, missing = common_rows(rows.loc[~gap])
    assert first not in set(common["origin_date"])
    counts = common.groupby("model").size()
    assert counts.nunique() == 1
    assert set(counts.index) == set(rows["model"])
    # Only the team with the gap misses forecasts.
    assert set(missing.loc[missing > 0].index) == {"hub_team_a"}


def test_shared_forecasts_count_those_the_reference_also_made(ebola) -> None:
    rows = hub_rows(ebola)
    first = rows["origin_date"].min()
    gap = (rows["model"] == REFERENCE) & (rows["origin_date"] == first)
    shared = shared_forecasts(rows.loc[~gap], REFERENCE)
    full = shared_forecasts(rows, REFERENCE)
    assert (shared < full).all()
    assert shared[REFERENCE] == (rows.loc[~gap, "model"] == REFERENCE).sum()


def test_german_hub_figure_ranks_by_relative_wis_on_common_forecasts(
    germany,
) -> None:
    rows = hub_rows(germany)
    first = rows["origin_date"].min()
    gap = (rows["model"] == "hub_team_b") & (rows["origin_date"] == first)
    fig = hub_figure(rows.loc[~gap], study="germany")
    common, _ = common_rows(rows.loc[~gap])
    rel = relative_scores(common, baseline=REFERENCE).set_index("model")
    assert rel.loc[REFERENCE, "rel_score"] == pytest.approx(1.0)
    assert _names(fig) == [
        model_label(m) for m in rel["rel_score"].sort_values().index
    ]
    gids = [ax.get_gid() for ax in fig.axes]
    # Mean national WIS, stacked from its parts, as the German hub's.
    assert "wis" in gids
    assert "rounds" not in gids
    assert len(_axis(fig, "wis").patches) == 3 * len(rel)
    plt.close(fig)


def test_the_ebola_hub_rows_group_alike_with_and_without_scores(
    ebola,
) -> None:
    # Real-time rows over retrospective ones, scored or not.
    empty = hub_figure(ebola.iloc[:0], study="ebola")
    ids = {model_label(m, "ebola"): m for m in HUB_OURS}
    groups = [row_group(ids[n], "ebola") for n in _names(empty)]
    order = ["Real time (submitted)", "Retrospective"]
    assert groups == sorted(groups, key=order.index)
    assert set(groups) == set(order)
    plt.close(empty)


def test_ebola_hub_figure_ranks_by_pairwise_skill(ebola) -> None:
    fig = hub_figure(
        ebola, study="ebola", split=FIRST_SUBMITTED, held_out_run=True
    )
    pair = pairwise_scores(hub_rows(ebola), baseline=REFERENCE).set_index(
        "model"
    )["pair_score"]
    assert pair[REFERENCE] == pytest.approx(1.0)
    # Ranked within the real-time rows and the retrospective rows.
    ranked, _ = group_rows(list(pair.sort_values().index), "ebola")
    assert _names(fig) == [model_label(m, "ebola") for m in ranked]
    # Two markers a row: the rounds before and from the first submission.
    assert len(_markers(_axis(fig, "rows"))) == 2 * len(pair)
    plt.close(fig)


def test_pairwise_hub_figures_show_what_each_score_rests_on(
    ebola, germany
) -> None:
    for scores, study, method in (
        (ebola, "ebola", None),
        (germany, "germany", "pairwise"),
    ):
        rows = hub_rows(scores)
        first = rows["origin_date"].min()
        gap = (rows["model"] == "hub_team_a") & (rows["origin_date"] == first)
        fig = hub_figure(
            rows.loc[~gap], study=study, method=method, chunks=CHUNKS[study]
        )
        shared = shared_forecasts(rows.loc[~gap], REFERENCE)
        counts = {t.get_text() for t in _axis(fig, "n").texts}
        assert {f"{n:,}" for n in shared} <= counts
        tiles = _axis(fig, "rounds").patches
        made = rows.loc[~gap].groupby("model")["origin_date"].nunique().sum()
        assert len(tiles) == made
        plt.close(fig)


def test_the_hub_baseline_is_drawn_as_a_hub_model(ebola, germany) -> None:
    # Only the random walk nowcast stands out as the reference; the hubs'
    # baselines are drawn and named as their other models are.
    for scores, study, base in (
        (ebola, "ebola", "BDBVHub-baseline"),
        (germany, "germany", "KIT-frozen_baseline"),
    ):
        fig = hub_figure(scores, study=study)
        row = _names(fig).index(model_label(base))
        tick = _axis(fig, "rows").get_yticklabels()[row]
        assert mpl.colors.same_color(tick.get_color(), INK["ink"])
        assert tick.get_fontweight() == "normal"
        ref = _names(fig).index(model_label(REFERENCE))
        assert _axis(fig, "rows").get_yticklabels()[ref].get_fontweight() == (
            "bold"
        )
        dots = [
            ln
            for ln in _markers(_axis(fig, "rows"))
            if ln.get_ydata()[0] == pytest.approx(row, abs=0.5)
        ]
        assert dots
        assert all(
            mpl.colors.same_color(ln.get_markeredgecolor(), NEUTRAL)
            for ln in dots
        )
        plt.close(fig)


def _key(ax) -> list[str]:
    return [t.get_text() for t in ax.texts if t.get_gid() == "ratio-key"]


def test_by_horizon_and_level_panels_each_have_a_ratio_axis(ebola) -> None:
    # Each within-row panel carries its own scale: a ratio over 1, 1 and
    # its inverse, on an axis line at the panel's right edge.
    fig = hub_figure(ebola, study="ebola")
    for gid in ("hz", "level"):
        ax = _axis(fig, gid)
        key = _key(ax)
        assert len(key) == 3
        assert key[1] == "1"
        assert key[2] in ("2/3", f"1/{key[0]}")
        axis = [ln for ln in ax.lines if ln.get_gid() == "ratio-axis"]
        assert len(axis) == 1
        assert list(axis[0].get_xdata()) == [1.0, 1.0]
        assert list(axis[0].get_ydata()) == pytest.approx([-_SWING, _SWING])
    plt.close(fig)


def test_each_within_row_panel_scales_to_its_own_values() -> None:
    from paperfigs.rows import _spark

    order = ["a", "b"]
    near = pd.DataFrame({1: [1.2, 0.9], 2: [1.1, 0.8]}, index=order)
    far = pd.DataFrame({1: [15.0, 0.9], 2: [1.1, 0.1]}, index=order)
    fig, (left, right) = plt.subplots(1, 2)
    _spark(left, [near], order, line=True)
    _spark(right, [far], order, line=False)
    assert _key(left) == ["1.5", "1", "2/3"]
    assert _key(right) == ["20", "1", "1/20"]
    plt.close(fig)


def test_the_rounds_panel_labels_every_round(ebola) -> None:
    with theme():
        fig = hub_figure(ebola, study="ebola", chunks=CHUNKS["ebola"])
    fig.canvas.draw()
    rounds = sorted(hub_rows(ebola)["origin_date"].unique())
    shown = [
        t.get_text()
        for t in _axis(fig, "rounds").get_xticklabels()
        if t.get_visible() and t.get_text()
    ]
    assert shown == [f"{pd.Timestamp(r):%-d %b}" for r in rounds]
    plt.close(fig)


def test_round_cover_is_the_share_of_a_rounds_places(ebola) -> None:
    rows = hub_rows(ebola)
    place = rows["location"].unique()[0]
    first = rows["origin_date"].min()
    gap = (
        (rows["model"] == "hub_team_a")
        & (rows["origin_date"] == first)
        & (rows["location"] == place)
    )
    cover = round_cover(rows.loc[~gap])
    n = rows["location"].nunique()
    assert cover.loc["hub_team_a", first] == pytest.approx((n - 1) / n)
    assert (cover.drop(index="hub_team_a") == 1).all().all()
    assert list(cover.columns) == sorted(cover.columns)


@pytest.fixture(scope="module")
def trajectories():
    fc, obs = dummy_study("ebola", seed=3, n_samples=20)
    delays = pd.Series(21, index=sorted(fc["location"].unique()))
    fc = attach_truth(fc, rolling_truth(obs, delays))
    keep = [*HUB_OURS, "hub_team_a", "hub_team_b"]
    fc = fc.loc[fc["model"].isin(keep)]
    # One team forecasts fewer places.
    few = sorted(fc["location"].unique())[:3]
    return fc.loc[(fc["model"] != "hub_team_b") | fc["location"].isin(few)]


def test_trajectories_are_scored_jointly_over_the_places_a_pair_shares(
    trajectories,
) -> None:
    pairs = place_energy(trajectories)
    n = trajectories["location"].nunique()
    with_few = pairs.loc[
        (pairs["model"] == "hub_team_b") | (pairs["other"] == "hub_team_b")
    ]
    assert set(with_few["n_places"]) == {3}
    assert set(pairs.drop(index=with_few.index)["n_places"]) == {n}
    assert (pairs["energy_log"] > 0).all()
    # Each pair is scored both ways on the same cells.
    ab = pairs.loc[
        (pairs["model"] == "foundation") & (pairs["other"] == REFERENCE)
    ]
    ba = pairs.loc[
        (pairs["model"] == REFERENCE) & (pairs["other"] == "foundation")
    ]
    assert len(ab) == len(ba) > 0


def test_pairwise_joint_skill_is_relative_to_the_reference(
    trajectories,
) -> None:
    pairs = place_energy(trajectories)
    skill = pairwise_joint(pairs, REFERENCE)
    overall = skill.loc[skill["horizon"].isna()].set_index("model")
    assert overall.loc[REFERENCE, "value"] == pytest.approx(1.0)
    assert set(overall.index) == set(trajectories["model"])
    assert (overall["value"] > 0).all()
    by_horizon = skill.loc[skill["horizon"].notna()]
    assert set(by_horizon["horizon"]) == set(trajectories["horizon"])
    ref = by_horizon.loc[by_horizon["model"] == REFERENCE, "value"]
    assert ref.to_numpy() == pytest.approx(1.0)
    assert pairwise_joint(pairs.iloc[:0], REFERENCE).empty


def test_joint_figure_ranks_the_trajectory_models(trajectories) -> None:
    pairs = place_energy(trajectories)
    skill = {
        "retrospective": pairwise_joint(pairs, REFERENCE),
        "all": pairwise_joint(pairs, REFERENCE, by_horizon=False),
    }
    fig = joint_figure(
        skill, round_cover(trajectories), chunks=["retrospective"]
    )
    order = skill["all"].set_index("model")["value"].sort_values().index
    ranked, _ = group_rows(list(order), "ebola")
    assert _names(fig) == [model_label(m, "ebola") for m in ranked]
    assert [ax.get_gid() for ax in fig.axes] == ["rows", "hz", "rounds", "n"]
    plt.close(fig)
    empty = joint_figure({})
    assert set(_names(empty)) == {model_label(m, "ebola") for m in HUB_OURS}
    plt.close(empty)


def test_studies_have_the_main_and_si_row_figures() -> None:
    from paperpipe.outputs import figure_names

    for study in ("germany", "ebola"):
        assert figure_names(study, "main") == ("nowcasts", "results", "hub")
    assert figure_names("synthetic", "main") == ("nowcasts", "results")
    for study, chunks in CHUNKS.items():
        si = figure_names(study, "si")
        assert "si-variants" in si
        # One full figure per chunk, with the WIS decomposition.
        assert {f"si-decomposition-{c}" for c in chunks} <= set(si)
        assert "si-results-development" in si
    germany = figure_names("germany", "si")
    assert {"si-hub-development", "si-hub-pairwise"} <= set(germany)
    ebola = figure_names("ebola", "si")
    assert "si-hub-development" in ebola
    assert "si-hub-pairwise" not in ebola
    # The joint score of trajectories is the Ebola study's only. Its main
    # figure against the hub is on the fair CRPS, so the SI has no other.
    assert "si-hub-energy" in ebola
    assert "si-hub-crps" not in ebola
    for other in ("synthetic", "germany"):
        assert "si-hub-energy" not in figure_names(other, "si")


def test_figures_step_knows_the_run_and_the_first_submission() -> None:
    from paperpipe.__main__ import build_parser

    args = ["figures", "ebola", "--scores", "s", "--locations", "l"]
    args += ["--main-dir", "m", "--si-dir", "s", "--meta", "x"]
    args += ["--truth", "t", "--config", "{}", "--forecasts", "f"]
    args += ["--observations", "o", "--mode", "paper"]
    assert build_parser().parse_args(args).mode == "paper"
    workflow = Path(__file__).parents[1] / "workflow"
    text = (workflow / "Snakefile").read_text()
    rule = text[text.index('f"figures_{study}"') :]
    rule = rule[: rule.index("\n# ")]
    assert "--mode {wildcards.mode}" in rule
    config = yaml.safe_load((workflow / "config.yaml").read_text())
    # One key for the Ebola split, the fine-tuned model's first hub
    # submission, outside the held-out block.
    assert config["ebola"]["prospective_from"] == "2026-12-05"


def test_figures_step_splits_ebola_at_its_split(monkeypatch) -> None:
    # The Ebola figures split the rounds at `--split`, the first
    # prospective round, as the German figures split their periods.
    import json
    from types import SimpleNamespace

    import paperpipe.__main__ as cli

    seen = {}
    monkeypatch.setattr(cli, "_read", lambda path: path)
    monkeypatch.setattr(cli, "validate_forecasts", lambda x: x)
    monkeypatch.setattr(cli, "validate_observations", lambda x: x)
    monkeypatch.setattr(cli, "read_meta", lambda _: {"source": "hub"})
    monkeypatch.setattr(cli, "baseline_of", lambda _: "baseline")
    monkeypatch.setattr(cli, "write_figures", lambda *_, **k: seen.update(k))
    args = SimpleNamespace(
        config=json.dumps({"nowcasts": []}),
        study="ebola",
        forecasts="f",
        observations="o",
        scores="s",
        locations="l",
        main_dir="m",
        si_dir="si",
        split="2026-12-05",
        crps_scores=None,
        meta="x",
        truth="t",
        mode="development",
        **dict.fromkeys(DEVELOPMENT_OPTIONS),
    )
    cli._figures(args)
    assert seen["split"] == pd.Timestamp("2026-12-05")
    assert "prospective" not in seen


DEVELOPMENT_OPTIONS = tuple(f"development_{n}" for n in DEVELOPMENT_FILES)


def test_figures_step_reads_the_development_build_s_files(monkeypatch) -> None:
    # A paper run's synthetic figures also read the development build's
    # forecasts, observations, truth and scores: the validation
    # simulations.
    import json
    from types import SimpleNamespace

    import paperpipe.__main__ as cli

    seen = {}
    monkeypatch.setattr(cli, "_read", lambda path: path)
    monkeypatch.setattr(cli, "validate_forecasts", lambda x: x)
    monkeypatch.setattr(cli, "validate_observations", lambda x: x)
    monkeypatch.setattr(cli, "read_meta", lambda _: {"source": "real"})
    monkeypatch.setattr(cli, "baseline_of", lambda _: "baseline")
    monkeypatch.setattr(cli, "write_figures", lambda *_, **k: seen.update(k))
    args = SimpleNamespace(
        config=json.dumps({"nowcasts": [], "heldout": {}}),
        study="synthetic",
        forecasts="f",
        observations="o",
        scores="s",
        locations="l",
        main_dir="m",
        si_dir="si",
        split=None,
        crps_scores=None,
        meta="x",
        truth="t",
        mode="paper",
        **{o: f"dev-{o}" for o in DEVELOPMENT_OPTIONS},
    )
    cli._figures(args)
    assert seen["development"] == {
        "forecasts": "dev-development_forecasts",
        "observations": "dev-development_observations",
        "truth": "dev-development_truth",
        "scores": "dev-development_scores",
    }
    args = SimpleNamespace(
        **{**vars(args), **dict.fromkeys(DEVELOPMENT_OPTIONS)}
    )
    cli._figures(args)
    assert seen["development"] is None


def test_figures_by_chunk_show_the_validation_rows_the_rest_do_not(
    monkeypatch, tmp_path
) -> None:
    # The development build's rows join a paper run's as the validation
    # chunk, for the figures drawn by chunk; the other figures, like the
    # tables, keep to the test simulations.
    import paperpipe.outputs as outputs

    seen = {}

    def capture(*args, **_):
        seen["args"] = args
        return {}

    monkeypatch.setattr(outputs, "_figures", capture)
    monkeypatch.setattr(outputs, "figure_names", lambda *_: ())

    def frame(where: str) -> pd.DataFrame:
        return pd.DataFrame(
            {"model": [REFERENCE], "location": [where], "value": [1.0]}
        )

    outputs.write_figures(
        "synthetic",
        frame("test"),
        frame("test"),
        frame("test"),
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        truth=frame("test"),
        nowcasts={},
        baseline=REFERENCE,
        held_out_run=True,
        development={
            name: frame("validation")
            for name in ("forecasts", "observations", "truth", "scores")
        },
    )
    forecasts, observations, scores = seen["args"][1:4]
    truth = seen["args"][6]
    for got in (forecasts, observations, scores, truth):
        assert list(got["location"]) == ["validation", "test"]
        assert list(got["chunk"]) == ["validation", "test"]
    own = outputs.own_rows(scores, "synthetic", held_out_run=True)
    assert list(own["location"]) == ["test"]
    # A development build, and a study without loaded chunks, keeps all.
    assert outputs.own_rows(frame("x"), "synthetic").equals(frame("x"))
    # Until the test simulations are scored the figures wait on them.
    seen.clear()
    outputs.write_figures(
        "synthetic",
        frame("test"),
        frame("test"),
        frame("test").iloc[:0],
        pd.DataFrame(),
        tmp_path / "main",
        tmp_path / "si",
        truth=frame("test"),
        nowcasts={},
        baseline=REFERENCE,
        held_out_run=True,
        development={n: frame("validation") for n in DEVELOPMENT_FILES},
    )
    assert "args" not in seen


def _synthetic_run(seed: int) -> tuple[dict, pd.DataFrame]:
    """Return a dummy synthetic run's frames and its locations."""
    from paperfigs.scores import score_forecasts
    from paperfigs.truth import attach_truth, rolling_truth
    from paperpipe.studies import load_data, run_forecasts

    obs, locations = load_data("synthetic", seeds=[seed])
    fc = run_forecasts("synthetic", seeds=[seed], n_samples=5)
    delays = locations.set_index("location")["delay_days"]
    truth = rolling_truth(obs, delays)
    frames = {
        "forecasts": fc,
        "observations": obs,
        "truth": truth,
        "scores": score_forecasts(attach_truth(fc, truth)),
    }
    return frames, locations


def test_only_the_figures_by_chunk_draw_the_validation_simulations(
    monkeypatch, tmp_path
) -> None:
    import paperpipe.outputs as outputs

    dev, _ = _synthetic_run(1)
    own, locations = _synthetic_run(2)
    chunks = {}

    def spy(name, real):
        def call(*args, **kwargs):
            # Every frame passed, by position: scores, then any forecasts,
            # observations and truth.
            for i, df in enumerate(args):
                if isinstance(df, pd.DataFrame):
                    got = df.get("chunk", ["test"])
                    chunks.setdefault((name, i), set()).update(got)
            return real(*args, **kwargs)

        monkeypatch.setattr(outputs, name, call)

    spied = ("ours_results", "ours_figure", "si_wis_over_time")
    for name in (*spied, "si_scores_by_factor"):
        spy(name, getattr(outputs, name))
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "workflow" / "config.yaml").read_text()
    )
    outputs.write_figures(
        "synthetic",
        own["forecasts"],
        own["observations"],
        own["scores"],
        locations,
        tmp_path / "main",
        tmp_path / "si",
        truth=own["truth"],
        nowcasts=config["nowcasts"],
        baseline=REFERENCE,
        held_out_run=True,
        development=dev,
    )
    both = {"validation", "test"}
    # The results figure's scores, forecasts, observations and truth.
    for i in range(4):
        assert chunks[("ours_results", i)] == both
    assert chunks[("ours_figure", 0)] == both
    assert chunks[("si_wis_over_time", 0)] == {"test"}
    assert chunks[("si_scores_by_factor", 0)] == {"test"}


def test_theme_uses_an_installed_journal_face() -> None:
    from matplotlib import font_manager

    assert FONTS
    assert set(FONTS) <= set(font_manager.get_font_names())
    with theme():
        assert mpl.rcParams["font.sans-serif"] == list(FONTS)


def test_captions_not_figures_name_the_checkpoint_and_the_parts() -> None:
    text = (Path(__file__).parents[1] / "main.qmd").read_text()
    for study, chunks in CHUNKS.items():
        start = text.index(f"build/figures/main/{study}-results.png")
        caption = text[start : text.index("\n:::", start)]
        assert "{{< meta results.finetuned >}}" in caption
        # The figure shows both parts, so its caption names both.
        for chunk in chunks:
            assert chunk in caption


def _texts(fig) -> list:
    return [
        t
        for t in fig.findobj(mpl.text.Text)
        if t.get_text().strip() and t.get_visible()
    ]


@pytest.mark.parametrize("kind", ["ours", "bars", "hub", "pairwise"])
def test_figures_fit_the_journals_page_and_type(germany, kind) -> None:
    # PLOS: at most 7.5 by 8.75 inches, text of 8 to 12 points.
    with theme():
        fig = {
            "ours": lambda: ours_figure(germany, study="germany"),
            "bars": lambda: ours_figure(germany, study="germany", style="bars"),
            "hub": lambda: hub_figure(germany, study="germany"),
            "pairwise": lambda: hub_figure(
                germany, study="germany", method="pairwise"
            ),
        }[kind]()
    assert fig.get_figwidth() == WIDTH_IN == 7.5
    assert fig.get_figheight() <= 8.75
    sizes = {t.get_fontsize() for t in _texts(fig)}
    assert min(sizes) >= 8
    assert max(sizes) <= 12
    plt.close(fig)


def test_reference_values_are_labelled_ticks(germany) -> None:
    with theme():
        fig = ours_figure(germany, study="germany")
    fig.canvas.draw()
    for gid, at in (("rows", "1"), ("log", "1"), ("bias", "0")):
        shown = [
            t.get_text()
            for t in _axis(fig, gid).get_xticklabels()
            if t.get_visible()
        ]
        assert at in shown
    for col in ("coverage_50", "coverage_95"):
        shown = [
            t.get_text()
            for t in _axis(fig, col).get_xticklabels()
            if t.get_visible()
        ]
        assert f"0.{col.split('_')[1]}".rstrip("0") in shown
    plt.close(fig)


def test_tick_labels_do_not_touch(germany) -> None:
    with theme():
        fig = ours_figure(germany, study="germany")
    fig.canvas.draw()
    for ax in fig.axes:
        boxes = sorted(
            (t.get_window_extent().x0, t.get_window_extent().x1)
            for t in ax.get_xticklabels()
            if t.get_visible() and t.get_text() and t.get_rotation() == 0
        )
        assert all(a[1] < b[0] for a, b in pairwise(boxes))
    plt.close(fig)


def test_a_tiff_is_saved_as_the_journal_takes_it(germany, tmp_path) -> None:
    from PIL import Image

    with theme():
        fig = ours_figure(germany, study="germany")
        path = save_figure(fig, tmp_path / "Fig1.tif")
    plt.close(fig)
    with Image.open(path) as image:
        assert image.mode == "RGB"
        assert image.info["compression"] == "tiff_lzw"
        assert round(float(image.info["dpi"][0])) == DPI == 300
        assert image.size[0] == round(WIDTH_IN * DPI)


def test_a_narrow_panel_keeps_its_reference_tick() -> None:
    # Where tick labels crowd, the nominal level stays and its
    # neighbours go, whatever the reference value is.
    from paperfigs.rows import _clear_ticks, _dots

    with theme():
        fig = plt.figure(figsize=(2.0, 1.0))
        ax = fig.add_axes((0.1, 0.3, 0.25, 0.6))
        _dots(ax, [pd.Series({"a": 0.2, "b": 0.8})], ["a", "b"], at=0.5)
        _clear_ticks(fig)
    shown = [t.get_text() for t in ax.get_xticklabels() if t.get_visible()]
    assert "0.5" in shown
    plt.close(fig)
