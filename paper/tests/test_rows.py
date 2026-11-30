import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from nowcasteval.labels import model_label

from paperfigs.dummy import dummy_factors, dummy_study
from paperfigs.periods import PERIODS
from paperfigs.rows import (
    HUB_OURS,
    OURS,
    hub_figure,
    hub_models,
    hub_rows,
    label_parts,
    location_level,
    ours_figure,
    row_order,
)
from paperfigs.scores import pairwise_scores, score_forecasts
from paperfigs.style import model_style

SPLIT = pd.Timestamp("2022-02-10")
REFERENCE = "randomwalknowcast"


@pytest.fixture(scope="module")
def germany():
    fc, obs = dummy_study("germany", seed=2, n_samples=20)
    return fc, obs, score_forecasts(fc)


@pytest.fixture(scope="module")
def ebola():
    fc, obs = dummy_study("ebola", seed=3, n_samples=20)
    return fc, obs, score_forecasts(fc)


def _row_axes(fig):
    """Axes that name models on their y axis: score panels' left facets."""
    return [ax for ax in fig.axes if ax.get_gid() == "rows"]


def _ticks(ax) -> list[str]:
    return [t.get_text() for t in ax.get_yticklabels()]


def _legend_texts(fig) -> set[str]:
    return {t.get_text() for leg in fig.legends for t in leg.get_texts()}


def test_parts_split_at_the_date_or_follow_the_run() -> None:
    df = pd.DataFrame(
        {"origin_date": pd.to_datetime(["2022-02-09", "2022-02-10"])}
    )
    assert list(label_parts(df, SPLIT, False)["period"]) == list(PERIODS)
    assert set(label_parts(df, None, False)["period"]) == {PERIODS[0]}
    assert set(label_parts(df, None, True)["period"]) == {PERIODS[1]}


def test_rows_are_ranked_by_the_latest_part_present() -> None:
    scores = {
        PERIODS[0]: pd.Series({"a": 0.5, "b": 2.0, "c": 1.0}),
        PERIODS[1]: pd.Series({"a": 1.5, "b": 0.8, "c": 1.0}),
    }
    assert row_order(scores, ["a", "b", "c"]) == ["b", "c", "a"]
    only_dev = {PERIODS[0]: scores[PERIODS[0]]}
    assert row_order(only_dev, ["a", "b", "c"]) == ["a", "c", "b"]


def test_models_without_a_score_go_last() -> None:
    scores = {PERIODS[0]: pd.Series({"a": 2.0, "b": 0.5})}
    assert row_order(scores, ["a", "b", "z"]) == ["b", "a", "z"]


def test_levels_of_german_and_ebola_rows() -> None:
    rows = pd.DataFrame(
        {
            "location": ["DE", "DE-BY", "DE", "CD", "CD-HU", "CD-HU-BU"],
            "stratum": ["all", "all", "00-04", "all", "all", "all"],
        }
    )
    assert list(location_level(rows)) == [
        "national",
        "states",
        "age groups",
        "national",
        "provinces",
        "zones",
    ]


def test_our_figure_names_every_model_on_its_axis(germany) -> None:
    fc, obs, scores = germany
    fig = ours_figure(fc, obs, scores, study="germany", models=OURS)
    axes = _row_axes(fig)
    assert axes
    names = {model_label(m) for m in OURS}
    for ax in axes:
        assert set(_ticks(ax)) == names
    # One order across every panel.
    assert len({tuple(_ticks(ax)) for ax in axes}) == 1
    plt.close(fig)


def test_no_legend_names_a_model(germany) -> None:
    fc, obs, scores = germany
    for fig in (
        ours_figure(fc, obs, scores, study="germany", models=OURS),
        hub_figure(scores, study="germany"),
    ):
        every = {model_label(m) for m in fc["model"].unique()}
        assert not _legend_texts(fig) & every
        plt.close(fig)


def test_tick_labels_take_the_model_colour(germany) -> None:
    fc, obs, scores = germany
    fig = ours_figure(fc, obs, scores, study="germany", models=OURS)
    ax = _row_axes(fig)[0]
    by_label = {model_label(m): m for m in OURS}
    for t in ax.get_yticklabels():
        want = mpl.colors.to_hex(model_style(by_label[t.get_text()], OURS)[0])
        assert mpl.colors.to_hex(t.get_color()) == want
    plt.close(fig)


def test_held_out_part_is_a_placeholder_until_it_has_rows(germany) -> None:
    fc, obs, scores = germany
    dev = scores.loc[scores["origin_date"] < SPLIT]
    fig = ours_figure(fc, obs, dev, study="germany", models=OURS)
    held = [ax for ax in fig.axes if ax.get_gid() == "placeholder"]
    assert held
    text = " ".join(t.get_text() for ax in held for t in ax.texts)
    assert "paper run" in text
    plt.close(fig)
    fig = ours_figure(
        fc, obs, scores, study="germany", models=OURS, split=SPLIT
    )
    assert not [ax for ax in fig.axes if ax.get_gid() == "placeholder"]
    plt.close(fig)


def test_our_figure_ranks_by_relative_score(germany) -> None:
    fc, obs, scores = germany
    dev = scores.loc[scores["origin_date"] < SPLIT]
    fig = ours_figure(fc, obs, dev, study="germany", models=OURS)
    ticks = _ticks(_row_axes(fig)[0])
    sub = dev.loc[dev["model"].isin(OURS)]
    totals = sub.groupby("model")["score"].mean()
    want = [model_label(m) for m in totals.sort_values().index]
    # Every model scores every forecast here, so the relative WIS ranks
    # as the mean WIS does.
    assert ticks == want
    plt.close(fig)


def test_hub_models_are_every_hub_team_with_two_of_ours(germany) -> None:
    _, _, scores = germany
    models = hub_models(scores["model"].unique())
    teams = {"hub_team_a", "hub_team_b", "hub_team_c"}
    assert teams | {"KIT-frozen_baseline", "hub_ensemble"} <= set(models)
    assert set(HUB_OURS) <= set(models)
    assert REFERENCE in HUB_OURS
    assert not {"foundation_zeroshot", "foundation_zeroshot_complete"} & set(
        models
    )


def test_hub_figure_ranks_by_pairwise_skill(ebola) -> None:
    _, _, scores = ebola
    fig = hub_figure(scores, study="ebola", held_out_run=True)
    ticks = _ticks(_row_axes(fig)[0])
    pair = pairwise_scores(hub_rows(scores), baseline=REFERENCE).set_index(
        "model"
    )["pair_score"]
    assert pair[REFERENCE] == pytest.approx(1.0)
    assert ticks == [model_label(m) for m in pair.sort_values().index]
    plt.close(fig)


def test_figures_have_lettered_panels(germany) -> None:
    fc, obs, scores = germany
    fig = ours_figure(fc, obs, scores, study="germany", models=OURS)
    letters = {ax.get_title(loc="left") for ax in fig.axes} - {""}
    assert letters == set("ABCDEFG")
    plt.close(fig)
    fig = hub_figure(scores, study="germany")
    letters = {ax.get_title(loc="left") for ax in fig.axes} - {""}
    assert letters == set("ABCDE")
    plt.close(fig)


def test_synthetic_figure_breaks_down_by_scenario_factor() -> None:
    fc, obs = dummy_study("synthetic", seed=1, n_samples=20)
    scores = score_forecasts(fc)
    fig = ours_figure(
        fc,
        obs,
        scores,
        study="synthetic",
        models=OURS,
        factors=dummy_factors(fc),
    )
    titles = " ".join(ax.get_title() for ax in fig.axes)
    assert "scenario factor" in titles
    texts = " ".join(t.get_text() for t in fig.findobj(mpl.text.Text))
    assert "Validation simulations" in texts
    grid = next(ax for ax in fig.axes if ax.get_title() == "By scenario factor")
    cells = [t.get_text() for t in grid.texts]
    assert sum(c.replace(".", "").isdigit() for c in cells) >= len(OURS)
    plt.close(fig)


def test_case_studies_have_our_and_the_hub_figures() -> None:
    from paperpipe.outputs import figure_names

    for study in ("germany", "ebola"):
        assert figure_names(study, "main") == ("nowcasts", "results", "hub")
        assert "si-variants" in figure_names(study, "si")
    assert figure_names("synthetic", "main") == ("nowcasts", "results")
    assert "si-variants" in figure_names("synthetic", "si")


def test_figures_step_knows_the_run() -> None:
    # A paper run's rows without a split are the held-out part.
    from pathlib import Path

    from paperpipe.__main__ import build_parser

    args = ["figures", "ebola", "--scores", "s", "--locations", "l"]
    args += ["--main-dir", "m", "--si-dir", "s", "--meta", "x"]
    args += ["--truth", "t", "--config", "{}", "--forecasts", "f"]
    args += ["--observations", "o", "--mode", "paper"]
    assert build_parser().parse_args(args).mode == "paper"
    snakefile = Path(__file__).parents[1] / "workflow" / "Snakefile"
    text = snakefile.read_text()
    rule = text[text.index('f"figures_{study}"') :]
    rule = rule[: rule.index("\n# ")]
    assert "--mode {wildcards.mode}" in rule


def test_common_rows_keep_forecasts_every_model_made(germany) -> None:
    from paperfigs.scores import common_rows

    _, _, scores = germany
    rows = hub_rows(scores)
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
    from paperfigs.scores import shared_forecasts

    _, _, scores = ebola
    rows = hub_rows(scores)
    first = rows["origin_date"].min()
    gap = (rows["model"] == REFERENCE) & (rows["origin_date"] == first)
    shared = shared_forecasts(rows.loc[~gap], REFERENCE)
    full = shared_forecasts(rows, REFERENCE)
    assert (shared < full).all()
    assert shared[REFERENCE] == (rows.loc[~gap, "model"] == REFERENCE).sum()


def test_hub_methods_follow_each_hub() -> None:
    from paperfigs.rows import HUB_METHODS

    assert HUB_METHODS == {"germany": "common", "ebola": "pairwise"}


def test_german_hub_figure_ranks_by_relative_wis_on_common_forecasts(
    germany,
) -> None:
    from paperfigs.scores import common_rows, relative_scores

    _, _, scores = germany
    rows = hub_rows(scores)
    first = rows["origin_date"].min()
    gap = (rows["model"] == "hub_team_b") & (rows["origin_date"] == first)
    fig = hub_figure(rows.loc[~gap], study="germany")
    common, _ = common_rows(rows.loc[~gap])
    rel = relative_scores(common, baseline=REFERENCE).set_index("model")
    ticks = _ticks(_row_axes(fig)[0])
    assert ticks == [
        model_label(m) for m in rel["rel_score"].sort_values().index
    ]
    titles = {ax.get_title() for ax in fig.axes}
    assert "Shared" not in titles
    plt.close(fig)


def test_pairwise_hub_figure_shows_shared_forecasts(ebola, germany) -> None:
    for scores, study, method in (
        (ebola[2], "ebola", None),
        (germany[2], "germany", "pairwise"),
    ):
        fig = hub_figure(scores, study=study, method=method)
        titles = {ax.get_title() for ax in fig.axes}
        assert "Shared" in titles
        plt.close(fig)


def test_germany_si_has_the_pairwise_hub_check() -> None:
    from paperpipe.outputs import figure_names

    assert "si-hub-pairwise" in figure_names("germany", "si")
    assert "si-hub-pairwise" not in figure_names("ebola", "si")


def test_figure_note_names_the_fine_tuned_checkpoint(tmp_path) -> None:
    import json

    from paperpipe.config import checkpoint_note

    ck = tmp_path / "finetuned" / "train" / "n3200"
    ck.mkdir(parents=True)
    (ck / "held-out.json").write_text(json.dumps({"held_out_loss": 0.2573}))
    note = checkpoint_note({"finetuned_record": f"{ck}/published.json"})
    assert note == (
        "Fine-tuned model: checkpoint n3200 of run finetuned "
        "(held-out loss 0.257)."
    )
    assert checkpoint_note({"finetuned_record": None}) == ""
