"""Tests of the simulation summary figures (`paperfigs.sim_figures`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.lines import Line2D


def _counts(days: int = 30, lags: int = 10) -> pd.DataFrame:
    """One outbreak whose onsets are each reported over `lags` days."""
    rows = []
    for day in range(days):
        ref = pd.Timestamp("2026-01-01") + pd.Timedelta(days=day)
        for lag in range(lags):
            rows.append(
                {
                    "outbreak": "34400-0001-1",
                    "location": "P01",
                    "reference_date": ref.date().isoformat(),
                    "report_date": (ref + pd.Timedelta(days=lag))
                    .date()
                    .isoformat(),
                    "count": 1 + day,
                }
            )
    return pd.DataFrame(rows)


def _sims(n: int = 101) -> pd.DataFrame:
    """Simulations with every summary the figures read, evenly spread."""
    rng = np.random.default_rng(1)
    x = np.linspace(0, 1, n)
    return pd.DataFrame(
        {
            "outbreak": [f"34400-{i:04d}" for i in range(n)],
            "round": [34 if i % 2 else 35 for i in range(n)],
            "weekly_growth_max": x,
            "weekly_growth_sd": x / 2,
            "max_growth_14d": x / 10,
            "delay_q50": 1 + 10 * x,
            "delay_q90": 5 + 20 * x,
            "delay_q99": 10 + 50 * x,
            "mean_delay": 2 + 10 * x,
            "delay_mean": 2 + 10 * x,
            "day0_share": x / 2,
            "reported_7d": 0.5 + x / 2,
            "negative_share": x / 10,
            "withdrawn": x / 20,
            "zero_share": x / 5,
            "weekday_amplitude": 1 + x,
            "mean_daily": 10 ** (3 * x),
            "gt_mean": 2 + 10 * x,
            "r_q95": 1 + x,
            "ascertainment": x,
            "n_places": rng.integers(1, 10, n),
            "n_ages": rng.integers(1, 5, n),
            "window": rng.choice(["early", "established"], n),
            "delay_family": rng.choice(["gamma", "lognormal"], n),
            "report_days": rng.choice(["daily", "weekly"], n),
            "layout": rng.choice(["single", "places", "ages"], n),
        }
    )


def _reference() -> pd.DataFrame:
    """German values of some summaries, one missing for the ages."""
    return pd.DataFrame(
        {
            "Germany national": {
                "weekly_growth_max": 0.3,
                "delay_q50": 4.0,
                "day0_share": 0.2,
                "negative_share": 0.05,
            },
            "Germany states": {
                "weekly_growth_max": 0.4,
                "delay_q50": 5.0,
                "day0_share": 0.1,
                "negative_share": 0.04,
            },
            "Germany ages": {
                "weekly_growth_max": 0.5,
                "delay_q50": 6.0,
                "day0_share": np.nan,
                "negative_share": 0.03,
            },
            "sim_q5": dict.fromkeys(
                ["weekly_growth_max", "delay_q50", "day0_share"], 0.0
            ),
        }
    )


def _german_marks(ax) -> list[str]:
    """The German series marked on a panel, by their labels."""
    return [
        line.get_label()
        for line in ax.get_lines()
        if str(line.get_label()).startswith("Germany")
    ]


def test_the_triangle_sums_counts_by_reference_and_delay_week() -> None:
    from paperfigs.sim_figures import triangle

    counts = _counts()
    tri = triangle(counts, "34400-0001")
    # 30 days of onsets are five weeks; delays of 0 to 9 days two weeks.
    assert tri.shape == (5, 2)
    assert tri.to_numpy().sum() == counts["count"].sum()
    # Each onset day has seven reports in its first delay week.
    assert tri.iloc[0, 0] == 7 * sum(range(1, 8))
    assert tri.index.name == "reference_week"
    assert tri.columns.name == "delay_week"


def test_the_triangle_reads_the_first_draw_only() -> None:
    from paperfigs.sim_figures import triangle

    counts = _counts()
    other = counts.assign(outbreak="34400-0001-2", count=1000)
    tri = triangle(pd.concat([counts, other]), "34400-0001")
    assert tri.to_numpy().sum() == counts["count"].sum()


def test_quantiles_are_the_5_25_50_75_and_95_percent() -> None:
    from paperfigs.sim_figures import quantiles

    q = quantiles(pd.Series(np.arange(101.0)))
    assert list(q.index) == [0.05, 0.25, 0.5, 0.75, 0.95]
    assert q.loc[0.05] == pytest.approx(5.0)
    assert q.loc[0.95] == pytest.approx(95.0)
    # Missing values are left out.
    q = quantiles(pd.Series([np.nan, 1.0, 1.0]))
    assert q.loc[0.5] == 1.0


def test_german_values_are_the_series_with_a_value() -> None:
    from paperfigs.sim_figures import german_values

    ref = _reference()
    assert german_values(ref, "day0_share") == {
        "Germany national": 0.2,
        "Germany states": 0.1,
    }
    assert german_values(ref, "zero_share") == {}
    assert german_values(None, "delay_q50") == {}


def test_shares_are_each_level_s_share_of_the_simulations() -> None:
    from paperfigs.sim_figures import shares

    got = shares(pd.Series(["a", "b", "a", None]))
    assert got.to_dict() == {"a": 0.5, "b": 0.25, "none": 0.25}


def test_the_summary_figure_has_the_example_and_the_distributions() -> None:
    from paperfigs.sim_figures import SUMMARY_PANELS, summary_figure

    fig = summary_figure(_sims(), _reference(), _counts(), "34400-0001")
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.has_data()]
    titles = [ax.get_title(loc="left") for ax in axes]
    # The triangle and the releases, then one panel per summary group.
    assert len(axes) == 2 + len(SUMMARY_PANELS)
    assert titles[0].startswith("A")
    assert titles[1].startswith("B")
    assert axes[0].images, "the triangle is drawn as an image"
    # The final counts and at least two releases.
    assert len(axes[1].get_lines()) >= 3
    # Each distribution panel marks Germany where a value exists.
    growth = axes[2]
    assert set(_german_marks(growth)) == {
        "Germany national",
        "Germany states",
        "Germany ages",
    }


def test_the_summary_figure_marks_no_german_value_it_lacks() -> None:
    from paperfigs.sim_figures import summary_figure

    fig = summary_figure(_sims(), _reference(), _counts(), "34400-0001")
    marked = {
        label
        for ax in fig.axes
        for label in _german_marks(ax)
        if ax.get_visible()
    }
    assert "Germany ages" in marked
    # Without a reference nothing is marked, and the panels still draw.
    fig = summary_figure(_sims(), None, _counts(), "34400-0001")
    assert not [label for ax in fig.axes for label in _german_marks(ax)]


def test_the_summary_figure_draws_without_its_example() -> None:
    from paperfigs.sim_figures import SUMMARY_PANELS, summary_figure

    fig = summary_figure(_sims(), _reference(), None, None)
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.has_data()]
    assert len(axes) == len(SUMMARY_PANELS)


@pytest.mark.parametrize(
    "layer", ["infections", "observation", "delays", "reporting", "strata"]
)
def test_each_layer_figure_draws_what_the_simulations_record(layer) -> None:
    from paperfigs.sim_figures import LAYERS, layer_figure

    sims = _sims()
    fig = layer_figure(sims, _reference(), layer)
    drawn = [ax for ax in fig.axes if ax.get_visible() and ax.has_data()]
    numeric, factors = LAYERS[layer]
    present = [c for c, *_ in numeric if c in sims] + [
        c for c, _ in factors if c in sims
    ]
    assert len(drawn) == len(present)
    assert drawn


def test_a_layer_figure_marks_germany_on_comparable_summaries() -> None:
    from paperfigs.sim_figures import layer_figure

    fig = layer_figure(_sims(), _reference(), "delays")
    titles = {ax.get_title(): ax for ax in fig.axes if ax.get_visible()}
    median = next(ax for t, ax in titles.items() if "median" in t.lower())
    assert "Germany national" in _german_marks(median)
    drawn = next(ax for t, ax in titles.items() if "drawn" in t.lower())
    assert _german_marks(drawn) == []


def test_a_layer_figure_s_factor_bars_are_shares() -> None:
    from paperfigs.sim_figures import layer_figure

    fig = layer_figure(_sims(), None, "delays")
    bars = [ax for ax in fig.axes if ax.get_visible() and len(ax.patches) == 2]
    assert bars
    widths = [p.get_width() for p in bars[0].patches]
    assert sum(widths) == pytest.approx(1.0)


def test_the_cli_draws_each_figure_or_says_what_it_waits_on(
    tmp_path,
) -> None:
    from paperfigs import sim_figures

    out = tmp_path / "summary.png"
    sim_figures.main(["--out", str(out)])
    assert out.is_file()
    sims, ref = tmp_path / "sims.csv", tmp_path / "ref.csv"
    _sims().to_csv(sims, index=False)
    _reference().to_csv(ref)
    counts = tmp_path / "counts-34400.csv.gz"
    _counts().to_csv(counts, index=False)
    out = tmp_path / "drawn.png"
    sim_figures.main(
        [
            "--sims",
            str(sims),
            "--reference",
            str(ref),
            "--counts",
            str(counts),
            "--example",
            "34400-0001",
            "--out",
            str(out),
        ]
    )
    assert out.stat().st_size > 10_000


def test_german_marks_are_lines_of_one_style_per_series() -> None:
    from paperfigs.sim_figures import GERMANY

    assert set(GERMANY) == {
        "Germany national",
        "Germany states",
        "Germany ages",
    }
    styles = {tuple(sorted(s.items())) for s in GERMANY.values()}
    assert len(styles) == 3
    Line2D([], [], **next(iter(GERMANY.values())))


def test_every_summary_panel_row_has_a_german_statistic() -> None:
    # The German development half is summarised by the workflow's
    # `series_stats`, so each main-figure row must be one of its keys.
    import importlib.util
    from pathlib import Path

    from paperfigs.sim_figures import SUMMARY_PANELS

    script = (
        Path(__file__).resolve().parents[2]
        / "workflow"
        / "scripts"
        / "grid_summaries.py"
    )
    spec = importlib.util.spec_from_file_location("grid_summaries", script)
    gs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gs)
    days = pd.date_range("2022-01-01", periods=60)
    counts = pd.DataFrame(
        {
            "reference_date": np.repeat(days, 3),
            "report_date": np.repeat(days, 3)
            + pd.to_timedelta(np.tile([0, 3, 90], 60), unit="D"),
            "count": np.tile([5, 3, 1], 60),
        }
    )
    german = set(gs.series_stats(counts))
    rows = {col for _, cols, _, _ in SUMMARY_PANELS for col, _ in cols}
    assert rows <= german, rows - german
