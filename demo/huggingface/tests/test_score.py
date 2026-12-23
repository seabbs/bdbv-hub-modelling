"""How runs did against the final counts."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import model
import score
import triangle as tr

WIDTH = {0.05: -8, 0.1: -6, 0.25: -2, 0.5: 0, 0.75: 2, 0.9: 6, 0.95: 8}


def triangle(final, cutoff="2026-03-10", latest="2026-04-30", settles=3):
    """Ten days to `cutoff`, with counts so far of 0 to 9."""
    dates = pd.date_range(end=cutoff, periods=10)
    index = pd.date_range("2026-03-01", periods=len(final or []))
    return tr.Triangle(
        "day",
        ["All"],
        dates,
        np.arange(10.0)[None, :],
        np.zeros((1, 10, 10)),
        [],
        pd.Timestamp(cutoff),
        pd.Timestamp(latest),
        None if final is None else pd.DataFrame({"All": final}, index=index),
        settles,
    )


def quantiles(cutoff="2026-03-10", centre=10.0, scale=1.0):
    """Three dates to `cutoff` and two ahead."""
    dates = pd.date_range(end=cutoff, periods=3).union(
        pd.date_range(cutoff, periods=3)
    )
    return pd.DataFrame(
        [
            (
                "All",
                d,
                "nowcast" if s <= 0 else "forecast",
                s,
                q,
                centre + scale * w,
            )
            for s, d in enumerate(dates, start=-2)
            for q, w in WIDTH.items()
        ],
        columns=list(model.COLUMNS),
    )


def test_only_dates_still_filling_in_and_settled_since_are_scored():
    # Counts settle 3 days on, so on 10 March the 8th to 10th had not.
    pairs = score.pair(triangle([5.0] * 11), quantiles())
    assert pairs["reference_date"].dt.day.tolist() == [8, 9, 10, 11]
    assert pairs["type"].tolist() == ["nowcast"] * 3 + ["forecast"]
    assert pairs["reported"].tolist()[:3] == [7, 8, 9]


def test_the_wis_is_the_repository_s_own():
    # Its package is not installed here, so its function is read by itself.
    path = Path(__file__).parents[3] / "packages/nowcasteval/src/nowcasteval"
    tree = ast.parse((path / "scoring.py").read_text())
    (own,) = [n for n in tree.body if getattr(n, "name", "") == "wis_quantile"]
    own.returns = None
    for arg in own.args.args:
        arg.annotation = None
    scope = {"np": np}
    exec(compile(ast.Module([own], []), "scoring.py", "exec"), scope)
    rng = np.random.default_rng(1)
    q = np.sort(rng.gamma(2, 20, (50, 7)), axis=1)
    y = rng.poisson(40, 50).astype(float)
    levels = np.array(model.LEVELS)
    want = scope["wis_quantile"](np.log1p(y), np.log1p(q), levels)["wis"]
    np.testing.assert_allclose(score.log_wis(y, q), want, rtol=1e-12)


def test_coverage_is_counted_over_every_date_and_place():
    one = score.pair(triangle([10.0, 10, 10, 10, 10, 10, 10, 11, 17, 30]),
                     quantiles())  # fmt: skip
    got = score.results([one])["nowcast"]
    assert (got.n, got.in90, got.in50) == (3, 2, 1)
    assert got.error == pytest.approx((1 + 7 + 20) / 3)
    assert score.results([one])["forecast"].n == 0


def test_a_relative_score_is_a_ratio_of_totals_on_the_same_counts():
    final = [10.0] * 30
    dates = ("2026-03-10", "2026-03-20")
    ours = [
        score.pair(triangle(final, d), quantiles(d, 12, k + 1))
        for k, d in enumerate(dates)
    ]
    other = [score.pair(triangle(final, d), quantiles(d, 20, 1)) for d in dates]
    got = score.relative(ours, other)["nowcast"]
    total = [sum(p.query("type == 'nowcast'")["wis"].sum() for p in x)
             for x in (ours, other)]  # fmt: skip
    assert got.value == pytest.approx(total[0] / total[1])
    assert (got.n, got.left_out) == (6, 0)
    # A date the other model cannot forecast is left out of both.
    part = score.relative(ours, [other[0], None])["nowcast"]
    want = (
        ours[0].query("type == 'nowcast'")["wis"].sum()
        / other[0].query("type == 'nowcast'")["wis"].sum()
    )
    assert part.value == pytest.approx(want)
    assert (part.n, part.left_out) == (3, 1)


def test_a_share_is_given_only_with_enough_counts():
    assert score.share(39, 42) == "93% (39 of 42)"
    assert score.share(4, 5) == "4 of 5"


def test_the_strip_names_the_other_model_only_when_it_ran():
    final = [10.0] * 30
    ours = [score.pair(triangle(final), quantiles(centre=12))]
    text = score.strip(ours)
    assert "Nowcast" in text
    assert "Forecast" in text
    assert "random walk" not in text
    assert "fine-tuned" not in text
    text = score.strip(ours, simple=ours)
    assert "random walk" in text
    assert "1.00" in text
    assert "fine-tuned" not in text
    both = score.strip(ours, simple=ours, base=ours, complete=ours)
    # Each model has rows of its own, with its own score.
    for name in score.NAMES.values():
        assert both.count(name) == 2
    assert both.count("1.00") == 6
    assert both.count('<th scope="col">') == 4


def test_a_model_with_no_nowcast_is_said_to_make_none():
    final = [10.0] * 30
    ours = [score.pair(triangle(final), quantiles(centre=12))]
    ahead = [p[p["type"] == "forecast"] for p in ours]
    text = score.strip(ours, simple=ours, complete=ahead)
    assert text.count("no nowcast") == 1
    assert text.count("1.00") == 3
    text = score.strip(ours, simple=ours, complete=[None])
    assert text.count("could not run") == 2
    said = score.details([triangle(final)], ours, complete=ahead)
    assert "scored only on the dates it forecasts" in said
    assert "nowcast's final counts, and its 50%" not in said


@pytest.mark.parametrize(
    ("tri", "words"),
    [
        (triangle(None, latest="2026-03-10"), "earlier nowcast date"),
        (triangle(None, settles=None), "too short"),
        (triangle([1.0], latest="2026-03-11"), "earlier nowcast date"),
    ],
)
def test_unknown_final_counts_are_said_to_be(tri, words):
    said = score.unknown([tri])
    assert "not in the data" in said
    assert words in said


def test_scores_are_given_overall_and_for_each_date_and_place():
    final = [10.0] * 30
    dates = ("2026-03-10", "2026-03-20")
    pairs = [score.pair(triangle(final, d), quantiles(d, 12)) for d in dates]
    table = score.table(pairs, simple=pairs)
    assert table["Nowcast date"].tolist() == [
        *["All"] * 2,
        *["10 Mar 2026"] * 2,
        *["20 Mar 2026"] * 2,
    ]
    assert table["Final counts"].tolist() == [6, 4, 3, 2, 3, 2]
    assert set(table[f"Score relative to {score.SIMPLE}"]) == {1.0}
