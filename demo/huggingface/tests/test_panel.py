"""The panel of results by the plot."""

import re

import pytest
from test_score import quantiles, triangle

import panel
import score


def pairs(centre):
    return [score.pair(triangle([10.0] * 30), quantiles(centre=centre))]


NEAR, FAR = pairs(12), pairs(40)


def rows(html, kind):
    """Return a kind's rows as lists of cells."""
    table = re.search(rf'<table class="{kind} .*?</table>', html, re.S)[0]
    body = table.split("<tbody>")[1].split("</tbody>")[0]
    return {
        name: re.findall(r"<td>(.*?)</td>", row)
        for name, row in re.findall(r'<tr class="(\w+)".*?>(.*?)</tr>', body)
    }


def test_all_nowcasts_come_before_all_forecasts():
    html = panel.draw(NEAR, simple=NEAR, base=NEAR, complete=FAR)
    assert html.index("<b>Nowcast</b>") < html.index("<b>Forecast</b>")
    for kind in score.KINDS:
        assert list(rows(html, kind)) == list(panel.SHORT)


def test_coverage_and_the_score_are_drawn_and_said():
    html = panel.draw(NEAR)
    n = score.results(NEAR)["nowcast"]
    assert f"90% interval: {score.share(n.in90, n.n)}" in html
    coverage, bar = rows(html, "nowcast")["ours"]
    assert coverage.count('class="dot') == 2
    widths = [float(w) for w in re.findall(r"width:([\d.]+)%", bar)]
    assert len(widths) == 3
    assert 0 < sum(widths) <= 100.01
    assert "vs random walk" not in html
    assert "vs complete data" not in html


def test_scores_are_relative_to_the_walk_then_to_complete_data():
    html = panel.draw(NEAR, simple=NEAR, complete=FAR)
    assert html.index("vs random walk") < html.index("vs complete data")
    got = rows(html, "nowcast")
    want = score.relative(NEAR, FAR)["nowcast"].value
    assert got["ours"][2:] == ["1.00", f"{want:.2f}"]
    # A model is not compared with itself.
    assert got["simple"][2] == ""
    assert got["complete"][3] == ""


def test_complete_data_alone_is_compared_with_the_walk_only():
    html = panel.draw(FAR, simple=NEAR, main="complete")
    assert "vs random walk" in html
    assert "vs complete data" not in html


def test_a_model_that_could_not_run_is_said_to():
    html = panel.draw(NEAR, simple=NEAR, complete=[None])
    assert html.count("could not run") == 2
    assert "vs complete data" not in html


def test_the_walk_has_room_while_it_runs():
    html = panel.draw(NEAR, waiting=True)
    assert html.count(panel.WAIT) == 2
    assert "vs random walk" in html


@pytest.mark.parametrize("top", [0.004, 0.03, 0.21, 0.6, 1, 3.7, 12])
def test_the_axis_has_round_steps_past_the_longest_bar(top):
    steps = panel.ticks(top)
    assert steps[0] == 0
    assert steps[-1] >= top * 0.999
    assert 3 <= len(steps) <= 6
