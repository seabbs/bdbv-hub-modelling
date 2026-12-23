"""The Space's page: what a run gives back, and what it keeps and logs."""

import io
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_model import simulated

import app
import baseline
import model

DAILY = "simulated-daily"
DATES = app.OPENING[DAILY]
SHOWN = (
    "status",
    "plot",
    "key",
    "results",
    "detail",
    "scores",
    "table",
    "quantiles",
    "scores_csv",
)


def fake(tri, ahead, value=10.0):
    dates = pd.date_range(tri.dates[-3], periods=3 + ahead)
    return pd.DataFrame(
        [
            (p, d, "nowcast" if s <= 0 else "forecast", s, q, value * q)
            for p in tri.places
            for s, d in enumerate(dates, start=-2)
            for q in model.LEVELS
        ],
        columns=list(model.COLUMNS),
    )


together: list[list[str]] = []
"""The models of each call for the GPU."""


@pytest.fixture
def ran(monkeypatch):
    """Stand in for the models, and record the dates and models run."""
    calls = []

    def models(wanted, ahead, size, delay=None):
        del delay
        value = {"ours": 10.0, "base": 10.0, "complete": 30.0}
        for what, tris in wanted.items():
            dates = [str(t.cutoff.date()) for t in tris]
            name = size if what == "ours" else what
            calls.append((name, dates, tris[0].places))
        together.append(list(wanted))
        return {
            what: [fake(t, ahead, value[what]) for t in tris]
            for what, tris in wanted.items()
        }

    def simple(tri, ahead):
        calls.append(("simple", [str(tri.cutoff.date())], tri.places))
        return fake(tri, ahead, 20.0)

    def complete(tris, ahead, size):
        dates = [str(t.cutoff.date()) for t in tris]
        calls.append((f"complete {size}", dates, tris[0].places))
        return [fake(t, ahead, 30.0) for t in tris]

    together.clear()
    monkeypatch.setattr(model, "run", models)
    monkeypatch.setattr(baseline, "forecast", simple)
    monkeypatch.setattr(app, "_SHARED", {})
    return calls


def steps(data=DAILY, dates=DATES, places=("All",), visit=None, **other):
    """Every step of a run, each by the names of what it shows."""
    given = {
        "counts": app.NEW,
        "delay": "",
        "held": app._mark(data),
        "weeks": 2,
        "size": "Tiny",
        "draw_simple": False,
        "which": [app.OURS],
        "narrow": "",
        **other,
    }
    out = app.refresh(
        data,
        dates=list(dates),
        places=list(places),
        visit=visit or app.Visit(),
        **given,
    )
    return [dict(zip(SHOWN, step, strict=True)) for step in out]


def run(*args, **other):
    return steps(*args, **other)[-1]


def skipped(value):
    return isinstance(value, dict) and value.get("__type__") == "update"


EXAMPLE = app.example(DAILY)
AREAS = "\n".join(
    [
        "reference_date,report_date,count,location",
        *(f"{r},{p}" for p in ("X", "Y") for r in EXAMPLE.splitlines()[1:]),
    ]
)


def test_each_date_is_in_the_plot_the_tables_and_the_csvs(ran):
    out = run()
    assert ran[0] == ("tiny", DATES, ["All"])
    shown = ["12 Apr 2026", "10 May 2026", "7 Jun 2026"]
    assert list(out["table"]["Nowcast date"].unique()) == shown
    assert list(out["scores"]["Nowcast date"].unique()) == ["All", *shown]
    long = pd.read_csv(io.StringIO(out["quantiles"]))
    assert list(long.columns) == ["model", "nowcast_date", *model.COLUMNS]
    assert sorted(long["nowcast_date"].unique()) == DATES
    assert set(long["model"]) == {"Fine-tuned Tiny", "Random walk nowcast"}
    assert "Score relative to" in out["scores_csv"].splitlines()[0]
    assert "(9 of 9)" not in out["results"]
    assert "of 42)" in out["results"]


def test_results_are_kept_for_the_visit_and_run_once(ran):
    visit = app.Visit()
    run(AREAS, DATES[:2], ["X"], visit)
    before = len(ran)
    run(AREAS, DATES[:2], ["X", "Y"], visit)
    run(AREAS, DATES[1:2], ["Y"], visit)
    assert len(ran) == before
    # One more date runs that date alone.
    run(AREAS, DATES, ["X"], visit)
    assert [c[1] for c in ran[before:]] == [DATES[2:], DATES[2:]]
    # Another visitor's are their own.
    run(AREAS, DATES[:1], ["X"])
    assert ran[-2][1] == DATES[:1]
    assert not app._SHARED


@pytest.mark.usefixtures("ran")
def test_the_coverage_comes_before_the_simple_model_s_score():
    first, last = steps()
    assert "&hellip;" in first["results"]
    assert "&hellip;" not in last["results"]
    assert "Nowcast" in first["results"]


@pytest.mark.usefixtures("ran")
def test_a_run_stops_once_the_page_has_moved_on():
    visit = app.Visit()
    settings = [DAILY, app.NEW, DATES, ["All"], "", app._mark(DAILY)]
    settings += [2, "Tiny", False, [app.OURS], ""]
    app.note(*settings, "5", visit)
    assert len(steps(visit=visit)) == 2
    app._SHARED.clear()
    app.note(*settings[:6], 3, *settings[7:], "7", visit)
    # An older note that arrives late changes nothing.
    app.note(*settings, "6", visit)
    assert len(steps(visit=visit)) == 1


def models_of(out):
    return set(pd.read_csv(io.StringIO(out["quantiles"]))["model"])


def test_the_other_models_run_only_when_asked(ran):
    out = run()
    assert {c[0] for c in ran} == {"tiny", "simple"}
    assert app.TRIANGLE not in out["results"] + out["detail"]
    every = run(which=list(app.MODELS))
    assert {c[0] for c in ran} == {"tiny", "simple", "base", "complete"}
    # In the order of the control, whatever the order they were ticked in.
    for shown in (every["results"], every["key"]):
        at = [shown.index(name) for name in app.MODELS]
        assert at == sorted(at)
    assert run(which=list(app.MODELS)[::-1])["results"] == every["results"]
    assert "scored only" not in every["detail"]
    assert models_of(every) == {
        "Chronos-3 Tiny, complete data only",
        "Chronos-3 Tiny, with reporting delays",
        "Fine-tuned Tiny",
        "Random walk nowcast",
    }
    for name in (app.COMPLETE, app.TRIANGLE):
        column = f"Score relative to {name}"
        assert column in every["scores_csv"].splitlines()[0].replace('"', "")
    # Ours are the same with and without them.
    assert every["table"].equals(out["table"])


@pytest.mark.parametrize(
    ("which", "ran_as", "called", "tag"),
    [
        ("COMPLETE", "complete", "Tiny, complete data only", "complete"),
        ("TRIANGLE", "base", "Tiny, with reporting delays", "before"),
    ],
)  # fmt: skip
def test_each_other_model_is_shown_alone(ran, which, ran_as, called, tag):
    name = getattr(app, which)
    out = run(which=[name])
    assert {c[0] for c in ran} == {ran_as, "simple"}
    assert name in out["results"]
    assert name in out["key"]
    assert "random walk" in out["results"]
    assert app.OURS not in out["results"] + out["key"]
    assert models_of(out) == {f"Chronos-3 {called}", "Random walk nowcast"}
    names = {t.name for t in out["plot"].data}
    assert f"{tag}: nowcast median" in names
    assert "nowcast median" not in names


def test_two_models_are_shown_side_by_side(ran):
    out = run(which=[app.COMPLETE, app.TRIANGLE])
    assert "tiny" not in {c[0] for c in ran}
    names = {t.name for t in out["plot"].data}
    assert {"complete: nowcast median", "before: nowcast median"} <= names
    assert app.OURS not in out["results"]


def test_the_models_shown_share_one_call_for_what_is_not_held(ran):
    visit = app.Visit()
    run(AREAS, DATES[:2], ["X"], visit, which=[app.OURS])
    assert together == [["ours"]]
    run(AREAS, DATES, ["X"], visit, which=list(app.MODELS))
    assert together[1:] == [["complete", "base", "ours"]]
    assert [c[1] for c in ran if c[0] == "tiny"][1:] == [DATES[2:]]
    run(AREAS, DATES, ["X"], visit, which=[app.TRIANGLE])
    assert len(together) == 2


def test_no_model_ticked_says_to_choose_one(ran):
    out = run(which=[])
    assert "Choose at least one model" in out["status"]
    assert not ran


@pytest.mark.usefixtures("ran")
def test_the_complete_data_model_can_have_no_result(monkeypatch):
    def without(n):
        def models(wanted, ahead, *_):
            return {
                what: [
                    None if what == "complete" and k < n else fake(t, ahead)
                    for k, t in enumerate(tris)
                ]
                for what, tris in wanted.items()
            }

        return models

    monkeypatch.setattr(model, "run", without(1))
    alone = run(which=[app.COMPLETE])
    assert list(alone["table"]["Nowcast date"].unique()) == [
        "10 May 2026",
        "7 Jun 2026",
    ]
    monkeypatch.setattr(model, "run", without(3))
    app._SHARED.clear()
    beside = run(which=[app.COMPLETE, app.OURS])
    assert "could not run" in beside["results"]
    alone = run(which=[app.COMPLETE])
    assert "enough complete data" in alone["status"]


def test_the_introduction_links_every_model_the_page_runs():
    for size in app.SIZES.values():
        link = f"https://huggingface.co/{model.CHECKPOINTS[size].repo})"
        assert link in app.ABOUT
    readme = (Path(app.__file__).parent / "README.md").read_text()
    head = readme.split("---")[1]
    data = "seabbs/simulated-outbreak-reporting"
    assert f"datasets:\n  - {data}\n" in head
    assert f"https://huggingface.co/datasets/{data}" in app.ABOUT


def test_the_introduction_links_every_model_the_page_runs():
    for size in app.SIZES.values():
        link = f"https://huggingface.co/{model.CHECKPOINTS[size].repo})"
        assert link in app.ABOUT
    readme = (Path(app.__file__).parent / "README.md").read_text()
    head = readme.split("---")[1]
    data = "seabbs/simulated-outbreak-reporting"
    assert f"datasets:\n  - {data}\n" in head
    assert f"https://huggingface.co/datasets/{data}" in app.ABOUT


def test_the_support_line_is_the_readme_s():
    readme = (Path(app.__file__).parent / "README.md").read_text()
    assert app.SUPPORT.strip() in readme
    assert "mailto:contact@samabbott.co.uk" in app.SUPPORT
    assert "[contact@samabbott.co.uk]" in app.SUPPORT


def test_a_date_the_simple_model_cannot_run_is_left_out_and_said(
    ran, monkeypatch
):
    real = baseline.forecast
    monkeypatch.setattr(
        baseline,
        "forecast",
        lambda tri, ahead: (
            None if str(tri.cutoff.date()) == DATES[0] else real(tri, ahead)
        ),
    )
    out = run()
    assert ran
    assert "could not run for 1 of the 3 dates" in out["detail"]


def test_a_visit_unused_for_an_hour_is_forgotten():
    from datetime import datetime, timedelta

    from gradio.state_holder import StateHolder

    holder = StateHolder()
    now = datetime(2026, 1, 1, 12)
    for name, minutes in (("old", 61), ("new", 59)):
        holder.session_data[name] = object()
        holder.time_last_used[name] = now - timedelta(minutes=minutes)
    app.forget(holder, now)
    assert list(holder.session_data) == ["new"]
    assert list(holder.time_last_used) == ["new"]


@pytest.mark.usefixtures("ran")
def test_totals_give_the_same_as_new_counts():
    want, got = run(), run(counts=app.TOTAL)
    assert got["plot"].to_json() == want["plot"].to_json()
    own = run(app.example(DAILY, app.TOTAL), counts=app.TOTAL)
    assert own["quantiles"] == want["quantiles"]


@pytest.mark.usefixtures("ran")
def test_final_counts_not_known_yet_are_said_to_be():
    out = run(dates=["2026-08-13"])
    assert "not in the data" in out["results"]
    assert out["scores"] is None
    assert "" in set(out["table"].get("Final count", [""]))


def test_the_locations_chosen_are_those_shown(ran):
    out = run(AREAS, DATES[:1], ["Y"])
    # The model reads them all, so the numbers do not depend on the choice.
    assert ran[0][2] == ["X", "Y"]
    assert set(out["table"]["Location"]) == {"Y"}
    long = pd.read_csv(io.StringIO(out["quantiles"]))
    assert set(long["location"]) == {"Y"}


@pytest.mark.usefixtures("ran")
@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"dates": []}, "at least one nowcast date"),
        ({"dates": [f"2026-05-0{d}" for d in range(1, 8)]}, "at most 6"),
        ({"dates": ["2027-01-01"]}, "13 August 2026"),
        ({"places": []}, "at least one location"),
        ({"places": [f"P{k}" for k in range(21)]}, "at most 20"),
        ({"weeks": 5}, "from 1 to 4 weeks"),
        ({"weeks": None}, "from 1 to 4 weeks"),
        ({"delay": "1.5"}, "whole number"),
        ({"delay": "ten"}, "whole number"),
        ({"size": "Huge"}, "Tiny or Mini"),
        ({"data": "a,b\n1,2"}, "Missing column"),
    ],
)
def test_a_problem_is_said_and_the_last_plot_is_kept(given, message):
    status, *rest = run(**given).values()
    assert 'role="alert"' in status
    assert "stale" in status
    assert message in status
    assert all(skipped(value) for value in rest)


def test_settings_follow_new_data_and_never_carry_over():
    dates, places, delay, held, said = app.settle(
        DAILY, app.NEW, None, None, None, None
    )
    assert dates["value"] == DATES
    assert ("12 Apr 2026", "2026-04-12") in dates["choices"]
    assert places["value"] == ["All"]
    assert not places["interactive"]
    assert "daily" in said
    # Nothing is sent back for the visitor's own choices.
    same = app.settle(DAILY, app.NEW, ["2026-04-01"], ["All"], "9", held)
    assert all(skipped(value) for value in same[:4])
    # Dropped for other data, whatever they were.
    dates, places, delay, new, _ = app.settle(
        AREAS, app.NEW, ["2026-04-01"], ["All"], "9", held
    )
    assert new != held
    assert dates["value"] == ["2026-08-13"]
    assert places["value"] == ["X", "Y"]
    assert delay == ""


def test_settings_of_other_data_are_never_run(ran):
    out = run(AREAS, held=app._mark(DAILY))
    assert all(skipped(value) for value in out.values())
    assert not ran


def test_evenly_spaced_dates_end_on_the_latest_chosen():
    held = app._mark(DAILY)
    choice = app.SPREAD + "3 dates, 2 weeks apart"
    dates, *_ = app.settle(
        DAILY, app.NEW, ["2026-05-10", choice], ["All"], "", held
    )
    assert dates["value"] == ["2026-04-12", "2026-04-26", "2026-05-10"]
    # As many as the data go back for.
    dates, *_ = app.settle(
        DAILY, app.NEW, ["2026-02-01", choice], ["All"], "", held
    )
    assert dates["value"] == ["2026-01-18", "2026-02-01"]
    dates, *_ = app.settle(DAILY, app.NEW, [choice], ["All"], "", held)
    assert dates["value"][-1] == "2026-08-13"


def test_every_opening_date_is_offered_and_ends_before_the_test_half():
    for name, opened in app.OPENING.items():
        dates, *_ = app.settle(name, app.NEW, None, None, None, None)
        assert set(opened) <= {value for _, value in dates["choices"]}
    assert max(app.OPENING["german-hospitalisations"]) < "2022-02-10"


def test_more_locations_than_the_limit_are_offered_not_refused():
    head, *rows = app.TEMPLATE.splitlines()
    text = "\n".join(
        [
            f"{head},location",
            *(f"{r},P{k:02d}" for k in range(22) for r in rows),
        ]
    )
    _, places, *_, said = app.settle(text, app.NEW, None, None, None, None)
    assert len(places["choices"]) == 22
    assert places["value"] == [f"P{k:02d}" for k in range(app.OPEN_PLACES)]
    assert places["label"] == "6 of 22 locations shown"
    assert "22 locations" in said


def test_every_location_can_be_chosen_or_cleared_at_once():
    offered = app.everywhere("german-states", app.NEW)
    assert len(offered["value"]) == 16
    label = app.counted("german-states", app.NEW, offered["value"])["label"]
    assert label == "16 of 16 locations shown"
    assert app.counted(DAILY, app.NEW, ["All"])["label"] == "One location"


def test_the_colours_are_one_bird_s():
    import chart

    # birdcolors 1.0.1's Blue_Pitta, in its order.
    assert (
        *("#2D43AB", "#EFCC48", "#E2682A"),
        *("#D4301F", "#866929", "#070708"),
    ) == chart.BLUE_PITTA
    used = {chart.NOWCAST, chart.FORECAST, chart.INK, chart.ALERT}
    assert used <= set(chart.BLUE_PITTA)
    readme = (Path(app.__file__).parent / "README.md").read_text()
    assert "birdcolors" in readme


def test_the_template_is_in_the_format_read():
    *_, said = app.settle(app.TEMPLATE, app.NEW, None, None, None, None)
    assert said.startswith("**Data read:** daily, reference dates 1 January")
    assert "Note" not in said


def test_data_that_cannot_be_read_empty_the_settings_and_say_why():
    dates, places, *_, said = app.settle(
        "a,b", app.NEW, ["x"], ["y"], None, "z"
    )
    assert dates["choices"] == places["choices"] == []
    assert "Missing column" in said


@pytest.mark.usefixtures("ran")
def test_a_place_name_is_shown_as_text_not_markup():
    name = "<img src=x onerror=alert(1)>"
    head, *rows = EXAMPLE.splitlines()
    text = "\n".join([head + ",location", *(f"{r},{name}" for r in rows)])
    out = run(text, places=[name])
    for part in ("status", "key", "results", "detail"):
        assert "<img" not in out[part]
    assert "<img" not in out["plot"].to_json()
    assert "<img" not in app.settle(text, app.NEW, *[None] * 4)[-1]


def test_a_failure_neither_shows_nor_logs_the_data(monkeypatch, caplog):
    def fail(*_):
        raise RuntimeError("secret-place 123")

    monkeypatch.setattr(model, "run", fail)
    monkeypatch.setattr(app, "_SHARED", {})
    with caplog.at_level(logging.DEBUG):
        status = run()["status"]
    assert "Something went wrong" in status
    assert "secret-place" not in status + caplog.text
    assert "RuntimeError" in caplog.text


def test_the_choices_are_never_named_in_an_error_or_a_warning(recwarn):
    box = app.Picker(["secret-place"], multiselect=True)
    assert box.preprocess(["other"]) == ["other"]
    assert box.postprocess(["other"]) == ["other"]
    assert not recwarn.list


def test_a_visitor_out_of_gpu_time_is_told_so(monkeypatch):
    class ZeroGPUQuotaExceeded(Exception):  # noqa: N818
        """As the `spaces` package names it."""

    def fail(*_):
        raise ZeroGPUQuotaExceeded("60s requested")

    monkeypatch.setattr(model, "run", fail)
    monkeypatch.setattr(app, "_SHARED", {})
    assert "No GPU time left" in run()["status"]


@pytest.mark.usefixtures("ran")
def test_a_call_zerogpu_drops_twice_is_said_to_be_that(monkeypatch):
    class ZeroGPUTaskException(Exception):  # noqa: N818
        pass

    def drop(*_, **__):
        raise ZeroGPUTaskException("worker")

    monkeypatch.setattr(model, "run", drop)
    status = run()["status"]
    assert "The GPU was not available. Please press Run again." in status
    assert "issue" not in status


def test_the_page_says_what_happens_to_data_and_that_it_is_a_demo():
    text = app.ABOUT + app.OWN_DATA
    for words in ("not saved", "identif", "Research demo"):
        assert words in text
    assert "decisions" not in text
    assert "simulated outbreaks only" not in text
    assert "an hour after" in app.DATA
    assert app.KEEP_SECONDS == 3600


def test_the_page_gives_the_measured_coverage_and_the_low_medians():
    assert "**How well it does.**" in app.NOTES
    assert "too low" in app.NOTES


def test_light_and_dark_mode_look_the_same():
    look = app.theme()
    for name, value in vars(look).items():
        if name.endswith("_dark"):
            light = getattr(look, name.removesuffix("_dark"), None)
            assert value == light, name


def test_the_front_matter_matches_the_code():
    import yaml

    here = Path(app.__file__).parent
    front = yaml.safe_load((here / "README.md").read_text().split("---")[1])
    assert front["sdk"] == "gradio"
    assert (here / front["app_file"]).is_file()
    assert (
        f"gradio=={front['sdk_version']}"
        in (here / "requirements-gradio.txt").read_text()
    )
    preloaded = " ".join(front["preload_from_hub"])
    for pin in model.CHECKPOINTS.values():
        assert pin.repo in front["models"]
        assert pin.revision in preloaded
    from nowcastfoundation.backends import chronos3

    for size in model.CHECKPOINTS:
        assert chronos3.REVISIONS[size] in preloaded


@pytest.mark.slow
@pytest.mark.parametrize("name", list(app.OPENING))
@pytest.mark.parametrize(
    ("counts", "delay"), [(app.NEW, ""), (app.TOTAL, ""), (app.NEW, "5")]
)
def test_each_example_runs_from_text_to_csv(name, counts, delay):
    dates, places, *_ = app.settle(name, counts, *[None] * 4)
    out = run(name, dates["value"], places["value"], counts=counts, delay=delay)
    assert "stale" not in out["status"]
    long = pd.read_csv(io.StringIO(out["quantiles"]))
    assert (long["value"] >= 0).all()
    assert np.isfinite(long["value"]).all()


@pytest.mark.slow
def test_two_places_run_end_to_end():
    (out,) = model.forecast([simulated()], 7, "tiny")
    assert set(out["location"]) == {"A", "B"}
