"""The Space's page: what a run gives back, and what it keeps and logs."""

import io
import logging
from pathlib import Path

import pandas as pd
import pytest
from test_model import simulated

import app
import model


@pytest.fixture
def quick(monkeypatch):
    def forecast(tri, ahead, size, delay=None):
        del size, delay
        dates = pd.date_range(tri.dates[-3], periods=3 + ahead)
        return pd.DataFrame(
            [
                (p, d, "nowcast" if s <= 0 else "forecast", s, q, 10 * q)
                for p in tri.places
                for s, d in enumerate(dates, start=-2)
                for q in model.LEVELS
            ],
            columns=list(model.COLUMNS),
        )

    monkeypatch.setattr(model, "forecast", forecast)


EXAMPLE = app.example("simulated-daily")


@pytest.mark.usefixtures("quick")
def test_a_run_gives_a_plot_a_table_and_a_csv():
    message, figure, table, text = app.run(EXAMPLE, app.NEW, 2, "Tiny")
    assert "10 May 2026" in message
    assert figure.data
    # Three nowcast days and two weeks ahead.
    assert len(table) == 17
    out = pd.read_csv(io.StringIO(text))
    assert list(out.columns) == list(model.COLUMNS)
    assert len(out) == 17 * len(model.LEVELS)


def test_changing_what_the_counts_are_changes_an_example_with_it():
    name = next(iter(app.EXAMPLES))
    total = app.example(app.EXAMPLES[name], app.TOTAL)
    assert app.reformat(EXAMPLE, name, app.TOTAL) == total
    assert app.reformat(total, name, app.NEW) == EXAMPLE
    # The visitor's own data are theirs to change.
    assert app.reformat("mine", None, app.TOTAL) == "mine"
    assert app.reformat(EXAMPLE + "2026", name, app.TOTAL) == EXAMPLE + "2026"


@pytest.mark.usefixtures("quick")
def test_an_example_of_totals_runs_as_the_same_counts_do():
    text = app.example("simulated-daily", app.TOTAL)
    message, figure, *_ = app.run(text, app.TOTAL, 2, "Tiny")
    want, same, *_ = app.run(EXAMPLE, app.NEW, 2, "Tiny")
    assert message == want
    assert figure.to_json() == same.to_json()


@pytest.mark.usefixtures("quick")
def test_an_earlier_nowcast_date_shows_what_was_reported_afterwards():
    message, figure, table, _ = app.run(
        EXAMPLE, app.NEW, 2, "Tiny", "2026-04-20"
    )
    assert "20 April 2026" in message
    assert "reported by 10 May 2026" in message
    column = table["Reported by 10 May 2026"]
    now = app.triangle.read(EXAMPLE)
    want = now.reported[
        0, list(now.dates.strftime("%Y-%m-%d")).index("2026-04-20")
    ]
    at = table["Reference date"] == "2026-04-20"
    assert column[at].tolist() == [f"{want:,.0f}"]
    assert "Reported by 10 May 2026" in {t.name for t in figure.data}


@pytest.mark.usefixtures("quick")
def test_dates_past_the_last_report_have_no_later_count():
    *_, table, _ = app.run(EXAMPLE, app.NEW, 2, "Tiny", "2026-05-05")
    column = table["Reported by 10 May 2026"]
    past = table["Reference date"] > "2026-05-10"
    assert set(column[past]) == {""}
    assert "" not in set(column[~past])


@pytest.mark.usefixtures("quick")
def test_the_nowcast_date_follows_new_data_until_it_is_chosen():
    # The last date filled in for the old data is not a choice.
    old = app.run(EXAMPLE, app.NEW, 2, "Tiny")
    text = "\n".join(r for r in EXAMPLE.splitlines() if ",2026-05-10," not in r)
    assert app.nowcast_date(text, "2026-05-10", "2026-05-10") == "2026-05-09"
    assert app.nowcast_date(text, "", "2026-05-10") == "2026-05-09"
    assert app.nowcast_date(text, "2026-04-01", "2026-05-10") == "2026-04-01"
    assert "10 May 2026" in old[0]


@pytest.mark.usefixtures("quick")
@pytest.mark.parametrize(
    ("weeks", "date", "delay", "message"),
    [
        (5, "", None, "from 1 to 4 weeks"),
        (0, "", None, "from 1 to 4 weeks"),
        (None, "", None, "from 1 to 4 weeks"),
        (1.5, "", None, "from 1 to 4 weeks"),
        (2, "2027-01-01", None, "10 May 2026"),
        (2, "20/04/2026", None, "YYYY-MM-DD"),
        (2, "", 1.5, "whole number"),
    ],
)
def test_a_setting_the_model_cannot_take_is_said(weeks, date, delay, message):
    said, *rest = app.run(EXAMPLE, app.NEW, weeks, "Tiny", date, delay)
    assert "Please check the settings" in said
    assert message in said
    assert rest == [None, None, ""]


def test_bad_data_gives_its_message_and_nothing_else():
    message, *rest = app.run("a,b\n1,2", app.NEW, 2, "Tiny")
    assert "Missing column" in message
    assert rest == [None, None, ""]


@pytest.mark.usefixtures("quick")
def test_a_place_name_is_shown_as_text_not_markup():
    text = EXAMPLE.splitlines()
    rows = [f"{r},<img src=x onerror=alert(1)>" for r in text[1:]]
    out = app.run("\n".join([text[0] + ",location", *rows]), app.NEW, 1, "Tiny")
    assert "<img" not in out[0]
    assert "<img" not in out[1].to_json()


def test_a_failure_neither_shows_nor_logs_the_data(monkeypatch, caplog):
    def fail(*_):
        raise RuntimeError("secret-place 123")

    monkeypatch.setattr(model, "forecast", fail)
    with caplog.at_level(logging.DEBUG):
        message, *_ = app.run(EXAMPLE, app.NEW, 2, "Tiny")
    assert "secret-place" not in message + caplog.text
    assert "RuntimeError" in caplog.text


def test_the_page_says_what_happens_to_data_and_that_it_is_a_demo():
    text = app.ABOUT + app.DATA
    for words in ("not saved", "identif", "research demo"):
        assert words in text
    assert "decisions" not in text
    assert "only" not in app.ABOUT


def test_the_front_matter_matches_the_code():
    import yaml

    here = Path(app.__file__).parent
    front = yaml.safe_load((here / "README.md").read_text().split("---")[1])
    assert front["sdk"] == "gradio"
    assert (here / front["app_file"]).is_file()
    assert (
        f"gradio=={front['sdk_version']}"
        in (here / "requirements-dev.txt").read_text()
    )
    preloaded = " ".join(front["preload_from_hub"])
    for pin in model.CHECKPOINTS.values():
        assert pin.repo in front["models"]
        assert pin.revision in preloaded
    from nowcastfoundation.backends import chronos3

    for size in model.CHECKPOINTS:
        assert chronos3.REVISIONS[size] in preloaded


@pytest.mark.slow
@pytest.mark.parametrize("name", list(app.EXAMPLES.values()))
@pytest.mark.parametrize(
    ("counts", "earlier", "delay"),
    [(app.NEW, 0, None), (app.TOTAL, 0, None), (app.NEW, 28, 5)],
)
def test_each_example_runs_from_text_to_csv(name, counts, earlier, delay):
    end = pd.Timestamp(app.triangle.latest(app.example(name)))
    date = str((end - pd.Timedelta(days=earlier)).date())
    message, figure, table, text = app.run(
        app.example(name, counts), counts, 2, "Tiny", date, delay
    )
    assert "Nowcast" in message
    assert figure.data
    assert len(table)
    out = pd.read_csv(io.StringIO(text))
    assert (out["value"] >= 0).all()


@pytest.mark.slow
def test_two_places_run_end_to_end():
    tri = simulated()
    out = model.forecast(tri, 7, "tiny")
    assert set(out["location"]) == {"A", "B"}


def test_a_visitor_out_of_gpu_time_is_told_so(monkeypatch):
    class ZeroGPUQuotaExceeded(Exception):  # noqa: N818
        """As the `spaces` package names it."""

    def fail(*_):
        raise ZeroGPUQuotaExceeded("60s requested")

    monkeypatch.setattr(model, "forecast", fail)
    message, *_ = app.run(EXAMPLE, app.NEW, 2, "Tiny")
    assert "No GPU time left" in message


def test_the_page_gives_the_measured_coverage_and_the_low_medians():
    assert "should fall" not in app.NOTES
    assert "**How well it does.**" in app.NOTES
    assert "too low" in app.NOTES
