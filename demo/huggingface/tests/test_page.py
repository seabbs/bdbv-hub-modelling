"""The page itself, driven in Chromium and WebKit against the running demo.

Needs both: `playwright install chromium webkit`, or a path to Chromium in
`CHROMIUM`.
"""

import csv
import io
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

import app
import panel
import score
import triangle as tr

pytestmark = pytest.mark.slow
HERE = Path(app.__file__).parent
MARK = "Zyxwtown upon the very long river, north bank"
"""A location's name, to look for in what the demo leaves behind."""

LAPTOP = (1280, 720)
SHORT = {name: panel.SHORT[k] for k, name in score.NAMES.items()}


def start(folder, port):
    """Serve the demo on a port, with a temporary folder of its own."""
    env = {
        **os.environ,
        "GRADIO_SERVER_NAME": "127.0.0.1",
        "GRADIO_SERVER_PORT": str(port),
        "GRADIO_TEMP_DIR": str(folder / "gradio"),
        "TMPDIR": str(folder),
        "TORCH_THREADS": "2",
    }
    with (folder / "log.txt").open("a") as log:
        demo = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=HERE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}")
            break
        except OSError:
            assert demo.poll() is None
            time.sleep(1)
    return demo


def free_port():
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    folder = tmp_path_factory.mktemp("page")
    port = free_port()
    demo = start(folder, port)
    yield f"http://127.0.0.1:{port}", folder
    demo.terminate()
    demo.wait()


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def browser(request):
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as p:
        path = {}
        if request.param == "chromium":
            path = {"executable_path": os.environ.get("CHROMIUM")}
        try:
            opened = getattr(p, request.param).launch(**path)
        except api.Error:
            pytest.skip(f"{request.param} is not installed")
        yield opened
        opened.close()


class Page:
    """What a visitor does and sees."""

    def __init__(self, browser, url, size=LAPTOP, dark=False):
        width, height = size
        self.page = browser.new_page(
            viewport={"width": width, "height": height},
            color_scheme="dark" if dark else "light",
        )
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.set_default_timeout(60_000)
        self.page.goto(url)
        self.page.wait_for_selector("#plot .main-svg")
        self.settle()

    def settle(self):
        """Wait until the last change has been run and shown."""
        since = time.time()
        while time.time() - since < 1.2:
            if self.page.evaluate(
                "!!document.querySelector('#status .busy') || document"
                ".querySelector('#results').innerText.includes('…')"
            ):
                since = time.time()
            time.sleep(0.1)

    def press(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()

    def pick(self, box, name, settle=True):
        """Choose from a box by typing, as with the keyboard."""
        field = self.page.locator(f"{box} input")
        field.click()
        field.fill(name)
        field.press("Enter")
        if settle:
            self.settle()

    def example(self, name):
        self.page.locator("#example input").click()
        self.page.get_by_role("option", name=name).click()
        self.settle()

    def chosen(self, box):
        texts = self.page.locator(f"{box} .token").all_inner_texts()
        return [t.strip() for t in texts]

    def drop(self, box, name, settle=True):
        token = self.page.locator(f"{box} .token", has_text=name)
        token.locator(".token-remove").click()
        if settle:
            self.settle()

    def clear(self, box):
        self.page.locator(f"{box} .remove-all").click()
        self.settle()

    def upload(self, path):
        with self.page.expect_file_chooser() as chooser:
            self.press("Upload a CSV")
        chooser.value.set_files(path)
        time.sleep(1)
        self.settle()

    def text(self, where):
        return self.page.locator(where).inner_text()

    def said(self):
        lines = self.page.locator("#status .said").all_inner_texts()
        return " ".join(lines)

    def lines(self):
        """The nowcast dates drawn, on the first panel."""
        return self.page.evaluate(
            "[...new Set(document.querySelector('#plot .js-plotly-plot')"
            ".layout.shapes.map(s => String(s.x0).slice(0, 10)))]"
        )

    def dimmed(self):
        return (
            self.page.evaluate(
                "getComputedStyle(document.querySelector('#plot')).opacity"
            )
            != "1"
        )

    def drawn(self):
        """Whether there is a plot, not Gradio's empty icon."""
        return self.page.locator("#plot .main-svg").count() > 0

    def quantiles(self, model="Fine"):
        texts = self.page.evaluate(
            "[...document.querySelectorAll('textarea,input')].map(e => e.value)"
        )
        (found,) = [t for t in texts if t.startswith("model,nowcast_date,")]
        rows = csv.DictReader(io.StringIO(found))
        return [r for r in rows if r["model"].startswith(model)]


@pytest.fixture
def page(server, browser):
    shown = Page(browser, server[0])
    yield shown
    assert not shown.errors
    shown.page.close()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Two locations' new counts, the same as totals, and twelve places."""
    folder = tmp_path_factory.mktemp("own")
    rows = pd.read_csv(HERE / "examples" / "simulated-daily.csv")
    rows = rows[rows["report_date"] <= "2026-06-30"]
    both = pd.concat([rows.assign(location=p) for p in (MARK, "Other")])
    both.to_csv(folder / "new.csv", index=False)
    both["count"] = both.groupby(["location", "reference_date"])[
        "count"
    ].cumsum()
    both.to_csv(folder / "totals.csv", index=False)
    many = pd.concat([rows.assign(location=f"Area {k:02d}") for k in range(22)])
    many[many["report_date"] <= "2026-04-30"].to_csv(
        folder / "many.csv", index=False
    )
    (folder / "bad.csv").write_text("a,b\n1,2\n")
    return folder


@pytest.mark.parametrize("size", [(1280, 720), (1440, 900)])
@pytest.mark.parametrize("name", ["daily", "weekly", "by age", "by state"])
def test_the_whole_plot_is_on_screen_at_opening(server, browser, size, name):
    page = Page(browser, server[0], size)
    if name != "daily":
        page.example(name)
    assert len(page.lines()) == 3
    for part in ("#plot .main-svg >> nth=0", "#results", "#key", "#bar"):
        box = page.page.locator(part).bounding_box()
        assert box["y"] >= 0
        # With a little room below.
        assert box["y"] + box["height"] <= size[1] - 12
        assert box["x"] + box["width"] <= size[0]
    plot = page.page.locator("#plot").bounding_box()
    assert plot["height"] > 0.55 * size[1]
    assert page.page.get_by_role(
        "button", name="Use your own data"
    ).is_visible()
    page.page.close()


FRAME = """
<!doctype html><body style="margin:0"><iframe src="URL"
  style="border:0;width:100%;height:600px"></iframe>
"""


@pytest.mark.parametrize("name", ["daily", "many"])
def test_the_page_keeps_its_size_in_a_frame_that_grows(
    server, browser, files, name
):
    # As on huggingface.co, whose frame is made as tall as what it holds.
    # The app is the one served, with the styles that it passes to launch().
    outer = browser.new_page(viewport={"width": 1440, "height": 900})
    outer.set_default_timeout(60_000)
    outer.set_content(FRAME.replace("URL", server[0]))
    inner = outer.frame_locator("iframe")
    inner.locator("#plot .main-svg").first.wait_for()
    if name == "many":
        with outer.expect_file_chooser() as chooser:
            inner.get_by_role("button", name="Use your own data").click()
            inner.get_by_role("button", name="Upload a CSV").click()
        chooser.value.set_files(files / "many.csv")
        inner.locator("#read", has_text="22 locations").wait_for()
        inner.get_by_role("button", name="Select all").click()
        inner.get_by_role("button", name="Use your own data").click()
        inner.locator(".rows-4").wait_for()
    seen = []
    for _ in range(12):
        tall = inner.locator("html").evaluate("e => e.scrollHeight")
        outer.locator("iframe").evaluate(
            "(e, tall) => { e.style.height = tall + 'px'; }", tall
        )
        time.sleep(0.3)
        seen.append(inner.locator("#plot").bounding_box()["height"])
    assert seen[-1] == seen[-4]
    assert 250 <= seen[-1] <= 700
    outer.close()


def test_a_phone_shows_the_controls_then_the_plot_uncut(server, browser):
    page = Page(browser, server[0], (390, 844))
    page.example("by age")
    wide = "document.documentElement.scrollWidth"
    assert page.page.evaluate(wide) <= 390
    bar = page.page.locator("#bar").bounding_box()
    plot = page.page.locator("#plot").bounding_box()
    assert bar["y"] + bar["height"] <= plot["y"]
    assert plot["height"] >= 600
    page.page.close()


@pytest.mark.parametrize(
    ("name", "date", "at"),
    [
        ("daily", "25 May 2026", "2026-05-25"),
        ("weekly", "30 May 2026", "2026-05-30"),
        ("by age", "15 Nov 2021", "2021-11-15"),
    ],
)
def test_choosing_a_date_draws_it(page, name, date, at):
    if name != "daily":
        page.example(name)
    page.pick("#dates", date)
    assert date in page.chosen("#dates")
    assert at in page.lines()
    assert not page.dimmed()
    assert page.said() == ""


def test_no_date_keeps_the_plot_dimmed_and_says_why_by_the_dates(page):
    page.clear("#dates")
    assert page.chosen("#dates") == []
    assert "at least one nowcast date" in page.said()
    assert page.dimmed()
    assert page.drawn()
    said = page.page.locator("#status").bounding_box()
    bar = page.page.locator("#bar").bounding_box()
    assert 0 <= said["y"] - (bar["y"] + bar["height"]) < 20
    page.pick("#dates", "10 May 2026")
    assert page.lines() == ["2026-05-10"]
    assert not page.dimmed()


def test_only_dates_with_enough_history_are_offered(page):
    has = tr.look(app.example("simulated-daily"))
    field = page.page.locator("#dates input")
    field.click()
    field.fill("Jan 2026")
    names = page.page.get_by_role("option").all_inner_texts()
    first = tr.said(pd.Timestamp(has.dates[0]), short=True)
    assert any(first in n for n in names)
    assert not any("10 Jan 2026" in n for n in names)
    # Typing something that is not offered leaves the choice as it was.
    field.fill("nonsense")
    field.press("Enter")
    field.press("Escape")
    page.settle()
    assert len(page.chosen("#dates")) == 3
    assert not page.dimmed()


def test_evenly_spaced_dates_are_one_choice(page):
    page.pick("#dates", "6 dates, 2 weeks apart")
    want = [
        *("2026-03-29", "2026-04-12", "2026-04-26"),
        *("2026-05-10", "2026-05-24", "2026-06-07"),
    ]
    assert page.lines() == want
    assert len(page.chosen("#dates")) == 6
    # Six still leave the plot on screen.
    plot = page.page.locator("#plot").bounding_box()
    assert plot["y"] + plot["height"] <= LAPTOP[1]
    page.pick("#dates", "1 Jul 2026")
    assert "at most 6" in page.said()
    assert page.dimmed()
    page.drop("#dates", "1 Jul 2026")
    assert page.said() == ""
    assert page.lines() == want


def test_the_keyboard_alone_chooses_and_removes(page):
    field = page.page.locator("#dates input")
    field.focus()
    field.press_sequentially("20 May 2026")
    field.press("Enter")
    page.settle()
    assert "2026-05-20" in page.lines()
    field.focus()
    field.press("Backspace")
    page.settle()
    assert "2026-05-20" not in page.lines()
    field.press("Escape")
    page.page.get_by_role("listbox").wait_for(state="detached")


def test_the_menus_open_in_full_and_close_on_a_click_away(page):
    for box in ("#example", "#dates"):
        page.page.locator(f"{box} input").click()
        menu = page.page.get_by_role("listbox")
        menu.wait_for()
        found = menu.bounding_box()
        assert found["y"] >= 0
        assert found["y"] + found["height"] <= LAPTOP[1]
        page.page.locator("#about h1").click()
        menu.wait_for(state="detached")


def test_switching_example_drops_the_choices_of_the_last(page):
    page.pick("#dates", "20 May 2026")
    page.example("by age")
    assert page.chosen("#dates") == ["6 Oct 2021", "3 Nov 2021", "1 Dec 2021"]
    assert len(page.chosen("#locations")) == 3
    page.drop("#locations", "Age 80+")
    assert {r["location"] for r in page.quantiles()} == {
        "Age 35-59",
        "Age 60-79",
    }
    page.clear("#locations")
    assert "at least one location" in page.said()
    assert page.drawn()
    page.example("weekly")
    assert page.said() == ""
    assert page.lines() == app.OPENING["simulated-weekly"]


def test_the_last_of_several_quick_changes_wins(page):
    for date in ("20 May 2026", "21 May 2026"):
        page.pick("#dates", date, settle=False)
    page.drop("#dates", "12 Apr 2026", settle=False)
    page.settle()
    want = ["2026-05-10", "2026-05-20", "2026-05-21", "2026-06-07"]
    assert page.lines() == want
    assert len(page.chosen("#dates")) == 4
    assert {r["nowcast_date"] for r in page.quantiles()} == set(want)


def test_changing_example_during_a_run_shows_the_last(page):
    page.example("by age")
    page.pick("#dates", "20 Nov 2021", settle=False)
    page.page.locator("#example input").click()
    page.page.get_by_role("option", name="weekly").click()
    time.sleep(0.5)
    page.settle()
    assert page.lines() == app.OPENING["simulated-weekly"]
    assert page.chosen("#dates")[0] == "18 Apr 2026"


def test_each_option_updates_the_plot(page):
    assert not page.page.locator("#options").is_visible()
    page.press("Options")
    before = page.quantiles()
    page.page.locator("#options input[type=number]").first.fill("4")
    page.page.keyboard.press("Tab")
    page.settle()
    four = page.quantiles()
    assert len(four) > len(before)
    page.page.get_by_label("Mini", exact=True).check()
    page.settle()
    assert page.quantiles() != four
    delay = page.page.locator("#delay input, #delay textarea")
    delay.fill("ten")
    delay.press("Enter")
    page.settle()
    assert "whole number" in page.said()
    assert page.dimmed()
    delay.fill("10")
    delay.press("Enter")
    page.settle()
    assert page.said() == ""
    assert len(page.quantiles()) < len(four)
    page.press("Options")
    assert not page.page.locator("#options").is_visible()


def test_the_other_models_are_shown_only_when_ticked(page):
    assert "random walk" in page.text("#results")
    assert "Random walk" not in page.text("#key")
    assert "Complete data" not in page.text("#results")
    ours = page.quantiles()
    page.press("Options")
    page.page.get_by_label("Draw the random walk nowcast").check()
    page.settle()
    assert "Random walk nowcast" in page.text("#key")
    for name in (app.COMPLETE, app.TRIANGLE):
        page.page.get_by_label(name, exact=True).check()
        page.settle()
        assert SHORT[name] in page.text("#results")
        assert name in page.text("#key")
    assert page.quantiles() == ours
    for name in (app.COMPLETE, app.TRIANGLE):
        page.page.get_by_label(name, exact=True).uncheck()
    page.settle()
    assert "Complete data" not in page.text("#results")
    assert "Chronos-3" not in page.text("#key")


@pytest.mark.parametrize(
    ("name", "called"),
    [
        (app.COMPLETE, "Chronos-3 Tiny, complete data only"),
        (app.TRIANGLE, "Chronos-3 Tiny, with reporting delays"),
    ],
)
def test_each_other_model_can_be_shown_alone(page, name, called):
    page.press("Options")
    page.page.get_by_label(name, exact=True).check()
    page.page.get_by_label(app.OURS, exact=True).uncheck()
    page.settle()
    results = page.text("#results")
    assert SHORT[name] in results
    assert SHORT[app.OURS] not in results
    assert "random walk" in results
    assert name in page.text("#key")
    assert page.quantiles(called)
    assert not page.quantiles()


def test_the_support_line_is_below_the_page(page):
    line = page.page.locator("#support")
    assert "contact@samabbott.co.uk" in line.inner_text()
    assert line.bounding_box()["y"] >= LAPTOP[1]


@pytest.mark.parametrize("size", [LAPTOP, (1920, 1000)])
def test_the_location_box_never_cuts_a_line(browser, server, size):
    page = Page(browser, server[0], size)
    page.example("by state")
    for name in ("Berlin", "Hamburg"):
        page.pick("#locations", name)
    lines = """() => {
      const box = document.querySelector("#locations .wrap-inner");
      const b = box.getBoundingClientRect();
      return [...box.querySelectorAll(".token")].map((t) => {
        const r = t.getBoundingClientRect();
        return r.bottom <= b.top + 1 || r.top >= b.bottom - 1
          || (r.top >= b.top - 1 && r.bottom <= b.bottom + 1);
      });
    }"""
    assert all(page.page.evaluate(lines))
    page.press("Select all")
    page.settle()
    assert all(page.page.evaluate(lines))
    assert page.page.locator("#plot").bounding_box()["y"] < 210
    page.page.close()


def test_every_model_at_once_leaves_the_key_and_scores_on_screen(page):
    page.press("Options")
    page.page.get_by_label("Draw the random walk nowcast").check()
    for name in app.MODELS[:2]:
        page.page.get_by_label(name, exact=True).check()
    page.settle()
    assert page.page.locator("#plot").bounding_box()["height"] >= 225
    for part in ("#key", "#results"):
        box = page.page.locator(part).bounding_box()
        assert box["y"] + box["height"] <= LAPTOP[1]
        assert box["height"] < 170


def test_the_open_own_data_panel_pushes_the_rest_down(page):
    page.press("Use your own data")
    page.page.wait_for_timeout(500)
    below = page.page.get_by_role("button", name="About these results")
    top = below.bounding_box()["y"]
    for part in ("#key", "#results"):
        box = page.page.locator(part).bounding_box()
        assert box["y"] + box["height"] <= top


def test_an_upload_of_new_counts_or_totals_is_read_and_run(page, files):
    page.press("Use your own data")
    assert page.page.get_by_text("could identify anyone").first.is_visible()
    page.upload(files / "new.csv")
    said = page.text("#read")
    assert "2 locations" in said
    assert MARK[:40] in said
    assert "daily, reference dates 9 January 2026 to" in said
    assert "new reports" in said
    # Their own data open at the last report date.
    assert page.chosen("#dates") == ["30 Jun 2026"]
    assert "not in the data" in page.text("#results")
    page.pick("#dates", "20 Apr 2026")
    assert "In interval" in page.text("#results")
    new = page.quantiles()
    assert {r["location"] for r in new} == {MARK, "Other"}
    # A long name is cut in its box, not by the page.
    token = page.page.locator("#locations .token").first.bounding_box()
    box = page.page.locator("#locations").bounding_box()
    assert token["x"] + token["width"] <= box["x"] + box["width"]

    page.upload(files / "totals.csv")
    assert "look like totals" in page.text("#read")
    # Another file, so the dates chosen for the last are gone.
    assert page.chosen("#dates") == ["30 Jun 2026"]
    page.page.get_by_label(app.TOTAL, exact=True).check()
    page.settle()
    assert "running totals" in page.text("#read")
    page.pick("#dates", "20 Apr 2026")
    assert page.quantiles() == new


def test_a_file_that_cannot_be_read_says_why_and_keeps_the_plot(page, files):
    page.press("Use your own data")
    page.upload(files / "bad.csv")
    assert "Missing column" in page.said()
    assert page.dimmed()
    assert page.drawn()
    page.example("daily")
    assert page.said() == ""
    assert page.lines() == app.OPENING["simulated-daily"]


def test_locations_are_added_removed_and_chosen_all_at_once(page):
    page.example("by state")
    assert page.text("#locations label, #locations .container > span") == (
        "3 of 16 locations shown"
    )
    page.pick("#locations", "Hamburg")
    assert "Hamburg" in page.chosen("#locations")
    assert "4 of 16" in page.text("#locations")
    kept = [r for r in page.quantiles() if r["location"] == "Hamburg"]
    page.press("Select all")
    page.settle()
    assert len(page.chosen("#locations")) == 16
    assert "16 of 16" in page.text("#locations")
    # Hiding or showing the others changes nothing.
    assert [r for r in page.quantiles() if r["location"] == "Hamburg"] == kept
    bar = page.page.locator("#bar").bounding_box()
    assert bar["height"] < 130
    page.page.locator("#which button", has_text="Clear").click()
    page.settle()
    assert page.chosen("#locations") == []
    assert "at least one location" in page.said()
    assert page.drawn()
    page.pick("#locations", "Berlin")
    assert page.said() == ""


def test_one_location_has_nothing_to_add_or_clear(page):
    buttons = page.page.locator("#which")
    assert not buttons.is_visible()
    page.page.wait_for_timeout(1000)
    field = page.page.locator("#locations input")
    hint = field.get_attribute("placeholder") if field.count() else ""
    assert not hint
    page.example("by state")
    assert buttons.is_visible()


def test_many_locations_of_one_s_own_stay_on_screen(page, files):
    page.press("Use your own data")
    page.upload(files / "many.csv")
    assert len(page.chosen("#locations")) == 6
    page.press("Use your own data")
    plot = page.page.locator("#plot").bounding_box()
    assert plot["y"] + plot["height"] <= LAPTOP[1]
    page.press("Select all")
    page.settle()
    assert len(page.chosen("#locations")) == 20
    page.pick("#locations", "Area 21")
    assert "at most 20 locations" in page.said()
    page.drop("#locations", "Area 00")
    assert page.said() == ""


def test_pasted_data_and_the_template_are_read(page, tmp_path):
    page.press("Use your own data")
    with page.page.expect_download() as download:
        page.press("Download a template")
    download.value.save_as(tmp_path / "template.csv")
    text = (tmp_path / "template.csv").read_text()
    page.page.locator("#csv-text textarea").fill(text)
    page.press("Use pasted data")
    time.sleep(1)
    page.settle()
    assert "Data read: daily" in page.text("#read")
    assert page.quantiles()
    assert page.page.locator("#example input").input_value() == app.OWN


def test_both_csvs_download(page, tmp_path):
    page.page.get_by_text("Tables and downloads").click()
    for name, head in (
        ("Download quantiles (CSV)", "model,nowcast_date"),
        ("Download scores (CSV)", "Nowcast date,Location"),
    ):
        with page.page.expect_download() as download:
            page.press(name)
        download.value.save_as(tmp_path / "out.csv")
        assert (tmp_path / "out.csv").read_text().startswith(head)


def contrast(first, second):
    def light(colour):
        parts = [int(float(v)) / 255 for v in re.findall(r"[\d.]+", colour)[:3]]
        parts = [
            v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
            for v in parts
        ]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    high, low = sorted((light(first), light(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_all_text_can_be_read_in_dark_mode(server, browser):
    page = Page(browser, server[0], dark=True)
    page.press("Options")
    page.press("Use your own data")
    for name in ("About these results", "Tables and downloads", "How it works"):
        page.page.get_by_role("button", name=name).click()
    page.page.locator("#dates input").click()
    time.sleep(1)
    found = page.page.evaluate(
        """() => {
          const back = (e) => {
            for (; e; e = e.parentElement) {
              const c = getComputedStyle(e).backgroundColor;
              if (!/, 0\\)$|transparent/.test(c)) return c;
            }
            return "rgb(255, 255, 255)";
          };
          return [...document.querySelectorAll("body *")]
            .filter(e => !e.closest("svg") && e.getClientRects().length &&
              [...e.childNodes].some(n => n.nodeType === 3 &&
                n.textContent.trim()))
            .map(e => [e.textContent.trim().slice(0, 40),
              getComputedStyle(e).color, back(e)]);
        }"""
    )
    assert len(found) > 50
    poor = [f for f in found if contrast(f[1], f[2]) < 4.5]
    assert not poor
    page.page.close()


def test_a_page_left_open_over_a_restart_says_so_and_then_works(
    browser, tmp_path_factory
):
    folder = tmp_path_factory.mktemp("restart")
    port = free_port()
    demo = start(folder, port)
    page = Page(browser, f"http://127.0.0.1:{port}")
    demo.terminate()
    demo.wait()
    page.pick("#dates", "20 May 2026", settle=False)
    line = page.page.locator("#gone")
    line.wait_for(timeout=30_000)
    assert "cannot be reached" in line.inner_text()
    demo = start(folder, port)
    try:
        # Gradio loads the page afresh once the server is back.
        line.wait_for(state="detached")
        page.page.wait_for_selector("#plot .main-svg")
        time.sleep(2)
        page.pick("#dates", "20 May 2026")
        assert "2026-05-20" in page.lines()
    finally:
        page.page.close()
        demo.terminate()
        demo.wait()


def test_a_page_of_another_server_says_to_refresh(page):
    page.page.route(
        "**/gradio_api/app_id", lambda r: r.fulfill(json={"app_id": 1})
    )
    page.pick("#dates", "20 May 2026", settle=False)
    line = page.page.locator("#gone")
    line.wait_for()
    assert "has restarted" in line.inner_text()
    page.page.unroute("**/gradio_api/app_id")
    line.get_by_role("button", name="Refresh").click()
    page.page.wait_for_selector("#plot .main-svg")
    assert page.page.locator("#gone").count() == 0


def test_nothing_of_the_data_is_left_on_disk_or_in_the_log(page, files, server):
    page.press("Use your own data")
    page.upload(files / "new.csv")
    page.drop("#locations", "Other")
    page.clear("#locations")
    assert page.quantiles()
    _, folder = server
    assert (folder / "log.txt").stat().st_size
    for path in folder.rglob("*"):
        if path.is_file():
            assert MARK.encode() not in path.read_bytes(), path


def test_nothing_of_a_visit_is_left_in_memory_after_it(browser, files):
    demo = app.build()
    port = free_port()
    demo.launch(
        server_port=port, prevent_thread_lock=True, quiet=True, ssr_mode=False
    )
    held = demo.state_holder.session_data
    try:
        page = Page(browser, f"http://127.0.0.1:{port}")
        page.press("Use your own data")
        text = (files / "new.csv").read_text()
        page.page.locator("#csv-text textarea").evaluate(
            "(e, text) => { e.value = text;"
            " e.dispatchEvent(new Event('input', {bubbles: true})); }",
            text,
        )
        page.press("Use pasted data")
        time.sleep(1)
        page.settle()
        assert MARK in str([s.config_values for s in held.values()])
        # A page left open past the hour still works.
        held.clear()
        page.pick("#dates", "20 Apr 2026")
        assert "2026-04-20" in page.lines()
        assert {r["location"] for r in page.quantiles()} == {MARK, "Other"}
        page.page.goto("about:blank")
        page.page.close()
        for _ in range(60):
            if MARK not in str([s.config_values for s in held.values()]):
                break
            time.sleep(1)
        assert not held
    finally:
        demo.close()
