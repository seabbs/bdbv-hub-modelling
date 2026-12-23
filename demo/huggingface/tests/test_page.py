"""The page itself, driven in a browser against the running demo.

Needs Chromium: `playwright install chromium`, or its path in `CHROMIUM`.
"""

import csv
import io
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

import app
import triangle as tr

pytestmark = pytest.mark.slow
HERE = Path(app.__file__).parent
MARK = "Zyxwtown"
"""A location's name, to look for in what the demo leaves behind."""


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    """The demo as run locally, with a temporary folder of its own."""
    folder = tmp_path_factory.mktemp("page")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    env = {
        **os.environ,
        "GRADIO_SERVER_NAME": "127.0.0.1",
        "GRADIO_SERVER_PORT": str(port),
        "GRADIO_TEMP_DIR": str(folder / "gradio"),
        "TMPDIR": str(folder),
        "TORCH_THREADS": "2",
    }
    url = f"http://127.0.0.1:{port}"
    with (folder / "log.txt").open("w") as log:
        demo = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=HERE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                try:
                    urllib.request.urlopen(url)
                    break
                except OSError:
                    assert demo.poll() is None
                    time.sleep(1)
            yield url, folder
        finally:
            demo.terminate()
            demo.wait()


@pytest.fixture(scope="module")
def browser():
    api = pytest.importorskip("playwright.sync_api")
    with api.sync_playwright() as p:
        path = os.environ.get("CHROMIUM")
        try:
            chromium = p.chromium.launch(executable_path=path)
        except api.Error:
            pytest.skip("Chromium is not installed")
        yield chromium
        chromium.close()


class Page:
    """What a visitor does and sees."""

    def __init__(self, browser, url):
        self.page = browser.new_page(viewport={"width": 1400, "height": 1300})
        self.page.set_default_timeout(60_000)
        self.page.goto(url)
        self.page.wait_for_selector(".js-plotly-plot .legend")

    def settle(self):
        """Wait until nothing on the page has changed for a second."""
        last, since = None, time.time()
        while time.time() - since < 1.5:
            now = self.page.evaluate(
                "document.body.innerText + [...document.querySelectorAll("
                "'input,textarea')].map(e => e.value).join('|') + document"
                ".querySelectorAll('.generating,.progress-text').length"
            )
            if now != last:
                last, since = now, time.time()
            time.sleep(0.2)

    def press(self, name):
        self.page.get_by_role("button", name=name, exact=True).click()
        self.settle()

    def upload(self, path):
        with self.page.expect_file_chooser() as chooser:
            self.page.get_by_role("button", name="Upload a CSV file").click()
        chooser.value.set_files(path)
        self.settle()

    def counts(self, name):
        self.page.get_by_label(name, exact=True).check()
        self.settle()

    def choose_date(self, date):
        box = self.page.locator("#nowcast-date input")
        box.click()
        box.fill(date)
        self.page.get_by_role("option", name=date).click()

    def date(self):
        return self.page.locator("#nowcast-date input").input_value()

    def places(self):
        return self.page.locator("#locations .token").all_inner_texts()

    def drop(self, place):
        token = self.page.locator("#locations .token", has_text=place)
        token.locator(".token-remove").click()
        self.settle()

    def text(self, where):
        return self.page.locator(where).inner_text()

    def quantiles(self):
        texts = self.page.evaluate(
            "[...document.querySelectorAll('textarea,input')].map(e => e.value)"
        )
        found = [t for t in texts if t.startswith("location,reference_date,t")]
        return list(csv.DictReader(io.StringIO(found[0]))) if found else []


@pytest.fixture
def page(server, browser):
    shown = Page(browser, server[0])
    yield shown
    shown.page.close()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """Two locations' new counts and the same as running totals."""
    folder = tmp_path_factory.mktemp("own")
    rows = pd.read_csv(HERE / "examples" / "simulated-daily.csv")
    rows = rows[rows["report_date"] <= "2026-06-30"]
    both = pd.concat([rows.assign(location=p) for p in (MARK, "Other")])
    both.to_csv(folder / "new.csv", index=False)
    both["count"] = both.groupby(["location", "reference_date"])[
        "count"
    ].cumsum()
    both.to_csv(folder / "totals.csv", index=False)
    return folder


def test_the_page_opens_with_final_counts_and_both_choices(page):
    assert page.date() == "2026-05-10"
    assert "Of " in page.text("#checked")
    assert page.page.get_by_text("Use your own data").is_visible()
    assert page.page.get_by_text("could identify anyone").first.is_visible()


def test_an_upload_of_new_counts_or_totals_is_read_and_run(page, files):
    page.upload(files / "new.csv")
    said = page.text("#read")
    assert "2 locations" in said
    assert MARK in said
    assert "daily, reference dates 9 January 2026 to" in said
    assert "new reports" in said
    # Their own data open at the last report date.
    assert page.date() == "2026-06-30"
    page.press("Run")
    assert "not known yet" in page.text("#checked")
    page.choose_date("2026-04-20")
    page.press("Run")
    assert "**" not in page.text("#checked")
    assert "Of " in page.text("#checked")
    new = page.quantiles()
    assert {r["location"] for r in new} == {MARK, "Other"}

    page.upload(files / "totals.csv")
    assert "look like totals" in page.text("#read")
    # Another file, so the date chosen for the last is gone.
    assert page.date() == "2026-06-30"
    page.counts(app.TOTAL)
    assert "running totals" in page.text("#read")
    page.choose_date("2026-04-20")
    page.press("Run")
    assert page.quantiles() == new


def test_the_locations_chosen_are_shown_with_the_same_numbers(page, files):
    page.upload(files / "new.csv")
    page.press("Run")
    both = page.quantiles()
    assert sorted(page.places()) == sorted([MARK, "Other"])
    page.drop("Other")
    page.press("Run")
    one = page.quantiles()
    assert one == [r for r in both if r["location"] == MARK]
    # Back to an example: neither choice is kept.
    page.page.get_by_label("Example", exact=True).click()
    page.page.get_by_role("option", name="German").click()
    page.settle()
    assert page.date() == "2021-12-01"
    assert len(page.places()) == 3
    assert {r["location"][:3] for r in page.quantiles()} == {"Age"}


def test_only_dates_with_enough_history_are_offered(page):
    has = tr.look(app.example("simulated-daily"))
    page.page.locator("#nowcast-date input").click()
    assert page.page.get_by_role("option", name=has.dates[0]).count() == 1
    assert page.page.get_by_role("option", name="2026-01-10").count() == 0


def test_the_template_downloads_and_reads(page, tmp_path):
    with page.page.expect_download() as download:
        page.page.get_by_role("button", name="Download a template").click()
    download.value.save_as(tmp_path / "template.csv")
    page.upload(tmp_path / "template.csv")
    assert "Data read: daily" in page.text("#read")
    page.press("Run")
    assert page.quantiles()


def test_nothing_of_the_data_is_left_on_disk_or_in_the_log(page, files, server):
    page.upload(files / "new.csv")
    page.press("Run")
    assert MARK in page.text("#read")
    assert page.quantiles()
    _, folder = server
    assert (folder / "log.txt").stat().st_size
    for path in folder.rglob("*"):
        if path.is_file():
            assert MARK.encode() not in path.read_bytes(), path
