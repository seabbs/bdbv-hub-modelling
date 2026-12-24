"""The Space: nowcast and forecast a reporting triangle in the browser.

The browser reads the chosen file and sends its text with each request, and
builds the CSVs to download from the reply, so none is written to the
Space's disk. Results are kept in memory for the visit alone. A failure
logs its type alone.

Two handlers do the work. `settle` is quick, and keeps the settings those of
the data. `refresh` runs the models and never changes a setting, so a choice
made during a run is not lost: the run after it uses it.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import datetime
from functools import cache
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

import baseline
import chart
import model
import panel
import score
import triangle

log = logging.getLogger(__name__)

TITLE = "Nowcast a reporting triangle"
NEW = "New reports on each report date"
TOTAL = "Total reported by each report date"
SIZES = {"Tiny": "tiny", "Mini": "mini", "Base": "base"}
EXAMPLES = {
    "Simulated outbreak, daily": "simulated-daily",
    "Simulated outbreak, weekly": "simulated-weekly",
    "Simulated outbreak, six places": "simulated-places",
    "German hospitalisations, by age": "german-hospitalisations",
    "German hospitalisations, by state": "german-states",
}
OPENING = {
    "simulated-daily": ["2026-04-12", "2026-05-10", "2026-06-07"],
    "simulated-weekly": ["2026-04-18", "2026-05-16", "2026-06-13"],
    "simulated-places": ["2026-03-04", "2026-04-01", "2026-04-29"],
    "german-hospitalisations": ["2021-10-06", "2021-11-03", "2021-12-01"],
    "german-states": ["2021-10-06", "2021-11-03", "2021-12-01"],
}
"""The nowcast dates each example opens at, early enough to be checked."""

SHOWN = {
    "german-hospitalisations": ["Age 35-59", "Age 60-79", "Age 80+"],
    "german-states": ["Baden-Württemberg", "Bavaria", "North Rhine-Westphalia"],
}
"""The locations an example opens on, those with most cases, if not all."""

OPEN_PLACES = 6
"""Most locations shown before the visitor adds more."""

MODELS = tuple(score.NAMES.values())
"""The models the page can show, in order."""

COMPLETE, TRIANGLE, OURS = MODELS

OPENED = Path(__file__).parent / "opening.csv"
"""The first example's results with Tiny, made by `make_opening.py`."""

SWINGS = "The German counts swing with the days of the week in the source."

OWN = "Your data"
"""What the example's box says when the visitor's own data are in use."""

MAX_DATES = 6
"""Most nowcast dates at once."""

SPREADS = {
    "3 dates, 2 weeks apart": (3, 2),
    "3 dates, 4 weeks apart": (3, 4),
    "6 dates, 2 weeks apart": (6, 2),
    "6 dates, 4 weeks apart": (6, 4),
}
"""Ways to choose evenly spaced dates, each ending on the latest chosen."""

SPREAD = "every:"
"""How the value of a `SPREADS` choice starts."""

KEEP = 400
"""Most results kept for a visit."""

KEEP_SECONDS = 3600
"""Longest a visit's results are kept once unused."""

REPO = "https://github.com/seabbs/bdbv-hub-modelling"

PAPER = "https://samabbott.co.uk/bdbv-hub-modelling/paper/"
"""The draft paper, as the site serves it."""

_LINKS = [
    f"[{name.lower()}](https://huggingface.co/{model.CHECKPOINTS[size].repo})"
    for name, size in SIZES.items()
]
OUR_MODELS = f"{', '.join(_LINKS[:-1])} and {_LINKS[-1]}"

ABOUT = f"""
# Nowcast a reporting triangle

Estimate what recent counts will be once late reports are in, and forecast the weeks after, with a fine-tuned [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny). Research demo.

Our models: {OUR_MODELS}. [Training data](https://huggingface.co/datasets/seabbs/simulated-outbreak-reporting). [Draft paper]({PAPER}). [Research project]({REPO}).
"""

SUPPORT = """
**Support this project.** This work is limited by compute and capacity. We would like to hear from organisations with either, especially those training foundation models, who want to collaborate on work of this kind. Get in touch: [contact@samabbott.co.uk](mailto:contact@samabbott.co.uk).
"""

OWN_DATA = """
CSV with `reference_date` (such as symptom onset), `report_date` and `count`, dates as YYYY-MM-DD. Add `location` for several places.
**Do not give data that could identify anyone.** Your data are not saved or logged.
"""

DATA = f"""
Give one row for each reference date and report date, with a whole number as its count.
A count is either the new reports on that report date or the total reported by it, so choose which.
A total can be left out when it has not changed, and either can go down when reports are corrected.

If every reference date is on the same weekday, the data are read as weekly.
Add a row with a count of 0 if nothing was reported on the last day.
Limits: {triangle.MAX_PLACES} locations at once, {triangle.MAX_STEPS} days or weeks up to the nowcast date and {triangle.MAX_ROWS:,} rows.

The browser sends your data to this Space with each change.
It reads them in memory and keeps the results, in memory, so that it need not run a date twice.
The results go when you close the page, or an hour after your last change.
"""

DAYS = pd.date_range("2026-01-01", periods=14)
TEMPLATE = "\n".join(
    ["reference_date,report_date,count"]
    + [
        f"{day.date()},{(day + pd.Timedelta(days=late)).date()},{count}"
        for day in DAYS
        for late, count in enumerate((6, 3, 1))
        if day + pd.Timedelta(days=late) <= DAYS[-1]
    ]
    + [""]
)
"""A small file in the format read, to fill in."""

NOTES = f"""
**Reading the plot.**
Each nowcast date is a run of its own that sees only what had been reported by that date.
Hollow diamonds are the counts it saw that were still filling in.
The nowcast covers them, and the forecast starts after the nowcast date.
Black dots are the final counts, which no run sees.
With several dates each shows its median and 90% interval, and one date shows its 50% interval too.
Each location has its own count scale.
Hiding a location doesn't change the others.
Nothing holds the nowcast at or above the count so far, so it can fall below it.

**How well it does.**
We checked nowcasts at one date in each of about 220 simulated validation outbreaks.
Mini's 90% intervals held 88% of daily and 89% of weekly counts, and Tiny's 87% and 85%.
For weekly data Mini's medians are often too low.
They were below the settled count for 58% of weeks, against 46% with Tiny (49% of days with both).
They were below the count already reported for 36% of weeks with Mini and 27% with Tiny (25% of days with both).
Base has not been checked this way yet.
We turn off Chronos-3's symmetric averaging, which made the medians lower.

**What is estimated.**
Each date's final count: the one reported by the delay at which 98% of cases are in, so very late reports are left out.
Set the longest delay under Options to choose how far back the nowcast goes, as older dates are taken as settled.
The results of several locations need not add up to a total.

**Models.**
Our {OUR_MODELS} models are LoRA adapters of Amazon's Chronos-3, all under Apache-2.0.
Chronos-3 can also be shown without fine-tuning, with the reporting delays or with complete data only.
The [draft paper]({PAPER}) describes how we simulated the outbreaks, fine-tuned the models and evaluate them.
The code is [on GitHub]({REPO}) under the MIT licence.

**Examples.**
The outbreaks are simulated, were not used in training and were not chosen for how well they are forecast.
The German data are COVID-19 hospitalisations as reported by 9 February 2022, from the Robert Koch Institute (CC BY 4.0) through the [German nowcasting hub](https://github.com/KITmetricslab/hospitalization-nowcast-hub), by age group for all of Germany and by state for all ages.
Fewer of its cases are dated Sunday or Monday, so daily counts swing through each week.
"""

PICK = """
(same) => new Promise((resolve) => {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".csv,text/csv,text/plain";
  input.id = "csv-file";
  input.style.display = "none";
  const done = (text, note) => { input.remove(); resolve([text, note]); };
  input.addEventListener("cancel", () => done(same, ""));
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return done(same, "");
    if (file.size > LIMIT) {
      return done(same, "That file is too large: at most SIZE MB.");
    }
    done(await file.text(), "");
  });
  document.body.appendChild(input);
  input.click();
})
""".replace("LIMIT", str(triangle.MAX_CHARACTERS)).replace(
    "SIZE", f"{triangle.MAX_CHARACTERS / 1e6:g}"
)
"""Read a file in the browser, keeping the data in use if none is."""

SAVE = """
(text) => {
  if (!text) { alert("There is no result to download yet."); return; }
  const url = URL.createObjectURL(new Blob([text], {type: "text/csv"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "NAME";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
"""
"""Save a text from the browser as the file NAME."""

NOW = "(...a) => { a[a.length - 2] = String(Date.now()); return a; }"
"""Add the time to what `note` is sent, as its calls can cross."""

BUSY = """
() => '<div class="busy stale" role="status">Updating</div>'
"""
"""Dim the last plot as soon as a setting changes, until its run is done."""

TOGGLE = """
() => {
  const panel = document.getElementById("PANEL");
  const open = panel.classList.toggle("open");
  document.getElementById("PANEL-button")
    .setAttribute("aria-expanded", open);
}
"""
"""Open or close the panel PANEL."""

HEAD = """
<script>
(() => {
  const tell = (text) => {
    let line = document.getElementById("gone");
    if (!text) { if (line) line.remove(); return; }
    if (!line) {
      line = document.createElement("div");
      line.id = "gone";
      line.setAttribute("role", "alert");
      document.body.prepend(line);
    }
    if (line.dataset.text === text) return;
    line.dataset.text = text;
    line.textContent = text + " ";
    const again = document.createElement("button");
    again.textContent = "Refresh";
    again.onclick = () => location.reload();
    line.append(again);
  };
  const check = async () => {
    const config = window.gradio_config;
    if (!config || document.hidden) return;
    try {
      const reply = await fetch(
        (config.root || "") + "/gradio_api/app_id", {cache: "no-store"});
      const now = await reply.json();
      tell(now.app_id === config.app_id ? "" :
        "The demo has restarted, so this page no longer works.");
    } catch {
      tell("The demo cannot be reached, so changes do nothing.");
    }
  };
  setInterval(check, 15000);
  setInterval(() => {
    // Gradio has no setting for the hint in a box of several choices.
    for (const [box, hint] of [["dates", "Add"], ["locations", "Add"]]) {
      const input = document.querySelector(`#${box} input`);
      const now = input && !input.disabled ? hint : "";
      if (input && input.placeholder !== now) input.placeholder = now;
    }
  }, 500);
  document.addEventListener("visibilitychange", check);
  document.addEventListener("change", () => setTimeout(check, 500));
  // Gradio's menus stay open on Escape.
  document.addEventListener("keydown", (event) => {
    const box = event.target;
    if (event.key === "Escape" && box.role === "combobox") box.blur();
  }, true);
  // Hugging Face shows the page in a frame that grows to fit it.
  if (window.self !== window.top) {
    document.documentElement.style.setProperty("--screen", "760px");
  }
  // The plot fills what the rest of the page leaves it.
  new ResizeObserver(() => window.dispatchEvent(new Event("resize")))
    .observe(document.documentElement);
  const watch = setInterval(() => {
    const plot = document.getElementById("plot");
    if (!plot) return;
    clearInterval(watch);
    new ResizeObserver(() => window.dispatchEvent(new Event("resize")))
      .observe(plot);
  }, 100);
})();
</script>
"""
"""Say when the page has outlived the server, and keep the plot to size."""

CSS = (
    f""":root {{ --ink: {chart.INK}; --muted: {chart.MUTED};
  --grid: {chart.GRID}; --line: {chart.LINE}; --alert: {chart.ALERT}; }}
"""
    + """
html, body, gradio-app { background: #fff !important; color-scheme: light; }
.gradio-container { max-width: none !important; }
.gradio-container > .main { padding: 0 24px 24px !important;
  max-width: 1800px !important; margin: 0 auto; }
.gradio-container .block, .gradio-container .form {
  border: 0 !important; box-shadow: none !important; background: none;
  overflow: visible;
}
#screen { display: flex; flex-flow: column nowrap; gap: 8px;
  height: max(var(--screen, 100vh), 560px); min-height: max-content;
  padding: 2px 0 14px; }
#screen > * { flex: 0 0 auto; }
#about h1 { font-size: 20px; font-weight: 600; line-height: 24px;
  margin: 0 0 2px; }
#about p { font-size: 14px; margin: 0; color: var(--muted); }
#bar { display: flex; flex-wrap: nowrap; gap: 12px !important;
  align-items: flex-start; }
#bar > * { min-width: 0 !important; }
#bar .form { gap: 12px !important; flex: 1 1 0; flex-wrap: nowrap; }
#bar .block { padding: 0; }
#example { flex: 0 0 264px; min-width: 0 !important; }
#dates { flex: 1 1 0; min-width: 0 !important; }
#where { flex: 0 1 21% !important; position: relative; }
#which { position: absolute; top: 0; right: 0; width: max-content;
  gap: 10px; flex-wrap: nowrap; }
#which button { border: 0 !important; background: none;
  min-width: max-content; white-space: nowrap;
  height: 18px; padding: 0; font-size: 12px; font-weight: 500;
  color: var(--ink); text-decoration: underline; }
#where:has(#locations input:disabled) #which { display: none; }
#bar > button { flex: 0 0 auto; height: 40px; white-space: nowrap;
  margin-top: 25px; font-size: 14px; font-weight: 500; padding: 0 14px; }
#own button { height: 36px; font-size: 14px; font-weight: 500; }
#screen button.secondary, #more button.secondary {
  border: 1px solid var(--line); border-radius: 6px; }
button[aria-expanded="true"] { border-color: var(--ink) !important; }
#example input { text-overflow: ellipsis; }
#screen .container .wrap { border: 1px solid var(--line); border-radius: 6px;
  box-shadow: none; background: #fff; }
#screen .container .wrap:focus-within { border-color: var(--ink);
  box-shadow: 0 0 0 1px var(--ink); }
#bar .wrap-inner { max-height: 90px; overflow-y: auto; min-height: 38px;
  padding: 3px 6px; gap: 4px; scroll-snap-type: y mandatory;
  scroll-padding: 3px; }
#bar .token { height: 25px; box-sizing: border-box; scroll-snap-align: start; }
#bar .token { background: var(--grid); border: 0; color: var(--ink);
  max-width: 100%; font-size: 13px; padding: 2px 2px 2px 8px;
  border-radius: 4px; }
#bar .token-remove { background: none; border: 0; }
#bar .secondary-wrap { min-width: 60px; }
#bar .token > span { overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
#own, #options { display: none; border-top: 1px solid var(--grid);
  border-bottom: 1px solid var(--grid); padding: 10px 0; }
#own.open, #options.open { display: flex; column-gap: 32px; }
#own .prose, #options .prose { font-size: 13px; }
#own .block, #options .block { padding: 0; }
#which-model .wrap { gap: 0; flex-direction: column; }
#which-model label { padding: 2px 0; white-space: nowrap; }
#own textarea, #delay input, #delay textarea { border: 1px solid var(--line); border-radius: 6px;
  padding: 8px; font-family: ui-monospace, monospace; font-size: 12px; }
#status, #key, #results, #picked { padding: 0 !important; min-height: 0; }
#under .html-container { padding: 0 !important; }
.said { font-size: 14px; color: var(--ink); }
.said.bad { border-left: 3px solid var(--alert); padding: 4px 10px;
  background: #fdf1f0; font-weight: 500; }
.said.wait { border-left: 3px solid var(--ink); padding: 4px 10px;
  background: #f4f5f7; font-weight: 500; }
.said.note { color: var(--muted); font-size: 13px; }
#screen:has(.stale) #plot, #screen:has(.stale) #key,
#screen:has(.stale) #results { opacity: 0.3; }
#under { display: flex; flex-flow: column; gap: 6px !important; }
#under > * { flex: 0 0 auto !important; min-width: 0 !important;
  width: 100%; }
.key { display: flex; flex-wrap: wrap; gap: 2px 18px; font-size: 13px;
  color: var(--ink); }
.key em { color: var(--muted); font-style: normal; }
#screen:has(.rows-4) { height: max(var(--screen, 100vh), 860px); }
.key span { display: inline-flex; align-items: center; gap: 6px; }
.kinds { display: flex; gap: 40px; }
#results table { flex: 1 1 0; width: 100%; table-layout: fixed; margin: 0;
  font-size: 13px; border-collapse: collapse; color: var(--ink); }
#results table, #results tr, #results tbody, #results thead, #results tfoot {
  border: 0 !important; background: none !important; }
#results th, #results td { padding: 0 0 0 16px; height: 19px;
  font-weight: 400; border: 0 !important; line-height: 1.2;
  font-variant-numeric: tabular-nums; white-space: nowrap; }
#results tr > :first-child { padding-left: 0; width: 132px;
  text-align: left; }
#results thead th { color: var(--muted); font-size: 12px; text-align: left; }
#results thead b { color: var(--ink); font-size: 13px; font-weight: 600; }
#results tr > :nth-child(n+4) { width: 104px; text-align: right; }
#results tbody td:nth-child(n+4) { font-weight: 600; }
#results tfoot td { height: 16px; }
.track { position: relative; height: 14px; border-left: 1px solid var(--line);
  background: linear-gradient(var(--grid), var(--grid)) 0 50% / 100% 1px
  no-repeat; }
.track.bars { display: flex; background: none; }
.track > .dot { position: absolute; top: 2px; margin-left: -5px; }
.track > .aim { position: absolute; top: 0; height: 14px; }
.dot { display: inline-block; box-sizing: border-box; width: 10px;
  height: 10px; border-radius: 50%; border: 2px solid var(--c, var(--ink));
  background: var(--c, var(--ink)); }
.dot.open { background: #fff; }
.aim { display: inline-block; width: 0; height: 12px;
  border-left: 1px dashed var(--muted); }
.bar { display: inline-block; height: 12px; margin-top: 1px;
  box-sizing: border-box; background: var(--c, var(--ink)); }
.bar.low { background: repeating-linear-gradient(45deg,
  var(--c, var(--ink)) 0 2px, #fff 2px 5px); }
.bar.high { background: repeating-linear-gradient(-45deg,
  var(--c, var(--ink)) 0 2px, #fff 2px 5px); }
.bar.low, .bar.high { box-shadow: inset 0 0 0 1px var(--c, var(--ink)); }
.axis { position: relative; height: 14px; font-size: 11px;
  color: var(--muted); border-top: 1px solid var(--line); }
.axis span { position: absolute; top: 3px; transform: translateX(-50%); }
.axis span::before { content: ""; position: absolute; top: -3px; left: 50%;
  height: 3px; border-left: 1px solid var(--line); }
#results .legend { display: flex; flex-wrap: wrap; gap: 2px 24px;
  font-size: 12px; margin-bottom: 2px; }
.legend span { display: inline-flex; align-items: center; gap: 5px; }
.legend b { color: var(--ink); font-weight: 600; }
.legend .bar { width: 16px; height: 10px; margin: 0 0 0 4px; }
.legend .dot, .legend .aim { margin-left: 4px; }
#results p { margin: 0; font-size: 13px; color: var(--muted); }
#screen > #plot { flex: 1 1 0; min-height: 225px; padding: 0; contain: size;
  height: auto !important; }
#plot > div:last-child, #plot .js-plotly-plot, #plot .plot-container {
  height: 100% !important; }
#plot .modebar-container { display: none; }
#status:not(:has(.said)) { display: none; }
#plot .progress-text, #plot .meta-text { display: none !important; }
#screen:has(.busy) { position: relative; }
#screen:has(.busy)::after { content: "Updating"; position: absolute;
  top: 55%; left: 50%; transform: translate(-50%, -50%); padding: 6px 16px;
  background: var(--ink); color: #fff; border-radius: 6px; font-size: 14px;
  font-weight: 500; }
#support { margin-top: 12px; }
#support p { font-size: 12px; color: var(--muted); }
#support a, #support strong { color: inherit; }
#support a { text-decoration: underline; }
#more { max-width: 900px; padding-top: 16px; }
#gone { position: sticky; top: 0; z-index: 1000; background: var(--ink);
  color: #fff; padding: 8px 24px; font: 500 14px system-ui, sans-serif; }
#gone button { margin-left: 8px; text-decoration: underline; color: #fff;
  background: none; border: 0; cursor: pointer; font: inherit; }
@media (max-width: 900px) {
  .gradio-container > .main { padding: 0 14px 20px !important; }
  #screen { height: auto; min-height: 0; }
  #bar { flex-wrap: wrap; gap: 10px; }
  #bar .form { flex: 1 1 100%; flex-direction: column; gap: 10px !important; }
  #example, #dates, #where { flex: 0 0 auto; width: 100%; }
  #where { flex: 1 1 100% !important; }
  #screen:has(.rows-4) { height: auto; }
  #bar > button { flex: 1 1 40%; margin-top: 0; }
  .kinds { flex-direction: column; gap: 10px; }
  #results th, #results td { padding-left: 10px; }
  #results tr > :first-child { width: 88px; white-space: normal; }
  #results tr > :nth-child(n+4) { width: 62px; white-space: normal; }
  #results thead th { font-size: 11px; }
  #screen > #plot { flex: 0 0 auto; contain: none; }
  #own, #options { flex-direction: column; }
}
"""
)

GPU_BUSY = {
    "ZeroGPUQuotaExceeded": "No GPU time left. Hugging Face gives each visitor a few minutes a day. Sign in to Hugging Face for more, or try again tomorrow.",
    "ZeroGPUQueueTimeout": "The GPUs are busy. Please try again in a few minutes.",
    "ZeroGPUTaskException": "The GPU was not available. Please press Run again.",
}
"""What to say when ZeroGPU gives no GPU, by its error's type."""


class Visit:
    """What is held in memory for one visit to the page."""

    def __init__(self) -> None:
        self.results: Cache = {}
        self.latest: tuple[Any, ...] | None = None
        self.when = 0.0

    def outdated(self, settings: tuple[Any, ...]) -> bool:
        """Return whether the page has moved on from these settings."""
        return self.latest is not None and self.latest != settings


def note(*given: Any) -> None:
    """Hold the settings now on the page, so a run for others can stop."""
    *settings, when, visit = given
    if float(when or 0) >= visit.when:
        visit.when = float(when or 0)
        visit.latest = tuple(settings)


Cache = dict[tuple[Any, ...], "pd.DataFrame | None"]
"""Results by data, nowcast date, model and settings."""

_SHARED: Cache = {}
"""The built-in examples' results, for every visitor."""


class Picker(gr.Dropdown):
    """A drop-down whose choices never reach the log.

    Gradio's own names them, here the visitor's locations, when a value is
    not among them. Values are checked by `refresh` instead.
    """

    is_template = True

    def preprocess(self, payload: Any) -> Any:
        """Return the value as sent."""
        return payload

    def _warn_if_invalid_choice(self, value: Any) -> None:
        del value


@cache
def example(name: str, counts: str = NEW) -> str:
    """Return an example's CSV text, its counts as `NEW` or `TOTAL`."""
    path = Path(__file__).parent / "examples" / f"{name}.csv"
    if counts == NEW:
        return path.read_text()
    rows = pd.read_csv(path)
    key = [c for c in ("location", "reference_date") if c in rows]
    rows = rows.sort_values([*key, "report_date"])
    rows["count"] = rows.groupby(key)["count"].cumsum()
    return rows.to_csv(index=False)


def source(data: str | None, counts: str) -> str:
    """Return the CSV text of the data, given as text or an example's name."""
    data = data or ""
    return example(data, counts) if data in OPENING else data


def _mark(data: str) -> str:
    """Return the data's fingerprint, to tell one set from another."""
    return hashlib.sha256(data.encode()).hexdigest()


def _day(date: str) -> str:
    return triangle.said(pd.Timestamp(date), short=True)


def spread(choice: str, chosen: Sequence[str], dates: list[str]) -> list[str]:
    """Return the evenly spaced dates of a `SPREADS` choice.

    They end on the latest of the dates `chosen`, or the latest there is.
    Fewer are returned where the data do not go back far enough.
    """
    n, weeks = SPREADS[choice.removeprefix(SPREAD)]
    end = max([d for d in chosen if d in dates] or dates[-1:])
    wanted = [
        str((pd.Timestamp(end) - pd.Timedelta(weeks=weeks * k)).date())
        for k in range(n)
    ]
    return sorted(d for d in wanted if d in dates)


def settle(
    data: str | None,
    counts: str,
    dates: list[str] | None,
    places: list[str] | None,
    delay: str | None,
    held: str | None,
) -> tuple[Any, ...]:
    """Return the settings to show for the data, and what was read.

    `held` is the fingerprint of the data the settings are for. Settings
    chosen for other data are dropped, never carried over.
    """
    now = _mark(data or "")
    try:
        text = source(data, counts)
        has = triangle.look(text)
        read = _read(text, counts, has)
    except triangle.InputError as err:
        none = gr.update(choices=[], value=[])
        return none, none, "", now, f"**Please check the data.** {_md(err)}"
    offered = [str(d) for d in has.dates]
    several = has.places != [triangle.ONE_PLACE]
    if held != now:
        dates = OPENING.get(data or "", offered[-1:])
        places = SHOWN.get(data or "", has.places[:OPEN_PLACES])
        delay = ""
    elif quick := [d for d in dates or [] if d.startswith(SPREAD)]:
        dates = spread(quick[-1], dates or [], offered)
    else:
        # The visitor's own choice stands, whatever they do meanwhile.
        return gr.skip(), gr.skip(), gr.skip(), gr.skip(), read
    return (
        gr.update(
            choices=[(name, SPREAD + name) for name in SPREADS]
            + [(_day(d), d) for d in reversed(offered)],
            value=dates,
        ),
        gr.update(
            choices=has.places,
            value=places,
            interactive=several,
            label=_counted(places or [], has),
        )
        if held != now
        else gr.skip(),
        delay,
        now,
        read,
    )


def _counted(places: Sequence[str], has: triangle.Loaded) -> str:
    """Return the locations' label, which says there are more to add."""
    if has.places == [triangle.ONE_PLACE]:
        return "One location"
    return f"{len(places)} of {len(has.places)} locations shown"


def counted(
    data: str | None, counts: str, places: list[str] | None
) -> dict[str, Any]:
    """Return the locations' label for those now chosen."""
    try:
        has = triangle.look(source(data, counts))
    except triangle.InputError:
        return gr.skip()
    return gr.update(label=_counted(places or [], has))


def everywhere(data: str | None, counts: str) -> dict[str, Any]:
    """Return every location of the data chosen, to the most allowed."""
    try:
        has = triangle.look(source(data, counts))
    except triangle.InputError:
        return gr.skip()
    return gr.update(value=has.places[: triangle.MAX_PLACES])


def _md(text: object) -> str:
    return escape(str(text))


def _read(text: str, counts: str, has: triangle.Loaded) -> str:
    """Say what was read from the data."""
    n = len(has.places)
    where = ""
    if has.places != [triangle.ONE_PLACE]:
        names = ", ".join(escape(p[:40]) for p in has.places[:10])
        more = f" and {n - 10} more" if n > 10 else ""
        where = f"{n} location{'s' if n > 1 else ''} ({names}{more}), "
    said = triangle.said
    line = (
        f"**Data read:** {where}{'weekly' if has.step == 'week' else 'daily'}, "
        f"reference dates {said(has.first)} to {said(has.last)}, reports to "
        f"{said(has.cutoff)}. Counts read as "
        + (
            "running totals by each report date."
            if counts == TOTAL
            else "new reports on each report date."
        )
    )
    tri = triangle.read(text, counts == TOTAL)
    notes = [n for n in tri.notes if "look like" in n]
    return "\n\n".join([line, *(f"**Note.** {n}" for n in notes)])


def _whole(value: float | str | None) -> int | None:
    """Return a whole number, None if it is blank or not one."""
    try:
        number = float(value or "")
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def _checked(
    dates: list[str] | None,
    places: list[str] | None,
    weeks: float | None,
    size: str,
    delay: str | None,
) -> int:
    """Return the weeks to forecast, or raise `SettingError`."""
    wrong = triangle.SettingError
    if not dates:
        raise wrong("Choose at least one nowcast date.")
    if len(dates) > MAX_DATES:
        raise wrong(
            f"Choose at most {MAX_DATES} nowcast dates: {len(dates)} are "
            "chosen."
        )
    if not places:
        raise wrong("Choose at least one location.")
    if len(places) > triangle.MAX_PLACES:
        raise wrong(
            f"Choose at most {triangle.MAX_PLACES} locations: "
            f"{len(places)} are chosen."
        )
    ahead = _whole(weeks)
    if ahead is None or not 1 <= ahead <= model.MAX_WEEKS:
        raise wrong(
            f"The forecast can be from 1 to {model.MAX_WEEKS} weeks, in "
            "whole weeks, as the model was trained to go no further."
        )
    if (delay or "").strip() and _whole(delay) is None:
        raise wrong(
            "The longest delay must be a whole number of days or weeks."
        )
    if size not in SIZES:
        raise wrong(f"Choose a model size: {', '.join(SIZES)}.")
    return ahead


def _line(kind: str, text: str) -> str:
    """Return a line of `#status`; `stale` ones dim the plot."""
    role = "alert" if kind == "bad stale" else "status"
    return f'<div class="said {kind}" role="{role}">{escape(text)}</div>'


def _problem(text: str) -> tuple[Any, ...]:
    """Say why there is no new result, leaving the last one, dimmed."""
    last = " The plot below is from before this change."
    return _line("bad stale", text + last), *[gr.skip()] * 8


def refresh(
    data: str | None,
    counts: str,
    dates: list[str] | None,
    places: list[str] | None,
    delay: str | None,
    held: str | None,
    weeks: float | None,
    size: str,
    draw_simple: bool,
    which: list[str] | None,
    narrow: str,
    visit: Visit,
) -> Iterator[tuple[Any, ...]]:
    """Run each nowcast date and yield what the page shows.

    The status, plot, key, results, details, two tables and two CSVs. The
    simple model is slower than ours, so its score comes in a second yield,
    and the run stops there if the page has moved on. After a problem the
    last plot stays, dimmed.
    """
    if held != _mark(data or "") or any(
        str(d).startswith(SPREAD) for d in dates or []
    ):
        # The settings are not those of the data yet: `settle` is on its way.
        yield (gr.skip(),) * 9
        return
    try:
        yield from _refresh(
            data or "",
            counts,
            sorted(set(dates or [])),
            places or [],
            delay,
            weeks,
            size,
            draw_simple,
            which or [],
            narrow == "yes",
            visit,
            (
                *(data, counts, dates, places, delay, held),
                *(weeks, size, draw_simple, which, narrow),
            ),
        )
    except triangle.InputError as err:
        yield _problem(str(err))
    except Exception as err:
        # The error's text can hold the data, so only its type is logged.
        kind = (
            str(err) if isinstance(err, model.RunError) else type(err).__name__
        )
        log.error("a run failed: %s", kind)
        yield _problem(
            GPU_BUSY.get(
                kind,
                "Something went wrong and there is no new result. Please "
                "open an issue on GitHub, without attaching your data.",
            )
        )


def _triangles(
    data: str, counts: str, dates: list[str], places: list[str]
) -> tuple[list[triangle.Triangle], list[triangle.Triangle]]:
    """Return the triangle of each date, as read and with `places` alone."""
    rows = triangle.parse(source(data, counts))
    read = [
        triangle.read(rows, counts == TOTAL, date, places) for date in dates
    ]
    return read, [triangle.pick(tri, places) for tri in read]


def _refresh(
    data: str,
    counts: str,
    dates: list[str],
    places: list[str],
    delay: str | None,
    weeks: float | None,
    size: str,
    draw_simple: bool,
    which: list[str],
    narrow: bool,
    visit: Visit,
    settings: tuple[Any, ...],
) -> Iterator[tuple[Any, ...]]:
    triangle.look(source(data, counts))
    n_weeks = _checked(dates, places, weeks, size, delay)
    chosen = [k for k, name in score.NAMES.items() if name in which]
    if not chosen:
        raise triangle.SettingError("Choose at least one model.")
    read, shown = _triangles(data, counts, dates, places)
    ahead = n_weeks * (1 if read[0].step == "week" else 7)
    lag = _whole(delay)
    kept = visit.results
    # An example's results are the same for everyone.
    held = _SHARED if data in OPENING else kept
    mark = _mark(data)

    def keyed(what: str, tri: triangle.Triangle, *by: Any) -> tuple[Any, ...]:
        date = str(tri.cutoff.date())
        return (mark, counts, date, tuple(tri.places), ahead, what, *by)

    def of(what: str, *by: Any) -> list[pd.DataFrame | None]:
        out = []
        for tri in read:
            table = held[keyed(what, tri, *by)]
            if table is not None:
                table = table[table["location"].isin(places)]
            out.append(table)
        return out

    by = (size, lag)
    wanted = {
        what: [t for t in read if keyed(what, t, *by) not in held]
        for what in chosen
    }
    wanted = {what: todo for what, todo in wanted.items() if todo}
    if wanted:
        for what, tables in model.run(wanted, ahead, SIZES[size], lag).items():
            for tri, table in zip(wanted[what], tables, strict=True):
                held[keyed(what, tri, *by)] = table
    *rest, main = chosen
    others = {what: of(what, *by) for what in rest}
    ours = of(main, *by)
    if all(table is None for table in ours):
        raise triangle.SettingError(
            "There are not enough complete data by these nowcast dates for "
            "this model. Choose later dates or another model."
        )
    checkable = bool(score.scored(shown, ours))
    todo = [t for t in read if keyed("simple", t) not in held]
    if (checkable or draw_simple) and todo:
        yield _show(
            data, shown, ours, others, size, narrow, checkable, False, main
        )
        for tri in todo:
            if visit.outdated(settings):
                return
            held[keyed("simple", tri)] = baseline.forecast(tri, ahead)
    if checkable or draw_simple:
        others["simple"] = of("simple")
    while len(kept) > KEEP:
        kept.pop(next(iter(kept)))
    yield _show(
        data, shown, ours, others, size, narrow, False, draw_simple, main
    )


def _key(
    tris: Sequence[triangle.Triangle],
    drawn: list[str],
    data: str,
    main: str = "ours",
) -> str:
    """Return the plot's key, with a note where the data need one."""
    rows, _ = chart.grid(len(tris[0].places))
    note = f"<em>{SWINGS}</em>" if data.startswith("german-") else ""
    key = chart.key(len(tris) == 1, drawn, main)
    return f'<div class="key rows-{rows}">{key}{note}</div>'


def _show(
    data: str,
    tris: list[triangle.Triangle],
    ours: list[pd.DataFrame | None],
    others: dict[str, list[pd.DataFrame | None]],
    size: str,
    narrow: bool,
    waiting: bool,
    draw_simple: bool,
    main: str,
) -> tuple[Any, ...]:
    """Return what `refresh` yields for these results.

    `ours` is the main model's, `main` in `score.NAMES`.
    """
    drawn = {k: v for k, v in others.items() if k != "simple" or draw_simple}
    pairs = [score.pair(t, o) for t, o in zip(tris, ours, strict=True)]
    paired = {
        k: [score.pair(t, o) for t, o in zip(tris, v, strict=True)]
        for k, v in others.items()
    }
    known = any(p is not None and len(p) for p in pairs)
    notes = list(dict.fromkeys(n for tri in tris for n in tri.notes))
    status = "".join(_line("note", n) for n in notes[:2])
    if known:
        results = panel.draw(pairs, **paired, waiting=waiting, main=main)
        detail = score.details(tris, pairs, **paired, main=main)
        scores = score.table(pairs, **paired)
    else:
        results = f"<p>{escape(score.unknown(tris))}</p>"
        detail, scores = "", None
    names = {
        "ours": f"Fine-tuned {size}",
        "simple": "Random walk nowcast",
        "base": f"Chronos-3 {size}, with reporting delays",
        "complete": f"Chronos-3 {size}, complete data only",
    }
    long = [
        t.assign(nowcast_date=tri.cutoff, model=name)
        for name, tables in (
            (names[main], ours),
            *((names[k], v) for k, v in others.items()),
        )
        for tri, t in zip(tris, tables, strict=True)
        if t is not None
    ]
    return (
        status,
        chart.draw(tris, ours, drawn, narrow, main),
        _key(tris, list(drawn), data, main),
        results,
        detail,
        scores,
        summary(ours, tris),
        pd.concat(long)[["model", "nowcast_date", *model.COLUMNS]].to_csv(
            index=False, date_format="%Y-%m-%d"
        ),
        "" if scores is None else scores.to_csv(index=False),
    )


def summary(
    tables: Sequence[pd.DataFrame | None], tris: Sequence[triangle.Triangle]
) -> pd.DataFrame:
    """Return each date's median and intervals, with any final count."""
    parts = []
    for tri, table in zip(tris, tables, strict=True):
        if table is None:
            continue
        index = ["location", "reference_date", "type"]
        wide = table.pivot(
            index=index, columns="quantile_level", values="value"
        )
        text = wide.apply(lambda c: c.map("{:,.0f}".format))
        out = pd.DataFrame(
            {
                "Median": text[0.5],
                "50% interval": text[0.25] + " to " + text[0.75],
                "90% interval": text[0.05] + " to " + text[0.95],
            }
        ).reset_index()
        if tri.final is not None:
            at = pd.MultiIndex.from_frame(out[["location", "reference_date"]])
            out["Final count"] = [
                "" if pd.isna(c) else f"{c:,.0f}"
                for c in tri.final.unstack().reindex(at)
            ]
        out.insert(0, "Nowcast date", _day(str(tri.cutoff.date())))
        parts.append(out)
    out = pd.concat(parts, ignore_index=True).fillna("")
    said = triangle.said
    out["reference_date"] = [said(d, short=True) for d in out["reference_date"]]
    out["type"] = out["type"].str.capitalize()
    return out.rename(
        columns={
            "location": "Location",
            "reference_date": "Reference date",
            "type": "Type",
        }
    )


def forget(holder: Any, now: datetime) -> None:
    """Drop all that is held of visits unused for `KEEP_SECONDS`.

    Gradio holds a copy of each visit's page, pasted data and locations
    included, and does not drop it by itself.
    """
    for session, used in list(holder.time_last_used.items()):
        if (now - used).total_seconds() > KEEP_SECONDS:
            holder.session_data.pop(session, None)
            holder.time_last_used.pop(session, None)


def sweep(page: gr.Blocks) -> None:
    """Forget unused visits, every minute."""
    while True:
        time.sleep(60)
        forget(page.state_holder, datetime.now())


EARLIER = (
    "This result was computed earlier with the same model. Change a setting "
    "and press Run to make your own."
)


def opening() -> dict[str, list[pd.DataFrame]]:
    """Return the first example's results made before, by model and date."""
    kept = pd.read_csv(OPENED, comment="#", parse_dates=["reference_date"])
    return {
        str(name): [
            table[list(model.COLUMNS)].reset_index(drop=True)
            for _, table in part.groupby("nowcast_date")
        ]
        for name, part in kept.groupby("model")
    }


def warm() -> None:
    """Run the simple model for the examples, so visitors need not wait."""
    for name, dates in OPENING.items():
        places = triangle.look(example(name)).places
        ran = (name, NEW, dates, places, "", _mark(name), 2, "Tiny")
        for _ in refresh(*ran, False, [OURS], "", Visit()):
            pass


def waiting(
    data: str | None,
    counts: str,
    dates: list[str] | None,
    places: list[str] | None,
    held: str | None,
    narrow: str,
) -> tuple[Any, ...]:
    """Mark the plot out of date, on ZeroGPU where a run needs asking for."""
    del counts, dates, places, narrow
    if held != _mark(data or ""):
        return (gr.skip(),)
    return (
        _line("wait stale", "The settings have changed. Press Run to update."),
    )


def theme() -> gr.themes.Base:
    """Return a plain theme that looks the same in light and dark mode."""
    ink, line = chart.INK, chart.LINE
    font = ["system-ui", "sans-serif"]
    look = gr.themes.Base(
        font=font, font_mono=["ui-monospace", "monospace"]
    ).set(
        body_background_fill="#ffffff",
        body_text_color=ink,
        body_text_color_subdued=chart.MUTED,
        background_fill_primary="#ffffff",
        background_fill_secondary="#ffffff",
        block_background_fill="#ffffff",
        block_border_width="0px",
        block_label_background_fill="#ffffff",
        block_label_text_color=ink,
        block_title_text_color=ink,
        block_title_text_weight="500",
        block_title_text_size="13px",
        block_info_text_color=chart.MUTED,
        border_color_primary=line,
        input_background_fill="#ffffff",
        input_placeholder_color=chart.MUTED,
        button_primary_background_fill=ink,
        button_primary_background_fill_hover="#3a3e47",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover="#f4f5f7",
        button_secondary_border_color=line,
        button_secondary_text_color=ink,
        checkbox_background_color_selected=ink,
        checkbox_border_color=chart.MUTED,
        checkbox_border_color_selected=ink,
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_selected="#ffffff",
        checkbox_label_text_color=ink,
        checkbox_label_text_color_selected=ink,
        link_text_color=chart.NOWCAST,
        slider_color=ink,
        table_text_color=ink,
        table_even_background_fill="#ffffff",
        table_odd_background_fill="#ffffff",
    )
    for name in [n for n in vars(look) if n.endswith("_dark")]:
        setattr(look, name, getattr(look, name.removesuffix("_dark"), None))
    return look


def build() -> gr.Blocks:
    """Return the page, showing the first example."""
    first = next(iter(EXAMPLES.values()))
    start = settle(first, NEW, None, None, None, None)
    dates_at, places_at, _, held_at, read_at = start
    # On ZeroGPU a run needs a visitor's GPU time, so the page opens on a
    # result made before.
    if model.ZERO:
        for name, tables in opening().items():
            by = ("Tiny", None) if name == "ours" else ()
            for date, table in zip(dates_at["value"], tables, strict=True):
                at = (_mark(first), NEW, date, (triangle.ONE_PLACE,), 14, name)
                _SHARED[(*at, *by)] = table
    *_, opened = refresh(
        first,
        NEW,
        dates_at["value"],
        places_at["value"],
        None,
        held_at,
        2,
        "Tiny",
        False,
        [OURS],
        "",
        Visit(),
    )
    if model.ZERO:
        opened = (_line("wait", EARLIER), *opened[1:])
    with gr.Blocks(title=TITLE, analytics_enabled=False) as page:
        with gr.Column(elem_id="screen"):
            gr.Markdown(ABOUT, elem_id="about")
            with gr.Row(elem_id="bar"):
                chosen = Picker(
                    list(EXAMPLES),
                    value=next(iter(EXAMPLES)),
                    label="Example",
                    elem_id="example",
                )
                dates = Picker(
                    dates_at["choices"],
                    value=dates_at["value"],
                    label="Nowcast dates",
                    multiselect=True,
                    elem_id="dates",
                )
                with gr.Column(elem_id="where"):
                    places = Picker(
                        places_at["choices"],
                        value=places_at["value"],
                        label=places_at["label"],
                        interactive=places_at["interactive"],
                        multiselect=True,
                        elem_id="locations",
                    )
                    with gr.Row(elem_id="which"):
                        every = gr.Button("Select all")
                        none = gr.Button("Clear")
                own_button = gr.Button(
                    "Use your own data", elem_id="own-button"
                )
                options_button = gr.Button("Options", elem_id="options-button")
                go = gr.Button(
                    "Run",
                    variant="primary",
                    elem_id="run",
                    visible=model.ZERO,
                )
            status = gr.HTML(opened[0], elem_id="status")
            with gr.Row(elem_id="own"):
                with gr.Column(scale=3, min_width=280):
                    gr.Markdown(OWN_DATA)
                    with gr.Row():
                        upload = gr.Button("Upload a CSV", variant="primary")
                        template = gr.Button("Download a template")
                    picked = gr.Markdown(elem_id="picked")
                    read = gr.Markdown(read_at, elem_id="read")
                with gr.Column(scale=3, min_width=280):
                    paste = gr.Textbox(
                        "",
                        label="Or paste it here",
                        placeholder="reference_date,report_date,count",
                        lines=3,
                        max_lines=3,
                        elem_id="csv-text",
                    )
                    use = gr.Button("Use pasted data")
                with gr.Column(scale=2, min_width=240):
                    counts = gr.Radio(
                        [NEW, TOTAL], value=NEW, label="What the counts are"
                    )
            with gr.Row(elem_id="options"):
                weeks = gr.Slider(
                    1,
                    model.MAX_WEEKS,
                    value=2,
                    step=1,
                    label="Weeks to forecast",
                    min_width=160,
                )
                size = gr.Radio(
                    list(SIZES),
                    value="Tiny",
                    label="Model size (larger is slower)",
                    min_width=248,
                )
                which = gr.CheckboxGroup(
                    list(MODELS),
                    value=[OURS],
                    label="Model",
                    min_width=250,
                    elem_id="which-model",
                )
                delay = gr.Textbox(
                    "",
                    label="Longest reporting delay, days or weeks",
                    placeholder="From the data",
                    min_width=220,
                    elem_id="delay",
                )
                with gr.Column(min_width=220):
                    draw_simple = gr.Checkbox(
                        False, label="Draw the random walk nowcast"
                    )
            plot = gr.Plot(opened[1], show_label=False, elem_id="plot")
            with gr.Row(elem_id="under"):
                key = gr.HTML(opened[2], elem_id="key")
                results = gr.HTML(opened[3], elem_id="results")
        with gr.Column(elem_id="more"):
            with gr.Accordion("About these results", open=False):
                detail = gr.Markdown(opened[4], elem_id="detail")
            with gr.Accordion("Tables and downloads", open=False):
                with gr.Row():
                    save = gr.Button("Download quantiles (CSV)")
                    save_scores = gr.Button("Download scores (CSV)")
                scores = gr.Dataframe(
                    opened[5], interactive=False, label="Scores"
                )
                table = gr.Dataframe(
                    opened[6], interactive=False, label="Nowcast and forecast"
                )
            with gr.Accordion("Data format and limits", open=False):
                gr.Markdown(DATA)
            with gr.Accordion("How it works", open=False):
                gr.Markdown(NOTES)
            gr.Markdown(SUPPORT, elem_id="support")
        hidden: dict[str, Any] = {"visible": "hidden"}
        data = gr.Textbox(first, **hidden)
        out = gr.Textbox(opened[7], **hidden)
        out_scores = gr.Textbox(opened[8], **hidden)
        blank_csv = gr.Textbox(TEMPLATE, **hidden)
        held = gr.Textbox(held_at, **hidden)
        narrow = gr.Textbox("", **hidden)
        when = gr.Textbox("", **hidden)
        visit = gr.State(Visit())

        def leave(request: gr.Request) -> None:
            """Forget a visit when its page is closed."""
            page.state_holder.session_data.pop(request.session_hash, None)
            page.state_holder.time_last_used.pop(request.session_hash, None)

        page.unload(leave)

        settings = [dates, places, delay, held]
        private: dict[str, Any] = {"api_visibility": "private"}
        quick: dict[str, Any] = {
            **private,
            "queue": False,
            "show_progress": "hidden",
        }
        settling = {
            "fn": settle,
            "inputs": [data, counts, *settings],
            "outputs": [*settings, read],
            **quick,
        }
        # Data, then the settings for them.
        chosen.input(
            lambda name, now: (
                EXAMPLES.get(name, now),
                gr.update(choices=list(EXAMPLES)) if name != OWN else gr.skip(),
                "",
                "",
            ),
            [chosen, data],
            [data, chosen, paste, picked],
            **quick,
        ).then(**settling)

        def mine() -> dict[str, Any]:
            # Made anew each time, as Gradio changes the one it is given.
            return gr.update(choices=[*EXAMPLES, OWN], value=OWN)

        upload.click(None, data, [data, picked], js=PICK, **private).then(
            lambda now: gr.skip() if now in OPENING else mine(),
            data,
            chosen,
            **quick,
        ).then(**settling)
        gr.on(
            [paste.blur, use.click],
            lambda text, now: (
                (text, mine(), "") if text.strip() else (now, gr.skip(), "")
            ),
            [paste, data],
            [data, chosen, picked],
            **quick,
        ).then(**settling)
        gr.on([dates.input, counts.input], **settling)

        every.click(everywhere, [data, counts], places, **quick)
        none.click(lambda: [], None, places, **quick)
        places.change(counted, [data, counts, places], places, **quick)

        inputs = [data, counts, *settings, weeks, size]
        inputs += [draw_simple, which, narrow]
        shown = [status, plot, key, results, detail]
        shown += [scores, table, out, out_scores]
        changes = [held.change, dates.change, places.change, counts.change]
        changes += [weeks.change, size.change, delay.submit, delay.blur]
        changes += [draw_simple.change, which.change, narrow.change]
        running: dict[str, Any] = {
            **private,
            "trigger_mode": "always_last",
            "show_progress": "minimal",
            "show_progress_on": plot,
        }
        if model.ZERO:
            gr.on(
                changes,
                waiting,
                [data, counts, dates, places, held, narrow],
                [status],
                **quick,
            )
            go.click(None, None, status, js=BUSY, **private)
            go.click(refresh, [*inputs, visit], shown, **running)
        else:
            gr.on(changes, None, None, status, js=BUSY, **private)
            gr.on(changes, note, [*inputs, when, visit], None, js=NOW, **quick)
            gr.on(changes, refresh, [*inputs, visit], shown, **running)
        page.load(
            None,
            None,
            narrow,
            js="() => window.innerWidth <= 900 ? 'yes' : ''",
            **private,
        )
        for button, panel in ((own_button, "own"), (options_button, "options")):
            button.click(
                None, None, None, js=TOGGLE.replace("PANEL", panel), **private
            )
        for button, text, name in (
            (save, out, "nowcast-quantiles.csv"),
            (save_scores, out_scores, "nowcast-scores.csv"),
            (template, blank_csv, "reporting-triangle-template.csv"),
        ):
            button.click(
                None, text, None, js=SAVE.replace("NAME", name), **private
            )
    page.queue(max_size=20, default_concurrency_limit=1)
    return page


def main(inbrowser: bool = False) -> None:
    """Serve the page, and open it in a browser if asked."""
    if model.ZERO:
        model.preload()
    page = build()
    threading.Thread(target=sweep, args=(page,), daemon=True).start()
    if not model.ZERO:
        threading.Thread(target=warm, daemon=True).start()
    page.launch(
        css=CSS,
        head=HEAD,
        theme=theme(),
        ssr_mode=False,
        footer_links=["gradio"],
        inbrowser=inbrowser,
    )


def local() -> None:
    """Serve the page on this computer and open it."""
    main(inbrowser=True)


if __name__ == "__main__":
    main()
