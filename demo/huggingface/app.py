"""The Space: nowcast and forecast a reporting triangle in the browser.

The browser reads the chosen file and sends its text with the request, and
builds the CSV to download from the reply, so neither is written to the
Space's disk. A failure logs its type alone.
"""

from __future__ import annotations

import hashlib
import logging
from functools import cache
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

import chart
import model
import score
import triangle

log = logging.getLogger(__name__)

NEW = "New reports on each report date"
TOTAL = "Total reported by each report date"
SIZES = {"Tiny": "tiny", "Mini": "mini"}
EXAMPLES = {
    "Simulated outbreak, daily": "simulated-daily",
    "Simulated outbreak, weekly": "simulated-weekly",
    "German COVID-19 hospitalisations by age": "german-hospitalisations",
}
DATES = {
    "simulated-daily": "2026-05-10",
    "simulated-weekly": "2026-05-16",
    "german-hospitalisations": "2021-12-01",
}
"""The nowcast date each example opens at, in the past of its last report."""

REPO = "https://github.com/seabbs/bdbv-hub-modelling"

ABOUT = """
# Nowcast a reporting triangle

Recent counts of cases look low because reports are still coming in.
A **nowcast** estimates what those counts will be once the reports are in.
A **forecast** goes on past the last report.
This demo makes both with [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny), a time series model that we fine-tuned on simulated outbreaks.

**This is a research demo.**
"""

OWN = """
### Use your own data

Upload or paste a CSV with these columns, dates as YYYY-MM-DD:
`reference_date` (such as symptom onset), `report_date` and `count`. Add `location` for several places.

**Do not give data that could identify anyone.** Your data are used in memory for each run and are not saved or logged.
"""

DATA = f"""
Give one row for each reference date and report date, with a whole number as its count.
A count is either the new reports on that report date or the total reported by it, so choose which.
A total can be left out when it has not changed, and either can go down when reports are corrected.

If every reference date is on the same weekday, the data are read as weekly.
Add a row with a count of 0 if nothing was reported on the last day.
Limits: {triangle.MAX_PLACES} locations at once, {triangle.MAX_STEPS} days or weeks up to the nowcast date and {triangle.MAX_ROWS:,} rows.

The browser sends your data to this Space, which holds them in memory while it reads them.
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
Filled points are dates whose reports are in, going by the reporting delays in the data.
Hollow points are still filling in, and the blue nowcast covers them.
The orange forecast starts after the nowcast date.
The model sees only what had been reported by the nowcast date.
Green diamonds are the final counts, which it never sees.
The darker band is the 50% interval and the lighter one the 90% interval.
Nothing holds the nowcast at or above the count so far, so it can fall below it.

**How well it does.**
We checked nowcasts at one date in each of about 220 simulated validation outbreaks.
Mini's 90% intervals held 88% of daily and 89% of weekly counts, and Tiny's 87% and 85%.
For weekly data Mini's medians are often too low.
They were below the settled count for 58% of weeks, against 46% with Tiny (49% of days with both).
They were below the count already reported for 36% of weeks with Mini and 27% with Tiny (25% of days with both).
We turn off Chronos-3's symmetric averaging, which made the medians lower.

**What is estimated.**
Each date's final count: the one reported by the delay at which 98% of cases are in, so very late reports are left out.
Set the longest delay under Options to choose how far back the nowcast goes, as older dates are taken as settled.
The results of several locations need not add up to a total.

**Models.**
[Tiny](https://huggingface.co/{model.CHECKPOINTS["tiny"].repo}) and [Mini](https://huggingface.co/{model.CHECKPOINTS["mini"].repo}) are LoRA adapters of Amazon's Chronos-3, all under Apache-2.0.
The code is [on GitHub]({REPO}) under the MIT licence.

**Examples.**
The two outbreaks are simulated, were not used in training and were not chosen for how well they are forecast.
The German data are COVID-19 hospitalisations as reported by 9 February 2022, from the Robert Koch Institute (CC BY 4.0) through the [German nowcasting hub](https://github.com/KITmetricslab/hospitalization-nowcast-hub), cut to three age groups.
"""

PICK = """
(same, example) => new Promise((resolve) => {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".csv,text/csv,text/plain";
  input.id = "csv-file";
  input.style.display = "none";
  const done = (text, note, from) => {
    input.remove();
    resolve([text, note, from]);
  };
  input.addEventListener("cancel", () => done(same, "", example));
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return done(same, "", example);
    if (file.size > LIMIT) {
      return done(same, "That file is too large: at most SIZE MB.",
        example);
    }
    done(await file.text(), "", null);
  });
  document.body.appendChild(input);
  input.click();
})
""".replace("LIMIT", str(triangle.MAX_CHARACTERS)).replace(
    "SIZE", f"{triangle.MAX_CHARACTERS / 1e6:g}"
)
"""Read a file in the browser into the text box."""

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

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
.lead { padding: 14px 16px 6px; }
#csv-text textarea { font-family: ui-monospace, monospace; font-size: 12px; }
"""

GPU_BUSY = {
    "ZeroGPUQuotaExceeded": "**No GPU time left.** Hugging Face gives each visitor a few minutes a day. Sign in to Hugging Face for more, or try again tomorrow.",
    "ZeroGPUQueueTimeout": "**The GPUs are busy.** Please try again in a few minutes.",
}
"""What to say when ZeroGPU gives no GPU, by its error's type."""

Result = tuple[str, go.Figure | None, str, pd.DataFrame | None, str]
"""The message, plot, check against the final counts, table and CSV."""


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


def reformat(text: str, chosen: str | None, counts: str) -> str:
    """Return an unedited example with its counts as asked, else `text`."""
    if chosen is None:
        return text
    name = EXAMPLES[chosen]
    unedited = text in (example(name, NEW), example(name, TOTAL))
    return example(name, counts) if unedited else text


def summary(table: pd.DataFrame, tri: triangle.Triangle) -> pd.DataFrame:
    """Return the table shown: each date's median and intervals.

    With any final counts known, those too, blank where they are not.
    """
    wide = table.pivot(
        index=["location", "reference_date", "type"],
        columns="quantile_level",
        values="value",
    ).round()

    def interval(low: float, high: float) -> pd.Series:
        return (
            wide[low].map("{:,.0f}".format)
            + " to "
            + wide[high].map("{:,.0f}".format)
        )

    out = pd.DataFrame(
        {
            "Median": wide[0.5].map("{:,.0f}".format),
            "50% interval": interval(0.25, 0.75),
            "90% interval": interval(0.05, 0.95),
        }
    ).reset_index()
    if tri.final is not None:
        counts = tri.final.unstack().swaplevel()
        at = pd.MultiIndex.from_frame(out[["reference_date", "location"]])
        out["Final count"] = [
            "" if pd.isna(c) else f"{c:,.0f}" for c in counts.reindex(at)
        ]
    out["reference_date"] = out["reference_date"].dt.strftime("%Y-%m-%d")
    return out.rename(
        columns={
            "location": "Location",
            "reference_date": "Reference date",
            "type": "Type",
        }
    )


def _said(tri: triangle.Triangle, table: pd.DataFrame) -> str:
    """Say what was run, and anything to know about the data."""
    past = table.loc[table["type"] == "nowcast", "reference_date"]
    said = triangle.said
    lines = [
        f"Nowcast from {said(past.min())} to {said(past.max())}, from what "
        f"had been reported by {said(tri.cutoff)}. "
        f"Forecast to {said(table['reference_date'].max())}."
    ]
    if tri.step == "week":
        lines[0] += " The data were read as weekly."
    return "\n\n".join(
        [*lines, *(f"**Note.** {n}" for n in map(escape, tri.notes))]
    )


def _whole(value: float | None) -> int | None:
    """Return a number as an integer, None if it is not a whole one."""
    return int(value) if value is not None and value == int(value) else None


def _data(text: str) -> str:
    """Return the text's fingerprint, to tell one set of data from another."""
    return hashlib.sha256(text.encode()).hexdigest()


@cache
def _opening() -> dict[str, str]:
    """Return the date each example's text opens at, in both formats."""
    return {
        _data(example(name, counts)): date
        for name, date in DATES.items()
        for counts in (NEW, TOTAL)
    }


def _problem(err: triangle.InputError) -> str:
    which = "settings" if isinstance(err, triangle.SettingError) else "data"
    return f"**Please check the {which}.** {escape(str(err))}"


def loaded(text: str, counts: str) -> str:
    """Say what was read from the data, before a run."""
    try:
        has = triangle.look(text)
        tri = triangle.read(text, counts == TOTAL)
    except triangle.InputError as err:
        return _problem(err)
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
    notes = [n for n in tri.notes if "look like" in n]
    return "\n\n".join([line, *(f"**Note.** {n}" for n in notes)])


def sync(
    text: str | None,
    counts: str,
    date: str | None,
    places: list[str] | None,
    delay: float | None,
    held: str | None,
) -> tuple[Any, ...]:
    """Return the settings to show for the data, and what was read.

    `held` is the fingerprint of the data the settings are for. Settings
    chosen for other data are dropped, never carried over.
    """
    text = text or ""
    now = _data(text)
    kept = held == now
    try:
        has = triangle.look(text)
    except triangle.InputError as err:
        none = gr.update(choices=[], value=None)
        return none, none, None, now, _problem(err)
    if not kept:
        last = has.dates[-1] if has.dates else None
        date = _opening().get(now, last)
        places, delay = has.places[: triangle.MAX_PLACES], None
    several = has.places != [triangle.ONE_PLACE]
    many = len(has.places) > triangle.MAX_PLACES
    info = "These data have one location."
    if many:
        info = (
            f"These data have {len(has.places)} locations. The model reads "
            f"at most {triangle.MAX_PLACES}, and only those chosen are read."
        )
    elif several:
        info = (
            "The model always reads all of them together, so choosing fewer "
            "does not change the numbers of those left."
        )
    return (
        gr.update(choices=has.dates, value=date),
        gr.update(
            choices=has.places, value=places, info=info, interactive=several
        ),
        delay,
        now,
        loaded(text, counts),
    )


def run(
    text: str,
    counts: str,
    weeks: float | None,
    size: str,
    date: str | None = None,
    places: list[str] | None = None,
    delay: float | None = None,
) -> Result:
    """Return the message, plot, check, table and CSV of one run."""
    try:
        tri = triangle.read(text or "", counts == TOTAL, date, places)
        shown = tri if places is None else triangle.pick(tri, places)
        ahead = _whole(weeks)
        if ahead is None or not 1 <= ahead <= model.MAX_WEEKS:
            raise triangle.SettingError(
                f"The forecast can be from 1 to {model.MAX_WEEKS} weeks, in "
                "whole weeks, as the model was trained to go no further."
            )
        if delay is not None and _whole(delay) is None:
            raise triangle.SettingError(
                "The longest delay must be a whole number of days or weeks."
            )
        ahead *= 1 if tri.step == "week" else 7
        table = model.forecast(tri, ahead, SIZES[size], _whole(delay))
        table = table[table["location"].isin(shown.places)]
        return (
            _said(shown, table),
            chart.draw(shown, table),
            score.verdict(shown, table),
            summary(table, shown),
            table.to_csv(index=False, date_format="%Y-%m-%d"),
        )
    except triangle.InputError as err:
        return _problem(err), None, "", None, ""
    except Exception as err:
        # The error's text can hold the data, so only its type is logged.
        kind = (
            str(err) if isinstance(err, model.RunError) else type(err).__name__
        )
        log.error("a run failed: %s", kind)
        if kind in GPU_BUSY:
            return GPU_BUSY[kind], None, "", None, ""
        return (
            "**Something went wrong** and there is no result. Please "
            f"[open an issue]({REPO}/issues) without attaching your data.",
            None,
            "",
            None,
            "",
        )


def submit(
    text: str | None,
    counts: str,
    weeks: float | None,
    size: str,
    date: str | None,
    places: list[str] | None,
    delay: float | None,
    held: str | None,
) -> tuple[Any, ...]:
    """Return `run`'s results, then the settings shown, as `sync` gives."""
    settings = sync(text, counts, date, places, delay, held)
    if held != settings[3]:
        date, places = (s.get("value") for s in settings[:2])
        delay = settings[2]
    return *run(text or "", counts, weeks, size, date, places, delay), *settings


def switch(
    text: str,
    chosen: str | None,
    counts: str,
    date: str | None,
    places: list[str] | None,
    delay: float | None,
    held: str | None,
) -> tuple[Any, ...]:
    """Return the data as the counts are now said to be, and `sync`'s."""
    new = reformat(text, chosen, counts)
    # The same data in the other format, so its settings still hold.
    held = _data(new) if held == _data(text) else held
    return new, *sync(new, counts, date, places, delay, held)


def build() -> gr.Blocks:
    """Return the page, showing the first example's run."""
    first = example(next(iter(EXAMPLES.values())))
    start = sync(first, NEW, None, None, None, None)
    # On ZeroGPU a run needs a visitor's GPU time, so none is made here.
    message, figure, check, table, quantiles = (
        ("Press Run to nowcast the example.", None, "", None, "")
        if model.ZERO
        else run(first, NEW, 2, "Tiny", start[0]["value"])
    )
    with gr.Blocks(
        title="Nowcast a reporting triangle", analytics_enabled=False
    ) as page:
        gr.Markdown(ABOUT)
        with gr.Row():
            with gr.Column(min_width=320), gr.Group():
                gr.Markdown("### Try an example", elem_classes="lead")
                chosen = gr.Dropdown(
                    list(EXAMPLES),
                    value=next(iter(EXAMPLES)),
                    label="Example",
                )
                # Any value is let through, to be checked by `run`: Gradio
                # logs the choices, here the visitor's, on a wrong one.
                free: dict[str, Any] = {"allow_custom_value": True}
                date = gr.Dropdown(
                    start[0]["choices"],
                    value=start[0]["value"],
                    label="Nowcast date",
                    info="Report dates with enough data before them. Type to "
                    "search.",
                    elem_id="nowcast-date",
                    **free,
                )
                places = gr.Dropdown(
                    start[1]["choices"],
                    value=start[1]["value"],
                    label="Locations",
                    info=start[1]["info"],
                    interactive=start[1]["interactive"],
                    multiselect=True,
                    elem_id="locations",
                    **free,
                )
            with gr.Column(min_width=320), gr.Group():
                gr.Markdown(OWN, elem_classes="lead")
                with gr.Row():
                    upload = gr.Button("Upload a CSV file", variant="primary")
                    template = gr.Button("Download a template")
                picked = gr.Markdown(container=False)
                data = gr.Textbox(
                    first,
                    label="Or paste it here, over the data in use",
                    lines=4,
                    max_lines=4,
                    elem_id="csv-text",
                )
                with gr.Accordion("Data format and limits", open=False):
                    gr.Markdown(DATA)
        read = gr.Markdown(start[4], elem_id="read")
        with gr.Row():
            with gr.Column(scale=2, min_width=320):
                counts = gr.Radio(
                    [NEW, TOTAL], value=NEW, label="What the counts are"
                )
                weeks = gr.Slider(
                    1,
                    model.MAX_WEEKS,
                    value=2,
                    step=1,
                    label="Weeks to forecast",
                )
                with gr.Accordion("Options", open=False):
                    size = gr.Radio(
                        list(SIZES),
                        value="Tiny",
                        label="Model",
                        info="Mini is larger and slower.",
                    )
                    delay = gr.Number(
                        None,
                        precision=None,
                        label="Longest reporting delay",
                        info="In days, or weeks for weekly data. Older dates "
                        "are taken as settled. Leave it blank to work it out "
                        "from the data.",
                    )
                go_button = gr.Button("Run", variant="primary")
            with gr.Column(scale=5, min_width=480):
                said = gr.Markdown(message)
                plot = gr.Plot(figure, show_label=False)
                checked = gr.Markdown(check, elem_id="checked")
                save = gr.Button("Download quantiles (CSV)")
                with gr.Accordion("Table", open=False):
                    shown = gr.Dataframe(
                        table, interactive=False, show_label=False
                    )
                gr.Markdown(NOTES)
        out = gr.Textbox(quantiles, visible="hidden")
        blank = gr.Textbox(TEMPLATE, visible="hidden")
        held = gr.Textbox(start[3], visible="hidden")
        settings = [date, places, delay, held]
        synced = [*settings, read]
        inputs = [data, counts, weeks, size, *settings]
        outputs = [said, plot, checked, shown, out, *synced]
        private: dict[str, Any] = {"api_visibility": "private"}
        refresh = {
            "fn": sync,
            "inputs": [data, counts, *settings],
            "outputs": synced,
            **private,
        }
        upload.click(
            None, [data, chosen], [data, picked, chosen], js=PICK, **private
        ).then(**refresh)
        data.blur(**refresh)
        chosen.input(
            lambda name, counts: (example(EXAMPLES[name], counts), ""),
            [chosen, counts],
            [data, picked],
            **private,
        ).then(submit, inputs, outputs, **private)
        counts.input(
            switch,
            [data, chosen, counts, *settings],
            [data, *synced],
            **private,
        )
        go_button.click(submit, inputs, outputs, **private)
        for button, text, name in (
            (save, out, "nowcast-quantiles.csv"),
            (template, blank, "reporting-triangle-template.csv"),
        ):
            button.click(
                None, text, None, js=SAVE.replace("NAME", name), **private
            )
    page.queue(max_size=20, default_concurrency_limit=1)
    return page


if __name__ == "__main__":
    if model.ZERO:
        model.preload()
    build().launch(css=CSS, ssr_mode=False, footer_links=["gradio"])
