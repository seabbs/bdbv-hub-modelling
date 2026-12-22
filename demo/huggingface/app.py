"""The Space: nowcast and forecast a reporting triangle in the browser.

The browser reads the chosen file and sends its text with the request, and
builds the CSV to download from the reply, so neither is written to the
Space's disk. A failure logs its type alone.
"""

from __future__ import annotations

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
REPO = "https://github.com/seabbs/bdbv-hub-modelling"

ABOUT = """
# Nowcast a reporting triangle

Recent counts of cases look low because reports are still coming in.
A **nowcast** estimates what those counts will be once the reports are in.
A **forecast** goes on past the last report.
This demo makes both with [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny), a time series model that we fine-tuned on simulated outbreaks.

**This is a research demo.**
"""

DATA = f"""
Give a CSV with one row for each reference date and report date:

- `reference_date`: when the case happened, such as symptom onset, as YYYY-MM-DD
- `report_date`: when it was reported, as YYYY-MM-DD
- `count`: a whole number
- `location`: optional, for several places

A count is either the new reports on that report date or the total reported by it, so choose which above.
A total can be left out when it has not changed, and either can go down when reports are corrected.

If every reference date is on the same weekday, the data are read as weekly.
The nowcast date is the last report date unless you choose an earlier one, so add a row with a count of 0 if nothing was reported that day.
Limits: {triangle.MAX_PLACES} locations, {triangle.MAX_STEPS} days or weeks and {triangle.MAX_ROWS:,} rows.

**Do not give data that could identify anyone.**
Your data are sent to this Space, used in memory for the one run and then dropped.
They are not saved or logged.
"""

NOTES = f"""
**Reading the plot.**
Filled points are dates whose reports are in, going by the reporting delays in the data.
Hollow points are still filling in, and the blue nowcast covers them.
The orange forecast starts after the nowcast date.
With an earlier nowcast date, the model sees only what had been reported by then.
The green diamonds show what was reported afterwards, and the most recent of those may still be filling in too.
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
Each date's count as it stands once reports have mostly settled (the delay by which 98% of dates have), so very late reports are left out.
Set the longest delay under Options to choose how far back the nowcast goes, as older dates are taken as settled.
With several locations, the model reads them together but the results need not add up to a total.

**Models.**
[Tiny](https://huggingface.co/{model.CHECKPOINTS["tiny"].repo}) and [Mini](https://huggingface.co/{model.CHECKPOINTS["mini"].repo}) are LoRA adapters of Amazon's Chronos-3, all under Apache-2.0.
The code is [on GitHub]({REPO}) under the MIT licence.

**Examples.**
The two outbreaks are simulated and were not used in training.
The German data are COVID-19 hospitalisations as reported by 1 December 2021, from the Robert Koch Institute (CC BY 4.0) through the [German nowcasting hub](https://github.com/KITmetricslab/hospitalization-nowcast-hub), cut to three age groups.
"""

PICK = """
(same, example, date, delay) => new Promise((resolve) => {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".csv,text/csv,text/plain";
  input.id = "csv-file";
  input.style.display = "none";
  const done = (text, note, from, kept) => {
    input.remove();
    resolve([text, note, from, ...kept]);
  };
  const as = [date, delay];
  input.addEventListener("cancel", () => done(same, "", example, as));
  input.addEventListener("change", async () => {
    const file = input.files[0];
    if (!file) return done(same, "", example, as);
    if (file.size > LIMIT) {
      return done(same, "That file is too large: at most SIZE MB.",
        example, as);
    }
    done(await file.text(), "File read. Press Run.", null,
      ["", null]);
  });
  document.body.appendChild(input);
  input.click();
})
""".replace("LIMIT", str(triangle.MAX_CHARACTERS)).replace(
    "SIZE", f"{triangle.MAX_CHARACTERS / 1e6:g}"
)
"""Read a file in the browser into the text box."""

TYPED = """
(...inputs) => {
  const box = document.querySelector("#nowcast-date input");
  if (box) inputs[DATE] = box.value;
  return inputs;
}
"""
"""Send the nowcast date as typed: the field keeps the last date it could
read, so another would be run without a word."""

SAVE = """
(text) => {
  if (!text) { alert("There is no result to download yet."); return; }
  const url = URL.createObjectURL(new Blob([text], {type: "text/csv"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "nowcast-quantiles.csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
"""
"""Save the quantiles from the browser."""

CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
#csv-text textarea { font-family: ui-monospace, monospace; font-size: 12px; }
"""

GPU_BUSY = {
    "ZeroGPUQuotaExceeded": "**No GPU time left.** Hugging Face gives each visitor a few minutes a day. Sign in to Hugging Face for more, or try again tomorrow.",
    "ZeroGPUQueueTimeout": "**The GPUs are busy.** Please try again in a few minutes.",
}
"""What to say when ZeroGPU gives no GPU, by its error's type."""

Result = tuple[str, go.Figure | None, pd.DataFrame | None, str]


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


def choose(chosen: str, counts: str) -> tuple[Any, ...]:
    """Return an example's text, with the settings of other data cleared."""
    text = example(EXAMPLES[chosen], counts)
    last = triangle.latest(text)
    return text, "", None, last, last


def reformat(text: str, chosen: str | None, counts: str) -> str:
    """Return an unedited example with its counts as asked, else `text`."""
    if chosen is None:
        return text
    name = EXAMPLES[chosen]
    unedited = text in (example(name, NEW), example(name, TOTAL))
    return example(name, counts) if unedited else text


def nowcast_date(text: str, date: str | None, filled: str | None) -> str | None:
    """Return the nowcast date to show for the data.

    `filled` is the date last filled in for the visitor. While they keep
    it, the date follows the data's last report date.
    """
    if date and date != filled:
        return date
    return triangle.latest(text or "")


def summary(table: pd.DataFrame, tri: triangle.Triangle) -> pd.DataFrame:
    """Return the table shown: each date's median and intervals.

    With an earlier nowcast date, also what was reported afterwards.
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
    if tri.later is not None:
        counts = tri.later.unstack().swaplevel()
        at = pd.MultiIndex.from_frame(out[["reference_date", "location"]])
        out[f"Reported by {triangle.said(tri.latest)}"] = [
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
    if tri.later is not None:
        lines[0] += (
            " The green diamonds are the counts reported by "
            f"{said(tri.latest)}."
        )
    if tri.step == "week":
        lines[0] += " The data were read as weekly."
    return "\n\n".join(
        [*lines, *(f"**Note.** {n}" for n in map(escape, tri.notes))]
    )


def _whole(value: float | None) -> int | None:
    """Return a number as an integer, None if it is not a whole one."""
    return int(value) if value is not None and value == int(value) else None


def run(
    text: str,
    counts: str,
    weeks: float | None,
    size: str,
    date: str | None = None,
    delay: float | None = None,
) -> Result:
    """Return the message, plot, table and CSV of one run."""
    try:
        tri = triangle.read(text or "", counts == TOTAL, date)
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
        return (
            _said(tri, table),
            chart.draw(tri, table),
            summary(table, tri),
            table.to_csv(index=False, date_format="%Y-%m-%d"),
        )
    except triangle.InputError as err:
        settings = isinstance(err, triangle.SettingError)
        which = "settings" if settings else "data"
        return (
            f"**Please check the {which}.** {escape(str(err))}",
            None,
            None,
            "",
        )
    except Exception as err:
        # The error's text can hold the data, so only its type is logged.
        kind = (
            str(err) if isinstance(err, model.RunError) else type(err).__name__
        )
        log.error("a run failed: %s", kind)
        if kind in GPU_BUSY:
            return GPU_BUSY[kind], None, None, ""
        return (
            "**Something went wrong** and there is no result. Please "
            f"[open an issue]({REPO}/issues) without attaching your data.",
            None,
            None,
            "",
        )


def submit(
    text: str,
    counts: str,
    weeks: float | None,
    size: str,
    date: str | None,
    delay: float | None,
    filled: str | None,
) -> tuple[Any, ...]:
    """Return `run`'s results, the nowcast date used and the date filled in."""
    date = nowcast_date(text, date, filled)
    latest = triangle.latest(text or "")
    return *run(text, counts, weeks, size, date, delay), date, latest


def refresh(text: str, date: str | None, filled: str | None) -> tuple[Any, ...]:
    """Return the nowcast date to show for edited data, and that filled in."""
    return nowcast_date(text, date, filled), triangle.latest(text or "")


def build() -> gr.Blocks:
    """Return the page, showing the first example's run."""
    first = next(iter(EXAMPLES.values()))
    # On ZeroGPU a run needs a visitor's GPU time, so none is made here.
    message, figure, table, quantiles = (
        ("Press Run to nowcast the example.", None, None, "")
        if model.ZERO
        else run(example(first), NEW, 2, "Tiny")
    )
    with gr.Blocks(
        title="Nowcast a reporting triangle", analytics_enabled=False
    ) as page:
        gr.Markdown(ABOUT)
        with gr.Row():
            with gr.Column(scale=2, min_width=320):
                chosen = gr.Dropdown(
                    list(EXAMPLES),
                    value=next(iter(EXAMPLES)),
                    label="Start from an example",
                )
                pick = gr.Button("Choose a CSV file")
                picked = gr.Markdown()
                data = gr.Textbox(
                    example(first),
                    label="Data (CSV), which you can edit or paste over",
                    lines=9,
                    max_lines=9,
                    elem_id="csv-text",
                )
                counts = gr.Radio(
                    [NEW, TOTAL], value=NEW, label="What the counts are"
                )
                date = gr.DateTime(
                    triangle.latest(example(first)),
                    include_time=False,
                    type="string",
                    label="Nowcast date",
                    elem_id="nowcast-date",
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
                with gr.Accordion("Data format, limits and privacy"):
                    gr.Markdown(DATA)
            with gr.Column(scale=5, min_width=480):
                said = gr.Markdown(message)
                plot = gr.Plot(figure, show_label=False)
                save = gr.Button("Download quantiles (CSV)")
                with gr.Accordion("Table", open=False):
                    shown = gr.Dataframe(
                        table, interactive=False, show_label=False
                    )
                gr.Markdown(NOTES)
        out = gr.Textbox(quantiles, visible="hidden")
        filled = gr.Textbox(triangle.latest(example(first)), visible="hidden")
        inputs = [data, counts, weeks, size, date, delay, filled]
        outputs = [said, plot, shown, out, date, filled]
        private: dict[str, Any] = {"api_visibility": "private"}
        pick.click(
            None,
            [data, chosen, date, delay],
            [data, picked, chosen, date, delay],
            js=PICK,
            **private,
        ).then(refresh, [data, date, filled], [date, filled], **private)
        data.blur(refresh, [data, date, filled], [date, filled], **private)
        save.click(None, out, None, js=SAVE, **private)
        chosen.input(
            choose,
            [chosen, counts],
            [data, picked, delay, date, filled],
            **private,
        ).then(submit, inputs, outputs, **private)
        counts.input(reformat, [data, chosen, counts], data, **private)
        typed = TYPED.replace("DATE", str(inputs.index(date)))
        go_button.click(submit, inputs, outputs, js=typed, **private)
    page.queue(max_size=20, default_concurrency_limit=1)
    return page


if __name__ == "__main__":
    if model.ZERO:
        model.preload()
    build().launch(css=CSS, ssr_mode=False, footer_links=["gradio"])
