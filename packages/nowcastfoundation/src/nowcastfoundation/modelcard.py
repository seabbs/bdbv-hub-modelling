# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The Hugging Face model card of a fine-tuned Chronos-3 checkpoint.

`model_card` writes the card, `README.md` in a Hub repository, from the
checkpoint's `settings.json`, the SHA-256 of its adapter files and its
evaluation (`CardEvaluation`): the validation losses (`sidecar.SIDECAR`),
the 7-day check (`finetune.evaluate.summarise_seven_day`) and its scores
against the reference models. The card opens with the Hub's metadata
(base model, licence, library, pipeline tag and tags).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple

import pandas as pd
import yaml

from .backends.chronos3 import MODELS, SIZE

__all__ = [
    "CARD_FILE",
    "DEMO",
    "DEMO_SCORES",
    "EXAMPLE",
    "LICENSE",
    "NOT_EVALUATED",
    "OPENING",
    "PITCH",
    "SCORE_COLUMNS",
    "SUPPORT",
    "VIDEO",
    "CardEvaluation",
    "DemoScore",
    "base_model",
    "citation_bibtex",
    "model_card",
]

CARD_FILE: Final = "README.md"
"""The model card's file name in a Hub repository."""

LICENSE: Final = "apache-2.0"
"""The adapter's licence on the Hub: Chronos-3's own, as the adapter
is applied to its weights."""

BASE_LICENSE: Final = "Apache-2.0"
"""Chronos-3's licence, as its model card states it."""

LIBRARY: Final = "peft"
"""The library that loads the adapter, in the Hub's metadata."""

PIPELINE_TAG: Final = "time-series-forecasting"
"""The Hub's task of the model."""

TAGS: Final = (
    "chronos-3",
    "lora",
    "nowcasting",
    "forecasting",
    "reporting-delays",
    "epidemiology",
    "infectious-disease",
    "time-series",
)
"""The Hub's tags of the model."""

REPOSITORY: Final = "https://github.com/seabbs/bdbv-hub-modelling"
"""The code that trained and evaluates the checkpoint."""

DEMO: Final = "https://huggingface.co/spaces/seabbs/chronos-3-nowcast"
"""The demo of the tiny and mini models (demo/huggingface/)."""

VIDEO: Final = f"{DEMO}/resolve/main/nowcast-demo-story.mp4"
"""The demo's video, kept in the Space's own repository."""

PITCH: Final = "Surveillance expertise, built into a forecasting model"
"""What the models are for, in one line: the cards, READMEs and site."""

OPENING: Final = (
    "The most recent counts in an outbreak are almost always too low, because "
    "reports take time to arrive. Correcting for this usually takes a "
    "specialist model and someone who knows how to set it up.",
    "We simulated thousands of outbreaks using established epidemiological "
    "models, and fine-tuned Amazon's Chronos-3 on them so it could learn how "
    "surveillance data behave. Give it counts by event date and report date, "
    "and it estimates what recent counts will become (a nowcast) and where "
    "they are heading (a forecast), with no model to configure.",
)
"""The paragraphs each model card opens with, after `PITCH`."""

SUPPORT: Final = (
    "**Support this project.** This work is limited by compute and capacity. "
    "We would like to hear from organisations with either, especially those "
    "training foundation models, who want to collaborate on work of this "
    "kind. Get in touch: "
    "[contact@samabbott.co.uk](mailto:contact@samabbott.co.uk)."
)
"""The line each card and README ends with."""


class DemoScore(NamedTuple):
    """A model's scores on one of the demo's examples.

    Each is its total weighted interval score, on the log scale, over the
    other model's for the same counts: the random walk nowcast's, and
    Chronos-3's before fine-tuning.
    """

    example: str
    nowcast: float
    forecast: float
    nowcast_before: float
    forecast_before: float


DEMO_SCORES: Final[Mapping[str, tuple[DemoScore, ...]]] = {
    "e6100d40e726": (
        DemoScore("Simulated outbreak, daily", 1.36, 0.71, 0.49, 0.27),
        DemoScore("Simulated outbreak, weekly", 1.11, 0.86, 0.40, 0.37),
        DemoScore("Simulated outbreak, six places", 0.97, 0.62, 0.39, 0.38),
        DemoScore("German hospitalisations, by age", 1.48, 0.93, 0.25, 0.28),
        DemoScore("German hospitalisations, by state", 1.47, 0.87, 0.18, 0.42),
    ),
    "7a2ba4b6d801": (
        DemoScore("Simulated outbreak, daily", 1.27, 0.91, 0.40, 0.31),
        DemoScore("Simulated outbreak, weekly", 1.22, 1.04, 0.53, 0.57),
        DemoScore("Simulated outbreak, six places", 1.03, 0.69, 0.39, 0.41),
        DemoScore("German hospitalisations, by age", 1.30, 0.96, 0.26, 0.31),
        DemoScore("German hospitalisations, by state", 1.33, 0.80, 0.18, 0.39),
    ),
}
"""Each published model's scores in the demo, by settings hash: its
examples at the three dates each opens on, with every location."""

SITE: Final = (
    "https://samabbott.co.uk/bdbv-hub-modelling/methods/finetuned-chronos/"
)
"""The site's page on using the fine-tuned model."""

NOT_EVALUATED: Final = "Not evaluated for this checkpoint."
"""The line of an evaluation section with nothing to report."""

SCORE_COLUMNS: Final = (
    "study",
    "target",
    "model",
    "reference",
    "metric",
    "relative",
)
"""The columns of `CardEvaluation.scores`: each model's score relative to
the reference model's (below 1 is better), by study and target."""


@dataclass(frozen=True)
class CardEvaluation:
    """What the card reports of a checkpoint's evaluation.

    Attributes
    ----------
    validation_loss : mapping
        The validation losses (`sidecar.SIDECAR`): `held_out_loss`,
        `held_out_loss_start` (base Chronos-3's) and
        `held_out_loss_by_level`, each optional.
    seven_day : mapping
        The 7-day check (`finetune.evaluate.summarise_seven_day`).
    scores : pandas.DataFrame or None
        Scores relative to a reference model, `SCORE_COLUMNS`.
    """

    validation_loss: Mapping[str, Any] = field(default_factory=dict)
    seven_day: Mapping[str, Any] = field(default_factory=dict)
    scores: pd.DataFrame | None = None

    def __post_init__(self) -> None:
        """Check the scores' columns."""
        if self.scores is not None:
            missing = [c for c in SCORE_COLUMNS if c not in self.scores]
            if missing:
                raise ValueError(
                    f"The card's scores lack {', '.join(missing)}."
                )


GRID_PATHS = (
    "packages/nowcastfoundation/config/finetune/grid.yaml",
    "config/finetune/grid.yaml",
)
"""Where checkpoints record the simulation grid, newest first."""


def citation_bibtex(path: Path | str) -> str:
    """Return a BibTeX entry of the repository from its `CITATION.cff`.

    Parameters
    ----------
    path : pathlib.Path or str
        The `CITATION.cff` file.

    Returns
    -------
    str
    """
    cff = yaml.safe_load(Path(path).read_text())
    authors = " and ".join(
        f"{a['family-names']}, {a['given-names']}" for a in cff["authors"]
    )
    doi = cff.get("doi", "")
    fields = {
        "author": authors,
        "title": f"{{{cff['title']}}}",
        "year": str(cff.get("date-released", "2026"))[:4],
        "publisher": "Zenodo" if doi else "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else cff["repository-code"],
    }
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
    return f"@software{{holt_bdbv_hub_modelling,\n{body}\n}}"


def base_model(settings: Mapping[str, Any]) -> str:
    """Return the Hugging Face model the adapter is of, from its settings."""
    return str(
        settings.get("chronos_model") or MODELS[str(settings.get("size", SIZE))]
    )


def _front_matter(settings: Mapping[str, Any], dataset: str) -> str:
    """Return the Hub's metadata block of the card."""
    meta = {
        "base_model": base_model(settings),
        "base_model_relation": "adapter",
        "library_name": LIBRARY,
        "pipeline_tag": PIPELINE_TAG,
        "license": LICENSE,
        "tags": list(TAGS),
    }
    if dataset:
        meta["datasets"] = [dataset]
    return "---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n"


def _adapter(settings: Mapping[str, Any]) -> list[str]:
    """Return the lines on the base model and the adapter."""
    lora = settings.get("lora", {})
    model = base_model(settings)
    lines = [
        "## Base model and adapter",
        "",
        f"- Base model: [{model}](https://huggingface.co/{model}) "
        f"at revision `{settings.get('chronos_revision')}`"
        f", licence {BASE_LICENSE}.",
        f"- LoRA adapter: rank {lora.get('r')}, alpha {lora.get('alpha')}"
        + (
            f", also training {', '.join(lora['modules_to_save'])}."
            if lora.get("modules_to_save")
            else "."
        ),
    ]
    bias = settings.get("series_bias")
    if bias:
        parts = "; ".join(f"{k}: {v}" for k, v in bias.items())
        lines.append(
            "- Learnt biases on Chronos-3's group attention between "
            f"related series ({parts})."
        )
    lines.append(
        f"- Trained with learning rate {settings.get('learning_rate')}, "
        f"batch size {settings.get('batch_size')} and "
        f"{_count(settings.get('steps'))} steps."
    )
    return lines


def _count(value: Any) -> str:
    """Return a whole number with thousands separators, or as it is."""
    return f"{value:,}" if isinstance(value, int) else str(value)


def _training(settings: Mapping[str, Any], dataset: str = "") -> list[str]:
    """Return the lines on the training data."""
    # Checkpoints record the grid in their code key's variant, or, before
    # code keys, by the path it had when they were trained.
    hashes = settings.get("code_sha256", {})
    variant = str(settings.get("code_variant", ""))
    grid = (
        variant.partition("-grid-")[2] or None
        if not isinstance(hashes, Mapping)
        else next((hashes[p] for p in GRID_PATHS if p in hashes), None)
    )
    lines = [
        "## Training data",
        "",
        f"- {_count(settings.get('n_outbreaks'))} simulated outbreaks from "
        "the joint renewal and reporting simulator"
        + (f", grid version `{grid[:12]}`." if grid else ".")
        + (
            f" They are published as [{dataset}]"
            f"(https://huggingface.co/datasets/{dataset})."
            if dataset
            else ""
        ),
        f"- Lag rule: {settings.get('lags')}.",
    ]
    layer = settings.get("release_layer")
    lines.append(
        "- Release layer: "
        + (
            "; ".join(f"{k} {v}" for k, v in layer.items())
            if isinstance(layer, Mapping)
            else "none"
        )
        + "."
    )
    days = settings.get("loss_horizon_days")
    covers = (
        "the whole horizon"
        if days is None
        else f"{days} days after the cut-off"
    )
    lines.append(
        f"- Context of {settings.get('context')} steps; the loss covers "
        f"{covers}."
    )
    lines.append(
        f"- Trained from commit `{str(settings.get('code_commit'))[:12]}` "
        f"of [{REPOSITORY.removeprefix('https://github.com/')}]"
        f"({REPOSITORY})."
    )
    return lines


def _layout(settings: Mapping[str, Any]) -> list[str]:
    """Return the lines on the input layout the adapter expects."""
    sources = ", ".join(f"`{s}`" for s in settings.get("sources", []))
    return [
        "## Expected input",
        "",
        "One block per reporting triangle, every place of the system in "
        "the block:",
        "",
        "- a target row per place of its counts by reference date "
        "(daily, or one step per 3 days or week);",
        "- each place's lag series (the counts reported by each delay) as "
        "past and future covariates.",
        "",
        "Totals over several steps, such as 7-day sums, come from "
        "Chronos-3's aggregation head, not from target rows.",
        f"Sources trained on: {sources}.",
        "`nowcastfoundation.checkpoints.forecast_triangle` builds the block "
        "from a triangle.",
    ]


def _number(value: Any) -> str:
    """Return a loss or ratio to 2 decimal places."""
    return f"{float(value):.2f}"


def _demo_scores(settings: Mapping[str, Any]) -> list[str]:
    """Return the lines on the model's scores in the demo, if it has any."""
    scores = DEMO_SCORES.get(str(settings.get("hash")))
    if not scores:
        return []
    n = len(scores)
    ahead = sum(s.forecast < 1 for s in scores)
    now = sum(s.nowcast < 1 for s in scores)
    lines = [
        "Against a random walk nowcast, a simple standard method, this "
        f"model's forecasts score better on {ahead} of the {n} demo examples "
        f"and its nowcasts on {now or 'none'}.",
        "Its nowcasts and forecasts both score better than Chronos-3's "
        "before fine-tuning on all of them.",
        "This is a small check on three dates an example, not an overall "
        "measure of the model.",
        "",
        "| Demo example | Nowcast, against random walk nowcast | Forecast, "
        "against random walk nowcast | Nowcast, against Chronos-3 before "
        "fine-tuning | Forecast, against Chronos-3 before fine-tuning |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {s.example} | "
        + " | ".join(_number(value) for value in s[1:])
        + " |"
        for s in scores
    ]
    return [
        *lines,
        "",
        "Each number is a ratio of weighted interval scores on the log scale: "
        "below 1 is better than the other model.",
        "",
    ]


def _validation_loss(losses: Mapping[str, Any]) -> list[str]:
    """Return the validation loss section."""
    lines = ["### Validation loss", ""]
    if "held_out_loss" not in losses:
        return [*lines, NOT_EVALUATED]
    loss = _number(losses["held_out_loss"])
    start = losses.get("held_out_loss_start")
    lines.append(
        f"Weighted quantile loss on validation blocks of simulations: {loss}"
        + (f" (base Chronos-3: {_number(start)})." if start else ".")
    )
    by_level = losses.get("held_out_loss_by_level") or {}
    if by_level:
        lines += ["", "| Level | Loss |", "|---|---|"]
        lines += [f"| {k} | {_number(v)} |" for k, v in by_level.items()]
    return lines


def _seven_day(check: Mapping[str, Any]) -> list[str]:
    """Return the 7-day check section."""
    lines = ["### 7-day check", ""]
    if not check:
        return [*lines, NOT_EVALUATED]
    return [
        *lines,
        "On validation blocks: the median of the aggregation head's 7-day "
        "total over the sum of the daily medians is "
        f"{_number(check['ratio'])}, "
        f"{float(check['inside90']):.0%} of the daily sums fall in the "
        "head's 90% interval, and the 7-day median is "
        f"{_number(check['rough_ratio'])} times as rough as the truth "
        f"({_count(check.get('n'))} steps).",
    ]


def _scores(scores: pd.DataFrame | None) -> list[str]:
    """Return the table of scores relative to the reference models."""
    lines = ["### Scores against reference models", ""]
    if scores is None or scores.empty:
        return [*lines, NOT_EVALUATED]
    head = "| Study | Target | Model | Reference | Metric | Relative |"
    lines += [
        "Each model's score over the reference model's: below 1 is better.",
        "",
        head,
        "|---|---|---|---|---|---|",
    ]
    for row in scores[list(SCORE_COLUMNS)].itertuples(index=False):
        study, target, model, reference, metric, relative = row
        lines.append(
            f"| {study} | {target} | {model} | {reference} | {metric} | "
            f"{_number(relative)} |"
        )
    return lines


def _checksums(
    settings: Mapping[str, Any], sha256: Sequence[tuple[str, str]]
) -> list[str]:
    """Return the checkpoint's identity: settings hash and file sums."""
    return [
        "## Files",
        "",
        f"Settings hash `{settings.get('hash')}`. SHA-256 of the adapter "
        "files, also in `sha256sums.txt`:",
        "",
        *(f"- `{name}`: `{sha}`" for name, sha in sha256),
    ]


EXAMPLE: Final = """import numpy as np
import pandas as pd

from nowcastfoundation import checkpoints as chronos_ft

# Twelve weeks of reports, each week's count spread over delays 0 to 3.
rng = np.random.default_rng(1)
weeks = pd.date_range("2026-08-01", periods=12, freq="7D")
cases = rng.poisson(np.linspace(5, 60, len(weeks)))
share = np.array([0.4, 0.3, 0.2, 0.1])
counts = np.stack([rng.multinomial(n, share) for n in cases]).astype(float)
# Row t is reported up to delay 11 - t at the last cut-off.
t, d = np.indices(counts.shape)
counts[t + d > len(weeks) - 1] = np.nan
triangle = pd.DataFrame(counts, index=weeks, columns=range(4))

# The {size} model on the Hugging Face Hub, checked against its SHA-256.
model = chronos_ft.load("{size}")
forecast = chronos_ft.forecast_triangle(
    triangle, horizon=2, model=model, quantile_levels=[0.1, 0.5, 0.9]
)
if __name__ == "__main__":
    print(f"checkpoint {{model.checkpoint.hash}}")
    print(
        forecast.pivot_table(
            index="reference", columns="quantile_level", values="value"
        )
    )
"""
"""The card's example at a Chronos-3 `size`: docs/examples/chronos_ft.py,
which the tests run with the tiny model on the Hub."""


def _use(settings: Mapping[str, Any]) -> list[str]:
    """Return the lines on installing and using the adapter."""
    model = base_model(settings)
    size = next((s for s, name in MODELS.items() if name == model), SIZE)
    return [
        "## Use",
        "",
        "Use the `nowcastfoundation` package, not PEFT alone.",
        "The adapter holds learned attention biases between related series, "
        "which only the package applies.",
        "PEFT on its own drops them with a warning, and the forecasts are "
        "then wrong.",
        "",
        "```sh",
        f'uv add "nowcastfoundation @ git+{REPOSITORY}'
        '#subdirectory=packages/nowcastfoundation"',
        'uv add chronos-forecasting==3.0.0 "peft>=0.17" "torch>=2.7"',
        "```",
        "",
        "```python",
        *EXAMPLE.format(size=size).splitlines(),
        "```",
        "",
        "It runs on the CPU unless `device` or the environment variable "
        "`DEVICE` names `cuda` or `mps`.",
        f"The [project's site]({SITE}) describes the triangle and the output.",
        f"A [demo]({DEMO}) runs the tiny and mini models on example data or "
        "your own.",
    ]


_USE: Final = (
    "## Intended use",
    "",
    "Nowcasts and short forecasts of infectious disease counts from data "
    "still being reported: a reporting triangle of counts by reference "
    "and report date, in one or more places, with daily or weekly "
    "releases. It gives quantiles of each count as reported once its "
    "reporting has settled, the count it was trained on: as reported by "
    "the outbreak's 98% reporting delay after its reference date.",
    "",
    "## Limitations",
    "",
    "- Trained on simulated outbreaks only; real reporting may differ "
    "from anything the simulator draws.",
    "- Checked on two real case studies (German COVID-19 "
    "hospitalisations and Bundibugyo virus disease in the Democratic "
    "Republic of the Congo); other settings are untested.",
    "- Forecasts beyond the trained horizon and inputs outside the "
    "expected layout are out of scope.",
    "- Not a substitute for epidemiological judgement in public health "
    "decisions.",
)


def model_card(
    settings: Mapping[str, Any],
    sha256: Sequence[tuple[str, str]],
    evaluation: CardEvaluation,
    citation: str,
    checkpoints_doi: str = "",
    dataset: str = "",
) -> str:
    """Return the model card of a fine-tuned checkpoint.

    Parameters
    ----------
    settings : mapping
        The checkpoint's `settings.json`.
    sha256 : sequence of (str, str)
        The SHA-256 of each adapter file, by name
        (`forecaster.Checkpoint.sha256`).
    evaluation : CardEvaluation
        What the card reports of its evaluation; each missing part says
        `NOT_EVALUATED`.
    citation : str
        The BibTeX to cite (`citation_bibtex`); empty leaves the section
        out.
    checkpoints_doi : str
        The concept DOI of the Zenodo record of every checkpoint of the
        fine-tuning runs (workflow/zenodo.yaml); empty leaves the section
        out.
    dataset : str
        The Hub dataset of the simulations, `<owner>/<name>`; empty leaves
        its links out.

    Returns
    -------
    str
        The card, Markdown with the Hub's YAML metadata first.
    """
    lines = [
        "# Chronos-3 fine-tuned for infectious disease reporting delays",
        "",
        f"**{PITCH}**",
        "",
        *(line for text in OPENING for line in (text, "")),
        "This is a research model, a LoRA adapter of "
        f"{base_model(settings)}, trained on simulated outbreaks only.",
        "",
        '<video controls width="100%">',
        f'  <source src="{VIDEO}" type="video/mp4">',
        "</video>",
        "",
        "The video shows the tiny model in the "
        f"[online demo]({DEMO}), beside Chronos-3 before fine-tuning.",
        "",
        *_use(settings),
        "",
        "## Results",
        "",
        *_demo_scores(settings),
        *_scores(evaluation.scores),
        "",
        *_USE,
        "",
        "## Licence",
        "",
        f"The adapter is released under the {BASE_LICENSE} licence, as "
        f"{base_model(settings)} is.",
        f"The code that trained it ({REPOSITORY}) is under the MIT licence.",
    ]
    if citation:
        lines += ["", "## Citation", "", "```bibtex", citation, "```"]
    lines += [
        "",
        "<details>",
        "<summary>Training, settings and files</summary>",
        "",
        *_adapter(settings),
        "",
        *_training(settings, dataset),
        "",
        *_layout(settings),
        "",
        "## Checks in training",
        "",
        *_validation_loss(evaluation.validation_loss),
        "",
        *_seven_day(evaluation.seven_day),
        "",
        *_checksums(settings, sha256),
    ]
    if checkpoints_doi:
        lines += [
            "",
            "## Checkpoints archive",
            "",
            "Every checkpoint of the fine-tuning runs, this one and the "
            "ablations', is archived on Zenodo: "
            f"https://doi.org/{checkpoints_doi}.",
        ]
    lines += ["", "</details>", "", "## Support", "", SUPPORT]
    return _front_matter(settings, dataset) + "\n" + "\n".join(lines) + "\n"
