# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The Hugging Face model card of a fine-tuned Chronos-3 checkpoint.

`model_card` writes the card, `README.md` in a Hub repository, from the
checkpoint's `settings.json`, the SHA-256 of its adapter files and its
evaluation (`CardEvaluation`): the validation losses (`sidecar.SIDECAR`),
the 7-day check (`finetune.evaluate.summarise_seven_day`) and its scores
against the reference models. The card opens with the Hub's metadata
(base model, licence, library, pipeline tag and tags). The simulations'
dataset card (workflow/scripts/release_hf_data.py) shares its `PROBLEM`,
`demo_links` and `SUPPORT`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import pandas as pd
import yaml

from .backends.chronos3 import MODELS, SIZE

__all__ = [
    "CARD_FILE",
    "EXAMPLE",
    "LICENSE",
    "NOT_EVALUATED",
    "PROBLEM",
    "RANDOM_WALK",
    "RAW",
    "SCORE_COLUMNS",
    "SUPPORT",
    "CardEvaluation",
    "base_model",
    "citation_bibtex",
    "citations",
    "demo_links",
    "model_card",
]

CARD_FILE: Final = "README.md"
"""The model card's file name in a Hub repository."""

CITATION: Final = "CITATION.cff"
"""The repository's citation, which a card cites after the paper's."""

PAPER_CITATION: Final = "paper/CITATION.cff"
"""The paper's citation."""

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

SITE: Final = (
    "https://samabbott.co.uk/bdbv-hub-modelling/methods/finetuned-chronos/"
)
"""The site's page on using the fine-tuned model."""

DEMO: Final = "https://huggingface.co/spaces/seabbs/chronos-3-nowcast"
"""The demo the cards link."""

VIDEO: Final = f"{DEMO}/resolve/main/media/nowcast-demo.mp4"
"""The demo's video, kept in the Space's own repository."""

PAGE: Final = "https://samabbott.co.uk/bdbv-hub-modelling/demo/"
"""The site's page with the video."""

PROBLEM: Final = (
    "The most recent counts in an outbreak are almost always too low, "
    "because reports take time to arrive.",
    "Correcting for this usually takes a specialist model and someone who "
    "knows how to set it up.",
)
"""The problem the work addresses, which opens every card."""

SUPPORT: Final = (
    "---",
    "",
    "**Support this project.**",
    "This work is limited by compute and capacity.",
    "We would like to hear from organisations with either, especially those "
    "training foundation models, who want to collaborate on work of this "
    "kind.",
    "[Get in touch](mailto:contact@samabbott.co.uk)",
)
"""The footer of every card."""

NOT_EVALUATED: Final = "Not evaluated for this checkpoint."
"""The line of an evaluation section with nothing to report."""

RANDOM_WALK: Final = "randomwalknowcast"
"""The random walk nowcast, as the scores' `reference`."""

RAW: Final = "zero-shot"
"""Raw Chronos-3 of the checkpoint's size, as the scores' `reference`."""

SCORE_COLUMNS: Final = (
    "hash",
    "study",
    "description",
    "level",
    "origins",
    "part",
    "reference",
    "scale",
    "relative",
)
"""The columns of `CardEvaluation.scores`: the mean weighted interval score
of the checkpoint `hash` relative to `reference`'s (`RANDOM_WALK` or `RAW`)
on the same forecasts, below 1 is better, by study, level, `part`
(`nowcast` or `forecast`) and `scale` (`count` or `log`), with the nowcast
dates scored (`origins`) and the study's `description`."""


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
        This checkpoint's scores relative to other models',
        `SCORE_COLUMNS`.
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


def citations(root: Path | str) -> str:
    """Return the BibTeX a card cites: the paper, then the repository.

    Each is left out if `root` has no `CITATION.cff` of it.
    """
    paper, software = (Path(root) / f for f in (PAPER_CITATION, CITATION))
    entries = []
    if paper.is_file():
        entries.append(citation_bibtex(paper, "holt_finetuning", "unpublished"))
    if software.is_file():
        entries.append(citation_bibtex(software))
    return "\n\n".join(entries)


def citation_bibtex(
    path: Path | str,
    key: str = "holt_bdbv_hub_modelling",
    kind: str = "software",
) -> str:
    """Return a BibTeX entry from a `CITATION.cff`.

    Parameters
    ----------
    path : pathlib.Path or str
        The `CITATION.cff` file, the repository's or a subproject's.
    key : str
        The entry's key.
    kind : str
        The entry's type; `unpublished` is noted as in preparation.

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
        "note": "In preparation" if kind == "unpublished" else "",
    }
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items() if v)
    return f"@{kind}{{{key},\n{body}\n}}"


def demo_links() -> list[str]:
    """Return the cards' link to the demo and its video, played in the page."""
    return [
        f"[Try the demo]({DEMO}) or [watch the video]({PAGE}), which compares "
        "a fine-tuned model with Chronos-3 given complete data only and with "
        "reporting delays.",
        "",
        '<video controls width="100%">',
        f'  <source src="{VIDEO}" type="video/mp4">',
        "</video>",
    ]


def base_model(settings: Mapping[str, Any]) -> str:
    """Return the Hugging Face model the adapter is of, from its settings."""
    return str(
        settings.get("chronos_model") or MODELS[str(settings.get("size", SIZE))]
    )


def _size(settings: Mapping[str, Any]) -> str:
    """Return the Chronos-3 size the adapter is of."""
    model = base_model(settings)
    return next((s for s, name in MODELS.items() if name == model), SIZE)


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
        (
            "- Every weight trained, with no LoRA"
            if lora.get("all_weights")
            else f"- LoRA adapter: rank {lora.get('r')}, "
            f"alpha {lora.get('alpha')}"
            + (
                ", on the feed-forward layers too"
                if lora.get("feed_forward")
                else ""
            )
        )
        + (
            f", also training {', '.join(lora['modules_to_save'])}."
            if lora.get("modules_to_save")
            else "."
        ),
    ]
    bias = settings.get("series_bias")
    if bias:
        lines.append(
            "- Learnt biases on Chronos-3's group attention between "
            f"related series ({bias.get('pairs')})"
            + (f", one set per {bias['per']}." if "per" in bias else ".")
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


CADENCES: Final = {
    "daily_gaps": "daily with gaps",
    "weekdays": "on weekdays",
}
"""How the card names a release cadence, where its own name is not plain."""


def _releases(layer: Mapping[str, Any]) -> list[str]:
    """Return the lines on how the training blocks' releases were varied."""
    varied = [
        f"{layer[key]['share']:.0%} {text}"
        for key, text in (
            ("start", "of blocks start their releases late"),
            ("no_lags", "have no lag series"),
            ("lag_jitter", "have a lag count moved from the rule's"),
        )
        if key in layer
    ]
    text = " and ".join(filter(None, [", ".join(varied[:-1]), *varied[-1:]]))
    lines = [f"- Releases: {text}."] if varied else []
    for step, shares in layer.get("cadences", {}).items():
        named = ", ".join(
            f"{CADENCES.get(name, name)} ({share:.0%})"
            for name, share in shares.items()
        )
        lines.append(f"- Blocks in {step} steps are released {named}.")
    return lines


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
    if isinstance(layer, Mapping):
        lines += _releases(layer)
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


COMPARED: Final = {
    (RANDOM_WALK, "count"): "Random walk nowcast",
    (RANDOM_WALK, "log"): "Random walk nowcast, log",
    (RAW, "count"): "Raw Chronos-3",
    (RAW, "log"): "Raw Chronos-3, log",
}
"""The score tables' columns, by reference and scale."""


FEW_DATES: Final = 5
"""The card warns of scores on fewer nowcast dates than this."""


def _part(scores: pd.DataFrame, part: str) -> list[str]:
    """Return one part's table, a row per study and level."""
    mine = scores[scores["part"] == part]
    held = set(zip(mine["reference"], mine["scale"], strict=True))
    columns = {k: v for k, v in COMPARED.items() if k in held}
    lines = [
        "| Data | Level | Dates | " + " | ".join(columns.values()) + " |",
        "|---" * (3 + len(columns)) + "|",
    ]
    keys = ["study", "level", "origins"]
    for (study, level, origins), rows in mine.groupby(keys, sort=False):
        values = rows.set_index(["reference", "scale"])["relative"]
        cells = [_number(values[k]) if k in values else "-" for k in columns]
        lines.append(f"| {study} | {level} | {origins} | {' | '.join(cells)} |")
    return lines


def _worse(scores: pd.DataFrame, reference: str, part: str) -> str:
    """Return how many of a part's comparisons the model does worse in."""
    mine = scores[(scores["reference"] == reference) & (scores["part"] == part)]
    return f"{(mine['relative'] > 1).sum()} of {len(mine)}"


def _scores(scores: pd.DataFrame | None, size: str) -> list[str]:
    """Return the scores on real data, nowcasts and forecasts apart."""
    lines = ["### Scores on real data", ""]
    if scores is None or scores.empty:
        return [*lines, "This checkpoint has no scores on real data."]
    raw = f"raw Chronos-3 {size}"
    result = (
        "This model scores worse than the random walk nowcast in "
        f"{_worse(scores, RANDOM_WALK, 'nowcast')} nowcast comparisons and "
        f"{_worse(scores, RANDOM_WALK, 'forecast')} forecast comparisons"
    )
    compared = (scores["reference"] == RAW).any()
    if compared:
        result += (
            f", and worse than {raw} in {_worse(scores, RAW, 'nowcast')} "
            f"and {_worse(scores, RAW, 'forecast')}"
        )
    lines.append(f"{result}.")
    if not compared:
        lines.append(
            f"The tables do not compare it with {raw}, whose forecasts of "
            "these data were not to hand when they were made."
        )
    dates = scores.drop_duplicates(["study", "part"])
    lines += [
        f"Its {row.study} {row.part} scores rest on only {row.origins} "
        "nowcast dates, so read them with care."
        for row in dates[dates["origins"] < FEW_DATES].itertuples()
    ]
    studies = scores.drop_duplicates("study")
    lines += [
        "",
        *(
            f"- {study}: {text}"
            for study, text in zip(
                studies["study"], studies["description"], strict=True
            )
        ),
        "",
        "Each value is this model's mean weighted interval score divided by "
        "the other model's on the same forecasts, so below 1 is better.",
        "Scores are on the counts and on log(1 + count).",
        "The random walk nowcast corrects recent counts for reporting delays "
        "with a chain ladder, then forecasts with a random walk.",
        "Dates is the number of nowcast dates scored.",
        "The model was not trained on these data, but they were used during "
        "development, so they are not a held-out test.",
    ]
    for part in ("nowcast", "forecast"):
        lines += ["", f"#### {part.capitalize()}s", "", *_part(scores, part)]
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
    size = _size(settings)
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
    ]


def _scored_on(scores: pd.DataFrame | None) -> str:
    """Return the limit on the real data the checkpoint was scored on."""
    if scores is None or scores.empty:
        return "- Not scored on real data."
    studies = " and ".join(scores["study"].drop_duplicates())
    return (
        f"- Scored on real data from {studies} only; other settings are "
        "untested."
    )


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
        The BibTeX to cite (`citations`); empty leaves the section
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
        "**Surveillance expertise, built into a forecasting model**",
        "",
        *PROBLEM,
        "We simulated thousands of outbreaks using established "
        "epidemiological models, and fine-tuned Amazon's Chronos-3 on them "
        "so it could learn how surveillance data behave.",
        "Give it counts by event date and report date, and it estimates "
        "what recent counts will become (a nowcast) and where they are "
        "heading (a forecast), with no model to configure.",
        "",
        *demo_links(),
        "",
        "This is a research model, a LoRA adapter of "
        f"{base_model(settings)}, trained on simulated outbreaks only.",
        "",
        *_use(settings),
        "",
        "## Results",
        "",
        *_scores(evaluation.scores, _size(settings)),
        "",
        *_USE,
        _scored_on(evaluation.scores),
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
    lines += ["", "</details>", "", *SUPPORT]
    return _front_matter(settings, dataset) + "\n" + "\n".join(lines) + "\n"
