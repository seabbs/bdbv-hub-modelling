# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Display names, colours and line styles of the models.

The paper, SI, dashboard and site show models by these names and colours,
never by their ids. Data keep the ids; names apply when drawing.

- `MODEL_LABELS`: each model id's display name.
- `MODEL_STYLES`: each model id's colour and dash (`solid`, `dashed` or
  `dotted`). Bars have no dashes, so the main models each have their
  own colour; the dashes keep fine-tuned solid, zero-shot on the
  reporting triangle dotted and zero-shot on complete data dashed in line plots.
  A model's Ebola hub submissions (`<model>_submitted`) share its colour,
  dotted.
- `STUDY_LABELS`: names a study gives a model in place of its own.
- `WIS_PART_STACK`, `WIS_PART_FILLS`: the order WIS parts stack in and
  how each fills (solid or hatched), so parts differ by more than shade.
- `model_label`: the display name of any id, including checkpoints
  (`<id>@<outbreaks>`), models fine-tuned on real data (`<id>_real`, or
  `<id>_finetuned_real` after the simulations) and hub teams, which keep
  their own names, in a study where given.
"""

from __future__ import annotations

from typing import Final

__all__ = [
    "CATEGORICAL",
    "FEED_FORWARD_COLOUR",
    "HORIZON_FILLS",
    "HORIZON_PARTS",
    "LAYOUT_COLOURS",
    "LEVEL_COLOURS",
    "MODEL_LABELS",
    "MODEL_STYLES",
    "NEUTRAL",
    "RELATION_COLOURS",
    "RUN_SHADES",
    "STUDY_LABELS",
    "UI_COLOURS",
    "WIS_PART_FILLS",
    "WIS_PART_STACK",
    "model_label",
]

FINETUNED: Final[dict[str, str]] = {
    "foundation": "foundation_zeroshot",
    "foundation_baselinenowcast": "foundation_zeroshot_baselinenowcast",
}
"""Each Chronos-3 model fine-tuned on simulations and its zero-shot
counterpart, the same block with the pretrained weights. A checkpoint's
scores are named by the zero-shot name (`base_model`), the checkpoint
telling them apart."""

FINETUNED_OF: Final[dict[str, str]] = {z: f for f, z in FINETUNED.items()}
"""Each zero-shot Chronos-3 model's fine-tuned counterpart."""


def base_model(name: str) -> str:
    """Return a model's zero-shot counterpart if it is fine-tuned, else it."""
    return FINETUNED.get(name, name)


MODEL_LABELS: Final[dict[str, str]] = {
    "foundation_zeroshot": "Zero-shot (reporting triangle)",
    "foundation": "Synthetic reporting (reporting triangle)",
    "foundation_zeroshot_complete": "Zero-shot (complete data)",
    "foundation_zeroshot_baselinenowcast": "Zero-shot (baselinenowcast)",
    "foundation_baselinenowcast": "Synthetic reporting (baselinenowcast)",
    "foundation_mini": "Synthetic reporting (mini)",
    "foundation_tiny": "Synthetic reporting (tiny)",
    "randomwalknowcast": "Random walk nowcast",
    "randomwalk": "Random walk",
    "renewalbvd": "Renewal model",
    "foundation_submitted": "Synthetic reporting (submitted)",
    "renewal_submitted": "Renewal model (submitted)",
    "randomwalknowcast_submitted": "Random walk nowcast (submitted)",
    "epiforecasts_renewal_submitted": "Epiforecasts renewal (submitted)",
    "epiforecasts_integral_submitted": "Epiforecasts integral (submitted)",
    "KIT-frozen_baseline": "Hub baseline (KIT)",
    "BDBVHub-baseline": "Hub baseline",
    "hub_ensemble": "Hub ensemble",
    "MeanEnsemble": "Hub ensemble (mean)",
    "MedianEnsemble": "Hub ensemble (median)",
    "Epiforecasts": "Epiforecasts (epinowcast)",
    "epinowcast": "epinowcast",
}
"""Display name of each model id."""

STUDY_LABELS: Final[dict[str, dict[str, str]]] = {
    "ebola": {"foundation": "Synthetic reporting (final)"},
}
"""Names a study gives a model in place of `MODEL_LABELS`'. The Ebola
study's fine-tuned model is the checkpoint we have when the paper is
finalised, scored on every round beside what we submitted."""

HORIZON_PARTS: Final[dict[str, str]] = {
    "nowcast": "Nowcast (reference dates up to the nowcast date)",
    "forecast": "Forecast (reference dates after it)",
}
"""The two parts of a horizon a score is split into, as the validation loss,
the dashboard and the paper split them."""

HORIZON_FILLS: Final[dict[str, str]] = {
    "nowcast": "solid",
    "forecast": "hatch-cross",
}
"""How each horizon part fills a bar in its model's colour: the forecast
part cross-hatched, so it differs from the WIS parts' single hatches."""

NEUTRAL: Final = "#6b7280"
"""Colour of a series with none of its own (a hub team, an unknown id)."""

# The dataviz reference categorical palette, light theme, in its order
# (validated for colour-blind separation as adjacent slots); slot 5,
# magenta, is left out as hard to see.
_SLOT_BLUE: Final = "#2a78d6"
_SLOT_ORANGE: Final = "#eb6834"
_SLOT_AQUA: Final = "#1baf7a"
_SLOT_YELLOW: Final = "#eda100"
_SLOT_GREEN: Final = "#008300"
_SLOT_VIOLET: Final = "#6250d6"
_SLOT_RED: Final = "#e34948"

# Model colours outside the categorical slots.
_ZERO_SHOT_GREEN: Final = "#2aa769"
_COMPLETE_PURPLE: Final = "#9146a4"
# Off the categorical palette: every slot is a green, a purple or a model
# drawn beside zero-shot on the random walk nowcast.
_BASELINENOWCAST_ORCHID: Final = "#b982b9"
_BROWN: Final = "#9c5916"
_GREY: Final = "#5f5e5a"

MODEL_STYLES: Final[dict[str, tuple[str, str]]] = {
    "KIT-frozen_baseline": (_GREY, "solid"),
    "BDBVHub-baseline": (_GREY, "solid"),
    "randomwalknowcast_submitted": (_SLOT_ORANGE, "dotted"),
    "randomwalknowcast": (_SLOT_ORANGE, "solid"),
    "randomwalk": (_SLOT_RED, "solid"),
    "renewal_submitted": (_BROWN, "dotted"),
    "epiforecasts_renewal_submitted": (_BROWN, "dashed"),
    "epiforecasts_integral_submitted": (_SLOT_VIOLET, "dashed"),
    "renewalbvd": (_BROWN, "solid"),
    "foundation_zeroshot_complete": (_COMPLETE_PURPLE, "dashed"),
    "foundation_zeroshot": (_ZERO_SHOT_GREEN, "dotted"),
    "foundation_submitted": (_SLOT_BLUE, "dotted"),
    "foundation": (_SLOT_BLUE, "solid"),
    "foundation_zeroshot_baselinenowcast": (_BASELINENOWCAST_ORCHID, "dotted"),
    "foundation_baselinenowcast": (_SLOT_BLUE, "dashed"),
    "foundation_mini": (_SLOT_YELLOW, "dashed"),
    "foundation_tiny": (_SLOT_YELLOW, "dotted"),
    "epinowcast": (_BROWN, "solid"),
    "Epiforecasts": (_BROWN, "solid"),
    "hub_ensemble": (_SLOT_YELLOW, "solid"),
    "MeanEnsemble": (_SLOT_YELLOW, "solid"),
    "MedianEnsemble": (_GREY, "solid"),
}
"""Colour (hex, light theme) and dash of each model id, in display order:
baselines, foundation models, others.

Zero-shot on the reporting triangle is green and zero-shot on complete
data purple, chosen with the dataviz palette validator: against
Synthetic reporting (reporting triangle) and Random walk nowcast every
pair is at least 8 apart (OKLab Delta E x 100) under simulated deuteranopia and
protanopia and 15 under normal vision, on light and dark backgrounds.
Zero-shot on the random walk nowcast is orchid, off the categorical
palette, and meets the same thresholds against every colour drawn
beside it.
Every pair of distinct colours differs by a CIEDE2000 of 5 or more under
normal vision and the three colour-blindness simulations, and the main
models' colours have a contrast of 3 or more on light and dark backgrounds
(the package's tests/test_labels.py)."""

WIS_PART_STACK: Final = ("underprediction", "dispersion", "overprediction")
"""Order of WIS parts in a stacked bar, from the bottom (or left) up."""

WIS_PART_FILLS: Final[dict[str, str]] = {
    "underprediction": "hatch-down",
    "dispersion": "solid",
    "overprediction": "hatch-up",
}
"""How each WIS part fills its segment in its model's colour, so parts
differ by more than shade: dispersion solid, overprediction hatched
rising to the right, underprediction hatched falling to the right."""

CATEGORICAL: Final[tuple[str, ...]] = (
    _SLOT_BLUE,
    _SLOT_ORANGE,
    _SLOT_AQUA,
    _SLOT_YELLOW,
    _SLOT_GREEN,
    _SLOT_VIOLET,
    _SLOT_RED,
)
"""Colours in order for series with no named colour of their own (such as
the kinds of attention module), assigned by fixed position, never cycled
past the end without a legend."""

FEED_FORWARD_COLOUR: Final = "#c2408f"
"""Colour of the encoder's feed-forward layers, drawn beside the kinds
and projections that take every `CATEGORICAL` colour: a magenta darker
than the reference palette's."""

RELATION_COLOURS: Final[dict[str, str]] = {
    "delays": _SLOT_BLUE,
    "up": _SLOT_AQUA,
    "down": _SLOT_ORANGE,
}
"""Colour of each attention bias: a place's count and lag series
(delays), a place to its parent (up) and a parent to its places (down)."""

LAYOUT_COLOURS: Final[dict[str, str]] = {
    "daily": _SLOT_BLUE,
    "weekly": _SLOT_ORANGE,
    "3day": _SLOT_AQUA,
}
"""Colour of each training data layout (source), in the trainer's order."""

LEVEL_COLOURS: Final[dict[str, str]] = {
    "national": _SLOT_BLUE,
    "intermediate": _SLOT_ORANGE,
    "leaf": _SLOT_AQUA,
}
"""Colour of each level of a place hierarchy."""

RUN_SHADES: Final[tuple[str, ...]] = (
    "#1c5cab",
    "#86b6ef",
    "#0d366b",
    "#5598e7",
)
"""Colours of earlier fine-tuning runs: steps of the fine-tuned model's blue
ramp (dataviz reference ramp 550, 250, 700, 350), so every run reads as
that model and the live run keeps the model's own colour."""

UI_COLOURS: Final[dict[str, tuple[str, str]]] = {
    "c1": (_SLOT_BLUE, "#3987e5"),
    "c2": (_SLOT_ORANGE, "#d95926"),
    "c3": (_SLOT_AQUA, "#199e70"),
    "c4": (_SLOT_YELLOW, "#c98500"),
    "ok": ("#0ca30c", "#0ca30c"),
    "bad": ("#d03b3b", "#e66767"),
}
"""Dashboard accents as (light, dark): links, toggles and chart series
(c1 to c4, the reference palette's first four slots) and status (ok, bad,
its good and critical). The dashboard writes them as CSS variables."""

_CHECKPOINT: Final = "@"
_REAL: Final[dict[str, str]] = {
    "_finetuned_real": "Synthetic reporting, then real data",
    "_real": "Real data",
}
"""Each suffix of a model fine-tuned on real data and its name, the longer
suffix first."""


def model_label(model: str, study: str | None = None) -> str:
    """Return a model's display name.

    Parameters
    ----------
    model : str
        A model id. A checkpoint `<id>@<outbreaks>` is named after its
        model with the outbreaks it was trained on, and `<id>_real` and
        `<id>_finetuned_real` by what they were fine-tuned on (`_REAL`)
        where `<id>`'s name has a variant in brackets. Ids without a name,
        such as hub teams, are returned unchanged.
    study : str, optional
        The study shown, whose `STUDY_LABELS` name replaces the model's.

    Returns
    -------
    str
        The display name.
    """
    if model in STUDY_LABELS.get(study or "", {}):
        return STUDY_LABELS[str(study)][model]
    name, sep, size = model.rpartition(_CHECKPOINT)
    if sep and size.isdigit():
        return f"{model_label(name, study)}, {int(size):,} outbreaks"
    for suffix, trained in _REAL.items():
        base = MODEL_LABELS.get(model.removesuffix(suffix), "")
        if model.endswith(suffix) and " (" in base:
            return f"{trained} ({base.split(' (', 1)[1]}"
    return MODEL_LABELS.get(model, model)
