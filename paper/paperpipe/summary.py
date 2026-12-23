"""The numbers the paper quotes, as Quarto metadata.

`study_summary` reads each study's run notes and main-text score table and
returns one entry per study: where its data came from, its baseline, the
best model with its relative scores, each of `QUOTED_MODELS` against
`randomwalknowcast`, each of `BASELINE_MODELS` against the study's
baseline and each of `RANKED_MODELS`' rank by pairwise skill.
`write_summary` writes them as YAML under `results`, so `main.qmd` and
`si.qmd` quote them with `{{< meta results.<study>.<field> >}}`. Where a
study has a split, the numbers are from its scored part (`SCOPES`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from nowcastfoundation.forecaster import checkpoint_spec

from paperfigs.checkpoints import ABLATIONS, ablation_model
from paperfigs.periods import PERIODS
from paperpipe.breakdowns import breakdown_summary
from paperpipe.meta import DUMMY_LABEL, baseline_of
from paperpipe.outputs import REFERENCE

__all__ = [
    "BASELINE_MODELS",
    "QUOTED_MODELS",
    "RANKED_MODELS",
    "finetuned_spec",
    "study_summary",
    "training_summary",
    "write_summary",
]


SCOPES: dict[str, tuple[str, str]] = {
    "germany": ("development period", "test period"),
    "ebola": ("development rounds", "test rounds"),
    "synthetic": ("development simulations", "held-out simulations"),
}
"""Each study's development and scored parts, as the text names them."""

QUOTED_MODELS: tuple[str, ...] = (
    "foundation_zeroshot_complete",
    "foundation_zeroshot",
    "foundation",
    "foundation_zeroshot_baselinenowcast",
    "foundation_baselinenowcast",
)
"""Models whose scores against `randomwalknowcast` the text quotes."""

BASELINE_MODELS: tuple[str, ...] = (*QUOTED_MODELS, REFERENCE)
"""Models whose scores against the study's baseline the text quotes."""

RANKED_MODELS: tuple[str, ...] = ("foundation", REFERENCE, "renewalbvd")
"""Models whose rank by pairwise skill the text quotes: the fine-tuned
model, the random walk nowcast and the renewal model our renewal hub id
tries first."""

PENDING = "pending"
"""What a quoted number of a study the run has reads until it has scores,
or a checkpoint until it is published."""


def _horizon_range(dates: pd.DataFrame | None) -> str:
    """Return the scored horizons as text, with minus signs."""
    if dates is None or dates.empty or "horizon_min" not in dates.columns:
        return PENDING
    low, high = (
        f"{int(dates[c].iloc[0])}".replace("-", "\N{MINUS SIGN}")
        for c in ("horizon_min", "horizon_max")
    )
    return low if low == high else f"{low} to {high}"


def study_summary(
    meta: Mapping[str, Any],
    scores: pd.DataFrame,
    mode: str | None = None,
    breakdown: pd.DataFrame | None = None,
    aggregation_outbreaks: int | None = None,
    dates: pd.DataFrame | None = None,
    ablations: pd.DataFrame | None = None,
) -> dict:
    """Return the quoted numbers of one study.

    Parameters
    ----------
    meta : mapping
        The study's run notes (`paperpipe.meta`).
    scores : pandas.DataFrame
        The study's main-text score table (`paperpipe.outputs`).
    mode : str, optional
        The run's mode, which names the synthetic study's part.
    breakdown : pandas.DataFrame, optional
        The study's scores by target and level
        (`paperpipe.breakdowns.breakdown_table`).
    aggregation_outbreaks : int, optional
        For the synthetic study, the held-out outbreaks also forecast
        under each further data aggregation, `pending` without it.
    dates : pandas.DataFrame, optional
        The study's `scored` table (`paperpipe.outputs.score_tables`):
        its `target_dates` is the number of dates with truth, and its
        `horizon_min` and `horizon_max` the horizons scored.
    ablations : pandas.DataFrame, optional
        The study's ablation table (`paperpipe.outputs.ablation_table`).

    Returns
    -------
    dict
        `source`, `label` (empty for real data), `note` (what is
        provisional), `baseline`, `n_models`, `best_model`,
        `best_rel_score`, `best_rel_log_score` and, where the baseline is
        another model, `best_rel_score_randomwalknowcast`, and `status`,
        which says when the scored part has no scores yet and is empty
        otherwise, and `scope`, the part the numbers come from (`SCOPES`),
        and `models`, each of `QUOTED_MODELS` relative to
        `randomwalknowcast`, or `pending` while it has no scores;
        `vs_baseline`, each of `BASELINE_MODELS` relative to the study's
        baseline; `rank`, each of `RANKED_MODELS` by pairwise skill
        (`_ranks`); and `breakdown`, each of `BASELINE_MODELS` relative to
        `randomwalknowcast` by target and level, overall as `all`
        (`paperpipe.breakdowns.breakdown_summary`), empty without one.
        The synthetic study also has `aggregation_outbreaks`.
        `truth_dates` is the number of target dates scored against the
        truth and `scored_horizons` the range of horizons scored, as
        text; both are `pending` without the `scored` table.
        `ablations` is each of `ABLATIONS` relative to the fine-tuned
        model on the same part as the rest, `pending` without its scores.
    """
    baseline = baseline_of(meta)
    dev, scored = SCOPES.get(meta["study"], ("", ""))
    # The synthetic study has no split: a paper run is all held out.
    if meta["study"] == "synthetic":
        scope = scored if mode == "paper" else dev
    else:
        scope = scored if "period" in scores.columns else dev
    if "period" in scores.columns:
        scores = scores.loc[scores["period"] == PERIODS[-1]]
    if "rel_score" not in scores.columns:
        scores = scores.assign(rel_score=pd.Series(dtype=float))
    others = scores.loc[scores["model"] != baseline].dropna(
        subset=["rel_score"]
    )
    best = others.loc[others["rel_score"].idxmin()] if len(others) else None

    def value(col: str) -> float | None:
        if best is None or col not in best or pd.isna(best[col]):
            return None
        return round(float(best[col]), 2)

    further = (
        {"aggregation_outbreaks": aggregation_outbreaks or PENDING}
        if meta["study"] == "synthetic"
        else {}
    )
    return further | {
        # The paper shows a study's results only when its run has it.
        "shown": True,
        "source": meta["source"],
        "label": DUMMY_LABEL if meta["source"] == "dummy" else "",
        "note": meta.get("note", ""),
        "baseline": baseline,
        "n_models": int(scores["model"].nunique()),
        "best_model": "" if best is None else str(best["model"]),
        "best_rel_score": value("rel_score"),
        "best_rel_log_score": value("rel_log_score"),
        "best_rel_score_randomwalknowcast": value(
            "rel_score_randomwalknowcast"
        ),
        "scope": scope,
        "truth_dates": PENDING
        if dates is None or dates.empty
        else int(dates["target_dates"].iloc[0]),
        "scored_horizons": _horizon_range(dates),
        "models": _against_reference(scores, baseline),
        "vs_baseline": _quoted(scores, "rel_score", BASELINE_MODELS),
        "rank": _ranks(scores),
        "ablations": _ablations(ablations),
        "breakdown": {}
        if breakdown is None or breakdown.empty
        else breakdown_summary(breakdown, BASELINE_MODELS),
        "status": (
            ""
            if len(scores)
            else "There are no scored forecasts yet, as no forecast of "
            "the scored part has its truth reported."
        ),
    }


def _against_reference(
    scores: pd.DataFrame, baseline: str
) -> dict[str, float | str]:
    """Return each quoted model's score relative to `REFERENCE`."""
    col = "rel_score" if baseline == REFERENCE else f"rel_score_{REFERENCE}"
    rel = (
        scores.set_index("model")[col].dropna()
        if col in scores.columns
        else pd.Series(dtype=float)
    )
    return {
        m: round(float(rel[m]), 2) if m in rel.index else PENDING
        for m in QUOTED_MODELS
    }


def _ablations(table: pd.DataFrame | None) -> dict[str, float | str]:
    """Return each ablation relative to the fine-tuned model.

    From the scored part where the table is split by `period`, as the
    study's other numbers are; `PENDING` without its scores.
    """
    if table is None or table.empty or "rel_score" not in table.columns:
        table = pd.DataFrame(columns=["model", "rel_score"])
    if "period" in table.columns:
        table = table.loc[table["period"] == PERIODS[-1]]
    rel = table.set_index("model")["rel_score"].dropna()
    return {
        a: round(float(rel[m]), 2)
        if (m := ablation_model(a)) in rel.index
        else PENDING
        for a in ABLATIONS
    }


def _key(model: str) -> str:
    """Return a model's metadata key: its name with `_` for `-`."""
    return model.replace("-", "_")


def _quoted(
    scores: pd.DataFrame, col: str, models: Sequence[str]
) -> dict[str, float | str]:
    """Return each model's `col` to two decimals, `PENDING` without one."""
    rel = (
        scores.set_index("model")[col].dropna()
        if col in scores.columns
        else pd.Series(dtype=float)
    )
    return {
        _key(m): round(float(rel[m]), 2) if m in rel.index else PENDING
        for m in models
    }


def _ranks(scores: pd.DataFrame) -> dict[str, int | str]:
    """Return each of `RANKED_MODELS`' rank by pairwise skill, and `n`.

    Models are ranked by `pair_score`, the pairwise relative skill on the
    natural scale, lowest first, among every model of the table that has
    one; `n` is how many have one.
    """
    skill = (
        scores.set_index("model")["pair_score"].dropna()
        if "pair_score" in scores.columns
        else pd.Series(dtype=float)
    )
    rank = skill.rank(method="min").astype(int)
    return {
        "n": len(skill),
        **{
            _key(m): int(rank[m]) if m in rank.index else PENDING
            for m in RANKED_MODELS
        },
    }


def finetuned_spec(record: Path | str) -> str:
    """Return the spec of the checkpoint a release record names.

    The record (`published.json`) sits in the checkpoint's segment folder
    beside its `settings.json`, whose spec (`checkpoint_spec`) the `_ft`
    models loaded.
    """
    settings = Path(record).with_name("settings.json")
    return checkpoint_spec(json.loads(settings.read_text()))


def finetuned_recipe(record: Path | str) -> dict[str, str]:
    """Return the block limit and precision the reported checkpoint trained at.

    Both follow the training GPU and are read from the `settings.json`
    beside the release record (`finetuned_spec`): the block limit as a
    number of series, the precision as its first word, fp32 when the
    settings record none.
    """
    settings = json.loads(Path(record).with_name("settings.json").read_text())
    precision = str(settings.get("training_precision", "fp32")).split()[0]
    limit = settings.get("block_limit")
    return {
        "block_limit": PENDING if limit is None else f"{int(limit):,}",
        "precision": precision,
    }


def training_summary(
    prefixes: Sequence[int], validation: int | None = None
) -> dict[str, str]:
    """Return the final run's checkpoints as the paper quotes them.

    The learning rate falls linearly to zero over the last prefix, so a
    checkpoint at `n` of `N` simulations is taken at `1 - n / N` of the
    starting rate. `validation` is the size of the validation set that
    chooses the checkpoint, the first simulations of the validation round.
    """
    *earlier, last = [int(n) for n in prefixes]

    def rate(n: int) -> str:
        return f"{round(100 * (1 - n / last))}%"

    first = earlier[0] if earlier else last
    penultimate = earlier[-1] if earlier else last
    listed = ", ".join(f"{n:,}" for n in earlier)
    return {
        "simulations": f"{last:,}",
        "checkpoints": f"{listed} and {last:,}" if earlier else f"{last:,}",
        "first": f"{first:,}",
        "first_rate": rate(first),
        "penultimate": f"{penultimate:,}",
        "penultimate_rate": rate(penultimate),
        **({"validation": f"{validation:,}"} if validation else {}),
    }


def _loss(record: Mapping[str, Any] | None) -> str:
    """Return a selection's validation loss to four decimals, or pending."""
    if not record or record.get("held_out_loss") is None:
        return PENDING
    return f"{float(record['held_out_loss']):.4f}"


def reported_summary(
    record: Mapping[str, Any] | None, size: str = "n"
) -> dict[str, str]:
    """Return a run's reported checkpoint as the paper quotes it.

    `record` is the run's selection (`nowcastfoundation.selection`); the
    checkpoint is given by its `size`, `n` (simulations) or `steps`,
    with its validation loss; both pending before it is selected.
    """
    key = "reported" if size == "n" else f"reported_{size}"
    value = f"{int(record[size]):,}" if record and record.get(size) else PENDING
    return {key: value, "reported_loss": _loss(record)}


def write_summary(
    path: Path,
    mode: str,
    studies: Mapping[str, dict],
    finetuned: str | None = None,
    realdata_after: str | None = None,
    prefixes: Sequence[int] = (),
    selections: Mapping[str, Mapping[str, Any]] | None = None,
    validation: int | None = None,
    recipe: Mapping[str, str] | None = None,
) -> None:
    """Write every study's numbers as Quarto metadata under `results`.

    `prefixes` are the final run's checkpoints, in simulations; the paper
    quotes them, the learning rate at the first and last but one and the
    validation set's size, `validation` (`training_summary`), under
    `training`.

    `selections` are the selection records of the final run (`finetuned`)
    and the real-data runs (`realdata`, `realdata_finetuned`): each
    reports its checkpoint with the lowest validation loss
    (`reported_summary`), under `training` by simulations and under a
    real-data run's name by steps.

    `realdata_after` is the last BDBV release the real-data model trained
    on, quoted by the SI.
    `recipe` is the reported checkpoint's block limit and precision
    (`finetuned_recipe`), under `recipe`, pending without one.
    `finetuned` is the fine-tuned checkpoint the `_ft` models loaded, or
    `pending` while the final run has published none.
    A study the run leaves out has no entry: the text quotes its numbers
    only in the sections it hides then.
    """
    pin = finetuned or PENDING
    chosen = selections or {}
    training = (
        {
            **training_summary(prefixes, validation),
            **reported_summary(chosen.get("finetuned")),
        }
        if prefixes
        else {}
    )
    doc = {
        "results": {
            "mode": mode,
            "finetuned": pin,
            "realdata_after": realdata_after or PENDING,
            **{
                run: reported_summary(chosen.get(run), "steps")
                for run in ("realdata", "realdata_finetuned")
            },
            "recipe": dict(
                recipe or {"block_limit": PENDING, "precision": PENDING}
            ),
            **({"training": training} if training else {}),
            **studies,
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
