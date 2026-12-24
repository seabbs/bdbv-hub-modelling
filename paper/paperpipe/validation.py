"""Each checkpoint's WIS on its run's validation simulations.

A fine-tuning run's checkpoints are scored on the run's validation
simulations as the paper scores its studies: the synthetic runner's
forecasts (`scripts/run_synthetic.py`) of the validation seeds by the
checkpoint (`foundation`) and by zero-shot Chronos-3
(`foundation_zeroshot`), read, given their truth and scored by the
paper's own steps (`paperpipe.studies`, `paperfigs.truth`,
`paperfigs.scores`). The rows give the WIS, the WIS relative to
zero-shot and the 50% and 90% coverage of each checkpoint on every
horizon, the nowcasts and the forecasts to four weeks, by level and over
all levels. They are for reporting and the checkpoint curves; the
reported checkpoint is chosen by validation loss alone
(`nowcastfoundation.selection`). The paper's held-out test seeds are
never scored here (`check_seeds`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Final

import pandas as pd

from paperfigs.schema import DEFAULT_TARGETS
from paperfigs.scores import (
    PART_COLUMNS,
    relative_scores,
    score_forecasts,
    summarise_scores,
)
from paperfigs.truth import attach_truth, rolling_truth
from paperpipe.studies import Sources, load_data, run_forecasts

__all__ = [
    "BASE",
    "COLUMNS",
    "HORIZON_PARTS",
    "TARGET",
    "TUNED",
    "check_seeds",
    "score_file",
    "synthetic_level",
    "validation_rows",
]

BASE: Final = "foundation_zeroshot"
"""Zero-shot Chronos-3, the reference each checkpoint is relative to."""

TUNED: Final = "foundation"
"""The fine-tuned model, loading the checkpoint scored."""

WALK: Final = "randomwalknowcast"
"""The random walk nowcast, the baseline of the case studies' scores."""

TARGET: Final = DEFAULT_TARGETS["synthetic"]
"""The target scored: the weekly totals, as the paper's main results."""

FORECAST_DAYS: Final = 28
"""The forecasts are scored to four weeks after the nowcast date."""

HORIZON_PARTS: Final[dict[str, Callable[[pd.Series], pd.Series]]] = {
    "all": lambda h: h <= FORECAST_DAYS,
    "nowcast": lambda h: h <= 0,
    "forecast": lambda h: (h > 0) & (h <= FORECAST_DAYS),
}
"""The parts of the horizons, in days from the nowcast date, as the paper
and the dashboard split them (`nowcasteval.labels.HORIZON_PARTS`)."""

COLUMNS: Final = (
    "run",
    "checkpoint",
    "outbreaks",
    "model",
    "horizons",
    "level",
    "n",
    "wis",
    "rel_wis",
    "rel_wis_walk",
    "rel_log_wis_walk",
    "coverage_50",
    "coverage_90",
    "log_wis",
    *PART_COLUMNS,
)
"""The validation score table's columns. `rel_wis` is relative to `BASE`,
`rel_wis_walk` and, on the log scale, `rel_log_wis_walk` to `WALK`, each on
the forecasts a model shares with it. `log_wis` is the WIS on the log
scale, and `PART_COLUMNS` the parts of the WIS on each scale."""


def synthetic_level(location: str) -> str:
    """Return a synthetic series' level from its hub code.

    The code follows the outbreak (`<outbreak>_<code>`,
    `paperdata.synthetic_runner.hub_codes`): the country `CD`, a place
    `CD-01`, an age group `CD-A1` or an age group of a place `CD-01-A1`.
    """
    code = location.rsplit("_", 1)[-1]
    parts = code.split("-")[1:]
    if not parts:
        return "national"
    if len(parts) == 2:
        return "places by age"
    return "age groups" if parts[0].startswith("A") else "places"


def check_seeds(seeds: Iterable[int], held_out: Iterable[int]) -> None:
    """Raise if any of `seeds` is one of the paper's held-out test seeds."""
    clash = sorted(set(seeds) & set(held_out))
    if clash:
        raise ValueError(
            "The validation scores never read the held-out test seeds: "
            + ", ".join(str(s) for s in clash)
        )


def score_file(forecasts: Path, seeds: Sequence[int]) -> pd.DataFrame:
    """Return the scores of the synthetic runner's weekly totals of `seeds`.

    As the paper's `data`, `forecasts`, `truth` and `scores` steps score
    the synthetic study, from the runner's file and the observations and
    factors beside it. Only the study's default target (`TARGET`, the
    weekly totals): the runner also forecasts a few outbreaks under
    further data aggregations, which would otherwise be pooled in.
    """
    sources = Sources(synthetic_forecasts=forecasts)
    obs, locations = load_data("synthetic", seeds, sources=sources)
    fc = run_forecasts("synthetic", seeds, sources=sources, source="real")
    obs = obs.loc[obs["target"] == TARGET]
    fc = fc.loc[fc["target"] == TARGET]
    delays = locations.set_index("location")["delay_days"].astype(int)
    return score_forecasts(attach_truth(fc, rolling_truth(obs, delays)))


def _summary(scores: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Return the WIS, coverage and n of each model by `by`."""
    names = {"score": "wis", "log_score": "log_wis"}
    out = summarise_scores(scores, by=by).rename(columns=names)
    parts = [c for c in PART_COLUMNS if c in scores]
    if parts:
        keys = ["model", *by]
        means = scores.groupby(keys, observed=True)[parts].mean()
        out = out.merge(means.reset_index(), on=keys, how="left")
    rel = relative_scores(scores, by=by, baseline=BASE)
    out = out.merge(
        rel[["model", *by, "rel_score"]], on=["model", *by], how="left"
    )
    out = out.rename(columns={"rel_score": "rel_wis"})
    if not (scores["model"] == WALK).any():
        nan = float("nan")
        return out.assign(rel_wis_walk=nan, rel_log_wis_walk=nan)
    walk = relative_scores(scores, by=by, baseline=WALK)
    names = {"rel_score": "rel_wis_walk", "rel_log_score": "rel_log_wis_walk"}
    walk = walk.rename(columns=names)
    return out.merge(
        walk[["model", *by, *names.values()]], on=["model", *by], how="left"
    )


def validation_rows(
    tuned: pd.DataFrame,
    base: pd.DataFrame,
    run: str,
    checkpoint: str,
    outbreaks: int,
    references: Sequence[pd.DataFrame] = (),
) -> pd.DataFrame:
    """Return a checkpoint's and zero-shot's validation score rows.

    Parameters
    ----------
    tuned, base : pandas.DataFrame
        The checkpoint's (`TUNED`) and zero-shot's (`BASE`) scores
        (`score_file`) on the same validation simulations.
    run, checkpoint : str
        The run and the checkpoint's label, `n<N>`.
    outbreaks : int
        The simulations the checkpoint was fine-tuned on.
    references : sequence of pandas.DataFrame
        Further untuned models' scores on the same simulations, such as
        zero-shot on the random walk nowcast, each relative to `BASE`.

    Returns
    -------
    pandas.DataFrame
        `COLUMNS`: by part of the horizons and by level (`all` over the
        levels), zero-shot and each reference as checkpoint `zero-shot`
        at 0 simulations.
    """
    scores = pd.concat([tuned, base, *references], ignore_index=True)
    scores = scores.assign(level=scores["location"].map(synthetic_level))
    parts = []
    for part, keep in HORIZON_PARTS.items():
        rows = scores.loc[keep(scores["horizon"])]
        if rows.empty:
            continue
        by_level = _summary(rows, ["level"])
        overall = _summary(rows.assign(level="all"), ["level"])
        parts.append(
            pd.concat([overall, by_level], ignore_index=True).assign(
                horizons=part
            )
        )
    out = pd.concat(parts, ignore_index=True)
    zero = out["model"] != TUNED
    out["checkpoint"] = checkpoint
    out.loc[zero, "checkpoint"] = "zero-shot"
    out["outbreaks"] = 0
    out.loc[~zero, "outbreaks"] = outbreaks
    out["run"] = run
    return out.reindex(columns=list(COLUMNS))
