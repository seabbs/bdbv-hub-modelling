r"""Score quantile and sample forecasts in the paper schema.

Scores follow scoringutils' defaults, and `tests/test_scoringutils.py`
checks them against scoringutils 2.2 on a fixed fixture.

Quantile forecasts (`metric` is `wis`):

- **WIS** (Bracher et al. 2021) from the shared scorer's `wis_quantile`
  on the central intervals the levels make, plus the median:
  $\frac{1}{K + 1/2}\left(\frac{1}{2}|y - m|
  + \sum_k \frac{\alpha_k}{2} \text{IS}_{\alpha_k}\right)$,
  with its split into dispersion, overprediction and underprediction
  (`WIS_PARTS`), which sum to it.
- **Bias** as scoringutils' `bias_quantile`: below the median,
  $1 - 2\max\{\tau : q_\tau \le y\}$; above it,
  $1 - 2\min\{\tau : q_\tau \ge y\}$; zero at the median.

Sample forecasts are scored on their quantiles by default
(`samples="wis"`, `metric` is `wis`): the WIS and its parts of their
linear sample quantiles at the shared scorer's `QUANTILE_LEVELS`, the 23
hub levels, as `evaluation.checkpoint` scores them. With `samples="crps"`
(`metric` is `crps`), for the SI:

- **CRPS** from the shared scorer's `crps_ensemble` (scoringrules'
  `crps_ensemble`) with the `fair` estimator
  (Ferro 2014), $\frac{1}{m}\sum_i |x_i - y| -
  \frac{1}{2m(m - 1)}\sum_{i \ne j} |x_i - x_j|$, whose expectation does
  not depend on the number of draws $m$. Hub teams give 100 draws and our
  models 1,000, and the `nrg` form, $E|X - y| - E|X - X'|/2$ over the
  empirical distribution, overstates the score by $E|X - X'|/(2m)$.
  `crps_estimator="nrg"` gives scoringRules' `crps_sample`, which
  scoringutils calls, for the parity test.
- **Bias** as scoringutils' `bias_sample`. For counts it is
  $1 - (P(X \le y) + P(X \le y - 1))$, otherwise $1 - 2P(X \le y)$.
  Whether a study forecasts counts is set in `STUDY_COUNTS`; scoringutils
  instead checks whether every value passed is an integer, which agrees
  on an all-integer table.

Both forms:

- **Log score**: the same score after `log1p` of the forecast and truth
  (scoringutils' `log_shift` with offset 1; Bosse et al. 2023).
- **Coverage** of central intervals, bounds included: 50% and 90%, or 50%
  and 95% for the German study (`STUDY_COVERAGE`). A
  sample forecast's bounds are its linear (type 7) sample quantiles, as
  scoringutils makes them; a quantile forecast without the levels gets a
  missing coverage.

Positive bias means overprediction. `relative_scores` divides a model's
mean score by the study baseline's mean score on the forecasts both made.
`pairwise_scores` gives each model's pairwise relative skill, as
scoringutils' `get_pairwise_comparisons` (`nowcasteval.scoring.pairwise_skill`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from nowcasteval.scoring import (
    QUANTILE_LEVELS,
    crps_ensemble,
    pairwise_skill,
    wis_quantile,
)

from paperfigs.schema import DEFAULT_STRATUM, FORECAST_KEYS

__all__ = [
    "SCORE_COLUMNS",
    "STUDY_BASELINES",
    "STUDY_COUNTS",
    "STUDY_COVERAGE",
    "WIS_PARTS",
    "common_rows",
    "coverage_column",
    "coverage_columns",
    "forecast_share",
    "metric_of",
    "pairwise_scores",
    "relative_scores",
    "score_forecasts",
    "shared_forecasts",
    "summarise_scores",
]

STUDY_BASELINES: Final[dict[str, str]] = {
    "synthetic": "randomwalknowcast",
    "germany": "randomwalknowcast",
    "ebola": "randomwalknowcast",
}
"""Reference model for relative scores in each study: the random walk
nowcast in every study, for every target. The hubs' own baselines are
scored as any other model, so they appear in the pairwise tables."""

STUDY_COVERAGE: Final[dict[str, tuple[float, ...]]] = {
    "synthetic": (0.5, 0.9),
    "germany": (0.5, 0.95),
    "ebola": (0.5, 0.9),
}
"""Central interval widths scored for coverage in each study.

The German hub's quantiles stop at 0.025 and 0.975 with no 0.05 or 0.95,
so it reports 95% rather than 90% coverage.
"""

STUDY_COUNTS: Final[dict[str, bool]] = {
    "synthetic": True,
    "germany": True,
    "ebola": True,
}
"""Whether each study forecasts counts, which sets the sample bias form.

This is a study setting rather than a check of the values, so a
forecast's bias does not depend on which other models are scored with it.
"""

SCORE_COLUMNS: Final = ("score", "log_score", "bias")
"""Score columns written by `score_forecasts`, beside `metric` and the
`coverage_<width>` columns."""

WIS_PARTS: Final = ("dispersion", "overprediction", "underprediction")
"""WIS's parts (Bracher et al. 2021), which sum to it."""

PART_COLUMNS: Final = (*WIS_PARTS, *(f"log_{p}" for p in WIS_PARTS))
"""The parts of `score` and `log_score`, missing for CRPS rows."""

SAMPLE_METRICS: Final = ("wis", "crps")
"""How `score_forecasts` scores sample forecasts."""

_MATCH: Final = (
    "location",
    "stratum",
    "origin_date",
    "target_date",
    "horizon",
)


def coverage_column(width: float) -> str:
    """Return the column name for a coverage width, such as `coverage_90`."""
    return f"coverage_{round(width * 100):d}"


def _by_width(columns) -> list[str]:
    """Return the coverage columns among `columns`, narrowest first."""
    cols = [c for c in columns if c.startswith("coverage_")]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def coverage_columns(scores: pd.DataFrame) -> list[str]:
    """Return the coverage columns with any value, narrowest first."""
    return [c for c in _by_width(scores.columns) if scores[c].notna().any()]


# --------------------------------------------------------------------------
# Quantile forecasts
# --------------------------------------------------------------------------


def _wis_parts(
    q: np.ndarray, levels: np.ndarray, y: np.ndarray
) -> dict[str, np.ndarray]:
    """WIS and its parts, natural and log scale, from the shared scorer."""
    nat = wis_quantile(y, q, levels)
    log = wis_quantile(np.log1p(y), np.log1p(q), levels)
    out = {"score": nat["wis"], "log_score": log["wis"]}
    for p in WIS_PARTS:
        out[p] = nat[p]
        out[f"log_{p}"] = log[p]
    return out


def _bias_quantile(
    q: np.ndarray, levels: np.ndarray, y: np.ndarray
) -> np.ndarray:
    med = q[:, np.isclose(levels, 0.5)][:, 0]
    below = np.where(q <= y[:, None], levels, 0.0).max(axis=1)
    above = np.where(q >= y[:, None], levels, 1.0).min(axis=1)
    out = np.where(y < med, 1 - 2 * below, 1 - 2 * above)
    return np.where(y == med, 0.0, out)


def _coverage_quantile(
    q: np.ndarray, levels: np.ndarray, y: np.ndarray, width: float
) -> np.ndarray:
    lo = np.isclose(levels, (1 - width) / 2)
    hi = np.isclose(levels, (1 + width) / 2)
    if not (lo.any() and hi.any()):
        return np.full(y.shape, np.nan)
    return ((q[:, lo][:, 0] <= y) & (y <= q[:, hi][:, 0])).astype(float)


def _score_quantile_block(
    block: pd.DataFrame, widths: tuple[float, ...]
) -> pd.DataFrame:
    """Score quantile forecasts that share one set of levels."""
    wide = block.pivot_table(
        index=[*FORECAST_KEYS, "truth"],
        columns="quantile_level",
        values="value",
    )
    levels = wide.columns.to_numpy(dtype=float)
    q = wide.to_numpy(dtype=float)
    out = wide.index.to_frame(index=False)
    y = out["truth"].to_numpy(dtype=float)
    out["metric"] = "wis"
    for name, value in _wis_parts(q, levels, y).items():
        out[name] = value
    out["bias"] = _bias_quantile(q, levels, y)
    for w in widths:
        out[coverage_column(w)] = _coverage_quantile(q, levels, y, w)
    return out


# --------------------------------------------------------------------------
# Sample forecasts
# --------------------------------------------------------------------------


CRPS_ESTIMATOR = "fair"
"""scoringrules' CRPS estimator for sample forecasts; `nrg` is
scoringutils'."""


def _bias_sample(x: np.ndarray, y: np.ndarray, counts: bool) -> np.ndarray:
    below = (x < y[:, None]).mean(axis=1)
    equal = (x == y[:, None]).mean(axis=1)
    if counts:
        # P(X <= y) + P(X <= y - 1) for integers.
        return 1 - (2 * below + equal)
    return 1 - 2 * (below + equal)


def _coverage_sample(x: np.ndarray, y: np.ndarray, width: float) -> np.ndarray:
    lo, hi = np.quantile(x, [(1 - width) / 2, (1 + width) / 2], axis=1)
    return ((lo <= y) & (y <= hi)).astype(float)


def _score_sample_block(
    block: pd.DataFrame,
    widths: tuple[float, ...],
    counts: bool,
    estimator: str = CRPS_ESTIMATOR,
    samples: str = "wis",
) -> pd.DataFrame:
    """Score sample forecasts that share one number of samples.

    `samples="wis"` scores their quantiles at `QUANTILE_LEVELS`;
    `samples="crps"` scores the draws by the CRPS.
    """
    keys = list(FORECAST_KEYS)
    ordered = block.sort_values([*keys, "sample_id"])
    first = ordered.drop_duplicates(keys)
    out = first.loc[:, [*keys, "truth"]].reset_index(drop=True)
    x = ordered["value"].to_numpy(dtype=float).reshape(len(out), -1)
    y = out["truth"].to_numpy(dtype=float)
    if samples == "wis":
        q = np.quantile(x, QUANTILE_LEVELS, axis=1).T
        out["metric"] = "wis"
        for name, value in _wis_parts(q, QUANTILE_LEVELS, y).items():
            out[name] = value
    else:
        out["metric"] = "crps"
        out["score"] = crps_ensemble(y, x, estimator)
        out["log_score"] = crps_ensemble(np.log1p(y), np.log1p(x), estimator)
    out["bias"] = _bias_sample(x, y, counts)
    for w in widths:
        out[coverage_column(w)] = _coverage_sample(x, y, w)
    return out


# --------------------------------------------------------------------------
# Scoring and summaries
# --------------------------------------------------------------------------


def _blocks(df: pd.DataFrame, column: str) -> list[pd.DataFrame]:
    """Split forecasts into blocks with the same levels or sample ids."""
    g = df.groupby(list(FORECAST_KEYS), sort=False)[column]
    # One signature per forecast, spread to its rows by group number. The
    # signature is the sorted tuple itself, so blocks match exactly.
    per = pd.factorize(g.agg(lambda v: tuple(sorted(v))))[0]
    sig = per[g.ngroup().to_numpy()]
    return [b for _, b in df.groupby(sig, sort=False)]


def score_forecasts(
    forecasts: pd.DataFrame,
    coverage: tuple[float, ...] | None = None,
    counts: bool | None = None,
    crps_estimator: str = CRPS_ESTIMATOR,
    samples: str = "wis",
) -> pd.DataFrame:
    """Score each forecast with a known truth.

    Quantile forecasts get the WIS. Sample forecasts get the WIS of their
    quantiles at `QUANTILE_LEVELS`, or the CRPS with `samples="crps"`.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Forecasts in the schema of `paper/schema.md`.
    coverage : tuple of float, optional
        Central interval widths to score coverage for. Defaults to
        `STUDY_COVERAGE` for each study.
    counts : bool, optional
        Whether sample forecasts are of counts, which picks the bias form.
        Defaults to `STUDY_COUNTS` for each study.
    crps_estimator : str
        scoringrules' CRPS estimator for sample forecasts: `fair`, whose
        expectation does not depend on the number of draws, or `nrg`,
        scoringutils' form.
    samples : str
        `wis` or `crps`, how sample forecasts are scored.

    Returns
    -------
    pandas.DataFrame
        One row per forecast: the key columns, `truth`, `metric` (`wis`
        or `crps`), `SCORE_COLUMNS`, `PART_COLUMNS` (missing for CRPS
        rows) and a `coverage_<width>` column per
        width, such as `coverage_90`. A study's row is missing for a width
        it does not score. Forecasts with missing truth are dropped.
    """
    if samples not in SAMPLE_METRICS:
        raise ValueError(f"samples must be one of {SAMPLE_METRICS}.")
    keys = list(FORECAST_KEYS)
    df = forecasts.loc[forecasts["truth"].notna()]
    if "stratum" not in df.columns:
        df = df.assign(stratum=DEFAULT_STRATUM)
    parts = []
    for study, one in df.groupby("study", sort=False):
        widths = coverage or STUDY_COVERAGE[str(study)]
        is_count = STUDY_COUNTS[str(study)] if counts is None else counts
        is_q = one["quantile_level"].notna()
        parts += [
            _score_quantile_block(b, widths)
            for b in _blocks(one[is_q], "quantile_level")
        ]
        parts += [
            _score_sample_block(b, widths, is_count, crps_estimator, samples)
            for b in _blocks(one[~is_q], "sample_id")
        ]
    columns = [*keys, "truth", "metric", *SCORE_COLUMNS, *PART_COLUMNS]
    if not parts:
        return pd.DataFrame(columns=columns)
    out = pd.concat(parts, ignore_index=True)
    out = out.reindex(columns=[*columns, *_by_width(out.columns)])
    return out.sort_values(keys, ignore_index=True)


def summarise_scores(
    scores: pd.DataFrame, by: Sequence[str] = ()
) -> pd.DataFrame:
    """Return the mean of each score by study, model and `by`.

    Parameters
    ----------
    scores : pandas.DataFrame
        Output of `score_forecasts`.
    by : sequence of str
        Further columns to group by, such as `horizon`.

    Returns
    -------
    pandas.DataFrame
        Mean scores and coverage, the `metric` and the number of
        forecasts, `n`.
    """
    group = ["study", "model", "metric", *by]
    g = scores.groupby(group, observed=True)
    out = g[[*SCORE_COLUMNS, *coverage_columns(scores)]].mean()
    out["n"] = g.size()
    return out.reset_index()


def metric_of(scores: pd.DataFrame) -> str:
    """Return the one metric in `scores`, `wis` or `crps`.

    Raises
    ------
    ValueError
        If the scores mix metrics.
    """
    metrics = scores["metric"].unique()
    if len(metrics) != 1:
        raise ValueError(f"Scores mix metrics: {', '.join(metrics)}.")
    return str(metrics[0])


def relative_scores(
    scores: pd.DataFrame,
    by: Sequence[str] = (),
    baseline: str | None = None,
) -> pd.DataFrame:
    """Divide each model's mean score by the baseline's on matched rows.

    Parameters
    ----------
    scores : pandas.DataFrame
        Output of `score_forecasts`.
    by : sequence of str
        Columns to group by beyond study and model, such as `location`.
    baseline : str, optional
        The reference model. Defaults to `STUDY_BASELINES` for each study.

    Returns
    -------
    pandas.DataFrame
        `study`, `model`, `by`, `rel_score`, `rel_log_score` and `n`, the
        number of matched forecasts. The baseline scores 1. For WIS,
        `rel_<part>` and `rel_log_<part>` give each of `WIS_PARTS` over the
        baseline's WIS, so they sum to `rel_score` and `rel_log_score`.

    Raises
    ------
    ValueError
        If a study's baseline has no scores.
    """
    parts = []
    for study, sc in scores.groupby("study", sort=False):
        ref = baseline or STUDY_BASELINES[str(study)]
        parts.append(_relative_one(sc, by, ref))
    return pd.concat(parts, ignore_index=True)


def _relative_one(
    scores: pd.DataFrame, by: Sequence[str], baseline: str
) -> pd.DataFrame:
    base = scores.loc[scores["model"] == baseline]
    if base.empty:
        raise ValueError(f"No scores for the baseline {baseline}.")
    match = ["study", *_MATCH]
    base = base.loc[:, [*match, "score", "log_score"]].rename(
        columns={"score": "base", "log_score": "base_log"}
    )
    paired = scores.merge(base, on=match, how="inner")
    group = ["study", "model", *by]
    g = paired.groupby(group, observed=True)
    parts = [c for c in PART_COLUMNS if c in paired and paired[c].notna().all()]
    sums = g[["score", "log_score", "base", "base_log", *parts]].sum()
    out = pd.DataFrame(
        {
            "rel_score": sums["score"] / sums["base"],
            "rel_log_score": sums["log_score"] / sums["base_log"],
            "n": g.size(),
        }
    )
    for c in parts:
        out[f"rel_{c}"] = (
            sums[c] / sums["base_log" if c.startswith("log_") else "base"]
        )
    return out.reset_index()


def pairwise_scores(
    scores: pd.DataFrame,
    by: Sequence[str] = (),
    baseline: str | None = None,
) -> pd.DataFrame:
    """Return each model's pairwise relative skill on both scales.

    Each pair of models is compared on the forecasts both made, and a
    model's skill is the geometric mean of its ratios against every model,
    scaled to the baseline's (`nowcasteval.scoring.pairwise_skill`), so
    models that forecast different targets and places are compared
    through the others.

    Parameters
    ----------
    scores : pandas.DataFrame
        Output of `score_forecasts`.
    by : sequence of str
        Columns to compare within beyond study, such as `horizon`.
    baseline : str, optional
        The reference model. Defaults to `STUDY_BASELINES` for each study.

    Returns
    -------
    pandas.DataFrame
        `study`, `model`, `by`, `pair_score` and `pair_log_score`, the
        skill on the natural and log scales. The baseline scores 1.
    """
    parts = []
    for study, sc in scores.groupby("study", sort=False):
        ref = baseline or STUDY_BASELINES[str(study)]
        skill = pairwise_skill(
            sc,
            ref,
            by=list(by),
            metrics=("score", "log_score"),
            match_on=_MATCH,
            rounds="origin_date",
        )
        parts.append(
            skill.assign(study=study).rename(
                columns={
                    "relative_score": "pair_score",
                    "relative_log_score": "pair_log_score",
                }
            )[["study", "model", *by, "pair_score", "pair_log_score"]]
        )
    return pd.concat(parts, ignore_index=True)


def common_rows(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Keep the forecasts every model made, as the German hub scored.

    Wolffram et al. (2023) compare mean WIS and relative WIS on the
    targets every model covers. A forecast is a study, location, stratum,
    origin, target date and horizon.

    Parameters
    ----------
    scores : pandas.DataFrame
        Output of `score_forecasts`.

    Returns
    -------
    tuple of pandas.DataFrame and pandas.Series
        The rows of the forecasts every model made, and the number of
        forecasts any model made that each model did not.
    """
    key = ["study", *_MATCH]
    n_models = scores["model"].nunique()
    made = scores.groupby(key, observed=True)["model"].nunique()
    every = made.loc[made == n_models].index
    keys = pd.MultiIndex.from_frame(scores[key])
    kept = scores.loc[keys.isin(every)]
    per_model = scores.groupby("model", observed=True).size()
    missing = (len(made) - per_model).rename("missing")
    return kept, missing


def shared_forecasts(scores: pd.DataFrame, reference: str) -> pd.Series:
    """Count each model's forecasts the reference also made.

    The pairwise comparison against the reference rests on these.

    Parameters
    ----------
    scores : pandas.DataFrame
        Output of `score_forecasts`.
    reference : str
        The reference model.

    Returns
    -------
    pandas.Series
        Shared forecasts by model.
    """
    key = ["study", *_MATCH]
    ref = scores.loc[scores["model"] == reference, key].drop_duplicates()
    shared = scores.merge(ref, on=key, how="inner")
    out = shared.groupby("model", observed=True).size()
    models = scores["model"].unique()
    return out.reindex(models, fill_value=0).rename("shared")


def forecast_share(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Return the share of the study's forecasts each model made.

    A study's expected forecasts are every location, stratum, origin,
    target and horizon any model forecast. A model that skips some, such
    as a random walk that skips flat series, scores only on the rest, so
    its share shows how much of the study its scores cover.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        Forecasts in the schema.

    Returns
    -------
    pandas.DataFrame
        `study`, `model`, `made`, `expected`, `missing` and `share`.
    """
    keys = [k for k in FORECAST_KEYS if k != "model"]
    df = forecasts
    if "stratum" not in df.columns:
        df = df.assign(stratum=DEFAULT_STRATUM)
    made = df.drop_duplicates([*keys, "model"])
    expected = made.drop_duplicates(keys).groupby("study").size()
    out = made.groupby(["study", "model"]).size().rename("made").reset_index()
    out["expected"] = out["study"].map(expected)
    out["missing"] = out["expected"] - out["made"]
    out["share"] = out["made"] / out["expected"]
    return out
