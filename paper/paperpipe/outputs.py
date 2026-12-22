"""Figures and score tables for the main text and the SI, per study.

`FIGURES` names each study's figures. The `results` and `hub` figures go
in the main text and the rest in the SI. The main figures show the models
of the `nowcasts` config and score on quantiles by WIS, but for the Ebola
`hub` figure, which scores the draws by the fair CRPS as the hub's teams
submit trajectories; the SI's `si-results-crps` does the same for every
model of ours. `score_tables` writes the relative scores overall and by
horizon and location, split by half where the study has a held-out
split, and for the synthetic study the grid of scenario factors. Every
table is shown in the SI.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from nowcasteval.labels import model_label
from nowcastgermany.data import STATES

from paperfigs.checkpoints import (
    ABLATIONS,
    ablation_model,
    drop_ablations,
    drop_checkpoints,
    drop_real_data,
)
from paperfigs.factors import factor_label
from paperfigs.joint import (
    pairwise_joint,
    place_energy,
    relative_joint_scores,
)
from paperfigs.nowcasts import (
    PLACE_RULE,
    other_places,
    ours_first,
    pick_origins,
    pick_outbreaks,
    pick_places,
    place_models,
)
from paperfigs.overlay import nowcast_overlay
from paperfigs.periods import add_period
from paperfigs.plots import (
    DAILY,
    HUB_TARGETS,
    rows_of_target,
    si_place_dots,
    si_scores_by_factor,
    si_scores_by_location_horizon,
    si_wis_over_time,
)
from paperfigs.results import (
    hub_results,
    ours_results,
    pick_shown,
    shared_origins,
)
from paperfigs.rows import (
    CHUNKS,
    DEVELOPMENT,
    HUB_OURS,
    OURS,
    VARIANTS,
    hub_figure,
    hub_models,
    joint_figure,
    label_chunks,
    location_level,
    ours_figure,
    round_cover,
    shown_chunks,
)
from paperfigs.schema import DEFAULT_TARGETS
from paperfigs.scores import (
    STUDY_BASELINES,
    pairwise_scores,
    relative_scores,
    summarise_scores,
)
from paperfigs.style import model_order, save_figure, theme
from paperfigs.truth import attach_truth
from paperpipe.meta import DUMMY_LABEL

__all__ = [
    "DEVELOPMENT_FILES",
    "FAIR_STUDIES",
    "FIGURES",
    "JOINT_STUDIES",
    "MAIN_TABLES",
    "SI_TABLES",
    "STUDY_SI_TABLES",
    "ablation_table",
    "figure_names",
    "joint_table",
    "own_rows",
    "real_finetune_combined",
    "real_finetune_table",
    "score_tables",
    "to_markdown",
    "write_figures",
]


def _chunk_figures(study: str) -> tuple[str, ...]:
    """Return the SI figures of a study's chunks, in the main layout."""
    return (
        "si-results-development",
        *(f"si-decomposition-{chunk}" for chunk in CHUNKS[study]),
        "si-variants",
    )


FIGURES: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "synthetic": {
        "main": ("nowcasts", "results"),
        "si": (
            *_chunk_figures("synthetic"),
            "si-nowcasts",
            "si-factors",
            "si-factors-log",
            "si-wis-over-time",
            "si-breakdown",
        ),
    },
    "germany": {
        "main": ("nowcasts", "results", "hub"),
        "si": (
            *_chunk_figures("germany"),
            "si-nowcasts",
            "si-places",
            "si-location-horizon",
            "si-location-horizon-log",
            "si-wis-over-time",
            "si-breakdown",
            "si-results-daily",
            "si-hub-development",
            "si-hub-pairwise",
        ),
    },
    "ebola": {
        "main": ("nowcasts", "results", "hub"),
        "si": (
            *_chunk_figures("ebola"),
            "si-nowcasts",
            "si-places",
            "si-location-horizon",
            "si-location-horizon-log",
            "si-wis-over-time",
            "si-breakdown",
            "si-results-crps",
            "si-hub-development",
            "si-hub-energy",
        ),
    },
}
"""Figure names of each study, for the main text and the SI.

`results` is `paperfigs.results.ours_results` and a case study's `hub`
`paperfigs.results.hub_results`; both show both of the study's chunks
(`paperfigs.rows.CHUNKS`), the second, while it has nothing, a greyed
stand-in drawn from the first in a development build and never in the
paper run. The SI
figures are named for what they show and drawn by `_figures`."""

PLACE_NAMES: Final[dict[str, Mapping[str, str]]] = {"germany": STATES}
"""Display names of the locations the forecast panels show, by study."""

DEVELOPMENT_FILES: Final = ("forecasts", "observations", "truth", "scores")
"""The development build's files a paper run's synthetic figures also
read (`write_figures`)."""

FAIR_STUDIES: Final = ("ebola",)
"""Studies whose samples are also scored by the fair CRPS, for the SI: the
Ebola hub, to compare our models with the hub's submitted trajectories."""

JOINT_STUDIES: Final = ("ebola",)
"""Studies whose sample trajectories are also scored jointly, by the fair
energy score: the Ebola hub, whose submissions are trajectories."""

MAIN_TABLES: Final = ("scores", "breakdown", "scored")
"""Tables of every study written to the main folder: the overall scores,
the key breakdown (`paperpipe.breakdowns.key_breakdown`) and `scored`,
the number of target dates and origin dates with scores, which the
summary quotes; the synthetic study adds `grid`. The paper shows its
tables in the SI."""

SI_TABLES: Final = (
    "scores-by-horizon",
    "scores-by-location",
    "scores-by-level",
    "ablations",
)

STUDY_SI_TABLES: Final[dict[str, tuple[str, ...]]] = {
    "germany": ("real-finetune",),
    "ebola": ("real-finetune",),
}
"""Further SI tables of a study: for Germany, Chronos-3 fine-tuned on the
real data against the simulation-trained model (`real_finetune_table`)."""

REAL_FINETUNE_MODELS: Final = (
    "foundation_zeroshot",
    "foundation",
    "foundation_real",
    "foundation_finetuned_real",
)
"""The Chronos-3 models of the real-data fine-tuning comparison, in the
table's order: zero-shot, fine-tuned on simulations, on real data, and on
simulations then real data."""

REAL_FINETUNE_LABELS: Final = {
    "foundation_finetuned_real": (
        "Fine-tuned on simulations, then real data (reporting triangle)"
    ),
}
"""Names of the comparison's models that `model_label` has none for."""


def figure_names(study: str, part: str) -> tuple[str, ...]:
    """Return the figure names of `study` for `part`, `main` or `si`."""
    return FIGURES[study][part]


def _factors(locations: pd.DataFrame) -> pd.DataFrame:
    return locations.drop(columns="delay_days")


def _national(study: str, forecasts: pd.DataFrame, nowcasts: Mapping) -> str:
    """Return the national location, else the one with most forecast."""
    national = nowcasts.get("national", {}).get(study)
    if national in set(forecasts["location"]):
        return str(national)
    return str(forecasts.groupby("location")["value"].sum().idxmax())


def _place_rows(
    truth: pd.DataFrame,
    places: list[tuple[str, str, str]],
    origins: list[pd.Timestamp],
    nowcasts: Mapping,
) -> list[tuple[pd.Timestamp, str, str, str]]:
    """Return the SI nowcast figure's rows: places picked by the rule.

    Each is drawn at the last origin shown in the main text
    (`paperfigs.nowcasts.pick_places`).
    """
    origin = origins[-1]
    picked = pick_places(
        truth,
        places,
        origin,
        nowcasts.get("place_rule", PLACE_RULE),
        int(nowcasts["seed"]),
    )
    return [(origin, loc, st, title) for loc, st, title in picked]


def own_rows(
    df: pd.DataFrame, study: str, held_out_run: bool = False
) -> pd.DataFrame:
    """Return the rows of the run's own chunks.

    A paper run's own chunks are the held-out ones and a development
    build's the others, and both for a study none of whose chunks is
    held out (`paperfigs.rows.shown_chunks`). Rows without a `chunk`
    column are all the run's own.
    """
    if "chunk" not in df.columns:
        return df
    return df.loc[df["chunk"].isin(shown_chunks(study, held_out_run))]


def _figures(
    study: str,
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    scores: pd.DataFrame,
    locations: pd.DataFrame,
    split: pd.Timestamp | None,
    truth: pd.DataFrame,
    nowcasts: Mapping,
    baseline: str,
    crps_scores: pd.DataFrame | None = None,
    held_out_run: bool = False,
    variant_scores: pd.DataFrame | None = None,
) -> dict[str, Figure]:
    from paperpipe.breakdowns import breakdown_table

    # The figures drawn by chunk show every chunk loaded; the rest show
    # the run's own rows, as the tables do.
    loaded = {
        "forecasts": forecasts,
        "observations": observations,
        "truth": truth,
        "scores": scores,
    }
    forecasts, observations, scores, truth = (
        own_rows(df, study, held_out_run)
        for df in (forecasts, observations, scores, truth)
    )
    # Every target and level, against the random walk nowcast.
    breakdown = breakdown_or_pending(
        breakdown_table(drop_checkpoints(scores), split=split), study
    )
    # The main text and the other SI figures score the hub's target, and
    # the synthetic study its default aggregation (`DEFAULT_TARGETS`).
    hub = HUB_TARGETS.get(study)
    shown_target = hub or DEFAULT_TARGETS[study]
    variants = rows_of_target(
        loaded["scores"] if variant_scores is None else variant_scores,
        shown_target,
    )
    crps = (
        None
        if crps_scores is None
        else rows_of_target(crps_scores, shown_target)
    )
    daily_sc = rows_of_target(scores, DAILY)
    forecasts = rows_of_target(forecasts, shown_target)
    scores = rows_of_target(scores, shown_target)
    observations = rows_of_target(observations, shown_target)
    truth = rows_of_target(truth, shown_target)
    seed = int(nowcasts["seed"])
    models = place_models(
        forecasts["model"].unique(), nowcasts["models"][study]
    )
    # Origins every shown model forecast from, where they share any.
    shown_fc = forecasts.loc[forecasts["model"].isin(models)]
    by_model = shown_fc.groupby("model")["origin_date"].agg(set)
    common = set.intersection(*by_model) if len(by_model) else set()
    pool = (
        shown_fc.loc[shown_fc["origin_date"].isin(common)]
        if common
        else shown_fc
    )
    origins = pick_origins(pool, int(nowcasts["origins"]), seed)
    # Every row figure: the study, the first origin of its second chunk
    # (the German test period, the prospective Ebola rounds) and whether
    # the run is the paper run.
    parts: dict[str, Any] = {
        "study": study,
        "split": split,
        "held_out_run": held_out_run,
    }
    factors = _factors(locations) if study == "synthetic" else None
    main = drop_checkpoints(scores)
    by_chunk = {
        name: rows_of_target(df, shown_target) for name, df in loaded.items()
    }
    chunked = drop_checkpoints(by_chunk["scores"])
    chunked_fc = by_chunk["forecasts"]
    chunked_fc = chunked_fc.loc[chunked_fc["model"].isin(models)]
    none = main.iloc[:0]
    # The same layout in the SI: the development chunks, each chunk with
    # the relative WIS stacked from its parts, and our models' variants.
    extra = {
        f"si-decomposition-{chunk}": ours_figure(
            chunked, chunks=[chunk], style="bars", **parts
        )
        for chunk in CHUNKS[study]
    }
    extra["si-breakdown"] = breakdown
    extra["si-results-development"] = ours_figure(
        chunked, chunks=DEVELOPMENT[study], **parts
    )
    extra["si-variants"] = ours_figure(
        drop_checkpoints(variants), models=VARIANTS, **parts
    )
    if "si-results-crps" in figure_names(study, "si"):
        # The SI's fair views of the draws: every model of ours by the
        # fair CRPS, and the hub's figure jointly over places, by the
        # fair energy score.
        every = model_order(main["model"].unique())
        scored = none if crps is None else drop_checkpoints(crps)
        extra["si-results-crps"] = ours_figure(scored, models=every, **parts)
        extra["si-hub-energy"] = _energy_figure(
            drop_checkpoints(forecasts),
            truth,
            parts,
            run=crps is not None and not crps.empty,
        )
    # Without a shown model's forecasts there is no origin to draw, and
    # the nowcast panels say what they wait on.
    waiting = f"Waiting on forecasts of {', '.join(nowcasts['models'][study])}."

    # Every model overlaid on one series a panel, in the row order of the
    # results figure: a panel per origin of one place, or per place.
    shown = ours_first(models, OURS)

    def by_origin(location: str, stratum: str = "all") -> Figure:
        if not origins:
            return _pending(waiting)
        rows = [(o, location, stratum, f"{o:%-d %b %Y}") for o in origins]
        return nowcast_overlay(
            forecasts, observations, truth, shown, rows, sharey=True
        )

    def by_place(places: list[tuple[str, str, str]]) -> Figure:
        if not origins:
            return _pending(waiting)
        rows = _place_rows(truth, places, origins, nowcasts)
        return nowcast_overlay(forecasts, observations, truth, shown, rows)

    # The main results: each shown model's forecasts of a few series at a
    # few dates of each chunk, over the comparison of our models.
    series = pick_shown(
        shared_origins(chunked_fc),
        study=study,
        split=parts["split"],
        held_out_run=held_out_run,
        national=nowcasts.get("national", {}).get(study),
        seed=seed,
        n_origins=int(nowcasts["origins"]),
        names=PLACE_NAMES.get(study),
    )
    # Rows for every listed model; one without scores is marked pending.
    rows = ours_first(list(nowcasts["models"][study]), OURS)
    results = ours_results(
        chunked,
        chunked_fc,
        by_chunk["observations"],
        by_chunk["truth"],
        series,
        models=rows or OURS,
        **parts,
    )
    if study == "synthetic":
        # Outbreaks are many, so scores break down by scenario factor.
        # The fine-tune's checkpoints are left out.
        assert factors is not None
        panels_ = pick_outbreaks(
            locations, nowcasts["factors"], int(nowcasts["outbreaks"]), seed
        )
        return extra | {
            "nowcasts": by_origin(panels_[0][0]),
            "results": results,
            "si-nowcasts": by_place(panels_),
            "si-factors": si_scores_by_factor(main, factors, baseline),
            "si-factors-log": si_scores_by_factor(
                main, factors, baseline, col="rel_log_score"
            ),
            "si-wis-over-time": si_wis_over_time(main),
        }
    national = _national(study, forecasts, nowcasts)
    daily = {
        "si-hub-development": hub_figure(
            chunked, chunks=DEVELOPMENT[study], **parts
        )
    }
    if study == "germany":
        daily["si-hub-pairwise"] = hub_figure(
            chunked, method="pairwise", **parts
        )
        daily["si-results-daily"] = ours_figure(
            daily_sc, models=model_order(daily_sc["model"].unique()), **parts
        )
    return (
        extra
        | daily
        | {
            "nowcasts": by_origin(national),
            "results": results,
            "hub": _hub_results(
                study,
                chunked,
                crps,
                forecasts,
                observations,
                truth,
                nowcasts,
                parts,
            ),
            "si-nowcasts": by_place(other_places(forecasts, national)),
            "si-places": si_place_dots(scores, models, baseline),
            "si-location-horizon": si_scores_by_location_horizon(
                scores, baseline, split=split
            ),
            "si-location-horizon-log": si_scores_by_location_horizon(
                scores, baseline, col="rel_log_score", split=split
            ),
            "si-wis-over-time": si_wis_over_time(scores, split=split),
        }
    )


def _hub_results(
    study: str,
    scores: pd.DataFrame,
    crps: pd.DataFrame | None,
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    truth: pd.DataFrame,
    nowcasts: Mapping,
    parts: Mapping[str, Any],
) -> Figure:
    """Return a case study's figure against the hub.

    Germany is scored by WIS, as its hub did. A study in `FAIR_STUDIES`
    is scored by the fair CRPS of the draws, and its scores are empty
    without them. The forecast panels draw the models named by
    `nowcasts.hub_drawn` (the hub's ensemble and ours), at the dates
    they share within each chunk (`paperfigs.results.shared_origins`).
    A model of ours the study lists has a row even without scores,
    marked pending.
    """
    if study in FAIR_STUDIES:
        scores = scores.iloc[:0] if crps is None else drop_checkpoints(crps)
    drawn = list(nowcasts.get("hub_drawn", {}).get(study, []))
    every = drop_checkpoints(forecasts)
    pool = every.loc[every["model"].isin(drawn)]
    shown = pick_shown(
        shared_origins(
            pool,
            study=study,
            split=parts["split"],
            held_out_run=parts["held_out_run"],
        ),
        study=study,
        split=parts["split"],
        held_out_run=parts["held_out_run"],
        national=nowcasts.get("national", {}).get(study),
        seed=int(nowcasts["seed"]),
        n_origins=int(nowcasts["origins"]),
        names=PLACE_NAMES.get(study),
    )
    listed = nowcasts.get("models", {}).get(study, [])
    return hub_results(
        scores,
        every,
        truth,
        shown=shown,
        drawn=drawn,
        observations=observations,
        expected=place_models(listed, HUB_OURS),
        **parts,
    )


def write_figures(
    study: str,
    forecasts: pd.DataFrame,
    observations: pd.DataFrame,
    scores: pd.DataFrame,
    locations: pd.DataFrame,
    main_dir: Path,
    si_dir: Path,
    split: pd.Timestamp | None = None,
    dummy: bool = False,
    *,
    truth: pd.DataFrame,
    nowcasts: Mapping,
    baseline: str,
    crps_scores: pd.DataFrame | None = None,
    held_out_run: bool = False,
    development: Mapping[str, pd.DataFrame] | None = None,
) -> list[Path]:
    """Write a study's figures as `<study>-<name>.png` and return the paths.

    Each figure is also written as a vector `<study>-<name>.pdf` beside
    its PNG, which is not among the returned paths.

    Parameters
    ----------
    study : str
        A key of `FIGURES`.
    forecasts, observations, scores : pandas.DataFrame
        The study's forecasts, observations and scores.
    locations : pandas.DataFrame
        The per-location table from `paperpipe.studies.load_data`.
    main_dir, si_dir : pathlib.Path
        Folders for the main-text and SI figures.
    split : pandas.Timestamp, optional
        First origin date of the study's second chunk, the German test
        period or the prospective Ebola rounds, marked on the figures.
    dummy : bool
        Whether the study ran on dummy data, which labels every figure.
    truth : pandas.DataFrame
        The rolling truth, drawn in the nowcast panels.
    nowcasts : mapping
        Which series, origins and models the nowcast panels show: the
        `nowcasts` block of the workflow config.
    baseline : str
        The model scores are relative to.
    crps_scores : pandas.DataFrame, optional
        `score_forecasts(..., samples="crps")` of the forecasts, for the
        `si-results-crps` of a study in `FAIR_STUDIES`.
    held_out_run : bool
        Whether the run is the paper run, whose results figures show the
        held-out chunks.
    development : mapping, optional
        The development build's `forecasts`, `observations`, `truth` and
        `scores`, for a paper run of the synthetic study, which has no
        date split: its validation simulations. They join the run's own
        rows, each labelled with its chunk, in the figures drawn by
        chunk; the other figures show the run's own rows (`own_rows`).

    Returns
    -------
    list of pathlib.Path
        The figures written.
    """
    dirs = {"main": main_dir, "si": si_dir}
    written = []
    # The figures wait on the run's own scores of the baseline.
    waiting = scores.empty or baseline not in set(scores["model"])
    if development is not None:
        own = dict(
            zip(
                DEVELOPMENT_FILES,
                (forecasts, observations, truth, scores),
                strict=True,
            )
        )
        stacked = {
            name: pd.concat(
                [
                    label_chunks(development[name], study),
                    label_chunks(frame, study, split, held_out_run),
                ],
                ignore_index=True,
            )
            if name in development
            else frame
            for name, frame in own.items()
        }
        forecasts, observations, truth, scores = stacked.values()
    # The ablations appear in their own SI table only
    # (`ablation_table`).
    forecasts = drop_ablations(forecasts)
    scores = drop_ablations(scores)
    if crps_scores is not None:
        crps_scores = drop_ablations(crps_scores)
    # The real-data models appear in their own SI table and with the
    # variants only.
    variant_scores = scores
    forecasts = drop_real_data(forecasts)
    scores = drop_real_data(scores)
    if crps_scores is not None:
        crps_scores = drop_real_data(crps_scores)
    with theme():
        figs = (
            _waiting_figures(study)
            if waiting
            else _figures(
                study,
                forecasts,
                observations,
                scores,
                locations,
                split,
                truth,
                nowcasts,
                baseline,
                crps_scores,
                held_out_run,
                variant_scores,
            )
        )
        for part, folder in dirs.items():
            folder.mkdir(parents=True, exist_ok=True)
            for name in figure_names(study, part):
                path = folder / f"{study}-{name}.png"
                if dummy:
                    _mark_dummy(figs[name])
                save_figure(figs[name], path)
                # A vector copy, which the paper's PDF uses in its place
                # (`vector-figures.lua`).
                save_figure(figs[name], path.with_suffix(".pdf"))
                plt.close(figs[name])
                written.append(path)
    return written


def _energy_figure(
    forecasts: pd.DataFrame,
    truth: pd.DataFrame,
    parts: Mapping[str, Any],
    run: bool,
) -> Figure:
    """Return the hub's figure by the fair energy score over places.

    Of the hub's models and ours of the figure against the hub that give
    sample trajectories, each pair scored on the places both forecast
    (`paperfigs.joint.place_energy`), by chunk. Empty unless `run`.
    """
    study = parts["study"]
    if not run:
        return joint_figure({}, study=study)
    fc = forecasts.loc[forecasts["sample_id"].notna()]
    fc = fc.loc[fc["model"].isin(hub_models(list(fc["model"].unique())))]
    fc = label_chunks(
        attach_truth(fc, truth), study, parts["split"], parts["held_out_run"]
    )
    shown = shown_chunks(study, parts["held_out_run"])
    fc = fc.loc[fc["chunk"].isin(shown)]
    pairs = place_energy(fc)
    chunk = label_chunks(pairs, study, parts["split"], parts["held_out_run"])[
        "chunk"
    ]
    skill = {c: pairwise_joint(pairs.loc[chunk == c], REFERENCE) for c in shown}
    skill["all"] = pairwise_joint(pairs, REFERENCE, by_horizon=False)
    return joint_figure(skill, round_cover(fc), study=study, chunks=shown)


def _waiting_figures(study: str) -> dict[str, Figure]:
    """Return a pending note for each of a study's figures."""
    note = "Waiting on the random walk nowcast's scores."
    names = [*figure_names(study, "main"), *figure_names(study, "si")]
    return {name: _pending(note) for name in names}


def breakdown_or_pending(table: pd.DataFrame, study: str) -> Figure:
    """Return a study's breakdown figure, or what it waits on."""
    from paperfigs.breakdowns import breakdown_figure

    if table.empty:
        return _pending("Waiting on the random walk nowcast's scores.")
    return breakdown_figure(table, study)


def _pending(note: str) -> Figure:
    """Return a small figure that says what it waits on."""
    fig, ax = plt.subplots(figsize=(6, 1.2))
    ax.axis("off")
    ax.text(0.5, 0.5, note, ha="center", va="center")
    return fig


def _mark_dummy(fig: Figure) -> None:
    fig.suptitle(DUMMY_LABEL, color="#b3261e", fontweight="bold")


REFERENCE: Final = "randomwalknowcast"
"""A second reference for the score tables when the baseline is another
model, such as a hub's point-forecast baseline."""


def _table(scores: pd.DataFrame, by: list[str], baseline: str) -> pd.DataFrame:
    keys = ["study", "model", *by]
    if scores.empty or baseline not in set(scores["model"]):
        return pd.DataFrame(columns=keys)
    rel = relative_scores(scores, by=by, baseline=baseline).drop(columns="n")
    pair = pairwise_scores(scores, by=by, baseline=baseline)
    out = (
        summarise_scores(scores, by=by)
        .merge(rel, on=keys, how="left")
        .merge(pair, on=keys, how="left")
    )
    if baseline != REFERENCE and REFERENCE in set(scores["model"]):
        ref = relative_scores(scores, by=by, baseline=REFERENCE)
        ref = ref.drop(columns="n").rename(
            columns={
                "rel_score": f"rel_score_{REFERENCE}",
                "rel_log_score": f"rel_log_score_{REFERENCE}",
            }
        )
        out = out.merge(ref, on=keys, how="left")
    return out


def _scored(scores: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Return the baseline's number of dates and range of horizons scored.

    The baseline is the reference of every relative score. Empty without
    its scores, as the study's other tables are.
    """
    columns = ["target_dates", "origin_dates", "horizon_min", "horizon_max"]
    scores = scores.loc[scores["model"] == baseline]
    if scores.empty:
        return pd.DataFrame(columns=columns)
    values = [
        scores["target_date"].nunique(),
        scores["origin_date"].nunique(),
        int(scores["horizon"].min()),
        int(scores["horizon"].max()),
    ]
    return pd.DataFrame([values], columns=columns)


def panel_grid(locations: pd.DataFrame) -> pd.DataFrame:
    """Each grid factor's levels and their shares of the outbreaks.

    The factors are the non-numeric columns: each simulation's cell.
    """
    cells = _factors(locations).set_index("location")
    names = [
        c for c in cells.columns if not pd.api.types.is_numeric_dtype(cells[c])
    ]
    parts = [
        cells[name]
        .value_counts(normalize=True)
        .rename_axis("level")
        .reset_index(name="share")
        .assign(factor=factor_label(name))
        for name in names
    ]
    return pd.concat(parts, ignore_index=True)[["factor", "level", "share"]]


_level = location_level
"""Each German or Ebola row's level (`paperfigs.rows.location_level`)."""


def real_finetune_table(
    scores: pd.DataFrame,
    split: pd.Timestamp | None,
    after: str | None = None,
) -> pd.DataFrame:
    """Compare Chronos-3 fine-tuned on real data with the other models.

    The real-data models saw the German development half and BDBV up to
    the release `after`, so only the German held-out half (from `split`)
    and BDBV origins after `after` are scored: each model's mean scores
    and coverage overall (`level` `all`) and by level, relative to
    `REFERENCE`, on the forecasts every model shares with it.

    Parameters
    ----------
    scores : pandas.DataFrame
        One study's scores, every model.
    split : pandas.Timestamp or None
        First German held-out origin date.
    after : str, optional
        The last BDBV release trained on; only later origins are kept.
        Without `split` or `after` the table is empty.

    Returns
    -------
    pandas.DataFrame
    """
    keep = scores["model"].isin([REFERENCE, *REAL_FINETUNE_MODELS])
    rows = scores.loc[keep]
    if after is not None:
        rows = rows.loc[rows["origin_date"] > pd.Timestamp(after)]
    elif split is not None:
        rows = rows.loc[rows["origin_date"] >= pd.Timestamp(split)]
    else:
        rows = rows.iloc[0:0]
    if rows.empty or REFERENCE not in set(rows["model"]):
        return pd.DataFrame(columns=["study", "model", "level"])
    rows = rows.assign(level=_level(rows))
    return pd.concat(
        [
            _table(rows, [], REFERENCE).assign(level="all"),
            _table(rows, ["level"], REFERENCE),
        ],
        ignore_index=True,
    )


ABLATION_BASELINE: Final = "foundation"
"""The fine-tuned model, which each ablation is scored relative to."""


def ablation_table(
    scores: pd.DataFrame, split: pd.Timestamp | None
) -> pd.DataFrame:
    """Score each ablation relative to the fine-tuned model.

    Each ablation run's reported checkpoint (`ablation_model`) against the
    fine-tuned model (`ABLATION_BASELINE`) on the forecasts both have,
    split by `period` with a `split`. Empty without any ablation's
    forecasts or the fine-tuned model's.

    Parameters
    ----------
    scores : pandas.DataFrame
        One study's scores, every model.
    split : pandas.Timestamp or None
        First held-out origin date.

    Returns
    -------
    pandas.DataFrame
    """
    models = [ablation_model(a) for a in ABLATIONS]
    present = set(scores["model"])
    if ABLATION_BASELINE not in present or not present & set(models):
        return pd.DataFrame(columns=["study", "model"])
    rows = scores.loc[scores["model"].isin([ABLATION_BASELINE, *models])]
    rows = add_period(rows, split)
    period = ["period"] if split is not None else []
    return _table(rows, period, ABLATION_BASELINE)


REAL_LEVELS: Final = (
    ("national", "national", "National"),
    ("states", "provinces", "States / provinces"),
    ("age groups", "zones", "Age groups / zones"),
)
"""German and BDBV levels shown side by side in the real-data table."""


def real_finetune_combined(
    germany: pd.DataFrame | None, ebola: pd.DataFrame | None
) -> pd.DataFrame:
    """Return the real-data comparison of both case studies as one table.

    One row per model and level (`REAL_LEVELS`), never pooled across
    levels, with each model's score relative to `REFERENCE` on the German
    held-out half and on BDBV rounds after the real-data model's last
    training release. A study without rows yet is blank.
    """

    def cells(rows: pd.DataFrame | None, level: str) -> dict[str, str]:
        if rows is None or rows.empty:
            return {}
        one = rows.loc[rows["level"] == level]
        return {
            str(m): f"{v:.2f}"
            for m, v in zip(one["model"], one["rel_score"], strict=True)
            if pd.notna(v)
        }

    frames = [f for f in (germany, ebola) if f is not None and not f.empty]
    present = {m for f in frames for m in f["model"]}
    models = [m for m in REAL_FINETUNE_MODELS if m in present]
    out = []
    for model in models:
        for de, cd, name in REAL_LEVELS:
            out.append(
                {
                    "Model": model,
                    "Level": name,
                    "German held-out": cells(germany, de).get(model, ""),
                    "BDBV": cells(ebola, cd).get(model, ""),
                }
            )
    return pd.DataFrame(
        out, columns=["Model", "Level", "German held-out", "BDBV"]
    )


PENDING: Final = {
    "germany": "*No held-out forecasts in this run.*\n",
    "ebola": (
        "*Pending: no BDBV round after the last release the real-data "
        "model trained on has truth yet.*\n"
    ),
}
"""What an empty real-data comparison says, by study."""

ABLATIONS_PENDING: Final = (
    "*No ablation forecasts in this run: each ablation waits on its "
    "run's reported checkpoint.*\n"
)
"""What an empty ablation table says."""


def score_tables(
    study: str,
    scores: pd.DataFrame,
    locations: pd.DataFrame,
    main_dir: Path,
    si_dir: Path,
    split: pd.Timestamp | None = None,
    baseline: str | None = None,
    after: str | None = None,
) -> list[Path]:
    """Write a study's score tables as CSV and return the paths.

    Each table has the mean scores, coverage and number of forecasts of
    each model, with `rel_score` and `rel_log_score` relative to the
    study's baseline, and to `REFERENCE` as well when the baseline is
    another model, and `pair_score` and `pair_log_score`, the pairwise
    relative skill on the natural and log scales (`pairwise_scores`).
    With a `split`, every table is split by `period`. The breakdowns by
    target and level (`paperpipe.breakdowns`) are against `REFERENCE`:
    the main text's key breakdown (`<study>-breakdown`) and the SI's full
    one (`<study>-scores-by-level`).

    Parameters
    ----------
    study : str
        `synthetic`, `germany` or `ebola`.
    scores : pandas.DataFrame
        The study's scores.
    locations : pandas.DataFrame
        The per-location table, for the synthetic grid.
    main_dir, si_dir : pathlib.Path
        Folders for the main-text and SI tables.
    split : pandas.Timestamp, optional
        First held-out origin date.
    baseline : str, optional
        The model scores are relative to. Defaults to the study's entry in
        `STUDY_BASELINES`.
    after : str, optional
        For BDBV, the last release the real-data models trained on; their
        comparison keeps only later origins (`real_finetune_table`).

    Returns
    -------
    list of pathlib.Path
        The tables written.
    """
    from paperpipe.breakdowns import breakdown_table, key_breakdown

    baseline = baseline or STUDY_BASELINES[study]
    # The breakdowns hold every target, against the random walk nowcast.
    levels = breakdown_table(
        drop_checkpoints(drop_real_data(drop_ablations(scores))), split=split
    )
    # The other tables score the hub's target; daily scores are in the
    # SI's daily-nowcast section and the breakdowns.
    scores = rows_of_target(
        scores, HUB_TARGETS.get(study) or DEFAULT_TARGETS[study]
    )
    every = scores
    ablations = ablation_table(every, split)
    scores = add_period(
        drop_checkpoints(drop_real_data(drop_ablations(scores))), split
    )
    period = ["period"] if split is not None else []
    tables = {
        main_dir / f"{study}-scores.csv": _table(scores, period, baseline),
        si_dir / f"{study}-scores-by-horizon.csv": _table(
            scores, [*period, "horizon"], baseline
        ),
        si_dir / f"{study}-scores-by-location.csv": _table(
            scores, [*period, "location", "stratum"], baseline
        ),
        main_dir / f"{study}-breakdown.csv": key_breakdown(levels, study),
        main_dir / f"{study}-scored.csv": _scored(scores, baseline),
        si_dir / f"{study}-scores-by-level.csv": levels,
        si_dir / f"{study}-ablations.csv": ablations,
    }
    if study == "synthetic":
        tables[main_dir / f"{study}-grid.csv"] = panel_grid(locations)
    if study in STUDY_SI_TABLES:
        tables[si_dir / f"{study}-real-finetune.csv"] = real_finetune_table(
            every, split, after if study == "ebola" else None
        )
    for path, table in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        shown = table
        if path.name == f"{study}-breakdown.csv":
            shown = table.rename(columns=lambda c: _breakdown_column(study, c))
        text = to_markdown(shown)
        if table.empty and path.name == f"{study}-ablations.csv":
            text = ABLATIONS_PENDING
        elif table.empty:
            text = PENDING.get(study, PENDING["germany"])
        path.with_suffix(".md").write_text(text)
    return list(tables)


def _breakdown_column(study: str, column: str) -> str:
    """Return a key breakdown column's name as the main text shows it."""
    from paperfigs.breakdowns import target_label

    if column == "model":
        return "Model"
    if column == "all":
        return "All aggregations" if study == "synthetic" else "Overall"
    if study == "synthetic":
        return target_label(study, column).replace("\n", " ")
    return column[:1].upper() + column[1:]


def to_markdown(table: pd.DataFrame, digits: int = 3) -> str:
    """Return a table as a Markdown pipe table, numbers to `digits`.

    Models are shown by their display names (`evaluation.labels`,
    `REAL_FINETUNE_LABELS`).
    """
    # Model ids are shown by their display names; missing ones stay blank.
    table = table.assign(
        **{
            c: table[c].map(
                lambda m: (
                    REAL_FINETUNE_LABELS.get(m, model_label(m))
                    if isinstance(m, str)
                    else m
                )
            )
            for c in table.columns
            if c in ("model", "Model")
        }
    )

    def cell(v: object) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.{digits}g}"
        return str(v).replace("|", "\\|")

    head = "| " + " | ".join(table.columns) + " |"
    rule = "|" + "---|" * len(table.columns)
    rows = [
        "| " + " | ".join(cell(v) for v in r) + " |"
        for r in table.itertuples(index=False)
    ]
    return "\n".join([head, rule, *rows]) + "\n"


def joint_table(
    scores: pd.DataFrame, path: Path, baseline: str | None = None
) -> Path:
    """Write the mean joint scores relative to the baseline, as Markdown.

    Parameters
    ----------
    scores : pandas.DataFrame
        `paperfigs.joint.joint_scores` output for one study.
    path : pathlib.Path
        The table, `<study>-joint.md`.

    Returns
    -------
    pathlib.Path
        The table written.
    """
    if scores.empty:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("*No sample trajectories to score jointly.*\n")
        return path
    table = relative_joint_scores(scores, baseline=baseline)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(table))
    return path
