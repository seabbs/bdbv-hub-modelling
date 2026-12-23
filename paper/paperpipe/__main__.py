"""Command line for the workflow's steps: `python -m paperpipe <step>`.

Steps, in workflow order:

- `data`: a study's observations, per-location table and run notes;
- `forecasts`: every model's forecasts for a study;
- `table`: the forecasts checked against the schema and the held-out
  guard;
- `truth`: the rolling truth, D days after each target date;
- `scores`: the forecasts scored against the truth (with `--samples
  crps`, the Ebola draws by the fair CRPS);
- `joint-scores`: sample trajectories scored jointly (energy score);
- `figures` and `score-tables`: main-text and SI outputs;
- `evidence`: SI tables, figures and numbers from evidence branches;
- `progress`: a fine-tuning run's progress figure, from its own tables;
- `realism`: the grid's simulations, with their settings, against the
  German development half;
- `pairing`: the walks' scores with and without pairing, summarised;
- `coupling`: Chronos-3's Ebola trajectories under each coupling;
- `renewal-variants`: the renewal variants compared on the Ebola rounds;
- `ebola-extra`: further Ebola samples, kept to some models;
- `germany-extra`: further German forecasts as a paper table;
- `summary`: the numbers the paper quotes, as Quarto metadata.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from nowcastfoundation.live_checkpoint import LIVE_RUN

from paperdata import germany
from paperfigs.checkpoints import drop_ablations
from paperfigs.joint import joint_scores
from paperfigs.schema import validate_forecasts, validate_observations
from paperfigs.scores import score_forecasts
from paperfigs.truth import attach_truth, rolling_truth
from paperpipe.config import (
    check_finetuned,
    check_no_heldout,
    check_no_heldout_releases,
    keep_finetuned,
    run_settings,
)
from paperpipe.evidence import (
    EBOLA_EVIDENCE,
    EVIDENCE,
    check_selected,
    realism_reference,
    with_settings,
    write_evidence,
)
from paperpipe.meta import baseline_of, read_meta, write_meta
from paperpipe.outputs import (
    DEVELOPMENT_FILES,
    joint_table,
    real_finetune_combined,
    score_tables,
    to_markdown,
    write_figures,
)
from paperpipe.studies import (
    NO_SOURCES,
    Sources,
    hub_scorable,
    load_data,
    missing,
    run_forecasts,
)
from paperpipe.summary import (
    finetuned_recipe,
    finetuned_spec,
    study_summary,
    write_summary,
)

log = logging.getLogger(__name__)

_DATES = ("origin_date", "target_date", "as_of_date")


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in _DATES:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    if "stratum" in df.columns:
        df["stratum"] = df["stratum"].astype(str)
    return df


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


BEFORE_HELP = "Keep the Ebola rounds before this date."


def _read_table(path: Path) -> pd.DataFrame | None:
    """Return a table, None if it is missing or has no columns."""
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return None


def _date(value: str | None) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value)


def _rounds_before(
    frame: pd.DataFrame, column: str, before: pd.Timestamp | None
) -> pd.DataFrame:
    """Keep the rows of releases (`column`) feeding rounds before `before`."""
    from paperdata import ebola

    if before is None:
        return frame
    rounds = ebola.rounds_of(pd.to_datetime(frame[column]))
    return frame.loc[rounds < before].reset_index(drop=True)


def _dated_before(
    frame: pd.DataFrame, before: pd.Timestamp | None
) -> pd.DataFrame:
    """Keep the rows whose `origin_date` (a round's) is before `before`.

    A forecast or score table's Ebola rows are dated by release only
    before its first round-dated row, so any row before `before` is of a
    round before it.
    """
    if before is None:
        return frame
    dates = pd.to_datetime(frame["origin_date"])
    return frame.loc[dates < before].reset_index(drop=True)


def _delays(locations: pd.DataFrame) -> pd.Series:
    return locations.set_index("location")["delay_days"].astype(int)


def _sources(a: argparse.Namespace) -> Sources:
    return Sources(
        synthetic_forecasts=a.synthetic_forecasts,
        germany_forecasts=tuple(a.germany_forecasts),
        germany_triangle=a.germany_triangle,
        hub=a.hub,
        ebola_data=a.ebola_data,
        ebola_config=a.ebola_config,
        ebola_backtest=a.ebola_backtest,
        ebola_extra=tuple(a.ebola_extra),
        ebola_draws=a.ebola_draws,
        ebola_draws_models=tuple(a.ebola_draws_models),
        round_releases=a.round_releases,
        submission_ledger=a.submission_ledger,
        ablations=tuple(_ablation(v) for v in a.ablation),
    )


def _ablation(value: str) -> tuple[str, str, Path]:
    """Return an `--ablation NAME:MODEL=FILE` option's parts."""
    head, sep, path = value.partition("=")
    name, colon, model = head.partition(":")
    if not (sep and colon and name and model and path):
        raise ValueError(f"`--ablation` takes NAME:MODEL=FILE, not {value!r}.")
    return name, model, Path(path)


def _data(a: argparse.Namespace) -> None:
    sources = _sources(a)
    reason = missing(a.study, sources, a.delay)
    if reason and a.mode == "paper":
        raise ValueError(
            f"The paper run cannot use dummy data for the {a.study} study: "
            f"{reason}."
        )
    if reason:
        log.warning("The %s study uses dummy data: %s.", a.study, reason)
        sources = NO_SOURCES
    obs, locations = load_data(
        a.study,
        seeds=a.seeds,
        before=_date(a.before),
        delay_days=a.delay,
        sources=sources,
    )
    if a.study == "germany":
        settings = run_settings(json.loads(a.config), a.mode)
        check_no_heldout_releases(obs, settings, a.delay)
    _write(validate_observations(obs), a.observations)
    _write(locations, a.locations)
    write_meta(
        a.meta,
        a.study,
        "dummy" if reason else "real",
        note="" if reason else a.note,
        with_hub=None if reason else hub_scorable(a.study, sources, a.delay),
    )


def _forecasts(a: argparse.Namespace) -> None:
    fc = run_forecasts(
        a.study,
        seeds=a.seeds,
        before=_date(a.before),
        n_samples=a.n_samples,
        sources=_sources(a),
        source=read_meta(a.meta)["source"],
        with_hub=bool(read_meta(a.meta).get("with_hub", False)),
        split=_date(a.split),
    )
    _write(fc, a.out)


def _table(a: argparse.Namespace) -> None:
    config = json.loads(a.config)
    check_finetuned(config, a.mode)
    fc = keep_finetuned(validate_forecasts(_read(a.raw)), config)
    check_no_heldout(fc, run_settings(config, a.mode))
    _write(fc, a.out)


def _truth(a: argparse.Namespace) -> None:
    obs = validate_observations(_read(a.observations))
    truth = rolling_truth(
        obs, _delays(_read(a.locations)), first_after=a.first_after
    )
    _write(truth, a.out)


def _scores(a: argparse.Namespace) -> None:
    fc = attach_truth(validate_forecasts(_read(a.forecasts)), _read(a.truth))
    # `--samples crps` scores sample forecasts by the fair CRPS, for the
    # Ebola SI (`paperpipe.outputs.FAIR_STUDIES`).
    _write(score_forecasts(fc, samples=a.samples), a.out)


def _figures(a: argparse.Namespace) -> None:
    config = json.loads(a.config)
    # The development build's files, which a paper run's synthetic
    # figures also show as the validation simulations.
    check = {
        "forecasts": validate_forecasts,
        "observations": validate_observations,
    }
    development = {
        name: check.get(name, lambda x: x)(_read(path))
        for name in DEVELOPMENT_FILES
        if (path := getattr(a, f"development_{name}")) is not None
    }
    write_figures(
        a.study,
        validate_forecasts(_read(a.forecasts)),
        validate_observations(_read(a.observations)),
        _read(a.scores),
        _read(a.locations),
        a.main_dir,
        a.si_dir,
        split=_date(a.split),
        crps_scores=None if a.crps_scores is None else _read(a.crps_scores),
        dummy=read_meta(a.meta)["source"] == "dummy",
        truth=_read(a.truth),
        nowcasts=config["nowcasts"],
        baseline=baseline_of(read_meta(a.meta)),
        held_out_run=a.mode == "paper",
        development=development or None,
    )


def _joint(a: argparse.Namespace) -> None:
    # The ablations are compared with the fine-tuned model in the SI only.
    fc = drop_ablations(validate_forecasts(_read(a.forecasts)))
    scores = joint_scores(attach_truth(fc, _read(a.truth)))
    _write(scores, a.out)
    joint_table(scores, a.table, baseline_of(read_meta(a.meta)))


def _evidence(a: argparse.Namespace) -> None:
    paths = {name: getattr(a, name) for name in EVIDENCE | EBOLA_EVIDENCE}
    # Of the Ebola inputs only rho_p keeps its origins; the others are
    # summaries of rows cut the same way. Without a cut (no prospective
    # round set) every round is development data.
    before = _date(a.ebola_before)
    rho = paths["copula_rho"]
    if before is not None and rho is not None:
        rows = pd.read_csv(rho)
        if len(_rounds_before(rows, "origin", before)) < len(rows):
            raise ValueError(
                f"{rho} holds rho_p of prospective Ebola rounds, from "
                f"{before:%Y-%m-%d}, which a {a.mode} run must not read."
            )
    pairs = dict(c.split("=", 1) for c in a.comparison)
    selected = {r: int(n) for r, n in (c.split("=", 1) for c in a.selected)}
    if a.mode == "paper":
        check_selected(selected, a.live_run, pairs)
    numbers = write_evidence(
        paths,
        a.si_dir,
        a.fig_dir,
        a.out,
        run=a.live_run,
        comparisons=pairs,
        selected=selected,
    )
    if a.mode == "paper" and numbers["evidence"]["waiting"]:
        raise ValueError(
            "The paper run cannot leave SI results out; it waits on "
            + "; ".join(numbers["evidence"]["waiting"])
            + "."
        )


def _validation_scores(a: argparse.Namespace) -> None:
    from paperpipe.validation import check_seeds, score_file, validation_rows

    check_seeds(a.seeds, a.held_out_seeds)
    base = score_file(a.base, a.seeds)
    references = [score_file(path, a.seeds) for path in a.reference]
    parts = []
    for entry in a.checkpoint:
        label, outbreaks, path = entry.split("=", 2)
        tuned = score_file(Path(path), a.seeds)
        rows = validation_rows(
            tuned, base, a.run_name, label, int(outbreaks), references
        )
        # Zero-shot's rows once, with the first checkpoint's.
        parts.append(rows if not parts else rows[rows["outbreaks"] > 0])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(a.out, index=False)


def _progress(a: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    from paperpipe.progress import progress_figure

    def table(path: Path | None) -> pd.DataFrame:
        return pd.DataFrame() if path is None else pd.read_csv(path)

    fig = progress_figure(
        table(a.loss),
        table(a.horizons),
        table(a.seven_day),
        None if a.bdbv is None else pd.read_csv(a.bdbv),
        run=a.title,
        reported=None
        if a.selection is None
        else int(json.loads(a.selection.read_text())["n"]),
        validation=None if a.validation is None else table(a.validation),
        real=a.real,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200)
    plt.close(fig)


def _round_of(path: Path) -> int | None:
    """Return the round of a round's file or folder, `r<round>/...`."""
    for part in reversed(path.parts):
        if found := re.fullmatch(r"r(\d+)", part):
            return int(found[1])
    return None


def _round_summaries(summaries: Path, sims: Path | None) -> pd.DataFrame:
    """Return a round's summaries, joined with its settings when given."""
    frame = pd.read_csv(summaries, low_memory=False)
    round_ = _round_of(summaries.parent)
    if sims is None:
        return frame if round_ is None else frame.assign(round=round_)
    files = sorted(sims.glob("settings-*.csv"))
    if not files:
        raise FileNotFoundError(f"no settings-*.csv in {sims}")
    settings = pd.concat(
        [pd.read_csv(f, low_memory=False) for f in files], ignore_index=True
    )
    found = _round_of(sims)
    return with_settings(frame, settings, round_ if found is None else found)


def _realism(a: argparse.Namespace) -> None:
    folders = a.sims or [None] * len(a.summaries)
    sims = pd.concat(
        [
            _round_summaries(p, f)
            for p, f in zip(a.summaries, folders, strict=True)
        ],
        ignore_index=True,
    )
    sims.to_csv(a.out_sims, index=False)
    realism_reference(pd.read_csv(a.germany), sims).to_csv(a.out_reference)


def _pairing(a: argparse.Namespace) -> None:
    from nowcasteval.pairing import summarise_pairing

    before = _date(a.before)
    rows = pd.concat(
        [_rounds_before(pd.read_csv(p), "origin", before) for p in a.scores],
        ignore_index=True,
    )
    if a.out_scores:
        _write(rows, a.out_scores)
    if a.rho:
        rho = _rounds_before(pd.read_csv(a.rho), "origin", before)
        _write(rho, a.out_rho)
    summarise_pairing(rows).to_csv(a.out, index=False)


def _coupling(a: argparse.Namespace) -> None:
    from paperpipe.coupling import coupling_rows, ebola_coupling

    forecasts = _dated_before(_read(a.forecasts), _date(a.before))
    rows = coupling_rows(forecasts, _read(a.truth))
    scores, summary = ebola_coupling(rows)
    _write(scores, a.out_scores)
    _write(summary, a.out)


def _renewal_variants(a: argparse.Namespace) -> None:
    from paperpipe.renewal import renewal_variants

    _write(renewal_variants(_read(a.scores), a.ledger), a.out)


def _ebola_extra(a: argparse.Namespace) -> None:
    raw = pd.read_csv(a.input)
    _write(raw.loc[raw["model"].str.match(a.models)], a.out)


def _round_releases(a: argparse.Namespace) -> None:
    from paperdata import ebola
    from paperpipe import rounds

    archives = rounds.round_archives(a.repo, a.asset)
    ebola.write_release_samples(archives, a.ledger, a.out)


def _germany_extra(a: argparse.Namespace) -> None:
    table = germany.extra_table(
        a.input, models=a.models, suffix=a.suffix, backtest=a.backtest
    )
    _write(table, a.out)


def _summary(a: argparse.Namespace) -> None:
    studies = {}
    for m, t in zip(a.meta, a.scores, strict=True):
        meta = read_meta(m)
        # The SI's breakdown table, which the same step writes.
        levels = t.parent.parent / "si" / f"{meta['study']}-scores-by-level.csv"
        scored = t.parent / f"{meta['study']}-scored.csv"
        ablations = t.parent.parent / "si" / f"{meta['study']}-ablations.csv"
        studies[meta["study"]] = study_summary(
            meta,
            pd.read_csv(t),
            a.mode,
            breakdown=pd.read_csv(levels) if levels.exists() else None,
            aggregation_outbreaks=a.aggregation_outbreaks,
            dates=pd.read_csv(scored) if scored.exists() else None,
            ablations=_read_table(ablations),
        )
    write_summary(
        a.out,
        a.mode,
        studies,
        finetuned=finetuned_spec(a.finetuned_record)
        if a.finetuned_record
        else None,
        realdata_after=a.realdata_after,
        recipe=finetuned_recipe(a.finetuned_record)
        if a.finetuned_record
        else None,
        prefixes=a.prefixes,
        validation=a.validation,
        selections={
            run: json.loads(path.read_text())
            for run, path in (
                ("finetuned", a.finetuned_selection),
                ("realdata", a.realdata_selection),
                ("realdata_finetuned", a.realdata_finetuned_selection),
            )
            if path is not None
        },
    )


def _real_finetune(a: argparse.Namespace) -> None:
    def read(path: Path) -> pd.DataFrame | None:
        frame = pd.read_csv(path) if path.stat().st_size else None
        return None if frame is None or frame.empty else frame

    ebola = read(a.ebola) if a.ebola else None
    table = real_finetune_combined(read(a.germany), ebola)
    a.out.write_text(to_markdown(table))


def _score_tables(a: argparse.Namespace) -> None:
    score_tables(
        a.study,
        _read(a.scores),
        _read(a.locations),
        a.main_dir,
        a.si_dir,
        split=_date(a.split),
        baseline=baseline_of(read_meta(a.meta)),
        after=a.realdata_after,
    )


def _limits(p: argparse.ArgumentParser) -> None:
    p.add_argument("study")
    p.add_argument("--seeds", type=int, nargs="*", default=[])
    p.add_argument("--before", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--synthetic-forecasts", type=Path, default=None)
    p.add_argument("--germany-forecasts", type=Path, nargs="*", default=[])
    p.add_argument("--germany-triangle", type=Path, default=None)
    p.add_argument("--hub", type=Path, default=None)
    p.add_argument("--ebola-data", type=Path, default=None)
    p.add_argument("--ebola-config", type=Path, default=None)
    p.add_argument("--ebola-backtest", type=Path, default=None)
    p.add_argument("--ebola-extra", type=Path, nargs="*", default=[])
    p.add_argument("--ebola-draws", type=Path, default=None)
    p.add_argument("--ebola-draws-models", nargs="*", default=[])
    p.add_argument("--round-releases", type=Path, default=None)
    p.add_argument("--submission-ledger", type=Path, default=None)
    p.add_argument(
        "--ablation",
        action="append",
        default=[],
        help="An ablation's forecasts in the study's layout, as "
        "NAME:MODEL=FILE, MODEL the model its checkpoint forecasts as.",
    )


def _outputs(p: argparse.ArgumentParser) -> None:
    p.add_argument("study")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--locations", type=Path, required=True)
    p.add_argument("--main-dir", type=Path, required=True)
    p.add_argument("--si-dir", type=Path, required=True)
    p.add_argument("--split", default=None)


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of every step."""
    parser = argparse.ArgumentParser(prog="paperpipe", description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)

    p = sub.add_parser("data")
    _limits(p)
    p.add_argument("--delay", type=int, default=None)
    p.add_argument("--note", default="", help="What is provisional.")
    p.add_argument("--mode", required=True)
    p.add_argument("--config", required=True, help="Workflow config as JSON.")
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--locations", type=Path, required=True)
    p.set_defaults(run=_data)

    p = sub.add_parser("forecasts")
    _limits(p)
    p.add_argument("--n-samples", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_forecasts)

    p = sub.add_parser("table")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--config", required=True, help="Workflow config as JSON.")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_table)

    p = sub.add_parser("truth")
    p.add_argument(
        "--first-after",
        action="store_true",
        help="Take the first release on or after D days, not the last before.",
    )
    p.add_argument("--observations", type=Path, required=True)
    p.add_argument("--locations", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_truth)

    p = sub.add_parser("scores")
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", choices=("wis", "crps"), default="wis")
    p.set_defaults(run=_scores)

    p = sub.add_parser("figures")
    _outputs(p)
    p.add_argument("--mode", default="development")
    p.add_argument("--crps-scores", type=Path, default=None)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--config", required=True, help="Workflow config as JSON.")
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--observations", type=Path, required=True)
    for name in DEVELOPMENT_FILES:
        p.add_argument(f"--development-{name}", type=Path, default=None)
    p.set_defaults(run=_figures)

    p = sub.add_parser("score-tables")
    _outputs(p)
    p.add_argument("--meta", type=Path, required=True)
    # The last BDBV release the real-data models trained on.
    p.add_argument("--realdata-after", default=None)
    p.set_defaults(run=_score_tables)

    p = sub.add_parser("joint-scores")
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--table", type=Path, required=True)
    p.set_defaults(run=_joint)

    p = sub.add_parser("evidence")
    for name in EVIDENCE | EBOLA_EVIDENCE:
        p.add_argument(f"--{name.replace('_', '-')}", type=Path, default=None)
    p.add_argument("--mode", required=True)
    p.add_argument(
        "--ebola-before",
        default=None,
        help="The first prospective Ebola round, which the run's Ebola "
        "analyses must not reach.",
    )
    p.add_argument("--si-dir", type=Path, required=True)
    p.add_argument("--fig-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--live-run",
        default=LIVE_RUN,
        help="The live fine-tuning run, by the checkpoint scores' `run`.",
    )
    p.add_argument(
        "--comparison",
        action="append",
        default=[],
        help="NAME=RUN: a COMPARISONS name and the variant run it compares.",
    )
    p.add_argument(
        "--selected",
        action="append",
        default=[],
        help="RUN=N: a run's reported checkpoint, by its simulations.",
    )
    p.set_defaults(run=_evidence)

    p = sub.add_parser("validation-scores")
    p.add_argument("--run-name", required=True)
    # Zero-shot's and each checkpoint's synthetic runner forecasts.
    p.add_argument("--base", type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        action="append",
        default=[],
        help="A further untuned model's forecasts, such as zero-shot on "
        "the random walk nowcast, relative to zero-shot as each checkpoint.",
    )
    p.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        help="LABEL=OUTBREAKS=FILE: a checkpoint and its forecasts.",
    )
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--held-out-seeds", type=int, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_validation_scores)

    p = sub.add_parser("progress")
    # A table not given (not made yet) leaves its panels empty.
    p.add_argument("--loss", type=Path, default=None)
    p.add_argument("--horizons", type=Path, default=None)
    p.add_argument("--seven-day", type=Path, default=None)
    p.add_argument("--bdbv", type=Path, default=None)
    # The run's selection record: its reported checkpoint, marked.
    p.add_argument("--selection", type=Path, default=None)
    # Its checkpoints' WIS on its validation simulations.
    p.add_argument("--validation", type=Path, default=None)
    # A run on real data alone: its loss panel only.
    p.add_argument("--real", action="store_true")
    p.add_argument("--title", default="")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_progress)

    p = sub.add_parser("realism")
    p.add_argument("summaries", type=Path, nargs="+")
    p.add_argument("--germany", type=Path, required=True)
    p.add_argument("--out-sims", type=Path, required=True)
    p.add_argument("--out-reference", type=Path, required=True)
    p.add_argument(
        "--sims",
        type=Path,
        nargs="+",
        help="Each round's simulation folder, in the summaries' order.",
    )
    p.set_defaults(run=_realism)

    p = sub.add_parser("pairing")
    p.add_argument("scores", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--before", default=None, help=BEFORE_HELP)
    p.add_argument(
        "--out-scores",
        type=Path,
        default=None,
        help="Where the scores, cut, are written.",
    )
    p.add_argument(
        "--rho",
        type=Path,
        default=None,
        help="The rolling rho_p beside the scores, cut with them.",
    )
    p.add_argument("--out-rho", type=Path, default=None)
    p.set_defaults(run=_pairing)

    p = sub.add_parser("coupling")
    p.add_argument("--forecasts", type=Path, required=True)
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--out-scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--before", default=None, help=BEFORE_HELP)
    p.set_defaults(run=_coupling)

    p = sub.add_parser("renewal-variants")
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_renewal_variants)

    p = sub.add_parser("ebola-extra")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--models", default=".")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_ebola_extra)

    p = sub.add_parser("round-releases")
    p.add_argument("--repo", default="seabbs/bdbv-hub-modelling")
    p.add_argument("--asset", default="hub.zip")
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_round_releases)

    p = sub.add_parser("germany-extra")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--models", default=None)
    p.add_argument("--suffix", default="")
    p.add_argument("--backtest", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_germany_extra)

    p = sub.add_parser("summary")
    p.add_argument("--mode", required=True)
    p.add_argument("--meta", type=Path, nargs="+", required=True)
    p.add_argument("--scores", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--finetuned-record", type=Path, default=None)
    p.add_argument("--prefixes", type=int, nargs="*", default=[])
    # The validation set's size, the first simulations of its round.
    p.add_argument("--validation", type=int, default=None)
    # Held-out outbreaks also forecast under each further aggregation.
    p.add_argument("--aggregation-outbreaks", type=int, default=None)
    # Each run's selection record (nowcastfoundation.selection).
    p.add_argument("--finetuned-selection", type=Path, default=None)
    p.add_argument("--realdata-selection", type=Path, default=None)
    p.add_argument("--realdata-finetuned-selection", type=Path, default=None)
    p.add_argument(
        "--realdata-after",
        default=None,
        help="The last BDBV release the real-data model trained on.",
    )
    p.set_defaults(run=_summary)

    p = sub.add_parser("real-finetune")
    p.add_argument("--germany", type=Path, required=True)
    p.add_argument("--ebola", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=_real_finetune)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one step."""
    args = build_parser().parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
