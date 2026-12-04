# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""The German nowcast benchmark page.

`germany_page` writes the page's table and score summaries from the
scores of `nowcastgermany backtest` (our models) and
`nowcastgermany teams` (the hub teams): `relative_scores` by level
and the `scoresummary` views, relative to the configured baseline.
`germany_explorer` draws the nowcasts at every `plot_every`-th
development date in the forecast explorer, against the 40-day truth and
the data each date saw (`nowcastgermany asof`).
Only the development half, nowcast dates before the split date, is shown:
the results are filtered to it, and the page refuses to write a nowcast
date on or after it (`held_out_leaks`), which CI checks again on the built
site (`germany-site-check`, `check_site`).
The configured hidden models start switched off.
Our models' forecasts are the fine-tuning workflow's German units, as
the paper's `paper-germany` release publishes them
(`nowcastgermany.store`); the page names the release and the checkpoint
shown (`germany-ft.md`).
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path
from typing import Final

import pandas as pd

from nowcasteval.explorer import (
    QUANTILE_COLUMNS,
    explorer_data,
    explorer_html,
    write_explorer,
)
from nowcasteval.plots import DASHES, MODEL_COLOURS, MODEL_STYLE, model_style
from nowcasteval.scorechart import write_score_chart
from nowcasteval.scoresummary import summary_html, summary_rows
from nowcasteval.tables import sortable_table
from nowcastgermany.data import PLACE_NAMES, level
from nowcastgermany.evaluation import (
    TEAM_NAMES,
    GermanyConfig,
    load_germany_config,
    nowcast_dates,
    relative_scores,
)

__all__ = [
    "LEVELS",
    "METRICS",
    "germany_explorer",
    "germany_page",
    "held_out_leaks",
    "model_styles",
]

LEVELS: Final = {
    "national": "National",
    "states": "States",
    "age": "Age groups",
}
"""The paper's levels, in order, and their labels."""

METRICS: Final = (
    ("wis", "WIS", None, True),
    ("ae_median", "Absolute error of the median", None, True),
    ("coverage_50", "50% coverage", 0.5, False),
    ("coverage_95", "95% coverage", 0.95, False),
)
"""The summaries' metrics, as `scoresummary.SUMMARY_METRICS`: the
paper's."""

_BANDS: Final = dict(
    zip(QUANTILE_COLUMNS, (0.025, 0.25, 0.5, 0.75, 0.975), strict=True)
)
"""The explorer's interval columns and the hub's levels they show."""

NOT_RUN = (
    "Not yet available: our models' German nowcasts and scores come from "
    "the fine-tuning workflow's German units, as the paper's "
    "`paper-germany` release publishes them, and none is published yet.\n"
)
"""What a page says when the site results hold no German scores of ours."""

_PAGES: Final = (
    "germany-nowcasts.md",
    "germany-scores.md",
    "germany-horizon.md",
    "germany-place.md",
    "germany-sources.md",
)

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


_RELEASES: Final = "https://github.com/seabbs/bdbv-hub-modelling/releases/tag"
_STAGED: Final = re.compile(r"checkpoint-(slots-)?[0-9a-f]{12}")
"""The name of a checkpoint staged locally by its spec, never released
(`nowcastfoundation.forecaster.staged_name`)."""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def model_styles(
    models: Sequence[str], ours: Collection[str]
) -> dict[str, tuple[str, str, str]]:
    """Return each model's light colour, dark colour and dash.

    Our models keep their own (`model_style`). The hub teams take the
    colours ours leave free in turn, solid and then dashed, so no two
    models look the same.

    Parameters
    ----------
    models : sequence of str
        Every model shown, in order.
    ours : collection of str
        Our models.

    Returns
    -------
    dict
        Model to its light colour, dark colour and dash.
    """
    out = {m: model_style(m, models) for m in models if m in ours}
    used = {MODEL_STYLE[m][0] for m in out if m in MODEL_STYLE}
    free = [i for i in range(len(MODEL_COLOURS["light"])) if i not in used]
    dashes = list(DASHES.values())
    teams = [m for m in models if m not in ours]
    for k, m in enumerate(teams):
        slot = free[k % len(free)]
        out[m] = (
            MODEL_COLOURS["light"][slot],
            MODEL_COLOURS["dark"][slot],
            dashes[(k // len(free)) % len(dashes)],
        )
    return {m: out[m] for m in models}


def _development(frame: pd.DataFrame, config: GermanyConfig) -> pd.DataFrame:
    """Keep the development half: nowcast dates before the split date."""
    return frame.loc[frame["origin"].astype(str) < config.split_date]


_CELL: Final = (
    "target",
    "origin",
    "truth_vintage",
    "location",
    "target_end_date",
)
"""Columns that identify a scored nowcast, as `relative_scores` matches."""


def _shared_cells(scores: pd.DataFrame) -> pd.DataFrame:
    """Keep, at each level, the nowcasts every model scored there made.

    So every row of a level has the same n, and a model is never ranked
    on nowcasts others lack. A model with no score at a level, such as a
    team that nowcast Germany only, does not narrow it.
    """
    keep = []
    for _, rows in scores.groupby("pool", sort=False):
        cells = rows[[*_CELL, "model"]].astype(str).drop_duplicates()
        count = cells.groupby(list(_CELL)).size()
        common = count[count == cells["model"].nunique()].index
        key = pd.MultiIndex.from_frame(rows[list(_CELL)].astype(str))
        keep.append(rows.loc[key.isin(common)])
    return pd.concat(keep) if keep else scores


def _refuse_held_out(frame: pd.DataFrame, split_date: str) -> None:
    """Raise if a nowcast or target end date is on or after the split."""
    for col in ("origin", "target_end_date"):
        if col in frame and (frame[col].astype(str) >= split_date).any():
            raise ValueError(
                f"The German page would show held-out {col}s (on or after "
                f"{split_date}); only development dates may be shown."
            )


def _json_dates(obj: object, path: str) -> Iterable[tuple[str, str]]:
    """Yield each ISO date string in a JSON value, with its key path."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _json_dates(value, f"{path}.{key}")
    elif isinstance(obj, list):
        for value in obj:
            yield from _json_dates(value, f"{path}[]")
    elif isinstance(obj, str):
        for date in _DATE.findall(obj):
            yield path, date


def held_out_leaks(paths: Iterable[Path], split_date: str) -> list[str]:
    """Return the held-out dates the German page's files name.

    A JSON file may name no date on or after the split date. A text
    file (Markdown or HTML) may name the split date itself, as the page's
    prose does, but no later date.

    Parameters
    ----------
    paths : iterable of pathlib.Path
        The page's files: the summary and explorer JSON, the snippets or
        the built page.
    split_date : str
        The first held-out nowcast date.

    Returns
    -------
    list of str
        One line per file and date found, empty if none.
    """
    found = []
    for path in paths:
        text = path.read_text()
        if path.suffix == ".json":
            hits = {
                (where, d)
                for where, d in _json_dates(json.loads(text), "")
                if d >= split_date
            }
        else:
            hits = {("", d) for d in _DATE.findall(text) if d > split_date}
        found += [f"{path}{where}: {d}" for where, d in sorted(hits)]
    return found


def _ft_note(results: Path) -> str:
    """Say which release and checkpoint our German forecasts come from."""
    path = results / "units.json"
    if not path.exists():
        return ""
    meta = json.loads(path.read_text())
    release = meta.get("release")
    if release is None:
        return (
            "Our models' German forecasts are not shown: no `paper-germany` "
            "release of the paper's German inputs is published yet.\n"
        )
    note = (
        "Our models' forecasts are those the fine-tuning workflow's German "
        "units made, as the paper reads them from its release "
        f"[`{release}`]({_RELEASES}/{release}), not rerun here."
    )
    checkpoint = meta.get("checkpoint")
    # A staged copy's name (`checkpoint-<spec>`) is never a release.
    if checkpoint and not _STAGED.fullmatch(checkpoint):
        note += (
            " The fine-tuned models load the paper's checkpoint "
            f"[`{checkpoint}`]({_RELEASES}/{checkpoint})."
        )
    return note + "\n"


def _read(
    results: Path,
    names: tuple[str, ...],
    shown: Callable[[Iterable[str]], list[str]],
) -> pd.DataFrame | None:
    """Stack the result files that exist, or None if none does.

    Models `shown` leaves out (the site's hidden ones) are dropped.
    """
    dtype = {"origin": str, "truth_vintage": str, "target_end_date": str}
    frames = [
        pd.read_csv(results / n, dtype=dtype)
        for n in names
        if (results / n).exists()
    ]
    if not frames:
        return None
    rows = pd.concat(frames, ignore_index=True)
    if "model" not in rows.columns:
        return rows
    keep = set(shown(rows["model"].unique()))
    return rows.loc[rows["model"].isin(keep)].reset_index(drop=True)


def germany_explorer(
    forecasts: pd.DataFrame,
    asof: pd.DataFrame | None,
    config: GermanyConfig,
    models: list[str],
) -> dict[str, object]:
    """Return the forecast explorer's data for the German nowcasts.

    Parameters
    ----------
    forecasts : pandas.DataFrame
        `nowcastgermany backtest` and `nowcastgermany teams` forecasts,
        with truth.
    asof : pandas.DataFrame, optional
        `nowcastgermany asof` output.
    config : GermanyConfig
        Gives the dates, the plot spacing and the hidden models.
    models : list of str
        Models in order, which sets their colours (`model_styles`).

    Returns
    -------
    dict
        `explorer_data` output, at every `plot_every`-th development date.
    """
    rounds = set(nowcast_dates(config)[:: config.plot_every])
    rows = forecasts.loc[
        forecasts["origin"].isin(rounds) & forecasts["model"].isin(models)
    ]
    wide = (
        rows.assign(quantile=rows["quantile"].round(6))
        .pivot_table(
            index=["model", "origin", "location", "target_end_date"],
            columns="quantile",
            values="value",
            aggfunc="first",
        )[list(_BANDS.values())]
        .set_axis(list(_BANDS), axis=1)
        .reset_index()
    )
    styles = model_styles(models, config.models)
    shown = [m for m in models if m in set(wide["model"])]
    wide["model"] = pd.Categorical(wide["model"], shown)
    wide = wide.sort_values(["model", "origin", "location"])
    wide = wide.assign(
        model=wide["model"].astype(str),
        ours=wide["model"].isin(set(config.models)),
        reference_date=wide["origin"],
    )
    truth = forecasts[["location", "target_end_date", "truth"]].dropna()
    truth = truth.drop_duplicates(["location", "target_end_date"])
    target = truth.rename(columns={"truth": "total"}).assign(
        kind="real", vintage="truth"
    )
    seen = None
    if asof is not None:
        seen = asof.rename(columns={"origin": "reference_date"})
    return explorer_data(
        wide,
        target,
        PLACE_NAMES,
        0,
        {m: styles[m] for m in shown},
        truth_vintage="truth",
        hidden=config.hidden,
        level_of=lambda x: LEVELS[level(x)],
        levels=tuple(LEVELS.values()),
        outer="95%",
        unit="hospitalisations",
        complete_through=str(truth["target_end_date"].max()),
        data_label=f"reported {config.truth_delay} days on",
        asof=seen,
    )


def germany_page(
    fig: Path,
    gen: Path,
    results: Path,
    config: GermanyConfig,
    shown: Callable[[Iterable[str]], list[str]],
) -> None:
    """Write the German nowcast benchmark page's table and summaries.

    Parameters
    ----------
    fig : pathlib.Path
        Where the summary JSON goes.
    gen : pathlib.Path
        Where the Markdown snippets go.
    results : pathlib.Path
        `nowcastgermany backtest` output (`scores.csv.gz`, `forecasts.csv.gz`),
        and if they have been run `nowcastgermany teams` output (`teams.csv.gz`,
        `teams-forecasts.csv.gz`) and `nowcastgermany asof` output
        (`asof.csv.gz`). If the scores are missing, the page says the
        benchmark has not been run.
    config : GermanyConfig
        The benchmark's source, which the page credits.
    shown : callable
        Keeps the models the page shows, in order (the site's
        `bdbvhub.reporting.site.site_models`).
    """
    url = f"https://github.com/{config.repo}/blob/{config.commit}"
    teams_url = (
        f"https://github.com/{config.teams_repo}/blob/{config.teams_commit}"
    )
    files = ", ".join(f"[`{p}`]({teams_url}/{p})" for p in config.submissions)
    _write(
        gen / "germany-sources.md",
        f"- The reporting triangle: [`{config.triangle}`]"
        f"({url}/{config.triangle}) in {config.repo} at "
        f"`{config.commit[:7]}`.\n"
        f"- The hub teams' nowcasts: {files} in {config.teams_repo} at "
        f"`{config.teams_commit[:7]}` (MIT).\n",
    )
    _write(gen / "germany-ft.md", _ft_note(results))
    if not (results / "scores.csv.gz").exists():
        for name in _PAGES[:-1]:
            _write(gen / name, NOT_RUN)
        return
    scores = _read(results, ("scores.csv.gz", "teams.csv.gz"), shown)
    assert scores is not None
    scores = _shared_cells(_development(scores, config))
    _refuse_held_out(scores, config.split_date)
    # Each sum has one truth, reported `truth_delay` days after it ends,
    # up to 40 days into the held-out half. The page names the truth,
    # not its report date.
    scores = scores.assign(truth_vintage=f"{config.truth_delay}-day truth")
    forecasts = _read(
        results, ("forecasts.csv.gz", "teams-forecasts.csv.gz"), shown
    )
    run = set(scores["model"])
    if forecasts is not None:
        run |= set(forecasts["model"])
    # One list for every view, so each model keeps its colour.
    models = [m for m in [*config.models, *TEAM_NAMES.values()] if m in run]
    write_score_chart(
        fig / "scoresummary-germany-latest.json",
        summary_rows(
            scores,
            models,
            model_styles(models, config.models),
            PLACE_NAMES,
            baseline=config.baseline,
            metrics=METRICS,
            default_on=[m for m in models if m not in config.hidden],
            pool_of=level,
            pool_labels=LEVELS,
        ),
    )
    srcs = {"latest": "../figures/scoresummary-germany-latest.json"}
    table = relative_scores(scores, ("pool",), config.baseline)
    table["pool"] = pd.Categorical(table["pool"], list(LEVELS))
    # The summary above gives the absolute scores, so the table fits the
    # page with the relative ones.
    table = table.sort_values(["pool", "rel_wis"]).drop(
        columns=["wis", "ae_median"]
    )
    _write(
        gen / "germany-scores.md",
        f"Nowcast dates before {config.split_date} only; the later half "
        "is held out for the paper.\n\n"
        + summary_html(srcs, "Overall scores by level")
        + "\n"
        + sortable_table(table, digits=3),
    )
    if forecasts is None:
        _write(gen / "germany-nowcasts.md", NOT_RUN)
    else:
        forecasts = _development(forecasts, config)
        _refuse_held_out(forecasts, config.split_date)
        write_explorer(
            fig / "explorer-germany.json",
            germany_explorer(
                forecasts,
                _read(results, ("asof.csv.gz",), shown),
                config,
                models,
            ),
        )
        _write(
            gen / "germany-nowcasts.md",
            explorer_html(
                "../figures/explorer-germany.json",
                "German nowcasts",
                summary=srcs,
            ),
        )
    _write(
        gen / "germany-horizon.md",
        summary_html(srcs, "Scores by horizon", view="horizon"),
    )
    _write(
        gen / "germany-place.md",
        summary_html(srcs, "Scores by place", view="place"),
    )
    written = [
        fig / "scoresummary-germany-latest.json",
        *[p for p in [fig / "explorer-germany.json"] if p.exists()],
        *[gen / name for name in (*_PAGES, "germany-ft.md")],
    ]
    leaks = held_out_leaks(written, config.split_date)
    if leaks:
        raise ValueError(
            "The German page names held-out dates: " + "; ".join(leaks[:5])
        )


def check_site(argv: Sequence[str] | None = None) -> int:
    """Check the built site's German page names no held-out nowcast date.

    The `germany-site-check SITE [--config
    packages/nowcastgermany/config/germany.toml]` command,
    run from the repo root after `mkdocs build`. Reads the German page
    and its summary and explorer JSON (`held_out_leaks`) and returns 1,
    listing them, if any names a date on or after the split date (or
    after it, in the page's prose), or if one is not built. The summary
    and explorer JSON may be missing only if the site results hold no
    German scores of ours (`--results`), when the page says they are not
    yet available (`germany_page`).
    """
    import argparse

    parser = argparse.ArgumentParser(description=check_site.__doc__)
    parser.add_argument("site", type=Path, nargs="?", default=Path("_site"))
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("packages/nowcastgermany/config/germany.toml"),
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/germany"),
        help="the site results' German folder (`germany_page`'s results)",
    )
    args = parser.parse_args(argv)
    split = load_germany_config(args.config).split_date
    files = [
        args.site / "germany" / "index.html",
        args.site / "figures" / "scoresummary-germany-latest.json",
        args.site / "figures" / "explorer-germany.json",
    ]
    missing = [str(f) for f in files if not f.exists()]
    ours = args.results / "scores.csv.gz"
    if missing and files[0].exists() and not ours.exists():
        print(
            f"::warning::our German results are not yet available ({ours}); "
            f"the page says so and has no {', '.join(missing)}"
        )
        files = [f for f in files if f.exists()]
    elif missing:
        print(f"Not built: {', '.join(missing)}", file=sys.stderr)
        return 1
    leaks = held_out_leaks(files, split)
    for leak in leaks:
        print(f"::error::held-out date on the German page: {leak}")
    if not leaks:
        print(f"The German page names no nowcast date from {split} on.")
    return 1 if leaks else 0
