"""One overview of relative skill across the validation set, Germany and Ebola.

Each model's relative WIS (sample CRPS for Ebola), on the log and the
absolute scale, scaled to the random walk nowcast (`REFERENCE_MODEL`), by
group: the synthetic validation set, Germany's levels and Ebola's levels
(`GROUPS`), and their means (`MEANS`). Read from the score tables the
workflow writes; until a table is written, from the units finished so far
(`partial`):

- Germany: the scoring cache's score table (`scores.read`) and each
  run's own (`RUN_TABLE`), `rel_log_wis` and `rel_wis` on the cells
  every model in the table shares (`nowcastgermany.checkpoint.germany_rows`).
- Ebola: the reference models' skill tables in the scoring cache and
  each run's checkpoints' (`partial.ebola_skill`), `rel_log_crps` and
  `rel_crps` from `nowcasteval.scoring.pairwise_skill` on the forecasts
  the models share (`bdbvhub.devunit.skill_rows`).
- The validation set: its rows (`page.validation_rows`),
  `rel_log_wis_walk` and `rel_wis_walk`, over every horizon and level.

A checkpoint is `<run>#<simulations>`, a run's variant model's (such as
fine-tuned on baselinenowcast) `<its selector entry>#<simulations>`
(`nowcasts.variant_group`); a reference its selector key,
at a Chronos-3 size other than the default `<key>@<size>`
(`nowcasts.sized`). A group with no table is missing, with why.
"""

from __future__ import annotations

import csv
import json
import logging
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nowcasteval import labels

from . import logs, nowcasts, paperstyle, partial
from .runs import Classifier, Reference, Run, split_label

LOG = logging.getLogger(__name__)

HORIZONS = ("all", "nowcast", "forecast")
"""The parts of the horizons scored: every day, those up to the nowcast
date and those after it."""

SCALES = {"log": "log_", "abs": ""}
"""Each scale's prefix on a score's column."""

BASE_MODEL = "foundation_zeroshot_baselinenowcast"
"""The other model values can be scaled to, at each Chronos-3 size:
zero-shot on the baselinenowcast nowcast."""

REFERENCE_MODEL = "randomwalknowcast"
"""The model every value is scaled to: every dataset has it."""

GROUPS: dict[str, str] = {
    "overall": "Overall mean",
    "validation": "Synthetic validation",
    "germany": "Germany mean, 7-day",
    "ebola": "Ebola mean",
    "germany:national:daily": "Germany national, daily",
    "germany:national": "Germany national, 7-day",
    "germany:age:daily": "Germany by age, daily",
    "germany:age": "Germany by age, 7-day",
    "germany:states:daily": "Germany by state, daily",
    "germany:states": "Germany by state, 7-day",
    "ebola:national": "Ebola national",
    "ebola:provinces": "Ebola provinces",
}
"""The groups, in page order: the means, then the score tables' levels.

Germany's levels are each on the daily counts and on the 7-day sums.
"""

MEANS: dict[str, tuple[str, ...]] = {
    "germany": ("germany:national", "germany:age", "germany:states"),
    "ebola": ("ebola:national", "ebola:provinces"),
    "overall": ("validation", "germany", "ebola"),
}
"""The groups each mean is over, equally weighted, in the order made.

Germany's is over the 7-day sums, the hub's target, alone.
"""

ROWS = ("overall", "validation", "germany", "ebola")
"""The groups of the chart's first row; the others are its second."""

VALIDATION_VALUE = "rel_log_wis_walk"
"""The validation table's column of the log-scale values."""

VALIDATION_NEEDS = "log_dispersion"
"""A column only rows with every value shown have: others are rescored."""

SCORES = {
    "validation": "relative WIS",
    "germany": "relative WIS",
    "ebola": "pairwise relative CRPS",
}
"""What a dataset's values are, for a bar's tooltip."""

MISSING = {
    "validation": "no random walk nowcast on the validation simulations yet",
    **{
        f"germany:{level}:daily": "no finished unit's daily counts yet"
        for level in ("national", "age", "states")
    },
}
"""Why a group has no values where its tables do not give them."""

NO_TABLE = "no score table yet"
"""Why a group with no table written has no values."""

RUN_TABLE = "reports/checkpoint-scores.csv"
"""A run's own German table (workflow rule run_table)."""

GERMAN_TARGET = "7day"
"""The view of a German row that names none: the hub's 7-day sums."""

GERMAN_GROUPS = {"7day": "", "daily": ":daily"}
"""The German views scored: each one's suffix on its level's group."""


def _rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open() as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and x > 0 else None


def _part(v: Any) -> float | None:
    """Return a score's part, which can be 0; None if it has none."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 5) if x == x else None


def _count(v: Any) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _sizes(run: Run) -> dict[str, int]:
    """Return a run's checkpoints' simulations by name (`n<N>`)."""
    if run.folder is None:
        return {}
    out = {}
    for name, s, _ in logs.checkpoints(run.folder):
        n = s.get("n_outbreaks")
        out[name] = int(n) if n else int(name[1:] or 0)
    return out


def _reference(
    model: str, size: str | None, references: Sequence[Reference]
) -> str | None:
    """Return a reference model's series at Chronos-3 size `size`.

    A configured reference's key, else `model:<name>` for a model
    `nowcasteval.labels` names; sized for Chronos-3's own models.
    """
    row = {"model": model, "checkpoint": "zero-shot"}
    key = next((r.key for r in references if r.matches(row)), None)
    if key is None:
        if not nowcasts.known(model):
            return None
        key = f"model:{model}"
    if not model.startswith(nowcasts.SIZED_MODELS):
        return key
    return nowcasts.sized(key, size)


class _Values:
    """Values by group and series: the first one given is kept.

    `by` are of the scores on the log scale, `natural` of the absolute
    scores.
    """

    def __init__(self) -> None:
        self.by: dict[str, dict[str, list[float | int]]] = {
            g: {} for g in GROUPS
        }
        self.natural: dict[str, dict[str, list[float | int]]] = {
            g: {} for g in GROUPS
        }
        self.scores: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
            scale: {} for scale in SCALES
        }

    def score(
        self, group: str, series: str | None, row: Mapping[str, Any], name: str
    ) -> None:
        """Add a row's mean score `name`, with its parts where it has them.

        On each scale, the `parts` in the order they stack
        (`labels.WIS_PART_STACK`), None for a CRPS.
        """
        if group not in GROUPS or group in MEANS or series is None:
            return
        for scale, prefix in SCALES.items():
            v = _num(row.get(f"{prefix}{name}"))
            if v is None:
                continue
            parts = [
                _part(row.get(f"{prefix}{p}")) for p in labels.WIS_PART_STACK
            ]
            self.scores[scale].setdefault(group, {}).setdefault(
                series,
                {
                    "value": round(v, 5),
                    "parts": None if None in parts else parts,
                    "n": _count(row.get("n")),
                },
            )

    def add(
        self, group: str, series: str | None, log: Any, natural: Any, n: Any
    ) -> None:
        if group not in GROUPS or group in MEANS or series is None:
            return
        for by, value in ((self.by, log), (self.natural, natural)):
            v = _num(value)
            if v is not None:
                by[group].setdefault(series, [round(v, 4), _count(n)])

    def means(self) -> None:
        """Add each mean group's values (`MEANS`).

        The geometric mean of a series' relative scores, each group the
        same weight. Only a series with a value in every group has one,
        so means are over the same groups.
        """
        for by in (self.by, self.natural):
            for mean, parts in MEANS.items():
                for s in by[parts[0]]:
                    got = [by[g][s] for g in parts if s in by[g]]
                    if len(got) == len(parts):
                        v = statistics.geometric_mean([x for x, _ in got])
                        n = sum(int(k) for _, k in got)
                        by[mean][s] = [round(v, 4), n]


def checkpoint(run: str, n: Any, model: str = nowcasts.RUN_MODEL) -> str | None:
    """Return a run's checkpoint series, `<run>#<simulations>`.

    A variant `model`'s is `<its selector entry>#<simulations>`. The
    tables name a checkpoint's model by its zero-shot counterpart
    (`labels.base_model`). None for any other model, or without its
    simulations, so no bar stands for an unknown one.
    """
    model = labels.FINETUNED_OF.get(model, model)
    got = _count(n)
    if not got or model not in labels.FINETUNED:
        return None
    key = (
        run
        if model == nowcasts.RUN_MODEL
        else nowcasts.variant_group(model, run)
    )
    return f"{key}#{got}"


def _german_target(row: Mapping[str, Any]) -> str:
    return row.get("target") or GERMAN_TARGET


def _german_group(row: Mapping[str, Any]) -> str:
    """Return a German row's group: its level's, on its view."""
    return f"germany:{row.get('level')}{GERMAN_GROUPS[_german_target(row)]}"


def _german_row(row: Mapping[str, Any], rule: str) -> bool:
    return (
        row.get("study") == "germany"
        and row.get("rule") == rule
        and _german_target(row) in GERMAN_GROUPS
        and not (row.get("layout") or "").strip()
    )


def german(
    values: Mapping[str, _Values],
    run_list: Sequence[Run],
    references: Sequence[Reference],
    score_rows: Iterable[Mapping[str, str]],
    rule: str,
    cache: Path,
    on_disk: Path | None = None,
) -> None:
    """Add Germany's values: each run's own table, then the cache's.

    A run with no table yet has its finished units' (`partial.german`),
    which give every run's scores with their parts and its daily counts.
    `values` are by part of the horizons (`HORIZONS`); a table's rows are
    nowcasts unless they say (`horizons`).
    """

    def part(row: Mapping[str, Any]) -> _Values:
        return values[row.get("horizons") or "nowcast"]

    for r in run_list:
        if r.folder is None:
            continue
        table = _rows(Path(r.folder) / RUN_TABLE)
        finished = _finished(r, cache, on_disk)

        def series_of(row: Mapping[str, Any], r: Run = r) -> str | None:
            model = row.get("model", "")
            if row.get("checkpoint") == "zero-shot":
                return _reference(model, r.size, references)
            return checkpoint(r.key, row.get("outbreaks"), model)

        for row in [*finished, *table]:
            if _german_row(row, rule):
                part(row).score(_german_group(row), series_of(row), row, "wis")
        for row in [*table, *finished]:
            if not _german_row(row, rule):
                continue
            series = series_of(row)
            part(row).add(
                _german_group(row),
                series,
                row.get("rel_log_wis"),
                row.get("rel_wis"),
                row.get("n"),
            )
    which = Classifier(run_list, references)
    keys = {r.key for r in references}
    for row in score_rows:
        if not _german_row(row, rule):
            continue
        series = which.series(row)
        if series is None and row.get("checkpoint") == "zero-shot":
            series = _reference(row.get("model", ""), None, references)
        elif series is not None and series not in keys:
            series = checkpoint(
                series, row.get("outbreaks"), row.get("model", "")
            )
        part(row).score(_german_group(row), series, row, "wis")
        part(row).add(
            _german_group(row),
            series,
            row.get("rel_log_wis"),
            row.get("rel_wis"),
            row.get("n"),
        )


def _finished(
    run: Run, cache: Path, on_disk: Path | None = None
) -> list[dict[str, Any]]:
    """Return a run's German rows from its finished units (`partial.german`).

    None if they cannot be scored yet.
    """
    if run.folder is None:
        return []
    try:
        return partial.german(Path(run.folder), Path(cache), run.size, on_disk)
    except Exception:
        LOG.exception("the finished German scores of %s", run.key)
        return []


def validation(
    values: Mapping[str, _Values],
    run_list: Sequence[Run],
    references: Sequence[Reference],
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """Add the synthetic validation's values, over every level.

    `rows` are each run's validation score rows, by its key. Rows scored
    without the random walk nowcast (no `rel_log_wis_walk`) have no value.
    """
    for r in run_list:
        for row in rows.get(r.key, ()):
            part = values.get(str(row.get("horizons")))
            if row.get("level") != "all" or part is None:
                continue
            if row.get("checkpoint") == "zero-shot":
                model = str(row.get("model", ""))
                series = _reference(model, r.size, references)
            else:
                series = checkpoint(r.key, row.get("outbreaks"))
            part.score("validation", series, row, "wis")
            part.add(
                "validation",
                series,
                row.get(VALIDATION_VALUE),
                row.get("rel_wis_walk"),
                row.get("n"),
            )


def ebola(
    values: Mapping[str, _Values],
    run_list: Sequence[Run],
    references: Sequence[Reference],
    cache: Path,
    on_disk: Path | None = None,
) -> None:
    """Add Ebola's values: the reference models', then each checkpoint's.

    A checkpoint with no table yet has its finished forecasts'
    (`partial.ebola_skill`), kept in `on_disk`.
    """
    folder = Path(cache) / partial.EBOLA_SKILL
    for path in sorted(folder.glob(f"{nowcasts.REFERENCE}*.csv")):
        size = nowcasts.folder_size(path.stem)
        stored = Path(cache) / partial.EBOLA_SCORES / f"{path.stem}.csv.gz"
        parts = (
            partial.ebola_reference(stored, on_disk) if stored.is_file() else []
        )
        for row in [*_rows(path), *parts]:
            part = values[row.get("horizons") or "all"]
            series = _reference(row.get("model", ""), size, references)
            part.score(f"ebola:{row.get('level')}", series, row, "crps")
            part.add(
                f"ebola:{row.get('level')}",
                series,
                row.get("rel_log_crps"),
                row.get("rel_crps"),
                row.get("n"),
            )
    for r in run_list:
        if r.folder is None:
            continue
        sizes = _sizes(r)
        skill = partial.ebola_skill(Path(r.folder), cache, r.size, on_disk)
        for name, rows in skill.items():
            n = sizes.get(name) or _count(name[1:])
            for row in rows:
                model = row.get("model", "")
                if model == name:
                    series = checkpoint(r.key, n)
                elif model == REFERENCE_MODEL:
                    series = _reference(model, r.size, references)
                else:
                    continue
                part = values[row["horizons"]]
                part.score(f"ebola:{row.get('level')}", series, row, "crps")
                part.add(
                    f"ebola:{row.get('level')}",
                    series,
                    row.get("rel_log_crps"),
                    row.get("rel_crps"),
                    row.get("n"),
                )


def _series(
    values: Mapping[str, Mapping[str, Any]],
    references: Sequence[Reference],
) -> dict[str, dict[str, str]]:
    """Return each reference series' label and colour, as the selector's."""
    refs = {r.key: r for r in references}
    out = {}
    for got in values.values():
        for s in got:
            if "#" in s or s in out:
                continue
            base, size = nowcasts.unsized(s)
            if base in refs:
                label = nowcasts.zero_shot_label(refs[base], size)
                colour = refs[base].colour
            else:
                model = base.removeprefix("model:")
                label = paperstyle.model_label(model)
                if model.startswith(nowcasts.SIZED_MODELS):
                    label = nowcasts.size_label(label, size)
                colour = paperstyle.model_colour(model)
            out[s] = {"label": label, "color": colour}
    return out


def _variants(
    values: Mapping[str, Mapping[str, Any]], run_list: Sequence[Run]
) -> list[dict[str, Any]]:
    """Return each run's variant models with values, as the selector's.

    Each its entry's `key`, its run (`of`), label and colour, and its
    `checkpoints`: each one's own entry (`nowcasts.variant_id`) and its
    simulations.
    """
    found = {s.rpartition("#")[0] for got in values.values() for s in got}
    out = []
    for r in run_list:
        saved = logs.checkpoints(r.folder) if r.folder is not None else []
        for model in labels.FINETUNED:
            key = nowcasts.variant_group(model, r.key)
            if key not in found:
                continue
            out.append(
                {
                    "key": key,
                    "of": r.key,
                    "label": paperstyle.run_model_label(r.label, model),
                    "color": paperstyle.model_colour(model),
                    "checkpoints": {
                        nowcasts.variant_id(
                            model, split_label(str(s.get("hash")))[0]
                        ): int(s["n_outbreaks"])
                        for _, s, _ in saved
                        if s.get("n_outbreaks")
                    },
                }
            )
    return out


def payload(
    run_list: Sequence[Run],
    references: Sequence[Reference],
    cache: Path,
    score_rows: Iterable[Mapping[str, str]],
    rule: str,
    validation_rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    on_disk: Path | None = None,
) -> dict[str, Any]:
    """Return the overview's data.

    `groups`: each group's key, label, chart row, score (`SCORES`) and
    why it is missing (empty when it has values); `values`: by group, each
    series' [value, forecasts scored] on the log scale, `natural` those
    of the absolute scores; `scores`: on each scale (`SCALES`), each
    level's mean scores themselves and their `parts` (`_Values.score`),
    whose names and fills `parts` gives; `horizons`: these three over the
    nowcasts and over the forecasts alone, not every horizon; `runs`: each
    run's key, label and colour; `variants`: their variant models
    (`_variants`); `series`: each reference series' label and colour;
    `reference`: the random walk's series; `bases`: each series values can be
    scaled to, it first.
    """
    values = {h: _Values() for h in HORIZONS}
    validation(values, run_list, references, validation_rows or {})
    german(values, run_list, references, score_rows, rule, cache, on_disk)
    ebola(values, run_list, references, cache, on_disk)
    for v in values.values():
        v.means()
    shown = {
        h: {
            "values": {g: x for g, x in v.by.items() if x},
            "natural": {g: x for g, x in v.natural.items() if x},
            "scores": v.scores,
        }
        for h, v in values.items()
    }
    # Every series with a value over some part of the horizons.
    by: dict[str, dict[str, Any]] = {g: {} for g in GROUPS}
    for v in values.values():
        for g, x in v.by.items():
            by[g] |= x
    walk = _reference(REFERENCE_MODEL, None, references) or ""
    series = _series(by, references)
    base = nowcasts.unsized(_reference(BASE_MODEL, None, references) or "")[0]
    return {
        "groups": [
            {
                "key": g,
                "label": label,
                "row": 0 if g in ROWS else 1,
                "score": (
                    "geometric mean of "
                    + "; ".join(GROUPS[p] for p in MEANS[g])
                    if g in MEANS
                    else SCORES[g.split(":")[0]]
                ),
                "missing": "" if by[g] else MISSING.get(g, NO_TABLE),
            }
            for g, label in GROUPS.items()
        ],
        **shown["all"],
        "horizons": {h: shown[h] for h in HORIZONS if h != "all"},
        "parts": [[p, labels.WIS_PART_FILLS[p]] for p in labels.WIS_PART_STACK],
        "bases": [
            walk,
            *(s for s in series if base and nowcasts.unsized(s)[0] == base),
        ],
        "runs": [
            {"key": r.key, "label": r.label, "color": r.colour}
            for r in run_list
        ],
        "variants": _variants(by, run_list),
        "series": series,
        "reference": walk,
    }


def section(
    run_list: Sequence[Run],
    references: Sequence[Reference],
    cache: Path,
    score_rows: Iterable[Mapping[str, str]],
    rule: str,
    tip: str = "",
    script: str = "",
    validation_rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    on_disk: Path | None = None,
) -> str:
    """Return the overview section: its note, chart, key and data.

    `tip` is the note's info marker and `script` the page's chart
    script (page/overview.js).
    """
    data = json.dumps(
        payload(
            run_list,
            references,
            cache,
            score_rows,
            rule,
            validation_rows,
            on_disk,
        ),
        separators=(",", ":"),
    ).replace("</", "<\\/")
    return (
        "<p class=mut>WIS (the synthetic validation and Germany) or CRPS "
        "(Ebola), relative to a baseline, where below 1 beats it, or the "
        "scores themselves with their parts. Runs and references are those "
        f"picked at the top of the page.{tip}</p>"
        "<div id=ovscale class=gck></div><div id=ovck class=gck></div>"
        "<div class=card><div id=ovplot></div>"
        "<div id=ovleg class=leg></div></div>"
        f'<script type="application/json" id=ovdata>{data}</script>'
        f"<script>{script}</script>"
    )
