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
  each run's checkpoints' (`EBOLA_SKILL`), `rel_log_crps` and `rel_crps` from
  `nowcasteval.scoring.pairwise_skill` on the forecasts the models
  share (`bdbvhub.devunit.skill_rows`).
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

REFERENCE_MODEL = "randomwalknowcast"
"""The model every value is scaled to: every dataset has it."""

GROUPS: dict[str, str] = {
    "overall": "Overall mean",
    "validation": "Synthetic validation",
    "germany": "Germany mean",
    "ebola": "Ebola mean",
    "germany:national": "Germany national",
    "germany:age": "Germany by age",
    "germany:states": "Germany by state",
    "ebola:national": "Ebola national",
    "ebola:provinces": "Ebola provinces",
}
"""The groups, in page order: the means, then the score tables' levels."""

MEANS: dict[str, tuple[str, ...]] = {
    "germany": ("germany:national", "germany:age", "germany:states"),
    "ebola": ("ebola:national", "ebola:provinces"),
    "overall": ("validation", "germany", "ebola"),
}
"""The groups each mean is over, equally weighted, in the order made."""

ROWS = ("overall", "validation", "germany", "ebola")
"""The groups of the chart's first row; the others are its second."""

VALIDATION_VALUE = "rel_log_wis_walk"
"""The validation table's column of the log-scale values."""

SCORES = {
    "validation": "relative WIS",
    "germany": "relative WIS",
    "ebola": "pairwise relative CRPS",
}
"""What a dataset's values are, for a bar's tooltip."""

MISSING = {
    "validation": "no random walk nowcast on the validation simulations yet",
}
"""Why a group has no values where its tables do not give them."""

NO_TABLE = "no score table yet"
"""Why a group with no table written has no values."""

RUN_TABLE = "reports/checkpoint-scores.csv"
"""A run's own German table (workflow rule run_table)."""

EBOLA_SKILL = "ebola-skill"
"""The Ebola skill tables' folder: the reference models' in the scoring
cache, each checkpoint's in its run's `scores/` (workflow rules/ebola.smk)."""

GERMAN_TARGET = "7day"
"""The German view scored: the hub's 7-day sums."""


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


def _german_row(row: Mapping[str, str], rule: str) -> bool:
    return (
        row.get("study") == "germany"
        and row.get("rule") == rule
        and (row.get("target") or GERMAN_TARGET) == GERMAN_TARGET
        and not (row.get("layout") or "").strip()
    )


def german(
    values: _Values,
    run_list: Sequence[Run],
    references: Sequence[Reference],
    score_rows: Iterable[Mapping[str, str]],
    rule: str,
    cache: Path,
    on_disk: Path | None = None,
) -> None:
    """Add Germany's values: each run's own table, then the cache's.

    A run with no table yet has its finished units' (`partial.german`).
    """
    for r in run_list:
        if r.folder is None:
            continue
        table = _rows(Path(r.folder) / RUN_TABLE)
        for row in table or _finished(r, cache, on_disk):
            if not _german_row(row, rule):
                continue
            model = row.get("model", "")
            if row.get("checkpoint") == "zero-shot":
                series = _reference(model, r.size, references)
            else:
                series = checkpoint(r.key, row.get("outbreaks"), model)
            values.add(
                f"germany:{row.get('level')}",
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
        values.add(
            f"germany:{row.get('level')}",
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
    values: _Values,
    run_list: Sequence[Run],
    references: Sequence[Reference],
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """Add the synthetic validation's values, over every horizon and level.

    `rows` are each run's validation score rows, by its key. Rows scored
    without the random walk nowcast (no `rel_log_wis_walk`) have no value.
    """
    for r in run_list:
        for row in rows.get(r.key, ()):
            if row.get("level") != "all" or row.get("horizons") != "all":
                continue
            if row.get("checkpoint") == "zero-shot":
                model = str(row.get("model", ""))
                series = _reference(model, r.size, references)
            else:
                series = checkpoint(r.key, row.get("outbreaks"))
            values.add(
                "validation",
                series,
                row.get(VALIDATION_VALUE),
                row.get("rel_wis_walk"),
                row.get("n"),
            )


def ebola(
    values: _Values,
    run_list: Sequence[Run],
    references: Sequence[Reference],
    cache: Path,
) -> None:
    """Add Ebola's values: the reference models', then each checkpoint's."""
    folder = Path(cache) / EBOLA_SKILL
    for path in sorted(folder.glob(f"{nowcasts.REFERENCE}*.csv")):
        size = nowcasts.folder_size(path.stem)
        for row in _rows(path):
            values.add(
                f"ebola:{row.get('level')}",
                _reference(row.get("model", ""), size, references),
                row.get("rel_log_crps"),
                row.get("rel_crps"),
                row.get("n"),
            )
    for r in run_list:
        if r.folder is None:
            continue
        sizes = _sizes(r)
        for path in sorted(
            Path(r.folder, "scores", EBOLA_SKILL).glob("n*.csv")
        ):
            n = sizes.get(path.stem) or _count(path.stem[1:])
            for row in _rows(path):
                model = row.get("model", "")
                if model == path.stem:
                    series = checkpoint(r.key, n)
                elif model == REFERENCE_MODEL:
                    series = _reference(model, r.size, references)
                else:
                    continue
                values.add(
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
    of the absolute scores; `runs`: each run's key, label and colour;
    `variants`: their variant models (`_variants`); `series`: each
    reference series' label and colour; `reference`: the random walk's
    series.
    """
    values = _Values()
    validation(values, run_list, references, validation_rows or {})
    german(values, run_list, references, score_rows, rule, cache, on_disk)
    ebola(values, run_list, references, cache)
    values.means()
    by = values.by
    return {
        "groups": [
            {
                "key": g,
                "label": label,
                "row": 0 if g in ROWS else 1,
                "score": (
                    "geometric mean of "
                    + ", ".join(GROUPS[p] for p in MEANS[g])
                    if g in MEANS
                    else SCORES[g.split(":")[0]]
                ),
                "missing": "" if by[g] else MISSING.get(g, NO_TABLE),
            }
            for g, label in GROUPS.items()
        ],
        "values": {g: v for g, v in by.items() if v},
        "natural": {g: v for g, v in values.natural.items() if v},
        "runs": [
            {"key": r.key, "label": r.label, "color": r.colour}
            for r in run_list
        ],
        "variants": _variants(by, run_list),
        "series": _series(by, references),
        "reference": _reference(REFERENCE_MODEL, None, references) or "",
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
        "<p class=mut>Relative WIS (the synthetic validation and Germany) or "
        "CRPS (Ebola) against the random walk nowcast, on the forecasts each "
        f"model shares with the others; below 1 beats it.{tip}</p>"
        "<div id=ovck class=gck></div><div id=ovref class=gck></div>"
        "<div id=ovscale class=gck></div>"
        "<div class=card><div id=ovplot></div>"
        "<div id=ovleg class=leg></div></div>"
        f'<script type="application/json" id=ovdata>{data}</script>'
        f"<script>{script}</script>"
    )
