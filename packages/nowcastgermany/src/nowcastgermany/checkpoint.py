# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Score each published Chronos-3 checkpoint.

Each checkpoint (its spec, `slots-<hash>` or a settings hash, staged as
`checkpoint-<spec>`) is a label, run beside `reference`
(randomwalknowcast and zero-shot Chronos-3, ragged and complete). A
label's units forecast and cache; `table` scores the caches into rows
of `evidence/checkpoint-scores.csv` with `rule` = `RULE`:

- `germany`: the development half of the German benchmark
  (packages/nowcastgermany/config/germany.toml), quantile WIS and log WIS on
  each model's own
  quantiles (`nowcastgermany.evaluation.germany_forecasts`), by level.
- `held_out`: the trainer's validation loss from the release's
  settings.json (unit `release`).

No BDBV rows are scored here: the workflow's BDBV check (`bdbvhub.ftcheck`)
scores each released checkpoint on the BDBV releases.

`nowcasts` fits the baselinenowcast models' nowcasts of the development
half into the nowcast cache (`nowcastgermany.evaluation.germany_nowcasts`)
before any unit forecasts, so no unit fits them on its GPU. With
`SCORE_MODELS=cpu` (`MODELS_ENV`) a unit forecasts only its models that
need no GPU (`cpu_models`, the reference's randomwalknowcast), on CPUs;
its GPU pass then finds them done and forecasts Chronos-3 alone.

A German unit splits its chunks of dates over `SCORE_WORKERS` worker
processes (`score_workers`), its rule's threads; each chunk is forecast
as one process would, so the rows are the same. On a card it shares it
forecasts in its own process. On a GPU of its own its workers
(`CUDA_WORKERS_ENV`) ask one model server, which holds the model on the
card, for their passes (`nowcastfoundation.backends.served`). A worker
exits when its coordinator does, which stops its workers on SIGTERM.

Relative scores divide by randomwalknowcast's on the cells every model
and checkpoint of a level made. Every score comes from
`nowcasteval.scoring`, as the paper's and the dashboard's do. Rows are
keyed by checkpoint hash and run, with the checkpoint's outbreaks and
grid.

Usage:
  python -m nowcastgermany.checkpoint germany CACHE LABEL [SEGMENT]
  python -m nowcastgermany.checkpoint nowcasts CACHE
  python -m nowcastgermany.checkpoint release CACHE HASH
  python -m nowcastgermany.checkpoint table CACHE EVIDENCE \\
    CHECKPOINTS HASH...
  python -m nowcastgermany.checkpoint run TRAIN SCORES REFERENCE RUN OUT
  python -m nowcastgermany.checkpoint daily TRAIN SCORES REFERENCE RUN OUT
  python -m nowcastgermany.checkpoint horizons TRAIN SCORES REFERENCE RUN OUT
  python -m nowcastgermany.checkpoint compare OUT TABLE...
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import os
import sys
import time
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from nowcasteval.labels import FINETUNED, base_model
from nowcastfoundation.backends import served
from nowcastfoundation.sidecar import SIDECAR, with_sidecar
from nowcastutils import endpoints, gpulog, stages, workers

RULE: Final = "own-quantile-wis_crps-1000-common"
"""The scoring rule: WIS and CRPS on each model's own quantiles, from
1000 draws on the common random stream (`nowcasteval.marginals`)."""
BASELINE: Final = "randomwalknowcast"
REFERENCE: Final = "reference"
REFERENCE_PIN: Final = "e8a1f5ae338b"
"""The checkpoint the reference pins, which its models never load."""


def reference_label(size: str) -> str:
    """Return the reference's label at Chronos-3 size `size`.

    `REFERENCE` at the default size, else `reference-<size>`, whose
    zero-shot models forecast at that size (`_pin`).
    """
    from nowcastfoundation.backends import chronos3 as backend3

    return REFERENCE if size == backend3.SIZE else f"{REFERENCE}-{size}"


def reference_size(label: str) -> str | None:
    """Return the size a reference label sets, None for none.

    `reference-<size>` sets `size`; `REFERENCE` and checkpoints set none.
    """
    from nowcastfoundation.backends import chronos3 as backend3

    size = label.removeprefix(f"{REFERENCE}-")
    return size if size != label and size in backend3.SIZES else None


def is_reference(label: str) -> bool:
    """Return whether `label` is a reference, at any size."""
    return label == REFERENCE or reference_size(label) is not None


GERMANY_CONFIG: Final = Path("packages/nowcastgermany/config/germany.toml")
"""The German evaluation's config, whose `nowcast.models` the units run."""
GERMANY_UNIT: Final = "germany-days"
"""The cache folder of the German units, which score every one of the
hub's 29 target days."""
GERMANY_CHUNK: Final = 5
"""German dates forecast together (`germany_unit`) unless `SCORE_DATES`
in the environment (local config) says otherwise. Each date has two
tasks (states, ages): small enough for `score.mem_mb`."""
VALIDATION_LOSS_LEVELS: Final = ("leaf", "national", "intermediate")
GERMANY_CELL: Final = ["origin", "location", "target_end_date"]
HORIZON_PARTS: Final = {
    "all": lambda h: h.notna(),
    "nowcast": lambda h: h <= 0,
    "forecast": lambda h: h > 0,
}
"""The parts of the German horizons a table scores: every day, the hub's
days back to the origin (nowcasts), and the days after it (forecasts)."""
COVERAGE: Final = (50, 90)
"""Central intervals scored for coverage: 50% and 90%."""
GERMANY_COVERAGE: Final = (50, 95)
"""The German rows' intervals: the hub's quantiles have no 0.05 or 0.95,
so there is no 90% interval and its rows keep the 95% one the hub
scored (`nowcastgermany.evaluation`)."""
WIS_PARTS: Final = ("dispersion", "overprediction", "underprediction")
"""WIS's components (Bracher et al. 2021), which sum to it."""
REPO: Final = "seabbs/bdbv-hub-modelling"
COLUMNS: Final = [
    "study",
    "level",
    "model",
    "checkpoint",
    "outbreaks",
    "n",
    "n_origins",
    "first_origin",
    "last_origin",
    "rel_wis",
    "rel_log_wis",
    "coverage_50",
    "coverage_90",
    "coverage_95",
    "grid",
    "rule",
    "rel_crps",
    "rel_log_crps",
    "loss",
    "loss_zero_shot",
    "run",
    "target",
    "daily_rule",
    "layout",
    "window",
    "rel_to",
    "wis",
    "crps",
    "n_blocks",
    "horizon_weeks",
    "zone_method",
    "factor",
    "factor_level",
    "dispersion",
    "overprediction",
    "underprediction",
    "precision",
]
"""The evidence table's columns, those of rows of other studies too."""
SORT: Final = ["rule", "study", "level", "model", "outbreaks", "checkpoint"]


# Labels and checkpoints ------------------------------------------------


def german_models(config: Path = GERMANY_CONFIG) -> tuple[str, ...]:
    """Return the models the German evaluation lists (`nowcast.models`)."""
    return tuple(tomllib.loads(Path(config).read_text())["nowcast"]["models"])


ZERO_SHOT: Final = "foundation_zeroshot"
"""The prefix of the zero-shot Chronos-3 models the reference runs."""


def label_models(
    label: str, config: Path = GERMANY_CONFIG, layout: str = "ragged"
) -> tuple[str, ...]:
    """Return the models a label runs, of those the German config lists.

    A reference, at any size (`reference_size`), runs the baseline and
    the zero-shot Chronos-3 models (ragged and complete), so its files
    hold every model its runs are compared with; a checkpoint runs the
    ones fine-tuned on
    simulations (`labels.FINETUNED`), `foundation` in the `layout` it was
    trained on (`segment_layout`).
    """
    models = german_models(config)
    if is_reference(label):
        zero = [m for m in models if m.startswith(ZERO_SHOT)]
        return (BASELINE, *zero)
    return tuple(
        (
            f"foundation_{layout}"
            if m == "foundation" and layout != "ragged"
            else m
        )
        for m in models
        if m in FINETUNED
    )


CHRONOS: Final = "foundation"
"""The prefix of every Chronos-3 model, the models that take a GPU."""


def cpu_models(models: Sequence[str]) -> tuple[str, ...]:
    """Return those of `models` that need no GPU: all but Chronos-3."""
    return tuple(m for m in models if not m.startswith(CHRONOS))


MODELS_ENV: Final = "SCORE_MODELS"
"""The environment variable naming the models a unit forecasts: `cpu`
for those that need no GPU (`cpu_models`), unset or empty for all."""


def only_models(models: Sequence[str], only: str) -> tuple[str, ...]:
    """Return the models a unit forecasts of `models` (`MODELS_ENV`).

    Raises
    ------
    ValueError
        If `only` is neither empty nor `cpu`.
    """
    if not only:
        return tuple(models)
    if only != "cpu":
        raise ValueError(f"{MODELS_ENV}={only}: cpu, or unset for all")
    return cpu_models(models)


def segment_layout(segment: Path | None) -> str:
    """Return the block layout a run's segment trained on.

    From its settings (`layout`, set only when not ragged); a release
    label, with no segment, is ragged.
    """
    if segment is None:
        return "ragged"
    settings = json.loads((Path(segment) / "settings.json").read_text())
    return str(settings.get("layout", "ragged"))


def run_of(settings: Mapping[str, Any]) -> str:
    """Return a checkpoint's run from its settings.

    `one-model`: the series bias; `slots-zeroinit` and `slots`: the
    slots runs; `no-slots`.
    """
    if settings.get("series_bias"):
        return "one-model"
    slots = settings.get("series_slots")
    if not slots:
        return "no-slots"
    return "slots-zeroinit" if slots.get("init") == "zero" else "slots"


def outbreaks_and_grid(settings: Mapping[str, Any]) -> tuple[int, str]:
    """Return a checkpoint's training outbreaks and grid, from settings.json.

    0 and `unknown` where the settings have none.
    """
    return (
        int(settings.get("n_outbreaks") or 0),
        str(settings.get("grid") or "unknown"),
    )


def validation_loss_rows(
    checkpoint: str, settings: Mapping[str, Any]
) -> pd.DataFrame:
    """Return the trainer's validation losses as rows."""
    by = settings.get("held_out_loss_by_level") or {}
    rows = [
        {
            "level": "all",
            "loss": settings.get("held_out_loss", np.nan),
            "loss_zero_shot": settings.get("held_out_loss_start", np.nan),
        }
    ]
    rows += [
        {"level": lv, "loss": by[lv]}
        for lv in VALIDATION_LOSS_LEVELS
        if lv in by
    ]
    out = pd.DataFrame(rows).assign(
        study="held_out",
        model="foundation_zeroshot",
        checkpoint=checkpoint,
        n=settings.get("n_validation", 0),
        n_origins=0,
        rule=RULE,
        target="7day",
    )
    out["loss"] = out["loss"].astype(float)
    return out.reindex(columns=COLUMNS)


# Scores ----------------------------------------------------------------


def tag(rows: pd.DataFrame, label: str) -> pd.DataFrame:
    """Name a label's rows by checkpoint and zero-shot model (`base_model`)."""
    return rows.assign(
        checkpoint="zero-shot" if is_reference(label) else label,
        model=rows["model"].map(base_model),
    )


def matched(rows: pd.DataFrame, cell: list[str]) -> pd.DataFrame:
    """Keep, in each level, the cells every model and checkpoint made."""
    key = rows["model"] + "@" + rows["checkpoint"]
    out = []
    for _, part in rows.assign(_k=key).groupby("level"):
        n = part.groupby(cell)["_k"].nunique()
        full = n.index[n == part["_k"].nunique()]
        out.append(part.set_index(cell).loc[full].reset_index())
    return pd.concat(out, ignore_index=True).drop(columns="_k")


def relative(
    rows: pd.DataFrame,
    study: str,
    metrics: tuple[str, str],
    baseline: str = BASELINE,
    target: str = "7day",
) -> pd.DataFrame:
    """Return mean scores relative to `baseline`, by level and model.

    With the mean WIS and its components, and coverage, where the rows
    have them. Rows are tagged with `target`.
    """
    widths = (*COVERAGE, *GERMANY_COVERAGE)
    extra = [
        "wis",
        *WIS_PARTS,
        *(f"coverage_{p}" for p in dict.fromkeys(widths)),
    ]
    extra = [c for c in extra if c in rows and c not in metrics]
    keys = ["level", "model", "checkpoint"]
    mean = rows.groupby(keys)[[*metrics, *extra]].mean()
    mean["n"] = rows.groupby(keys).size()
    origins = rows.groupby(keys)["origin"]
    mean["n_origins"] = origins.nunique()
    mean["first_origin"] = origins.min()
    mean["last_origin"] = origins.max()
    base = mean.xs((baseline, "zero-shot"), level=("model", "checkpoint"))
    at = mean.index.get_level_values("level")
    for m in metrics:
        mean[f"rel_{m}"] = mean[m] / base[m].reindex(at).to_numpy()
    out = mean.reset_index().assign(study=study, rule=RULE, target=target)
    return out.reindex(columns=COLUMNS)


def merge_evidence(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Add rule rows to the evidence, replacing the checkpoints' old ones.

    The rule's rows of checkpoints not in `new` are kept; rows of any
    other rule are dropped.
    """
    old = old.reindex(columns=COLUMNS)
    mine = set(new["checkpoint"].astype(str))
    old = old.loc[
        (old["rule"] == RULE) & ~old["checkpoint"].astype(str).isin(mine)
    ]
    out = pd.concat([old, new.reindex(columns=COLUMNS)], ignore_index=True)
    return out.sort_values([*SORT, "target"], kind="stable").reset_index(
        drop=True
    )


# Units -----------------------------------------------------------------


WORKERS_ENV: Final = "SCORE_WORKERS"
"""The environment variable with the worker processes a German unit
splits its dates over: its rule's threads (`flowlib.scoring.unit_shell`)."""

START_METHOD: Final = workers.START_METHOD
"""How a unit starts its workers (`nowcastutils.workers.START_METHOD`)."""


CUDA_WORKERS_ENV: Final = "CUDA_SCORE_WORKERS"
"""The worker processes of a German unit on a GPU of its own: each
prepares its dates on the CPU and asks one model server, which holds the
model on the card, for its passes, so the card is fed while the others
prepare theirs (`nowcastfoundation.backends.served`)."""

GPU_LOG: Final = "gpu.csv"
"""A unit's card use, a row a chunk (`nowcastutils.gpulog`), on CUDA."""


def score_workers() -> int:
    """Return the worker processes a German unit splits its dates over.

    `SCORE_WORKERS` (`WORKERS_ENV`), else one: the unit forecasts in its
    own process. On CUDA (`DEVICE`) `CUDA_WORKERS_ENV`, else one, as on a
    card shared with a trainer the unit holds one share.
    """
    if os.environ.get("DEVICE") == "cuda":
        return max(1, int(os.environ.get(CUDA_WORKERS_ENV) or 1))
    return max(1, int(os.environ.get(WORKERS_ENV) or 1))


def score_dates() -> int:
    """Return the German dates a unit forecasts together.

    `SCORE_DATES` from the local config (`flowlib.machine.torch_env`),
    else `GERMANY_CHUNK`: more is faster and holds more in memory.
    """
    return int(os.environ.get("SCORE_DATES") or GERMANY_CHUNK)


SHARD_ENV: Final = "SCORE_SHARD"
"""The environment variable naming a unit's shard, `K/S`: the unit
forecasts only its share of the dates, the `K`th of every `S`. `check`
(`CHECK`) forecasts nothing: it fails if a date is not done, as a unit
run after its shards should find them all done."""

CHECK: Final = "check"


def score_shard() -> tuple[int, int] | str | None:
    """Return the unit's shard and shard count, `CHECK`, or None.

    From `SHARD_ENV`.

    Raises
    ------
    ValueError
        If the setting is neither `K/S` with `0 <= K < S` nor `CHECK`.
    """
    given = os.environ.get(SHARD_ENV)
    if not given:
        return None
    if given == CHECK:
        return CHECK
    k, _, n = given.partition("/")
    if not (k.isdigit() and n.isdigit() and int(k) < int(n)):
        raise ValueError(
            f"{SHARD_ENV}={given}: not K/S with 0 <= K < S, nor {CHECK}"
        )
    return int(k), int(n)


@contextlib.contextmanager
def _locked(root: Path) -> Iterator[None]:
    """Hold the unit folder's lock: shards of a unit append to its files."""
    import fcntl

    with (Path(root) / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


PRECISION_FILE: Final = "precision.txt"


def record_precision(root: Path) -> None:
    """Write the precision a unit forecasts in to its folder."""
    from nowcastfoundation.backends.runtime import (
        inference_precision,
        torch_device,
    )

    Path(root).mkdir(parents=True, exist_ok=True)
    precision = inference_precision(torch_device())
    # Moved into place: a unit's shards write the same file.
    out = Path(root) / PRECISION_FILE
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_text(precision + "\n")
    tmp.rename(out)


def unit_precision(root: Path) -> str:
    """Return the precision a unit forecast in, fp32 if it records none."""
    path = Path(root) / PRECISION_FILE
    return path.read_text().strip() if path.exists() else "fp32"


def _pin(label: str, segment: Path | None = None) -> None:
    """Pin the checkpoint, so no process resolves `latest` mid-run.

    A run's own `segment` folder, when given, is the checkpoint
    (`forecaster.local_checkpoint`), else the release `label` names. A
    reference at a size (`reference_size`) sets the size its zero-shot
    models forecast at.
    """
    if segment is not None:
        os.environ["BDBV_CHRONOS_FT"] = str(segment)
        return
    os.environ["BDBV_CHRONOS_FT"] = (
        REFERENCE_PIN if is_reference(label) else label
    )
    size = reference_size(label)
    if size is not None:
        from nowcastfoundation.backends import chronos3 as backend3

        os.environ[backend3.SIZE_ENV] = size


def _free() -> None:
    """Free JAX's compiled functions, which grow with each origin."""
    import jax

    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()


def _write(frame: pd.DataFrame, path: Path) -> None:
    """Write a gzipped CSV atomically, so a stopped run leaves no part.

    The temporary file is this process's own, as units sharing a cache
    write the same files (the shared truth).
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False, compression="gzip")
    tmp.rename(path)


def german_tasks_dir(
    cache: Path,
    triangle: Path,
    n_samples: int,
    seed: int,
    max_delay: int | None = None,
) -> Path:
    """Return the store of the German tasks every checkpoint scores.

    Keyed on what the tasks are built from: the triangle file's bytes,
    the task-building code (`nowcastgermany.data` and the
    `nowcastutils.dates` it uses),
    the fields of the `ForecastTask` they are pickled as, the draws and
    seed, and the longest delay the models see (`max_delay`).
    """
    import hashlib
    import inspect

    from nowcastgermany import data as dg
    from nowcastutils import base, dates

    h = hashlib.sha256()
    with Path(triangle).open("rb") as f:
        for part in iter(lambda: f.read(1 << 24), b""):
            h.update(part)
    for module in (dg, dates):
        h.update(inspect.getsource(module).encode())
    fields = [f.name for f in dataclasses.fields(base.ForecastTask)]
    h.update(repr(fields).encode())
    h.update(f"{n_samples}-{seed}".encode())
    if max_delay is not None:
        h.update(f"max_delay-{max_delay}".encode())
    return Path(cache) / GERMANY_UNIT / f"tasks-{h.hexdigest()[:12]}"


TRUTH_FILE: Final = "truth.csv.gz"
"""The German truth the plots show (`evaluation.truth_context`)."""

WRITTEN_FILE: Final = "written.tsv"
"""A unit folder's record of each date and model written, with its key."""

EVERY: Final = "*"
"""The model of a record that covers every model of its date."""


def written(root: Path) -> dict[tuple[str, str], str]:
    """Return the key each date's rows of each model were written with.

    Lines are `date<TAB>model<TAB>key`, or `date<TAB>key` for every model
    of the date (`EVERY`); a later line replaces an earlier one.
    """
    path = Path(root) / WRITTEN_FILE
    if not path.exists():
        return {}
    out: dict[tuple[str, str], str] = {}
    for line in path.read_text().splitlines():
        p = line.split("\t")
        if len(p) == 2:
            out[(p[0], EVERY)] = p[1]
        elif len(p) == 3:
            out[(p[0], p[1])] = p[2]
    return out


def _record(root: Path, date: str, keys: Mapping[str, str]) -> None:
    with (Path(root) / WRITTEN_FILE).open("a") as f:
        f.writelines(f"{date}\t{m}\t{k}\n" for m, k in keys.items())


def model_key(model: str) -> str:
    """Return the code key of a model's forecasts, past its tasks.

    The parts of the repository's code the German unit and the model's
    own factory reach, and the German config (`nowcastutils.stages`,
    "german-model"), so an edit to another model, or a change proven to
    leave forecasts as they were, keeps it. "" where a model's rows were
    keyed on their tasks alone before code keys, on the same code.
    """
    return str(stages.stage_value("german-model", variant=model))


def unit_code_value(label: str, layout: str = "ragged") -> str:
    """Return the code key of a unit's rows: its models' (`model_key`).

    The workflow's German unit rules read it as a file, so a unit reruns
    when a model it runs moves; within it, only that model's rows are
    redone (`unit_keys`).
    """
    models = label_models(label, layout=layout)
    kind = REFERENCE if is_reference(label) else "checkpoint"
    keys = {m: model_key(m) for m in models}
    return str(stages.combined_value("german-unit", keys, variant=kind))


MODEL_REVISIONS: Final[Mapping[str, int]] = {
    "foundation_zeroshot_baselinenowcast": 1,
    "foundation_baselinenowcast": 1,
}
"""Revisions of models whose forecasts changed with no change to their
tasks: a checkpoint's rows are keyed on the task store alone, so a bump
redoes that model's rows in every unit. 1: the own quantiles to the
cut-off are the sample quantiles of all nowcast draws, not one draw per
level."""


def unit_keys(models: Sequence[str], tasks: str) -> dict[str, str]:
    """Return the key each model's rows of a unit are written with.

    The task store's name (`german_tasks_dir`), the model's code key
    (`model_key`) where it has one, the model's revision, if it has
    one (`MODEL_REVISIONS`). The device and precision are not in it:
    forecasts on a GPU differ from the CPU's only at float rounding.
    """
    out = {}
    for m in models:
        code = model_key(m)
        key = f"{tasks}-{code}" if code else tasks
        if m in MODEL_REVISIONS:
            key = f"{key}-r{MODEL_REVISIONS[m]}"
        out[m] = key
    return out


def _reaches(path: Path, last: int, targets: Sequence[str]) -> bool:
    """Whether a unit's date file holds `targets` up to `last` days.

    Files written before the forecast days or a target were added are
    forecast again. A file with no `target` column holds 7-day sums.
    """
    if not path.exists():
        return False
    rows = pd.read_csv(path)
    if rows.empty or int(rows["horizon"].max()) < last:
        return False
    held = set(rows["target"]) if "target" in rows else {"7day"}
    return set(targets) <= held


TRIANGLE_ENV = "GERMANY_TRIANGLE"
"""The environment variable with the German triangle's path, which the
workflow sets to the file its fetch rule wrote."""


def triangle_path(config: Any) -> Path:
    """Return the German triangle a unit reads.

    `TRIANGLE_ENV` when set (the workflow's fetched file), else
    `data/raw/germany/<the config's triangle file>`.
    """
    given = os.environ.get(TRIANGLE_ENV)
    if given:
        return Path(given)
    return Path("data/raw/germany") / Path(config.triangle).name


@dataclasses.dataclass(frozen=True)
class _Unit:
    """What a German unit's worker needs to forecast and write its dates."""

    root: Path
    tasks_dir: Path
    models: tuple[str, ...]


_TRIANGLE: list[pd.DataFrame] = []
"""A worker process's German triangle, read once (`_start_worker`)."""


def _start_worker(
    label: str,
    segment: Path | None,
    path: Path,
    counter: Any,
    n_workers: int,
    parent: int,
) -> None:
    """Set up a worker: its checkpoint, its own cores, and the triangle.

    It exits when its coordinator, process `parent`, does.
    """
    from nowcastgermany.data import hub_triangle

    workers.watch_parent(parent)
    _pin(label, segment)
    workers.pin_worker(counter, n_workers)
    _TRIANGLE[:] = [hub_triangle(path)]


def _worker_chunk(
    unit: _Unit, need: tuple[str, ...], chunk: list[str]
) -> list[dict[str, Any]]:
    """Forecast a chunk in a worker process (`_forecast_chunk`)."""
    return _forecast_chunk(unit, _TRIANGLE[0], need, chunk)


def _forecast_chunk(
    unit: _Unit,
    triangle: pd.DataFrame,
    need: tuple[str, ...],
    chunk: list[str],
) -> list[dict[str, Any]]:
    """Forecast a chunk of dates with the models `need`, one file a date.

    Returns the seconds by model and date (`germany_forecasts`). The
    date's rows of the unit's other models are kept.
    """
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    timings: list[dict[str, Any]] = []
    fc = de.germany_forecasts(
        list(need),
        triangle,
        chunk,
        config.n_samples,
        config.seed,
        unit.tasks_dir,
        max_delay=config.truth_delay,
        horizons=config.horizons,
        targets=config.targets,
        timings=timings,
    )
    fc = de.with_truth(fc, triangle, config.truth_delay)
    for date in chunk:
        mine = fc.loc[fc["origin"] == date].reset_index(drop=True)
        out = unit.root / f"{date}.csv.gz"
        if len(need) < len(unit.models) and out.exists():
            # The other models' rows of the date are kept.
            old = pd.read_csv(out)
            kept = old["model"].isin(unit.models) & ~old["model"].isin(need)
            mine = pd.concat([old.loc[kept], mine], ignore_index=True)
        _write(mine, out)
    _free()
    if os.environ.get("DEVICE") == "cuda":
        # This process's card memory, which the coordinator logs.
        timings.append({GPU_KEY: gpulog.torch_memory()})
    return timings


GPU_KEY: Final = "_gpu"
"""A chunk's timings entry holding its process's card memory."""

Chunk = tuple[tuple[str, ...], list[str]]
"""The models a chunk of dates needs, and the dates."""


def _chunk_results(
    unit: _Unit,
    triangle: pd.DataFrame,
    chunks: Sequence[Chunk],
    n_workers: int,
    start: tuple[str, Path | None, Path],
) -> Iterator[tuple[Chunk, list[dict[str, Any]]]]:
    """Yield each chunk with its timings as it is done, in any order.

    In this process with one worker; else over `n_workers` processes
    (`nowcastutils.workers.pooled`), each with its share of the job's
    threads and cores.
    `start` is the label, segment and triangle path a worker loads. On
    an error, or SIGTERM in the main thread, the workers are stopped
    without finishing their chunks.
    """
    if n_workers <= 1 or len(chunks) <= 1:
        for need, chunk in chunks:
            yield (need, chunk), _forecast_chunk(unit, triangle, need, chunk)
        return
    tasks = [(unit, need, chunk) for need, chunk in chunks]
    for (_, need, chunk), timings in workers.pooled(
        _worker_chunk,
        tasks,
        n_workers,
        _start_worker,
        start,
        START_METHOD,
    ):
        yield (need, chunk), timings


def germany_unit(cache: Path, label: str, segment: Path | None = None) -> None:
    """Forecast each German development date, own quantiles with truth.

    Each date is forecast at the German config's horizons (`horizons`):
    the hub's nowcast and the forecast days after it. The fine-tuned
    models load the release `label` names, or a run's own `segment`
    folder (`<run>/train/n<N>`) when given, cached as `label`. Its
    chunks of dates are split over `score_workers()` processes; on CUDA
    they ask one model server, which holds the model on the card, for
    their passes (`nowcastfoundation.backends.served`). With a shard
    (`score_shard`), only its share of the dates; with `CHECK`, none,
    failing if any is not done. With `MODELS_ENV`, only those models
    (`only_models`): the CPU pass records no precision, which is its GPU
    pass's.
    """
    shard = score_shard()
    _pin(label, segment)
    # Started once the checkpoint is pinned, so it loads the unit's.
    serving = shard != CHECK and served.wanted(score_workers())
    with served.serve() if serving else contextlib.nullcontext():
        _unit_dates(cache, label, segment, shard)


def _unit_dates(
    cache: Path,
    label: str,
    segment: Path | None,
    shard: tuple[int, int] | str | None,
) -> None:
    """Forecast a German unit's dates not yet done (`germany_unit`)."""
    from nowcastgermany import evaluation as de
    from nowcastgermany.data import hub_triangle

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    path = triangle_path(config)
    triangle = hub_triangle(path)
    # Built once for every checkpoint, then read back.
    tasks_dir = german_tasks_dir(
        cache, path, config.n_samples, config.seed, config.truth_delay
    )
    root = cache / GERMANY_UNIT / label
    root.mkdir(parents=True, exist_ok=True)
    models = list(label_models(label, layout=segment_layout(segment)))
    run = only_models(models, os.environ.get(MODELS_ENV, ""))
    if len(run) == len(models):
        record_precision(root)
    dates = de.nowcast_dates(config, held_out=False)
    if isinstance(shard, tuple):
        dates = sorted(dates)[shard[0] :: shard[1]]
    # The plots' truth from `plot_start`, shared by every unit.
    _write(
        de.truth_context(triangle, config),
        cache / GERMANY_UNIT / TRUTH_FILE,
    )
    last = max(config.horizons)
    # A date's rows are kept only if forecast from this task store: the
    # tasks' building code is in its name (`german_tasks_dir`). The
    # reference's do not depend on a checkpoint, so each model's are also
    # keyed on its own code and the German config (`model_key`), and a
    # change redoes that model's rows alone.
    want = unit_keys(models, tasks_dir.name)
    have = written(root)
    groups: dict[tuple[str, ...], list[str]] = {}
    for d in dates:
        full = not _reaches(root / f"{d}.csv.gz", last, config.targets)
        need = tuple(
            m
            for m in run
            if full or have.get((d, m), have.get((d, EVERY))) != want[m]
        )
        if need:
            groups.setdefault(need, []).append(d)
    if shard == CHECK and groups:
        missing = sorted(d for ds in groups.values() for d in ds)
        raise RuntimeError(
            f"germany {label}: {len(missing)} dates not done by its shards,"
            f" from {missing[0]}"
        )
    # Rows of a model the label no longer runs (a renamed or dropped
    # model) go from every date, also those nothing is redone on.
    gone = {d for (d, m) in have if m != EVERY and m not in models}
    gone &= set(dates)
    for d in sorted(gone - {d for ds in groups.values() for d in ds}):
        out = root / f"{d}.csv.gz"
        if out.exists():
            old = pd.read_csv(out)
            _write(old.loc[old["model"].isin(models)], out)
    # Dates are forecast `score_dates()` at a time, Chronos-3 predicted for
    # all of them in a few batched passes, and written one file a date so
    # a stopped run resumes. The chunks are the same however many workers
    # forecast them, so their rows are too.
    step = score_dates()
    chunks: list[Chunk] = [
        (need, ds[i : i + step])
        for need, ds in groups.items()
        for i in range(0, len(ds), step)
    ]
    unit = _Unit(root, tasks_dir, tuple(models))
    done = len(dates) - sum(len(c) for _, c in chunks)
    times = root / "timings.csv"
    start = time.monotonic()
    results = _chunk_results(
        unit, triangle, chunks, score_workers(), (label, segment, path)
    )
    # On CUDA the card is sampled while the unit runs, a row a chunk.
    card = gpulog.GpuLog() if os.environ.get("DEVICE") == "cuda" else None
    server = served.client()
    since = time.monotonic()
    with card or contextlib.nullcontext():
        # This process alone records the dates and their timings.
        for (need, chunk), got in results:
            timings = [t for t in got if GPU_KEY not in t]
            with _locked(root):
                # Seconds by model and date, for the `benchmarks` target.
                pd.DataFrame(timings).assign(dates=len(chunk)).to_csv(
                    times, mode="a", header=not times.exists(), index=False
                )
                for date in chunk:
                    _record(root, date, {m: want[m] for m in need})
                if card is not None:
                    now = time.monotonic()
                    memory = [t[GPU_KEY] for t in got if GPU_KEY in t]
                    if server is not None:
                        # The model is the server's, and its memory.
                        memory = [server.memory()]
                    row = card.row(
                        label=label,
                        dates=len(chunk),
                        seconds=round(now - since, 1),
                        **(memory[0] if memory else {}),
                    )
                    gpulog.append(root / GPU_LOG, row)
                    since = now
            done += len(chunk)
            print(
                f"germany {label} {len(chunk)} dates to {chunk[-1]} "
                f"({done}/{len(dates)}): {time.monotonic() - start:.0f} s",
                flush=True,
            )
    print(f"germany {label} done", flush=True)


def _start_nowcast_worker(
    path: Path, counter: Any, n_workers: int, parent: int
) -> None:
    """Set up a nowcast worker: its own cores and the triangle."""
    from nowcastgermany.data import hub_triangle

    workers.watch_parent(parent)
    workers.pin_worker(counter, n_workers)
    _TRIANGLE[:] = [hub_triangle(path)]


def _nowcast_chunk(tasks_dir: Path, chunk: list[str]) -> list[str]:
    """Fit a chunk of dates' nowcasts with this process's triangle.

    Returns the chunk.
    """
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(GERMANY_CONFIG)
    de.germany_nowcasts(
        german_models(),
        _TRIANGLE[0],
        chunk,
        config.n_samples,
        config.seed,
        tasks_dir,
        horizons=config.horizons,
        max_delay=config.truth_delay,
    )
    return chunk


def germany_nowcast_unit(cache: Path) -> None:
    """Fit the baselinenowcast nowcasts of the German development dates.

    Into the nowcast cache (`BASELINENOWCAST_CACHE`), each date as its
    units forecast it, so they only read them. Its chunks of dates
    (`score_dates`) are split over `score_workers()` processes; with a
    shard (`score_shard`), only its share of the dates.
    """
    from nowcastgermany import evaluation as de
    from nowcastgermany.data import hub_triangle

    shard = score_shard()
    config = de.load_germany_config(GERMANY_CONFIG)
    path = triangle_path(config)
    tasks_dir = german_tasks_dir(
        cache, path, config.n_samples, config.seed, config.truth_delay
    )
    dates = sorted(de.nowcast_dates(config, held_out=False))
    if isinstance(shard, tuple):
        dates = dates[shard[0] :: shard[1]]
    step = score_dates()
    chunks = [dates[i : i + step] for i in range(0, len(dates), step)]
    n_workers = score_workers()
    start = time.monotonic()
    if n_workers <= 1 or len(chunks) <= 1:
        _TRIANGLE[:] = [hub_triangle(path)]
        done: Iterator[list[str]] = (
            _nowcast_chunk(tasks_dir, c) for c in chunks
        )
    else:
        done = (
            got
            for _, got in workers.pooled(
                _nowcast_chunk,
                [(tasks_dir, c) for c in chunks],
                n_workers,
                _start_nowcast_worker,
                (path,),
                START_METHOD,
            )
        )
    count = 0
    for chunk in done:
        count += len(chunk)
        print(
            f"nowcasts {len(chunk)} dates to {chunk[-1]} "
            f"({count}/{len(dates)}): {time.monotonic() - start:.0f} s",
            flush=True,
        )
    print("nowcasts done", flush=True)


def release_unit(cache: Path, label: str) -> None:
    """Write a checkpoint's settings.json, with any validation-loss sidecar.

    From the checkpoint staged under the local root first, else from the
    release that holds it (`nowcastgermany.store.holding_release`), as
    the output source says (`nowcastutils.endpoints`).

    Raises
    ------
    FileNotFoundError
        If the checkpoint is neither staged nor held by a release.
    """
    from nowcastfoundation.forecaster import latest_release, staged_name
    from nowcastgermany import store

    root = cache / "heldout"
    root.mkdir(parents=True, exist_ok=True)
    out = root / f"{label}.json"
    staged = endpoints.local_dir(staged_name(label))
    if endpoints.reads_local(
        (staged / "settings.json").is_file(),
        f"The checkpoint {label} is not staged under the local root "
        f"{endpoints.local_root()}",
    ):
        settings = json.loads((staged / "settings.json").read_text())
        held = staged / SIDECAR
        sidecar = json.loads(held.read_text()) if held.is_file() else None
    else:
        tag = store.holding_release(label)
        if tag is None:
            raise FileNotFoundError(
                f"The checkpoint {label} is not staged under the local root "
                f"{endpoints.local_root()}, and no release holds it: not the "
                f"main run's, {latest_release()}."
            )
        settings = store.release_file(tag, "settings.json")
        if settings is None:
            raise FileNotFoundError(f"The release {tag} has no settings.json.")
        # Offloaded checkpoints keep their validation losses in a sidecar.
        sidecar = store.release_file(tag, SIDECAR)
    if sidecar is not None:
        settings = with_sidecar(settings, sidecar)
    out.write_text(json.dumps(settings, indent=1))


# Table -----------------------------------------------------------------


def _cached(root: Path, target: str = "7day") -> pd.DataFrame | None:
    files = sorted(root.glob("*.csv.gz"))
    if not files:
        return None
    dtype = {"origin": str, "target_end_date": str}
    rows = pd.concat([pd.read_csv(f, dtype=dtype) for f in files])
    if "target" not in rows:
        return rows if target == "7day" else None
    keep = rows["target"].fillna("7day") == target
    return rows.loc[keep].drop(columns="target")


def unit_cached(
    label: str, folder: Path, target: str = "7day"
) -> pd.DataFrame | None:
    """Return a label's cached rows of view `target` (`_cached`).

    A reference at another size (`reference_size`) whose rows hold no
    baseline, as one forecast before it ran the baseline, takes those of
    base's `REFERENCE` unit beside it.
    """
    rows = _cached(Path(folder), target)
    if reference_size(label) is None:
        return rows
    if rows is not None and (rows["model"] == BASELINE).any():
        return rows
    base = _cached(Path(folder).parent / REFERENCE, target)
    if base is None:
        return rows
    base = base.loc[base["model"] == BASELINE]
    return base if rows is None else pd.concat([rows, base], ignore_index=True)


def _with_precision(
    rows: pd.DataFrame, folders: Mapping[str, Path]
) -> pd.DataFrame:
    """Give each checkpoint's rows the precision its unit forecast in."""
    at = {
        ("zero-shot" if is_reference(lb) else lb): unit_precision(folder)
        for lb, folder in folders.items()
    }
    return rows.assign(precision=rows["checkpoint"].map(at))


def germany_rows(
    folders: Mapping[str, Path],
    target: str = "7day",
    baseline: str = BASELINE,
    horizons: str = "nowcast",
) -> pd.DataFrame:
    """Return the German development half's rule rows.

    `folders` gives each label's cached German unit. Rows are of the view
    `target` (`7day` or `daily`), relative to zero-shot `baseline`, on
    the part of the horizons `horizons` names (`HORIZON_PARTS`): by
    default the hub's, as the paper scores the teams.
    """
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    parts = []
    for label, folder in folders.items():
        fc = unit_cached(label, folder, target)
        if fc is None or fc.empty:
            continue
        keep = HORIZON_PARTS[horizons](fc["horizon"])
        fc = fc.loc[(fc["origin"] < config.split_date) & keep]
        nat = de.score_germany(fc, config.truth_delay)
        logged = fc.assign(
            value=np.log1p(fc["value"].clip(lower=0)),
            truth=np.log1p(fc["truth"]),
        )
        log = de.score_germany(logged, config.truth_delay)
        log = log[["model", *GERMANY_CELL, "wis"]].rename(
            columns={"wis": "log_wis"}
        )
        sc = nat.merge(log, on=["model", *GERMANY_CELL])
        parts.append(tag(sc, label))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    sc = pd.concat(parts, ignore_index=True).rename(columns={"pool": "level"})
    out = relative(
        matched(sc, GERMANY_CELL),
        "germany",
        ("wis", "log_wis"),
        baseline,
        target,
    )
    return _with_precision(out, folders)


def _existing(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=list(columns))
    return pd.read_csv(path)


def table(
    cache: Path, evidence: Path, checkpoints: Path, hashes: Sequence[str]
) -> pd.DataFrame:
    """Score the caches of `hashes` and the reference into the tables.

    Rows of other rules, and of this rule for other checkpoints, are kept.
    """
    meta = {}
    for h in hashes:
        settings = json.loads((cache / "heldout" / f"{h}.json").read_text())
        meta[h] = (settings, *outbreaks_and_grid(settings))
    labels = [REFERENCE, *hashes]
    # No BDBV rows are computed (the BDBV check's, `bdbvhub.ftcheck`), and
    # those already in `evidence` are kept.
    new = pd.concat(
        [
            germany_rows({lb: cache / GERMANY_UNIT / lb for lb in labels}),
            *(validation_loss_rows(h, m[0]) for h, m in meta.items()),
        ],
        ignore_index=True,
    )
    new["outbreaks"] = new["checkpoint"].map({h: m[1] for h, m in meta.items()})
    new["outbreaks"] = new["outbreaks"].fillna(0).astype(int)
    new["grid"] = new["checkpoint"].map({h: m[2] for h, m in meta.items()})
    runs = {h: run_of(m[0]) for h, m in meta.items()}
    new["run"] = new["checkpoint"].map(runs).fillna("zero-shot")
    merged = merge_evidence(_existing(evidence, COLUMNS), new)
    merged.round(4).to_csv(evidence, index=False)
    ck = _existing(checkpoints, ["checkpoint", "outbreaks", "grid"])
    add = pd.DataFrame(
        [(h, m[1], m[2]) for h, m in meta.items()],
        columns=["checkpoint", "outbreaks", "grid"],
    )
    ck = pd.concat(
        [ck.loc[~ck["checkpoint"].astype(str).isin(add["checkpoint"])], add],
        ignore_index=True,
    )
    ck.to_csv(checkpoints, index=False)
    return new


def _segments(train: Path) -> list[Path]:
    """Return a run's saved segments `n<N>` with settings, smallest first."""
    return sorted(
        (
            d
            for d in Path(train).glob("n*")
            if d.name[1:].isdigit() and (d / "settings.json").is_file()
        ),
        key=lambda d: int(d.name[1:]),
    )


def _reference_of(reference: Path | str) -> str:
    """Return the label of a reference unit's folder.

    Its name at a size (`reference_size`), else `REFERENCE`.
    """
    name = Path(reference).name
    return name if reference_size(name) is not None else REFERENCE


VIEWS: Final = {"7day": "7-day sums", "daily": "daily counts"}
"""The German views' names in the daily comparison's sets."""


def daily_table(
    train: Path, scores: Path, reference: Path, run: str
) -> pd.DataFrame:
    """Return a run's checkpoints on both German views, for the SI.

    Each saved segment's relative WIS on the 7-day sums (against the
    config's `baseline`) and on the daily counts (against its
    `daily_baseline`), by level, in the comparison layout (`set`, `run`,
    `outbreaks`, `score`) of `paperpipe.evidence.comparison_figure`.
    """
    from nowcastgermany import evaluation as de

    config = de.load_germany_config(
        "packages/nowcastgermany/config/germany.toml"
    )
    folders = {_reference_of(reference): Path(reference)} | {
        d.name: Path(scores) / d.name
        for d in _segments(train)
        if (Path(scores) / d.name).is_dir()
    }
    outbreaks = {
        d.name: outbreaks_and_grid(
            json.loads((d / "settings.json").read_text())
        )[0]
        for d in _segments(train)
    }
    bases = {"7day": config.baseline, "daily": config.daily_baseline}
    parts = []
    for target in config.targets:
        rows = germany_rows(folders, target, bases[target])
        rows = rows.loc[rows["checkpoint"].isin(outbreaks)]
        parts.append(
            pd.DataFrame(
                {
                    "set": f"Germany, {VIEWS[target]}, " + rows["level"],
                    "run": run,
                    "outbreaks": rows["checkpoint"].map(outbreaks),
                    "score": rows["rel_wis"],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def horizon_table(
    train: Path, scores: Path, reference: Path, run: str
) -> pd.DataFrame:
    """Return a run's checkpoints on each part of the German horizons.

    Each saved segment `n<N>` of `train` and zero-shot (`reference`), by
    level and model, on every horizon, the nowcasts and the forecasts
    (`HORIZON_PARTS`), each row tagged with its part as `horizons`, with
    its checkpoint's outbreaks (0 for zero-shot) and the run's name.
    """
    segments = _segments(train)
    folders = {_reference_of(reference): Path(reference)} | {
        d.name: Path(scores) / d.name
        for d in segments
        if (Path(scores) / d.name).is_dir()
    }
    outbreaks = {
        d.name: outbreaks_and_grid(
            json.loads((d / "settings.json").read_text())
        )[0]
        for d in segments
    }
    parts = [
        germany_rows(folders, horizons=part).assign(horizons=part)
        for part in HORIZON_PARTS
    ]
    new = pd.concat(parts, ignore_index=True)
    new["outbreaks"] = new["checkpoint"].map(outbreaks).fillna(0).astype(int)
    new["run"] = np.where(new["checkpoint"] == "zero-shot", "zero-shot", run)
    return new.reindex(columns=[*COLUMNS, "horizons"])


def run_table(
    train: Path, scores: Path, reference: Path, run: str
) -> pd.DataFrame:
    """Score a run's own saved checkpoints into the tables' rows.

    Each saved segment `n<N>` of `train` is a checkpoint labelled `n<N>`:
    its German unit cached in `scores/n<N>` (rule score_run_germany),
    beside zero-shot's in `reference`, and its validation losses from its
    settings and sidecar. Rows carry the run's name as `run`.
    """
    segments = _segments(train)
    settings = {}
    for d in segments:
        sidecar = d / SIDECAR
        settings[d.name] = with_sidecar(
            json.loads((d / "settings.json").read_text()),
            json.loads(sidecar.read_text()) if sidecar.is_file() else None,
        )
    folders = {_reference_of(reference): Path(reference)} | {
        d.name: Path(scores) / d.name
        for d in segments
        if (Path(scores) / d.name).is_dir()
    }
    new = pd.concat(
        [
            germany_rows(folders),
            *(validation_loss_rows(lb, s) for lb, s in settings.items()),
        ],
        ignore_index=True,
    )
    meta = {lb: outbreaks_and_grid(s) for lb, s in settings.items()}
    new["outbreaks"] = new["checkpoint"].map(
        {lb: m[0] for lb, m in meta.items()}
    )
    new["outbreaks"] = new["outbreaks"].fillna(0).astype(int)
    new["grid"] = new["checkpoint"].map({lb: m[1] for lb, m in meta.items()})
    new["run"] = np.where(new["checkpoint"] == "zero-shot", "zero-shot", run)
    return new.reindex(columns=COLUMNS)


def comparison(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Return the runs' tables as one, with zero-shot's rows once."""
    rows = pd.concat(tables, ignore_index=True)
    zero = rows["run"] == "zero-shot"
    return pd.concat(
        [rows.loc[zero].drop_duplicates(), rows.loc[~zero]],
        ignore_index=True,
    )


def main(argv: Sequence[str]) -> None:
    """Run one unit, or rebuild the tables."""
    if len(argv) < 2:
        raise SystemExit(__doc__)
    study, cache = argv[0], Path(argv[1])
    if study == "germany" and 3 <= len(argv) <= 4:
        segment = Path(argv[3]) if len(argv) == 4 else None
        if score_shard() == CHECK:
            # The gather, a CPU job, keeps the precision its shards
            # recorded, so it asks no device for one.
            root = cache / GERMANY_UNIT / argv[2]
            os.environ["PRECISION"] = unit_precision(root)
        germany_unit(cache, argv[2], segment)
    elif study == "nowcasts" and len(argv) == 2:
        germany_nowcast_unit(cache)
    elif study == "release" and len(argv) == 3:
        release_unit(cache, argv[2])
    elif study == "run" and len(argv) == 6:
        out = run_table(cache, Path(argv[2]), Path(argv[3]), argv[4])
        out.round(4).to_csv(argv[5], index=False)
    elif study == "daily" and len(argv) == 6:
        out = daily_table(cache, Path(argv[2]), Path(argv[3]), argv[4])
        out.round(4).to_csv(argv[5], index=False)
    elif study == "horizons" and len(argv) == 6:
        out = horizon_table(cache, Path(argv[2]), Path(argv[3]), argv[4])
        out.round(4).to_csv(argv[5], index=False)
    elif study == "compare" and len(argv) >= 3:
        tables = [pd.read_csv(p) for p in argv[2:]]
        comparison(tables).to_csv(cache, index=False)
    elif study == "table" and len(argv) >= 4:
        new = table(cache, Path(argv[2]), Path(argv[3]), argv[4:])
        print(new.round(3).to_string(index=False), flush=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
