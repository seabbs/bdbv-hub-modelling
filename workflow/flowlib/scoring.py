"""Checkpoint scoring units' commands and the German report's arguments.

A unit is one `nowcastgermany.checkpoint` study for one checkpoint
label, cached under its study folder (rules/score.smk). `Scoring` holds
what `score.smk`, `evaluate.smk` and the report rules ask of the units;
`common.smk` builds one and binds its methods.
"""

from __future__ import annotations

import ast
import hashlib
import os
import shlex
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from flowlib import (
    compute,
    forecast,
    gpushare,
    machine,
    notify,
    releases,
    runs,
)
from flowlib.training import Training
from nowcastutils import codekey, stages

EVALUATE = "uv run --group chronos python -m nowcastgermany.checkpoint"
"""The scoring CLI."""

REFERENCE_NAMES = {
    "reference": "Zero-shot",
    "randomwalknowcast": "Random walk nowcast",
}
"""The German report's names of the reference unit's models."""

REFERENCE = "reference"

BASELINE = "randomwalknowcast"
"""The reference unit's model no Chronos-3 size changes."""
"""The label of the unit of the models no checkpoint changes."""

REFERENCE_ENTRY = "nowcastgermany.checkpoint"
"""The German scoring unit's module: the reference's forecasts depend on
the repository's modules it imports (`nowcastutils.codekey`)."""

REFERENCE_FILES = ("packages/nowcastgermany/config/germany.toml",)
"""What else the reference's forecasts depend on: the German config."""


NOWCAST_MODULES = (
    "nowcastbaselines.baselinenowcast",
    "nowcastbaselines.randomwalk",
    "nowcastutils.hierarchy",
    "nowcastutils.dates",
)
"""The modules whose imports the nowcast cache key follows
(`nowcastfoundation.forecaster._nowcast_code`)."""

NOWCAST_SOURCE = (
    "packages/nowcastfoundation/src/nowcastfoundation/forecaster.py"
)
"""The forecaster, whose nowcast functions the nowcast cache key hashes."""

NOWCAST_FUNCTIONS = (
    "baselinenowcast_draws",
    "_zone_draws",
    "_walked",
    "_by_place",
    "seven_day_nowcast",
    "_pack",
    "_unpack",
)
"""The forecaster's functions whose source the nowcast cache key hashes."""


def _code(entries: Sequence[str], extra: Sequence[str]) -> list[str]:
    """Return the files modules `entries` import, and `extra`, repo-relative.

    Only the repository's modules the job imports (`codekey.module_files`),
    so a change to one it never imports keeps its key. The imports are
    followed once a process (`_imports`), as a run asks for a key per job;
    `_digest` still reads the files each time.
    """
    return list(_imports(tuple(entries), tuple(extra)))


@cache
def _imports(
    entries: tuple[str, ...], extra: tuple[str, ...]
) -> tuple[str, ...]:
    repo = codekey.PACKAGES.parent
    files = [
        str(Path(f).relative_to(repo)) for f in codekey.module_files(entries)
    ]
    return tuple(sorted([*files, *extra]))


def _digest(files: Sequence[str]) -> str:
    """Return the digest of repo-relative files (`codekey.digest`).

    Hashed once a process while the files' times and sizes stay the same
    (`_hashed`), as a run asks for a key per job; an edited file is
    hashed again.
    """
    repo = codekey.PACKAGES.parent
    stamps = []
    for f in files:
        stat = (repo / f).stat()
        stamps.append((f, stat.st_mtime_ns, stat.st_size))
    return _hashed(repo, tuple(stamps))


@cache
def _hashed(repo: Path, stamps: tuple[tuple[str, int, int], ...]) -> str:
    return codekey.digest([repo / f for f, _, _ in stamps], repo)


def nowcast_code_key(source: Path | str | None = None) -> str:
    """Return the key of the code the nowcast cache key hashes.

    The digest of `NOWCAST_MODULES`' files (`_digest`) and the source of
    `NOWCAST_FUNCTIONS` in the forecaster (`source`, by default
    `NOWCAST_SOURCE`), decorators included, read without importing it.
    So the German nowcast stamps rerun when the nowcasts' cache keys
    move, and not on an edit elsewhere in the forecaster, which would
    only find every nowcast cached.
    """
    path = Path(source or codekey.PACKAGES.parent / NOWCAST_SOURCE)
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    defs = {
        n.name: n
        for n in ast.parse(text).body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    h = hashlib.sha256(_digest(_code(NOWCAST_MODULES, ())).encode())
    for name in NOWCAST_FUNCTIONS:
        node = defs[name]
        start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        h.update("".join(lines[start - 1 : node.end_lineno]).encode())
    return h.hexdigest()[:12]


def reference_code(label: str) -> list[str]:
    """Return the files the reference unit depends on; none for a checkpoint."""
    if label != REFERENCE:
        return []
    return _code([REFERENCE_ENTRY], REFERENCE_FILES)


def key_file(folder: Path | str, name: str, key: str) -> str:
    """Return the file that stands for `key`, made once; `folder/name-key`.

    Every profile reruns a job on file times only (`rerun-triggers:
    mtime`), so a code key reaches a rule as an input file named by the
    key. The first key in `folder` is dated from the epoch, so outputs
    made before keys existed stay current; a later one (the code changed)
    is dated now, so the rule reruns once. Checkouts with other code each
    keep their own file, so two sharing one ROOT never rerun each other's
    work back and forth. Written at DAG build, atomically.
    """
    folder = Path(folder)
    path = folder / f"{name}-{key}.key"
    if path.is_file():
        return str(path)
    folder.mkdir(parents=True, exist_ok=True)
    # Its own name's keys alone: a key holds no `-`, so `reference-tiny`'s
    # are not `reference`'s.
    first = not any(
        "-" not in p.stem[len(name) + 1 :] for p in folder.glob(f"{name}-*.key")
    )
    fd, name_ = tempfile.mkstemp(dir=folder, prefix=f".{path.name}.")
    os.close(fd)
    tmp = Path(name_)
    tmp.write_text(f"{key}\n")
    if first:
        os.utime(tmp, (0, 0))
    tmp.replace(path)
    return str(path)


GERMANY_TRIANGLE = "germany/COVID-19_hospitalizations.csv"
"""The German data under ROOT (rule germany_triangle), which every German
unit reads."""


def germany_key() -> str:
    """Return the German units' code key (`Scoring.germany_key_input`).

    A digest of the files the scoring unit's module imports and the
    German config (`REFERENCE_ENTRY`, `REFERENCE_FILES`).
    """
    return _digest(_code([REFERENCE_ENTRY], REFERENCE_FILES))


def unit_inputs(local: Mapping[str, str], name: str) -> list[str]:
    """Return what German unit `name` is made from that no unit makes.

    Its code key's file (`key_file`, by the unit's key name: a reference
    label, or `<run>-n<N>` for a run's checkpoint) and the German data
    (`GERMANY_TRIANGLE`). A done stamp older than either is made again.
    """
    return [
        key_file(f"{local['SCORE_CACHE']}/keys", name, germany_key()),
        f"{local['ROOT']}/{GERMANY_TRIANGLE}",
    ]


def reference_key(label: str) -> str:
    """Return a digest of `reference_code`'s contents ("" for a checkpoint).

    The reference unit reads it as a file (`Scoring.reference_key_input`),
    and redoes only the rows of the models whose own key moved.
    """
    files = reference_code(label)
    return _digest(files) if files else ""


FT_CHECK_ENTRY = "bdbvhub.ftcheck"
"""The BDBV check's module: its forecasts depend on the repository's
modules it imports (the models, the release tasks), past the data."""

FT_CHECK_FILES = ("packages/nowcastbdbv/config/backtest.toml",)
"""What else the BDBV check's forecasts depend on: the backtest config.
The active-zone rule in packages/nowcastfoundation/config/finetune.toml
is keyed by its values (`ft_check_key`), so a new checkpoint pinned there
reruns only the fine-tuned model."""


def ft_check_code() -> list[str]:
    """Return the files the BDBV check's forecasts depend on."""
    return _code([FT_CHECK_ENTRY], FT_CHECK_FILES)


def ft_check_key(root: Path | str = ".") -> str:
    """Return a digest of `ft_check_code` and the active-zone rule.

    The check's forecasts read it as a file (`key_file`), so they rerun
    when it changes, not on a checkout. The rule is read from `root`.
    """
    import hashlib
    import tomllib

    conf = tomllib.loads(
        (
            Path(root) / "packages/nowcastfoundation/config/finetune.toml"
        ).read_text()
    )
    rule = {k: v for k, v in conf.items() if k.startswith("active_zone")}
    h = hashlib.sha256(_digest(ft_check_code()).encode())
    h.update(repr(sorted(rule.items())).encode())
    return h.hexdigest()[:12]


FT_CHECK_SCORE_ENTRY = "bdbvhub.reporting.ftcheck_scores"
"""The BDBV check's scoring module, run once a forecast folder."""


def ft_check_score_key() -> str:
    """Return a digest of the code that scores a BDBV check folder.

    Of the modules `FT_CHECK_SCORE_ENTRY` imports and the backtest config.
    It names the stored scores, so other code scores a folder again and
    makes none of its forecasts again (`ft_check_key`).
    """
    return _digest(_code([FT_CHECK_SCORE_ENTRY], FT_CHECK_FILES))


EVALUATOR_ENTRY = "nowcastfoundation.finetune.evaluate"
"""The validation-loss evaluator's module
(`workflow/scripts/evaluate_offloaded.py` runs it)."""

EVALUATOR_FILES = (
    "workflow/scripts/evaluate_offloaded.py",
    "workflow/flowlib/evaluations.py",
)
"""The evaluation rules' script and the files it writes by."""


def evaluator_code() -> list[str]:
    """Return the files the validation-loss evaluation's results depend on."""
    return _code([EVALUATOR_ENTRY], EVALUATOR_FILES)


EVALUATOR_KEY = "evaluator_stage"
"""The name of the evaluation rules' key files (`key_file`), keyed on the
evaluator's stage value (`nowcastutils.stages`), apart from the file
digests' `evaluator` files."""


def unit_shell(study: str, segment: str = "", shard: str = "") -> str:
    """Return a unit's shell command, as a rule's `shell:` template.

    The unit of `study` caches under {params.cache} as {params.label};
    `segment`, if given, is the run's own checkpoint folder it loads.
    When it starts is the scheduler's: its rule's `resources` (memory,
    GPU) against the machine's (flowlib.machine). A German unit splits
    its dates over as many worker processes as its rule has threads.
    `shard` "each" forecasts only shard {wildcards.shard} of
    {params.shards} of them; "check" forecasts none and fails if any is
    not done (`nowcastgermany.checkpoint.score_shard`).
    """
    # The German unit reads the triangle its rule takes as input.
    triangle = (
        "SCORE_WORKERS={threads} GERMANY_TRIANGLE={input.germany} "
        if study == "germany"
        else ""
    )
    part = {
        "": "",
        "each": "SCORE_SHARD={wildcards.shard}/{params.shards} ",
        "check": "SCORE_SHARD=check ",
    }[shard]
    return (
        f"mkdir -p {{params.copy_back}} && "
        f"env {{params.env}} {triangle}{part}{EVALUATE} {study} "
        f"{{params.cache}} {{params.label}} {segment}> {{log}} 2>&1 "
        f"&& touch {{output}}"
    )


def reference_size(label: str) -> str | None:
    """Return the Chronos-3 size of reference label `label`, else None.

    `reference` is at the default size, `reference-<size>` at `size`
    (`sized`); a checkpoint's label is no reference.
    """
    if label == "reference":
        return runs.SIZE
    size = label.removeprefix("reference-")
    return size if size != label and size in runs.SIZES else None


def sized(label: str, size: str) -> str:
    """Return reference `label`'s label at Chronos-3 size `size`.

    `label` at the default size, else `<label>-<size>`, whose zero-shot
    models forecast at `size` (`nowcastgermany.checkpoint.reference_size`).
    """
    return label if size == runs.SIZE else f"{label}-{size}"


def report_args(
    run: str,
    saved: Iterable[int],
    references: Iterable[str],
    unit_dir: str,
    size: str = runs.SIZE,
    real: bool = False,
) -> str:
    """Return the German report's LABEL=NAME arguments and reference folders.

    `saved` are the run's saved prefixes; each reference label's rows,
    randomwalknowcast's among them, are read from `unit_dir`/<label> at
    the run's `size` (`sized`). The names of a run on real data alone
    (`real`) say it trained on the dates.
    """
    note = f", {runs.TRAINED_ON}" if real else ""
    names = REFERENCE_NAMES | {f"n{n}": f"{run} n{n}{note}" for n in saved}
    args = [shlex.quote(f"{k}={v}") for k, v in names.items()]
    args += [f"--from {lb}={unit_dir}/{sized(lb, size)}" for lb in references]
    return " ".join(args)


GERMANY_UNIT = "germany-days"
"""The German units' cache folder, as `evaluation.checkpoint.GERMANY_UNIT`."""

NOWCAST_CACHE = "baselinenowcast"
"""The score cache's folder of the baselinenowcast models' nowcasts, which
every scoring job reads and adds to
(`nowcastfoundation.forecaster.cached_nowcast`): they do not depend on the
checkpoint."""

NOWCAST_SHARDS = "nowcast-shards"
"""The score cache's folder of the stamps of `NOWCAST_CACHE`'s fits of
the German development dates, one a shard (`nowcast_shard`)."""

CPU_SHARDS = "cpu-shards"
"""A German unit folder's stamps of a reference's models forecast on
CPUs (`cpu_shards`), one a shard."""

NOWCAST_WORKER_MB = 2048
"""The least memory (MB) of each worker fitting German nowcasts, an
estimate: the triangle, a chunk of dates' tasks and their nowcasts. Its
benchmark's peak takes over once it has one."""

QUANTILE_CACHE = "chronos-quantiles"
"""The score cache's folder of Chronos-3's quantiles of each group, which
every forecasting job reads and adds to
(`nowcastfoundation.forecaster.cached_quantiles`): a release's block is
predicted once for its own forecast and every later release's coupling,
across shards, runs and reruns."""

WORKER_MB = 4608
"""The least memory (MB) of each of a German unit's worker processes,
each holding what one process forecasting a chunk of dates holds: a
worker peaked at 4.6 GB, and the reference unit's four at 17.7 GB with
their coordinator (laptop CPU, five dates a chunk)."""

COORDINATOR_MB = 1024
"""The memory (MB) a German unit's coordinator holds beside its workers."""

GPULOG = "packages/nowcastutils/src/nowcastutils/gpulog.py"
"""The script that samples a GPU job's card while it runs."""

GPU_JOBS = "gpu-jobs.csv"
"""The score cache's log of each GPU job's card use, a row a job
(`nowcastutils.gpulog.wrap`): its wildcards, seconds, and the card's
mean and most utilisation and most memory in use, clocks, power against
its limit, temperature, throttle reasons, PCIe link, card and host."""

GPU_SERVER_MB = 9_216
"""The memory (MB) of the model server of a German unit on a GPU of its
own (`compute.GPU_UNIT_WORKERS`), the one process that holds the model
for its workers (`nowcastfoundation.backends.served`): a reference
shard, one process holding the model and forecasting alone, peaked near
8 GB on the LSHTM cluster (sacct), with a margin. Its workers hold no
model and take `WORKER_MB` each, a CPU worker's, which holds one. A unit
killed at it retries with twice (`memory.per_attempt`)."""

EVALUATION_WORKER_MB = 3072
"""The least memory (MB) of a validation-loss shard's model and batches: base
Chronos-3 with the adapter merged and one batch's activations
(`nowcastfoundation.finetune.evaluate.shard_entries`). Its benchmark's
peak takes over once it has one."""

EVALUATION_COORDINATOR_MB = 2048
"""The memory (MB) a validation-loss shard holds beside its model: the
validation blocks and its entries."""


class Scoring:
    """The checkpoint scoring units of a workflow config on this machine.

    Parameters
    ----------
    config : mapping
        The workflow config (`score`).
    local : mapping
        This machine's settings (`localconfig.read`): SCORE_CACHE and
        FORECAST_DEVICE/FORECAST_THREADS, which
        override the config's `forecast` (`flowlib.forecast`), and
        SCORE_WORKERS, which overrides `score.workers`.
    training : Training
        The fine-tuning runs whose checkpoints are scored.
    checkpoints : object
        Snakemake's `checkpoints`, whose `release_list` lists the
        releases to score.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        local: Mapping[str, str],
        training: Training,
        checkpoints: Any,
    ) -> None:
        self.sc: Mapping[str, Any] = config["score"]
        self.local = local
        self.training = training
        self.checkpoints = checkpoints
        self.cache = local["SCORE_CACHE"]
        # Every forecasting job's device and threads (`forecast` in the
        # config, which the machine may override).
        self.forecast = forecast.settings(config, local)
        self.unit_threads = self.forecast.threads
        # A German unit's worker processes, one thread each: the
        # machine's `SCORE_WORKERS`, else the config's `score.workers`.
        self.score_workers = int(
            local.get("SCORE_WORKERS") or self.sc["workers"]
        )
        # The worker processes fitting the German nowcasts, on the CPU:
        # the machine's `NOWCAST_WORKERS`, else `score.nowcast_workers`.
        self.nowcast_workers = int(
            local.get("NOWCAST_WORKERS") or self.sc["nowcast_workers"]
        )
        # The shards a German unit's dates are forecast in: the machine's
        # `GERMANY_SHARDS`, else the config's `score.germany_shards`.
        self.germany_shard_count = int(
            local.get("GERMANY_SHARDS") or self.sc["germany_shards"]
        )
        # Each validation-loss evaluation job (a pass's shard, the 7-day check,
        # the validation forecasts) takes a forecasting job's threads, so
        # it starts on the cores any one job frees.
        self.evaluation_threads = self.unit_threads
        # The shards a validation-loss pass is scored in: the machine's
        # `EVAL_SHARDS`, else the config's `score.eval_shards`.
        self.eval_shards = int(
            local.get("EVAL_SHARDS") or self.sc["eval_shards"]
        )
        # The shards the validation forecasts are made in (a checkpoint's,
        # zero-shot's): the machine's `VALIDATION_SHARDS`, else the
        # config's `score.validation.shards`; at most one an outbreak.
        validation = self.sc["validation"]
        self.validation_shards = min(
            int(local.get("VALIDATION_SHARDS") or validation["shards"]),
            int(validation["outbreaks"]),
        )
        # A synthetic validation shard's worker processes: one, unless it
        # runs whole on a GPU (`compute.GPU_SYNTHETIC_WORKERS`).
        self.synthetic_workers = 1
        # A checkpoint's scoring takes a GPU no run trains on, if any;
        # else, on one machine, a share of a trainer's card where it has
        # room (flowlib.gpushare), or on Slurm a GPU kept for it.
        gpus = self._gpus()
        training = len(training.still_training()) if gpus else 0
        self.gpu_share = self._share() if gpus <= training else None
        kept = self._kept()
        self.checkpoint_forecast = compute.scoring_forecast(
            self.forecast,
            gpus,
            0 if kept else training,
            self.gpu_share.scorer_mb if self.gpu_share else 0,
        )
        # The German units take `score.device` where set; unset, the
        # checkpoint scoring device.
        self.germany_forecast = compute.germany_forecast(
            self.checkpoint_forecast, self.sc["device"]
        )
        # The BDBV check's forecasts, on the forecasting device; the
        # German and Ebola units' joins, which forecast nothing, on theirs.
        self.check_forecast = self.forecast
        self.join_forecast = self.germany_forecast
        # On Slurm with SLURM_SCORING=gpu (its default) or gpu-shards each
        # scoring shard runs on a whole GPU, in a GPU job that queues
        # beside the trainer: the validation loss and forecasts, the German
        # units, the Ebola rounds and the BDBV check alike
        # (`compute.scores_on_gpu`).
        if compute.scores_on_gpu(local):
            self.checkpoint_forecast = self.forecast.on("cuda")
            self.germany_forecast = self.checkpoint_forecast
            self.check_forecast = self.checkpoint_forecast
            # A join holds no GPU: on the forecasting device.
            self.join_forecast = self.forecast
        # The German nowcasts are fitted on CPUs in `germany_shard_count`
        # shards. A unit on a GPU of its own runs whole, in one process
        # (`compute.whole_units`): one shard, every date, its model and
        # data loaded once; a stopped unit resumes from its per-date cache.
        # So are a reference's models that need no GPU (`cpu_shards`), and
        # the synthetic references' nowcasts in `validation_shards`.
        self.nowcast_shard_count = self.germany_shard_count
        self.synthetic_nowcast_shard_count = self.validation_shards
        if self.whole(self.germany_forecast.gpu):
            self.germany_shard_count = 1
            # Its workers feed its card (`compute.GPU_UNIT_WORKERS`).
            self.score_workers = compute.GPU_UNIT_WORKERS
        if self.whole(self.checkpoint_forecast.gpu):
            self.eval_shards = 1
            self.validation_shards = 1
            # Its workers feed its card (`compute.GPU_SYNTHETIC_WORKERS`).
            self.synthetic_workers = compute.GPU_SYNTHETIC_WORKERS
        # A synthetic validation shard's threads: a forecasting job's, and
        # at least one a worker.
        self.synthetic_threads = max(
            self.evaluation_threads, self.synthetic_workers
        )

    def whole(self, gpu: bool) -> bool:
        """Return whether a unit on a GPU (`gpu`) runs whole.

        As `compute.whole_units` says, for this machine.
        """
        return compute.whole_units(self.local, gpu)

    def _gpus(self) -> int:
        """Return the CUDA GPUs the run's scoring may take.

        This machine's under `COMPUTE=single`; a Slurm run's share
        (`compute.slurm_gpus`); else none, where jobs run on machines
        whose GPUs this one cannot count.
        """
        got = compute.mode(self.local)
        if got == "slurm":
            return compute.slurm_gpus(self.local)[0]
        if got != "single":
            return 0
        return len(machine.gpu_ids(self.local))

    def _kept(self) -> int:
        """Return a Slurm run's GPUs kept for scoring (0 elsewhere)."""
        if compute.mode(self.local) != "slurm":
            return 0
        return compute.slurm_gpus(self.local)[1]

    def _share(self) -> gpushare.Share | None:
        """Return how a trainer's card is shared with scoring, or None.

        Only under `COMPUTE=single` (flowlib.gpushare), from this
        machine's settings, its card and the trainers' steps under ROOT.
        Said once in the run's log.
        """
        if compute.mode(self.local) != "single":
            return None
        given = gpushare.settings(self.local)
        if not given.enabled:
            return None
        card = machine.gpu_card_mb(self.local)
        rows = gpushare.trainer_rows(self.local.get("ROOT"))
        got = gpushare.plan(given, card, rows, gpushare.scorer_mb(given))
        print(gpushare.explain(got, given, card), file=sys.stderr)
        return got

    def trainer_gpu_mb(self) -> int:
        """Return the card memory (MB) a trainer plans in, 0 for all of it.

        `gpushare.Share.trainer_mb` where scoring shares its card; the
        trainer's `gpu_mem_mb` claim and its `TRAINER_GPU_MB`.
        """
        return self.gpu_share.trainer_mb if self.gpu_share else 0

    def checkpoint_labels(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return the checkpoints to score, less `score.skip`."""
        if self.sc["labels"] is not None:
            return list(self.sc["labels"])
        listing = self.checkpoints.release_list.get().output[0]
        return releases.chosen(listing, self.sc)

    def score_order(self) -> list[str]:
        """Return the labels, oldest published first (none before listed)."""
        return releases.oldest_first(f"{self.cache}/releases.json", self.sc)

    def unit_memory_floor(self) -> int:
        """Return a German unit's least memory.

        `WORKER_MB` a worker and `COORDINATOR_MB`; one worker on CUDA,
        where the unit forecasts in its own process
        (`nowcastgermany.checkpoint.score_workers`). On a GPU of its own
        one model server holds the model for the workers
        (`GPU_SERVER_MB`).
        """
        gpu = self.germany_forecast.gpu
        if gpu and self.whole(gpu):
            return (
                GPU_SERVER_MB + WORKER_MB * self.score_workers + COORDINATOR_MB
            )
        workers = 1 if gpu else self.score_workers
        return WORKER_MB * workers + COORDINATOR_MB

    def nowcast_memory_floor(self) -> int:
        """Return a German nowcast shard's least memory."""
        return NOWCAST_WORKER_MB * self.nowcast_workers + COORDINATOR_MB

    def german_nowcasts(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return every German nowcast shard's stamp, while a unit needs it.

        The `finetune` target wants them from the top of the run, so they
        are fitted on the CPU before any German unit waits on them. None
        once every German unit the target wants is done.
        """
        units = [u for u in self.finetune_scores() if f"/{GERMANY_UNIT}/" in u]
        if not units or all(Path(u).exists() for u in units):
            return []
        shards = range(self.nowcast_shard_count)
        return [f"{self.cache}/{NOWCAST_SHARDS}/{k}.done" for k in shards]

    def nowcast_shard(self, wc: Any) -> list[str]:
        """Return the stamp of the German nowcasts of a unit's shard.

        Shard k of the nowcasts fits the dates shard k of every German
        unit forecasts, so a unit's shard reads them all from the cache.
        None where the shard or its unit is done: making the stamp would
        make them run again. A whole unit's one shard holds every date, so
        only the unit's own done file counts, not an older run's shard.
        """
        if getattr(wc, "run", None) is not None and hasattr(wc, "n"):
            unit = f"{self.run_scores_dir(wc.run)}/{GERMANY_UNIT}"
            name = f"n{wc.n}"
        else:
            unit, name = f"{self.cache}/{GERMANY_UNIT}", wc.label
        whole = self.germany_shard_count < self.nowcast_shard_count
        done = [f"{unit}/{name}.done"]
        if not whole:
            done.append(f"{unit}/shards/{name}-{wc.shard}.done")
        if any(Path(p).exists() for p in done):
            return []
        # A whole unit (one shard) reads every nowcast shard's dates.
        shards = range(self.nowcast_shard_count) if whole else [wc.shard]
        return [f"{self.cache}/{NOWCAST_SHARDS}/{k}.done" for k in shards]

    def cpu_shards(self, wc: Any) -> list[str]:
        """Return the stamps of a reference unit's CPU models of a shard.

        A reference's models that need no GPU (randomwalknowcast,
        `nowcastgermany.checkpoint.cpu_models`) are forecast on CPUs in
        `nowcast_shard_count` shards (rule score_germany_cpu_shard), as
        the nowcasts are: a unit's shard reads its own, a whole unit's
        every one. None for a checkpoint, which has none, or where the
        shard or its unit is done (`nowcast_shard`).
        """
        if wc.label not in self.reference_labels():
            return []
        stamps = self.nowcast_shard(wc)
        unit = f"{self.cache}/{GERMANY_UNIT}/{CPU_SHARDS}"
        return [f"{unit}/{wc.label}-{Path(p).stem}.done" for p in stamps]

    def synthetic_nowcasts(self, wc: Any, folder: str) -> list[str]:
        """Return the stamps of a synthetic reference shard's nowcasts.

        Fitted on CPUs (rule validation_synthetic_nowcasts_shard) in
        `synthetic_nowcast_shard_count` shards into `folder`'s
        `NOWCAST_SHARDS`: a shard reads its own, a whole run's (one
        shard) every one. None where the shard or the reference is done:
        making the stamps would make them run again.
        """
        done = [
            f"{folder}/forecasts.csv.gz",
            f"{folder}/shards/{wc.shard}.csv.gz",
        ]
        if any(Path(p).exists() for p in done):
            return []
        count = self.synthetic_nowcast_shard_count
        whole = self.validation_shards < count
        shards = range(count) if whole else [int(wc.shard)]
        return [f"{folder}/{NOWCAST_SHARDS}/{k}.done" for k in shards]

    def base_priority(self, wc: Any) -> float:
        """Return a step-0 unit's priority (`flowlib.compute`'s order).

        `evaluation_priority`, but in a size's zero-shot GPU job
        (`compute.grouped_gpu`) `compute.REFERENCE_PRIORITY`: Snakemake
        ranks a group job by its highest member, so a zero-shot job then
        never outranks a checkpoint's when the scoring GPU frees.
        """
        if compute.grouped_gpu(self.local):
            return compute.REFERENCE_PRIORITY
        return self.evaluation_priority(wc)

    def nowcast_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `unit_env` for the German nowcasts: on the CPU."""
        return self._env(self.forecast.on("cpu"), threads, resources, wc)

    def cpu_unit_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `nowcast_env` for a reference's CPU models alone.

        `SCORE_MODELS=cpu` (`nowcastgermany.checkpoint.MODELS_ENV`).
        """
        return f"{self.nowcast_env(wc, threads, resources)} SCORE_MODELS=cpu"

    def base_shards(self, wc: Any) -> list[str]:
        """Return step 0's shard files (`eval_shards` of them)."""
        evals = Path(self.training.train_dir(wc.run)) / "evals"
        return [
            str(evals / "step-0000000-shards" / f"{k}.pkl")
            for k in range(self.eval_shards)
        ]

    def checkpoint_shards(self, wc: Any) -> list[str]:
        """Return checkpoint n's shard files (`eval_shards` of them)."""
        where = Path(self.training.train_dir(wc.run)) / f"n{wc.n}"
        return [
            str(where / "held-out-shards" / f"{k}.pkl")
            for k in range(self.eval_shards)
        ]

    def evaluation_memory_floor(self) -> int:
        """Return a validation-loss shard's least memory: one process's."""
        return EVALUATION_WORKER_MB + EVALUATION_COORDINATOR_MB

    def unit_priority(
        self, base: float, reference: float
    ) -> Callable[[Any], float]:
        """Return a German unit's priority (`flowlib.compute`'s order).

        A reference label's is `reference`; a checkpoint's is `base`,
        newer checkpoints higher.
        """

        def priority(wc: Any) -> float:
            if wc.label in self.reference_labels():
                return reference
            return releases.priority(self.score_order(), wc.label, base)

        return priority

    def ft_check_priority(
        self, base: float, reference: float
    ) -> Callable[[Any], float]:
        """Return a BDBV check forecast's priority (`flowlib.compute`).

        A reference model's is `reference`; a checkpoint's (`ft-<label>`)
        is `base`, newer checkpoints higher.
        """

        def priority(wc: Any) -> float:
            if not wc.fmodel.startswith("ft-"):
                return reference
            label = wc.fmodel.removeprefix("ft-")
            return releases.priority(self.score_order(), label, base)

        return priority

    def unit_env(self, wc: Any, threads: int, resources: Any) -> str:
        """Return the unit's device (torch and JAX), threads and batch.

        A unit taking the `gpu` resource runs through `machine.CLAIM`
        first, on a GPU of its own.
        """
        return self._env(self.forecast, threads, resources, wc)

    def evaluation_priority(self, wc: Any) -> float:
        """Return a validation-loss job's priority (`flowlib.compute`).

        `EVALUATION_PRIORITY`, after the hand-offs and the next segment's
        batches, before the other CPU jobs: step 0 (no `n`)
        first, which every checkpoint's evaluation needs, then the newest
        checkpoint.
        """
        base = compute.EVALUATION_PRIORITY
        if getattr(wc, "n", None) is None:
            return base + 0.5
        return compute.side_priority(base, int(wc.n))

    def checkpoint_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `unit_env` for a checkpoint's scoring (its own device)."""
        return self._env(self.checkpoint_forecast, threads, resources, wc)

    def germany_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `unit_env` for a German unit (`score.device`).

        On a GPU of its own, its workers feed the card through one model
        server (`nowcastgermany.checkpoint.CUDA_WORKERS_ENV`).
        """
        fc = self.germany_forecast
        env = self._env(fc, threads, resources, wc)
        if fc.gpu and self.whole(fc.gpu):
            env += f" CUDA_SCORE_WORKERS={threads}"
        return env

    def join_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `unit_env` for a German or Ebola unit's join."""
        return self._env(self.join_forecast, threads, resources, wc)

    def check_env(
        self,
        wc: Any,
        threads: int,
        resources: Any,
    ) -> str:
        """Return `unit_env` for a BDBV check forecast's shard.

        On the CPU where its job asks for no GPU (a baseline).
        """
        fc = self.check_forecast
        if fc.gpu and not int(getattr(resources, "gpu", 1)):
            fc = fc.on("cpu")
        return self._env(fc, threads, resources, wc)

    def _env(
        self,
        fc: forecast.Forecast,
        threads: int,
        resources: Any,
        wc: Any = None,
    ) -> str:
        """Return a job's environment on `fc`'s device with `threads`.

        Through the launcher on a shared machine (`machine.launch_prefix`),
        which pins it to its threads of cores and waits for its memory,
        and through `machine.CLAIM` for a GPU of its own. Its
        baselinenowcast models keep their nowcasts in the score cache's
        `NOWCAST_CACHE` folder, and Chronos-3's quantiles are kept in its
        `QUANTILE_CACHE` folder.
        """
        env = machine.torch_env(self.local, threads, fc.device)
        env["JAX_PLATFORMS"] = forecast.JAX_PLATFORM[fc.device]
        if fc.shared:
            env[forecast.SHARE_ENV] = str(fc.gpu_mem_mb)
        if fc.device == "cuda":
            # Card memory grown in segments, so passes of other sizes
            # reuse it rather than leave it in fragments.
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["BASELINENOWCAST_CACHE"] = f"{self.cache}/{NOWCAST_CACHE}"
        env["CHRONOS_QUANTILE_CACHE"] = f"{self.cache}/{QUANTILE_CACHE}"
        claim = ""
        if fc.gpu:
            claim = f"{machine.CLAIM} "
        elif fc.shared:
            claim = f"{machine.CLAIM} {machine.SHARE_FLAG} "
        launch = machine.launch_prefix(
            self.local, threads, mem_mb=int(getattr(resources, "mem_mb", 0))
        )
        out = f"{claim}{launch}{machine.shell_env(env)}"
        if fc.gpu and int(getattr(resources, "gpu", 1)):
            # The card's use while the job runs, a row a job (GPU_JOBS).
            label = ",".join(f"{k}={v}" for k, v in dict(wc or {}).items())
            out += (
                f" python3 {GPULOG} wrap {self.cache}/{GPU_JOBS} "
                f"{shlex.quote(label or 'job')} --"
            )
        return out

    def unit_rows(self, study: str) -> Callable[[Any], str]:
        """Return the unit's rows folder, which a worker brings back."""
        return lambda wc: f"{self.cache}/{study}/{wc.label}/"

    def unit_shell(self, study: str, segment: str = "", shard: str = "") -> str:
        """Return a unit's shell command (`unit_shell`)."""
        return unit_shell(study, segment, shard)

    def germany_shards(self, wc: Any) -> list[str]:
        """Return a German unit's shard stamps (`germany_shards` of them).

        A reference label's under the score cache, a run's checkpoint's
        under the run's.
        """
        if getattr(wc, "run", None) is not None and hasattr(wc, "n"):
            unit = f"{self.run_scores_dir(wc.run)}/{GERMANY_UNIT}"
            name = f"n{wc.n}"
        else:
            unit, name = f"{self.cache}/{GERMANY_UNIT}", wc.label
        return [
            f"{unit}/shards/{name}-{k}.done"
            for k in range(self.germany_shard_count)
        ]

    def run_scores_dir(self, run: str) -> str:
        """Return the run's score cache: its own checkpoints' units."""
        return f"{self.training.dir}/{run}/scores"

    def run_prefixes(self, run: str) -> list[int]:
        """Return the run's checkpoints a target asks for.

        On a machine that trains (`finetune` in TARGETS) those saved and
        those within reach (`trainable`), so a table or report pulls
        the training and scoring it needs; elsewhere those saved, so a
        machine that only scores never trains.
        """
        if "finetune" in str(self.local.get("TARGETS", "")).split():
            return self.training.trainable(run)
        prefixes = self.training.runs[run].ft["prefixes"]
        return [n for n in prefixes if self.training.saved(run, n)]

    def run_units(self, run: str) -> list[str]:
        """Return the German units of the run's checkpoints (`run_prefixes`)."""
        unit = f"{self.run_scores_dir(run)}/{GERMANY_UNIT}"
        return [f"{unit}/n{n}.done" for n in self.run_prefixes(run)]

    def reference_key_input(self, label: str) -> list[str]:
        """Return the reference unit's code-key file (`key_file`).

        None for a checkpoint, whose own files are its inputs.
        """
        key = reference_key(label)
        if not key:
            return []
        return [key_file(f"{self.cache}/keys", label, key)]

    def germany_key_input(self, wc: Any) -> list[str]:
        """Return a German unit's code-key file (`key_file`).

        The reference's, or a checkpoint's or a run's checkpoint's on the
        same code (`reference_code`'s files), so a unit's shards run
        again when it moves and redo the rows whose model keys moved,
        before the unit's gather checks every row's key.
        """
        if getattr(wc, "run", None) is not None and hasattr(wc, "n"):
            name = f"{wc.run}-n{wc.n}"
        else:
            name = wc.label
        return [key_file(f"{self.cache}/keys", name, germany_key())]

    def nowcast_key_input(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return the German nowcasts' code-key file (`key_file`).

        The code the nowcasts' cache keys hash (`nowcast_code_key`), so
        the nowcast stamps fit again when those keys move
        (`nowcastfoundation.forecaster.nowcast_key`).
        """
        key = nowcast_code_key()
        return [key_file(f"{self.cache}/keys", "germany-nowcasts", key)]

    def evaluator_key_input(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return the evaluator's code-key file (`key_file`).

        The evaluation rules' input, so they rerun when the evaluator's
        code changes, not on a checkout. Keyed on its stage value, which
        maps a proven no-op change back to the code it replaced
        (`[[equivalence]]`), so such a change reruns nothing.
        """
        key = str(stages.stage_value("evaluator"))
        return [key_file(f"{self.cache}/keys", EVALUATOR_KEY, key)]

    def reference_labels(self) -> list[str]:
        """Return the reference labels, at every size trained.

        At the default size, and at each other size a trained run
        fine-tunes (`sized`).
        """
        sizes = [runs.SIZE] + [
            self.training.runs[r].size for r in self.training.trained_runs()
        ]
        return list(
            dict.fromkeys(
                sized(lb, s) for s in sizes for lb in self.sc["reference"]
            )
        )

    def references(self) -> list[str]:
        """Return every reference label's German unit (`reference_labels`)."""
        unit = f"{self.cache}/{GERMANY_UNIT}"
        return [f"{unit}/{label}.done" for label in self.reference_labels()]

    def label_held(self, label: str) -> bool:
        """Return whether a reference label's zero-shots wait their turn.

        Those of a size whose turn has not come (`Training.held_sizes`).
        """
        held = self.training.held_sizes()
        return any(
            label == sized(lb, s) for s in held for lb in self.sc["reference"]
        )

    def run_references(self, run: str) -> list[str]:
        """Return the German units of run `run`'s references, at its size.

        Each runs randomwalknowcast too, so no size needs base's.
        """
        unit = f"{self.cache}/{GERMANY_UNIT}"
        size = self.training.runs[run].size
        return [f"{unit}/{sized(lb, size)}.done" for lb in self.sc["reference"]]

    def report_names(self, wc: Any) -> str:
        """Return the German report's LABEL=NAME arguments and folders."""
        return report_args(
            wc.run,
            self.run_prefixes(wc.run),
            self.sc["reference"],
            f"{self.cache}/{GERMANY_UNIT}",
            self.training.runs[wc.run].size,
            self.training.runs[wc.run].real,
        )

    def scored_runs(self) -> list[str]:
        """Return the runs in their turn scored on German development data.

        Not a run on real data alone, which trains on that period.
        """
        return [
            run
            for run in self.training.turn_runs()
            if not self.training.runs[run].real
        ]

    def finetune_scores(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return what fine-tuning scores: its checkpoints' German units.

        Each simulated run's German unit (`scored_runs`) of every
        checkpoint `finetune` asks for, in its turn, and the reference
        labels' units they are compared with, at the sizes whose turn has
        come (`label_held`); Snakemake keeps those that are up to date.
        """
        units = [
            f"{self.run_scores_dir(run)}/{GERMANY_UNIT}/n{n}.done"
            for run in self.scored_runs()
            for n in self.training.trainable(run)
        ]
        unit = f"{self.cache}/{GERMANY_UNIT}"
        return units + [
            f"{unit}/{label}.done"
            for label in self.reference_labels()
            if not self.label_held(label)
        ]

    def run_scores(self, wc: Any = None) -> list[str]:  # noqa: ARG002
        """Return each scored run's German report, in its turn.

        Once its references' sizes' turns have come too (`label_held`).
        """
        return [
            f"{self.training.dir}/{run}/reports/german/index.html"
            for run in self.scored_runs()
            if not any(
                self.label_held(Path(u).stem) for u in self.run_references(run)
            )
        ]

    def table_inputs(self, wc: Any) -> dict[str, list[str]]:  # noqa: ARG002
        """Return the units the score tables read, by study."""
        labels = self.checkpoint_labels()
        every = [*self.sc["reference"], *labels]
        return {
            "germany": [
                f"{self.cache}/{GERMANY_UNIT}/{label}.done" for label in every
            ],
            "release": [
                f"{self.cache}/heldout/{label}.done" for label in labels
            ],
        }

    def unit_stamps(self, wc: Any = None) -> list[str]:
        """Return every unit the tables read, as one list.

        `rule score` asks for them itself, so a new label's units run
        under tables already built.
        """
        return [f for files in self.table_inputs(wc).values() for f in files]

    def land_tables(
        self,
        input: Any,
        output: Any,  # noqa: ARG002
        params: Any,
        wildcards: Any,  # noqa: ARG002
    ) -> None:
        """Commit the score tables on the evidence branch and push them."""
        head = notify.land(
            input, params.evidence, params.checkpoints, params.branch
        )
        notify.post(
            f"checkpoint scores landed at {head[:9]} on origin/{params.branch}",
            self.local,
        )
