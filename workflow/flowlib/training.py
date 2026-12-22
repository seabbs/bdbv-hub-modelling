"""The fine-tuning runs' files, seeds and steps, for the rules.

Each run (`runs` in workflow/config.yaml, `flowlib.runs`) trains in
<ROOT>/runs/<run>/train/ one segment per checkpoint prefix
(`flowlib.segments`), on batches of the simulation rounds
(`flowlib.rounds`). `Training` holds what `finetune.smk`, `evaluate.smk`,
`publish.smk` and the report rules ask of the runs; `common.smk` builds
one and binds its methods.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flowlib import (
    compute,
    evaluations,
    hosts,
    manifest,
    notify,
    releases,
    runs,
    segments,
)
from flowlib.rounds import Rounds
from nowcastfoundation.selection import SELECTION_FILE, read_selection
from nowcastfoundation.sidecar import (
    SIDECAR,
    VALIDATION_SET,
    VALIDATION_SET_KEY,
)

SEGMENT_COPY_BACK: tuple[str, ...] = (
    "outbreaks.txt",
    "consumed.txt",
    "block-combinations.json",
    "finetuned-ckpt/adapter_config.json",
)
"""Files publishing reads beside a segment's outputs, copied back with
them from a worker elsewhere (flowlib.compute)."""


def batch_name(kind: str, seed: int | str) -> str:
    """Return a batch's file name: its `counts` or `settings`."""
    return f"{kind}-{seed}.{'csv.gz' if kind == 'counts' else 'csv'}"


AUTO_RELEASE_MODES = ("off", "dev", "release")
"""What AUTO_RELEASE in config/local.env takes (empty is off)."""


def auto_release_mode(local: Mapping[str, Any]) -> str | None:
    """Return the release a run's reported checkpoint goes to, None if off.

    `dev` (checkpoint-<run>-dev) or `release` (checkpoint-<run>), from
    AUTO_RELEASE; empty or `off` uploads nothing.

    Raises
    ------
    ValueError
        If AUTO_RELEASE is none of `AUTO_RELEASE_MODES`.
    """
    value = str(local.get("AUTO_RELEASE") or "off").strip()
    if value not in AUTO_RELEASE_MODES:
        raise ValueError(
            f"AUTO_RELEASE must be empty or one of "
            f"{', '.join(AUTO_RELEASE_MODES)}, not {value!r}"
        )
    return None if value == "off" else value


class Training:
    """The fine-tuning runs of a workflow config on this machine.

    Parameters
    ----------
    config : mapping
        The workflow config (`runs`, `finetune`).
    local : mapping
        This machine's settings (`localconfig.read`).
    rounds : Rounds
        The simulation rounds the runs train on.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        local: Mapping[str, str],
        rounds: Rounds,
    ) -> None:
        self.config = config
        self.local = local
        self.rounds = rounds
        self.runs: dict[str, runs.Run] = runs.resolve(config, local)
        self.dir = f"{local['ROOT']}/runs"
        self._listed: dict[str, set[int]] = {}
        self._wanted: dict[str, set[int]] | None = None
        self._next: frozenset[int] | None = None

    # Runs and their settings.

    def trained_runs(self) -> list[str]:
        """Return the runs `finetune` trains."""
        return runs.trained(self.config, self.runs)

    def trainer_priority(self, wc: Any) -> float:
        """Return a run's trainer priority: the order runs take a GPU.

        `TRAIN_PRIORITY` plus a fraction below one, highest for the
        first of `train_runs`, then the rest of them in order, then the
        other runs in the config's order: the order runs free to start
        take a GPU (`run_before` says which are).
        """
        trained = self.trained_runs()
        order = trained + [r for r in self.runs if r not in trained]
        rank = order.index(wc.run)
        return compute.TRAIN_PRIORITY + (len(order) - rank) / (len(order) + 1)

    def run_of(self, wc: Any) -> runs.Run:
        """Return a job's run."""
        return self.runs[wc.run]

    def train_dir(self, run: str) -> str:
        """Return a run's training folder."""
        return self.runs[run].train

    def ft(self, key: str) -> Callable[[Any], Any]:
        """Return a param: the job's run's `finetune` setting `key`."""
        return lambda wc: self.runs[wc.run].ft[key]

    def local_or_ft(self, key: str, setting: str) -> Callable[[Any], Any]:
        """Return a param: this machine's `key`, else the run's `setting`."""
        return lambda wc: self.local.get(key) or self.runs[wc.run].ft[setting]

    def segment_copy_back(self, wc: Any) -> list[str]:
        """Return the files a segment's worker copies back beside it.

        Its checkpoint's `SEGMENT_COPY_BACK`, the segment's log over
        every attempt and its chunk timings (nowcastfoundation's
        `finetune.stream.write_timings`).
        """
        train = self.train_dir(wc.run)
        return [
            *(f"{train}/n{wc.n}/{name}" for name in SEGMENT_COPY_BACK),
            f"{train}/n{wc.n}.log",
            f"{train}/timings/n{wc.n}.json",
        ]

    def saved(self, run: str, n: int) -> bool:
        """Return whether checkpoint n of the run is saved."""
        return Path(f"{self.train_dir(run)}/n{n}/settings.json").exists()

    # Evaluation.

    def first_prefix(self, run: str) -> int:
        """Return the run's first checkpoint: the one with no previous."""
        return next(n for n, p in self.runs[run].prev.items() if p is None)

    def earlier_settings(self, wc: Any) -> list[str]:
        """Return the settings of the run's checkpoints before n."""
        train, n = self.train_dir(wc.run), int(wc.n)
        return [
            f"{train}/n{p}/settings.json"
            for p in self.run_of(wc).ft["prefixes"]
            if p < n
        ]

    def validation_set_key(self, wc: Any) -> list[str]:
        """Return the run's validation set key, once written.

        `VALIDATION_SET_KEY`: an input of every evaluation, so a new
        validation set reruns them.
        The trainer writes it before step 0; until then there is none.
        """
        path = Path(self.train_dir(wc.run)) / VALIDATION_SET_KEY
        return [str(path)] if path.is_file() else []

    def evaluate_inputs_from(self, wc: Any) -> list[str]:
        """Return files a checkpoint's evaluation reads but no rule makes."""
        r, n, train = self.run_of(wc), int(wc.n), self.train_dir(wc.run)
        return [
            f"{train}/n{n}/finetuned-ckpt/",
            f"{train}/{VALIDATION_SET}",
            *(f"{train}/n{p}/{SIDECAR}" for p in r.ft["prefixes"] if p < n),
        ]

    def offloaded(self, run: str, n: int) -> list[str]:
        """Return checkpoint n's sidecar, if its run evaluates offloaded."""
        if self.runs[run].ft["eval"] != "offload":
            return []
        return [f"{self.train_dir(run)}/n{n}/{SIDECAR}"]

    # The reported checkpoint (nowcastfoundation.selection).

    def selection(self, run: str) -> str:
        """Return the run's selection record (rule select_checkpoint)."""
        return f"{self.train_dir(run)}/{SELECTION_FILE}"

    def selection_inputs(self, wc: Any) -> list[str]:
        """Return what a run's selection reads: each checkpoint's losses.

        Every prefix's settings, with its sidecar if offloaded; a real
        run's alone, its loss on its validation dates being the
        trainer's, never a simulated sidecar's.
        """
        real = self.runs[wc.run].real
        return [
            f
            for n in self.runs[wc.run].ft["prefixes"]
            for f in [
                f"{self.train_dir(wc.run)}/n{n}/settings.json",
                *([] if real else self.offloaded(wc.run, n)),
            ]
        ]

    def final_settings(self, run: str) -> str:
        """Return the settings of the run's final checkpoint."""
        last = self.runs[run].ft["prefixes"][-1]
        return f"{self.train_dir(run)}/n{last}/settings.json"

    def chain_reference(self, run: str) -> str:
        """Return the final settings a simulated run is checked against.

        Those of the first simulated run (`flowlib.chain`); "" for that
        run and for real-data runs.
        """
        simulated = [r for r, v in self.runs.items() if not v.real]
        if self.runs[run].real or not simulated or run == simulated[0]:
            return ""
        return self.final_settings(simulated[0])

    def auto_release(self, run: str) -> list[str]:
        """Return the run's upload record where AUTO_RELEASE is on, else [].

        Rule auto_release uploads its reported checkpoint, once staged,
        to the release `auto_release_mode` names.
        """
        if auto_release_mode(self.local) is None:
            return []
        return [f"{self.train_dir(run)}/auto-release.json"]

    def selected(self, run: str) -> int | None:
        """Return the run's reported checkpoint, None before it is chosen.

        Its lowest validation loss once every checkpoint is scored, as
        rule select_checkpoint recorded it.
        """
        record = read_selection(self.train_dir(run))
        return int(record["n"]) if record else None

    def check_report(
        self,
        input: Any,
        output: Any,
        params: Any,  # noqa: ARG002
        wildcards: Any,
    ) -> None:
        """Report whether checkpoint `check_at` beats zero-shot, and say so."""
        text, line = evaluations.check_report(
            Path(input[0]).parent,
            wildcards.run,
            int(wildcards.n),
            self.runs[wildcards.run].ft["prefixes"],
        )
        Path(output[0]).write_text(f"{text}\n")
        notify.post(line, self.local)

    # Seeds and segments.

    def training_seeds(self, run: str) -> list[int]:
        """Return the run's training seeds, in the order it trains on them.

        Never its validation seeds (`held_seeds`) or the test round's
        (`test_seeds`): `segments.training_seeds` raises if they meet.
        """
        f = self.runs[run].ft
        return segments.training_seeds(
            f["seed_file"],
            f["rounds"],
            self.rounds.seeds_of,
            held=[*self.held_seeds(run), *self.test_seeds()],
        )

    def held_seeds(self, run: str) -> list[int]:
        """Return the run's validation seeds, its validation round's."""
        return self.rounds.seeds_of(self.runs[run].ft["validation_round"])

    def validation_seeds(self, run: str) -> list[int]:
        """Return the seeds the run's checkpoints are scored on by WIS.

        Its validation round's (`held_seeds`), the simulations its
        validation loss is on; never the test round (`test_seeds`).
        """
        return self.held_seeds(run)

    def test_seeds(self) -> list[int]:
        """Return the grid's test round's seeds, which only the paper scores."""
        test = self.config["grid_rounds"].get("test_round")
        return self.rounds.seeds_of(test) if test is not None else []

    def held_range(self, run: str) -> str:
        """Return the run's validation seeds as the trainer takes them."""
        seeds = self.held_seeds(run)
        return f"{seeds[0]} {seeds[-1]}"

    def listed_batches(self, run: str) -> set[int]:
        """Return the batches that can be had now, listed once per run.

        Listed when the run plans, not kept in a file, so a later run sees
        rounds finished since: the rounds host's whole rounds, mirrored in
        the run's `rounds/` (flowlib.hosts.mirrored_seeds), else the
        `sims-r<N>` releases' batches. Written to
        <run>/available-batches.txt for the record.
        """
        if run in self._listed:
            return self._listed[run]
        this = self.runs[run]
        wanted = {
            this.ft["validation_round"],
            *map(self.rounds.round_of, self.training_seeds(run)),
        }
        seeds: set[int] = set()
        for r in sorted(wanted):
            if this.ft["sims_from"] == "remote":
                seeds |= hosts.mirrored_seeds(
                    self.rounds.remote,
                    f"{self.rounds.remote_dir}/r{r}",
                    f"{this.mirror}/r{r}",
                )
            else:
                seeds |= releases.release_seeds(self.rounds.sim["repo"], r)
        record = Path(f"{this.dir}/available-batches.txt")
        record.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_seeds(sorted(seeds), record)
        self._listed[run] = seeds
        return seeds

    def available_seeds(self, run: str) -> list[int]:
        """Return the training seeds whose batches can be had now."""
        listed = self.listed_batches(run) if self.runs[run].elsewhere else None
        return segments.available_seeds(
            self.training_seeds(run), self.held_seeds(run), listed
        )

    def outbreaks_or_full(self, run: str, seed: int) -> int:
        """Return a batch's outbreaks if simulated, else a full batch."""
        return segments.outbreaks_or_full(
            [
                f"{self.runs[run].dir}/sims/settings-{seed}.csv",
                f"{self.rounds.dir}/r{self.rounds.round_of(seed)}/sims/"
                f"settings-{seed}.csv",
            ],
            self.rounds.sim["batch"],
        )

    def segment_seeds(self, run: str, n: int) -> list[int]:
        """Return segment n's seeds: n outbreaks, a spare, the validation."""
        return segments.segment_seeds(
            n,
            self.available_seeds(run),
            self.held_seeds(run),
            lambda s: self.outbreaks_or_full(run, s),
        )

    def unsaved_seeds(self, run: str) -> set[int]:
        """Return the seeds `run`'s segments in reach not yet saved read.

        Segments read nested seed lists, so these are the last such
        segment's (`trainable`, `saved`). None for a real-data run.
        """
        if self.runs[run].real:
            return set()
        todo = [n for n in self.trainable(run) if not self.saved(run, n)]
        return set(self.segment_seeds(run, max(todo))) if todo else set()

    def next_seeds(self) -> frozenset[int]:
        """Return the seeds every trained run's unsaved segments read.

        Their batches go before the side jobs
        (`compute.NEXT_BATCH_PRIORITY`). Read once a DAG build.
        """
        if self._next is None:
            self._next = frozenset(
                s
                for run in self.trained_runs()
                for s in self.unsaved_seeds(run)
            )
        return self._next

    def batches_wanted(self) -> bool:
        """Return whether a batch a run reading local rounds needs is unmade.

        While one is, the simulation slots keep their memory
        (`machine.share_side_memory`).
        """
        return any(
            not Path(
                f"{self.rounds.dir}/r{self.rounds.round_of(seed)}/sims/"
                f"settings-{seed}.csv"
            ).exists()
            for run in self.trained_runs()
            if self.runs[run].ft["sims_from"] == "local"
            for seed in self.unsaved_seeds(run)
        )

    def batch_priority(self, wc: Any) -> float:
        """Return a batch's priority: unsaved segments' batches first."""
        base = (
            compute.NEXT_BATCH_PRIORITY
            if int(wc.seed) in self.next_seeds()
            else compute.BATCH_PRIORITY
        )
        return segments.batch_priority(
            int(wc.seed), base, self.rounds.sim["seed_base"]
        )

    def batch_inputs(
        self, run: str, seeds: Any, kinds: tuple[str, ...] = ("settings",)
    ) -> list[str]:
        """Return the files of `run`'s batches `seeds` a job waits on.

        A run reading this machine's rounds (`sims_from: local`) waits on
        the rounds' files, with no job a batch, as each would take a slot
        of the cluster profile's rate limit: its links to a round's batch
        are made here, as it plans, if the batch is in, else by the batch's
        job as it lands (`batch_links`). Otherwise the run's own copies
        (rule fetch_batch).
        """
        there = self.runs[run]
        sims = Path(f"{there.dir}/sims")
        if there.ft["sims_from"] != "local":
            return [str(sims / batch_name(k, s)) for s in seeds for k in kinds]
        out = []
        for seed in seeds:
            rnd = Path(f"{self.rounds.dir}/r{self.rounds.round_of(seed)}/sims")
            names = [batch_name(k, seed) for k in ("counts", "settings")]
            if all((rnd / n).exists() for n in names):
                sims.mkdir(parents=True, exist_ok=True)
                for name in names:
                    link = sims / name
                    if not link.exists():
                        link.unlink(missing_ok=True)
                        link.symlink_to(os.path.relpath(rnd / name, sims))
            out += [str(rnd / batch_name(k, seed)) for k in kinds]
        return out

    def batch_links(self, seed: int | str) -> list[str]:
        """Return the sims folders a batch is linked into as it lands.

        Those of the trained runs reading this machine's rounds whose
        seeds hold it (`batch_inputs`).
        """
        if self._wanted is None:
            self._wanted = {
                run: {
                    *self.training_seeds(run),
                    *self.held_seeds(run),
                    *self.validation_seeds(run),
                }
                for run in self.trained_runs()
                if not self.runs[run].real
                and self.runs[run].ft["sims_from"] == "local"
            }
        return [
            f"{self.runs[run].dir}/sims"
            for run, seeds in self._wanted.items()
            if int(seed) in seeds
        ]

    def segment_inputs(self, wc: Any) -> dict[str, Any]:
        """Return a segment's batches, seed list and previous checkpoint.

        Plus the last checkpoint of the run it waits on (`run_before`).
        """
        run, n = wc.run, int(wc.n)
        there, train = self.runs[run], self.train_dir(run)
        # A finished checkpoint is final: its batches are not gathered
        # again, so a machine without them never retrains it.
        if Path(f"{train}/n{n}/settings.json").exists():
            return {}
        out: dict[str, Any] = {
            "sims": self.batch_inputs(run, self.segment_seeds(run, n)),
            "seeds": f"{there.dir}/seeds.txt",
        }
        if there.ft["real_training"]:
            out["real"] = runs.real_training_blocks(there)
        if there.prev[n] is not None:
            out["prev"] = f"{train}/n{there.prev[n]}/settings.json"
        if before := self.run_before(run):
            last = max(self.runs[before].ft["prefixes"])
            out["before"] = f"{self.train_dir(before)}/n{last}/settings.json"
        return out

    def run_inputs(self, wc: Any) -> dict[str, Any]:
        """Return a trainer part's batches and seed list (rule train_run).

        Those of its first segment left to train: the trainer streams the
        later segments' batches as they land (their waits ask for them,
        `await_inputs`). Its earlier segments are saved.
        """
        run = wc.run
        todo = [n for n in self.trainable(run) if not self.saved(run, n)]
        if not todo:
            return {}
        first = self.segment_inputs(SimpleNamespace(run=run, n=min(todo)))
        return {k: v for k, v in first.items() if k not in ("prev", "before")}

    def await_inputs(self, wc: Any) -> dict[str, Any]:
        """Return a checkpoint's wait's inputs (rule await_segment).

        Its segment's batches, so they are simulated while the trainer
        runs, and its run's trainer's (`run_inputs`), so the wait, and
        its clock, start only once the trainer can be queued. Segments'
        batches are nested, so its own hold the trainer's. None once the
        checkpoint is saved, which is final.
        """
        if self.saved(wc.run, int(wc.n)):
            return {}
        own = self.segment_inputs(wc)
        return {k: v for k, v in own.items() if k not in ("prev", "before")}

    def run_before(self, run: str) -> str | None:
        """Return the run whose last checkpoint a run's segments wait on.

        The one `compute.parallel_runs` places before it in
        `trained_runs`, so each of the runs that train at once trains to
        its end before the next takes its GPU, on Slurm too, where a
        run's GPU frees between its parts. A run on real data alone takes
        its turn as the others do (`real_inputs`). None under another
        cluster profile, which gives each trainer its own GPU.
        """
        mode = self.local.get("COMPUTE") or "single"
        if mode not in (*compute.MODES, "slurm"):
            return None
        order = self.trained_runs()
        if run not in order:
            return None
        rank = order.index(run) - compute.parallel_runs(self.local)
        return order[rank] if rank >= 0 else None

    def turn_come(self, run: str) -> bool:
        """Return whether a run's trainer parts may be queued.

        Whether the run before it (`run_before`) has saved its last
        checkpoint, or there is none (`SLURM_TRAINER=run`).
        """
        before = self.run_before(run)
        if before is None:
            return True
        last = max(self.runs[before].ft["prefixes"])
        return Path(f"{self.train_dir(before)}/n{last}/settings.json").exists()

    def turn_runs(self) -> list[str]:
        """Return the trained runs whose turn has come (`turn_come`).

        Where each run's trainer is one job (`compute.trains_by_run`), a
        run's checkpoints and their scoring are asked for in its turn, as
        its trainer is; elsewhere every trained run's, each segment
        waiting on the run before it.
        """
        runs_ = self.trained_runs()
        if not compute.trains_by_run(self.local):
            return runs_
        return [r for r in runs_ if self.turn_come(r)]

    def held_sizes(self) -> set[str]:
        """Return the Chronos-3 sizes whose zero-shots wait their turn.

        Those of trained runs on simulations whose turn has not come, but
        no run in its turn trains at: a size's zero-shots run in its first
        run's turn (`turn_runs`).
        """
        now = self.turn_runs()
        sims = [r for r in self.trained_runs() if not self.runs[r].real]
        return {self.runs[r].size for r in sims if r not in now} - {
            self.runs[r].size for r in sims if r in now
        }

    def fetch_source(self, wc: Any) -> dict[str, str] | list[str]:
        """Return a batch's files in local rounds, if the run reads them."""
        if self.runs[wc.run].ft["sims_from"] != "local":
            return []
        sims = f"{self.rounds.dir}/r{self.rounds.round_of(wc.seed)}/sims"
        return {
            "counts": f"{sims}/counts-{wc.seed}.csv.gz",
            "settings": f"{sims}/settings-{wc.seed}.csv",
        }

    def real_inputs(self, wc: Any) -> dict[str, Any]:
        """Return a real run's checkpoint's blocks and the one before.

        Its run's block files (`runs.real_blocks`), the selection record
        of the run whose reported checkpoint it starts from
        (`start_from`), so it trains once that is chosen, the final
        checkpoint whose series it aims at (`runs.series_source`), so it
        trains after that run, after the first the previous checkpoint,
        whose state it resumes from, and the last checkpoint of the run
        it waits its turn on (`run_before`).
        """
        run, n = self.runs[wc.run], int(wc.n)
        out: dict[str, Any] = dict(runs.real_blocks(run, self.runs))
        if start := run.ft.get("start_from"):
            out["start"] = self.selection(start)
        if series := runs.series_source(run, self.runs):
            out["series"] = series
        if run.prev[n] is not None:
            out["prev"] = f"{run.train}/n{run.prev[n]}/settings.json"
        if before := self.run_before(wc.run):
            last = max(self.runs[before].ft["prefixes"])
            out["before"] = f"{self.train_dir(before)}/n{last}/settings.json"
        return out

    def real_runs(self) -> list[str]:
        """Return the runs that train on real data alone."""
        return [name for name, run in self.runs.items() if run.real]

    def trainable(self, run: str) -> list[int]:
        """Return the prefixes done or within reach of the seed list.

        A real run's are all its prefixes: it needs no simulations.
        """
        if self.runs[run].real:
            return list(self.runs[run].ft["prefixes"])
        f = self.runs[run].ft
        return segments.trainable(
            f["prefixes"],
            f["outbreaks"],
            self.rounds.sim["batch"],
            self.available_seeds(run),
            lambda n: self.saved(run, n),
            lambda s: self.outbreaks_or_full(run, s),
        )

    def still_training(self) -> list[str]:
        """Return the trained runs with a segment in reach left to train."""
        return [
            run
            for run in self.trained_runs()
            if any(not self.saved(run, n) for n in self.trainable(run))
        ]

    def finetune_inputs(self, wc: Any) -> list[str]:  # noqa: ARG002
        """Return each trained run's checkpoints, validation losses, checks."""
        out = []
        for run in self.turn_runs():
            there, train, ns = (
                self.runs[run],
                self.train_dir(run),
                self.trainable(run),
            )
            out += [f"{train}/n{n}/settings.json" for n in ns]
            # The reported checkpoint, once the last one is in reach, and
            # its upload where the machine opts in (AUTO_RELEASE).
            if there.ft["prefixes"][-1] in ns:
                out.append(self.selection(run))
                out += self.auto_release(run)
            if there.real:
                # Its validation loss is the trainer's, on real data: no
                # simulated validation checks, and no BDBV check (BDBV is
                # in its training data).
                if self.local["PUBLISH"]:
                    out += [f"{train}/n{n}/published.json" for n in ns]
                continue
            # An offloaded run's validation losses, scored after each segment.
            out += [f for n in ns for f in self.offloaded(run, n)]
            # Each checkpoint's 7-day check (rule seven_day_check).
            out += [f"{train}/n{n}/seven-day.json" for n in ns]
            # Its validation forecasts and base Chronos-3's, for the
            # dashboard (rules validation_forecasts, _base).
            out += [f"{train}/n{n}/{evaluations.VALIDATION_FILE}" for n in ns]
            out += [f"{train}/{evaluations.VALIDATION_BASE}"] if ns else []
            # Each checkpoint's WIS on the validation simulations, for
            # reporting (rules validation_synthetic, validation_scores).
            out += [f"{there.dir}/reports/validation-scores.csv"] if ns else []
            # A machine that publishes as it trains (PUBLISH in local.env):
            # each checkpoint staged locally (no upload), a saved
            # checkpoint's BDBV check, and its validation losses once scored.
            if self.local["PUBLISH"]:
                out += [f"{train}/n{n}/published.json" for n in ns]
                out += [
                    f"{train}/n{n}/ft-check.done"
                    for n in ns
                    if self.saved(run, n)
                ]
                out += [
                    f for n in ns for f in self.released_validation_loss(run, n)
                ]
            # The check once its checkpoint is within reach, so it never
            # pulls the training past the batches there are.
            if there.check in ns:
                out.append(f"{there.dir}/reports/n{there.check}-check.txt")
        return out

    def released_validation_loss(self, run: str, n: int) -> list[str]:
        """Return checkpoint n's validation losses, if offloaded.

        They join its staged folder once scored, so a release made after
        holds them (`finetune.stream.release_run`).
        """
        return self.offloaded(run, n)

    def published_checkpoints(self, wc: Any) -> list[str]:  # noqa: ARG002
        """Return the saved checkpoints' staged records, validation losses."""
        return [
            f
            for run in self.trained_runs()
            for n in self.runs[run].ft["prefixes"]
            if self.saved(run, n)
            for f in [
                f"{self.train_dir(run)}/n{n}/published.json",
                *self.released_validation_loss(run, n),
            ]
        ]
