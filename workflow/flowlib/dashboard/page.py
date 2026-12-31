"""The dashboard page: training status, losses, bias, scores and nowcasts.

`build` returns the whole page as HTML, in sections behind a sticky bar
of section links, the live run's step and one shared run and reference
selector that every chart follows. Its data come from the runs' folders
(`logs`, `training`, `bias`), the score table (`scores`), each
configured dataset's forecasts (`nowcasts`) and an optional mailbox,
through `sources.Sources`; its runs, references, datasets and defaults
from configuration. The page's
scripts, style and tooltips are in `page/`.
"""

from __future__ import annotations

import csv
import functools
import html
import json
import logging
import math
import re
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from nowcasteval import labels

from .. import runs as flowruns
from . import (
    bias,
    kv,
    level_loss_lora,
    logs,
    nowcasts,
    overview,
    paperstyle,
    partial,
    progress,
    scores,
    svg,
    training,
)
from .logs import _size
from .runs import Reference, Run, checkpoint_settings, split_label
from .sources import Sources

LOG = logging.getLogger(__name__)

ASSETS = Path(__file__).with_name("page")
MODES = ("raw", "start", "base")
STALE = 600
"""Seconds after which the last log line is stale."""
BIAS_PANEL = (320, 180)
"""Every attention bias panel's size (width, height), the learning rate's
too, so the section is an even grid (page/bias.js draws the rest)."""
ADAPTER = "finetuned-ckpt/adapter_model.safetensors"
"""A checkpoint's adapter, which the trainer writes before it scores it."""


@functools.cache
def _asset(name: str) -> str:
    """Return a page asset, read once a process.

    So a server keeps the scripts and markup of the code it started
    with, though its checkout moves on: a newer script never meets older
    markup.
    """
    return (ASSETS / name).read_text()


EXPLAIN: dict[str, str] = json.loads(_asset("explain.json"))
"""Plain-language notes behind each info marker."""


@dataclass
class Context:
    """What one page shows and where its data come from."""

    runs: Sequence[Run]
    references: Sequence[Reference]
    source: Sources
    rule: str
    outbreaks: int
    learning_rate: float
    prefixes: Sequence[int]  # `finetune.prefixes`
    datasets: Sequence[Mapping[str, Any]] = ()
    mailbox: Path | None = None
    mail_filter: str = ""
    mail_hide: str = ""
    hidden_studies: set = field(default_factory=set)
    mail_lines: int = 400
    once: bool = False
    data_files: bool = False
    """Written once beside its locations' nowcasts (a snapshot's
    `data/<dataset>/<location>.json`): the page fetches them as the
    served one does, so they are not in it."""
    public: bool = False
    """The public copy (`flowlib.dashboard.publish`): written once, without
    the parts only the live dashboard can show (`LIVE_ONLY`)."""
    every: dict[str, int] = field(default_factory=dict)
    """Each dataset's nowcast dates shown, one in every that many days
    (`nowcasts.shown_date`); all where a dataset has none."""
    view: Mapping[str, Any] = field(default_factory=dict)
    logs: dict[str, logs.RunLog] = field(default_factory=dict)
    stores: dict[str, dict] = field(default_factory=dict)
    excluded: set = field(default_factory=set)
    nowcast_cache: Path | None = None
    """Where each forecast file's digest is kept across builds and each
    build's locations are spilled (`nowcasts.build`'s `on_disk`); None
    keeps them in memory."""
    held_out_from: dict[str, str] = field(default_factory=dict)
    """Each dataset's held-out half's first nowcast date: never read."""
    shards: dict[str, int] = field(default_factory=dict)
    """How many shard jobs each kind of score is made in
    (`partial.shard_counts`), for the partial scores' share done."""
    snakemake_logs: Path | None = None
    """The checkout's Snakemake logs (`.snakemake/log`), whose newest
    run the Workflow panel shows (`progress`); None: no panel."""

    def keep_from(self, old: Context) -> None:
        """Take over `old`'s logs and nowcasts that still hold here.

        So a rebuild reads only the log lines and forecast files that
        are new or changed. A run's log is its folder's; a dataset's
        nowcasts are kept with the same references and exclusions, and
        rebuilt from their kept files when the runs differ.
        """
        folders = {str(r.folder) for r in self.runs if r.folder is not None}
        self.logs.update({k: v for k, v in old.logs.items() if k in folders})
        if list(self.references) != list(old.references) or set(
            self.excluded
        ) != set(old.excluded):
            return
        same_runs = list(self.runs) == list(old.runs)
        for key, store in old.stores.items():
            kept = store if same_runs else {"files": store.get("files", {})}
            self.stores.setdefault(key, kept)

    def _runlog(self, run: Run) -> logs.RunLog:
        key = str(run.folder)
        if key not in self.logs:
            self.logs[key] = logs.RunLog(run.folder)
        return self.logs[key]

    def log(self, run: Run) -> list[dict[str, Any]]:
        """Return a run's logged steps (none for a run with no folder)."""
        if run.folder is None:
            return []
        return self._runlog(run).rows()

    def sims(self, run: Run) -> Callable[[float], float]:
        """Return the simulations a run has trained by a step.

        From its own checkpoints and logged chunks (`training.anchors`),
        for the curves' simulations axis; where the run is now comes from
        its status alone (`live_status`).
        """
        pairs, spo = self._anchors(run)
        return lambda step: training.sims_at(pairs, step, spo)

    def _anchors(self, run: Run) -> tuple[list[tuple[int, int]], float]:
        cks = _checkpoints(run)
        chunks = self._runlog(run).chunks() if run.folder else {}
        pairs = training.anchors(cks, chunks)
        return pairs, training.steps_per_simulation(cks)

    def dataset(self, key: str) -> Mapping[str, Any]:
        """Return a configured dataset by key (an empty one if unknown)."""
        return next(
            (d for d in self.datasets if d["key"] == key),
            {"key": key, "label": key, "groups": []},
        )

    def nowcasts(self, key: str) -> dict[str, Any] | None:
        """Return a dataset's nowcasts, rebuilt only when its files change."""
        ds = self.dataset(key)
        days, ranges, _ = nowcasts.horizons(ds)
        return nowcasts.cached_build(
            self.source.dataset(key),
            self.runs,
            self.references,
            self.stores.setdefault(key, {}),
            levels=nowcasts.LEVELS,
            excluded=self.excluded,
            order=[(g["name"], g["match"]) for g in ds.get("groups") or ()],
            sources=ds.get("sources"),
            unit=ds.get("unit") or key,
            days=days,
            ranges=ranges,
            until=self.held_out_from.get(key),
            every=self.every.get(key),
            shards=self.shards.get(ds.get("unit") or key),
            on_disk=(
                None
                if self.nowcast_cache is None
                else self.nowcast_cache / (ds.get("unit") or key)
            ),
        )


def _json(payload: Any) -> str:
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


def ui_colours() -> str:
    """Return the dashboard's accent colours as CSS variables.

    From the shared map (`labels.UI_COLOURS`), light and dark; the page's
    stylesheet holds only neutrals.
    """
    light = ";".join(f"--{k}:{v[0]}" for k, v in labels.UI_COLOURS.items())
    dark = ";".join(f"--{k}:{v[1]}" for k, v in labels.UI_COLOURS.items())
    return (
        f":root{{{light}}}@media(prefers-color-scheme:dark){{:root{{{dark}}}}}"
    )


def tip(key: str) -> str:
    """Return the info marker of a note in `EXPLAIN`."""
    text = html.escape(EXPLAIN.get(key, ""), quote=True)
    return f'<span class=info tabindex=0 data-tip="{text}">ⓘ</span>'


def _fmt(v: Any, n: int = 4) -> str:
    if v is None:
        return ""
    return f"{v:.{n}f}" if isinstance(v, float) else html.escape(str(v))


def _dur(s: float | None) -> str:
    if s is None or s != s or s < 0:
        return "n/a"
    return kv.duration(s)


def _checkpoints(run: Run) -> list[tuple[str, dict, float | None]]:
    return [] if run.folder is None else logs.checkpoints(run.folder)


@dataclass
class Status:
    """The live run's state, for the tiles and the sticky bar.

    `step` and `done` (simulations, whole chunks) are the trainer's
    status (`training.status_position`), None without one; `chunk` is
    its progress within the chunk it trains (`training.chunk_progress`)
    and `trained` the simulations trained with that share of the chunk;
    `rate` is the steps a second since the last restart.
    """

    step: int | None
    rate: float | None
    last_t: float | None
    params: dict[str, Any]
    saved: set[int]
    pending: list[int]
    nxt: int | None
    trained: float | None = None
    span: float | None = None
    mean_rate: float | None = None
    done: float | None = None
    chunk: dict[str, Any] | None = None

    @property
    def estimate(self) -> bool:
        """Whether the progress within the chunk is an estimate."""
        return bool(self.chunk and self.chunk.get("estimate"))

    @property
    def target(self) -> int:
        """Return the final checkpoint's size."""
        return max(self.params["prefixes"] or [0])

    def eta(self, n: int | None) -> str:
        """Return the time until checkpoint `n` at the rate since restart.

        The steps still to go are the simulations still to go at the
        run's own steps a simulation so far (`step / trained`), the
        simulations trained counting the share of the chunk in training;
        marked ≈ where that share is an estimate.
        """
        if not n or self.step is None or not self.trained:
            return "n/a"
        if self.trained >= n:
            return "due now"
        if not self.rate:
            return "n/a"
        spo = self.step / self.trained
        left = _dur((n - self.trained) * spo / self.rate)
        return f"≈ {left}" if self.estimate else left


def run_sizes(prefixes: Sequence[int], outbreaks: int) -> list[int]:
    """Return a run's checkpoint sizes as the trainer makes them.

    The prefixes below the run's simulations, then the run's simulations.
    """
    return sorted({int(p) for p in prefixes if p < outbreaks} | {outbreaks})


def live_status(
    live: Run, rows: list[dict[str, Any]], planned: Sequence[int]
) -> Status:
    """Return the live run's position, speed and checkpoints.

    `planned` are its checkpoints, with those saved (`logs.prefixes`).
    The step and simulations trained are the trainer's status alone
    (`training.status_position`); the logged steps since the last
    restart (`training.resumed_at`) and the status give the rate.
    """
    folder = live.folder
    last_t = rows[-1]["t"] if rows else None
    position = training.status_position(folder) if folder else None
    step = position["step"] if position else None
    done = float(position["outbreaks"]) if position else None
    chunk = training.chunk_progress(folder) if position else None
    trained = chunk["trained"] if chunk else done
    # Timestamped steps: every logged step, and the trainer's status file
    # (written every few steps), as evaluations log a step only every few
    # hundred (`training.recent_rate`).
    points = [(r["t"], r["step"]) for r in rows]
    status = training.status_point(folder) if folder else None
    if status:
        points.append(status)
    since = training.resumed_at(folder) if folder else None
    rate, span = training.recent_rate(points, since=since)
    if since is not None and not any(t >= since for t, _ in points):
        rate, span = None, None
    params = (
        training.run_params(
            folder, training.history(live), step, planned, trained
        )
        if folder
        else {
            "lr_outbreaks": 0,
            "groups": {},
            "current": {},
            "logged": {},
            "prefixes": list(planned),
        }
    )
    sizes = params["prefixes"]
    saved = {
        n
        for n in sizes
        if folder and (folder / f"train/n{n}/settings.json").exists()
    }
    # Written but not yet scored at the checkpoint: its adapter is saved.
    # Snakemake makes a segment's empty output folders when it starts.
    pending = [
        n
        for n in sizes
        if n not in saved
        and folder
        and (folder / f"train/n{n}/{ADAPTER}").exists()
    ]
    nxt = next((n for n in sizes if n not in saved and n not in pending), None)
    return Status(
        step,
        rate,
        last_t,
        params,
        saved,
        pending,
        nxt,
        trained,
        span,
        training.mean_rate(points),
        done,
        chunk,
    )


def chunk_status(st: Status) -> str:
    """Return the simulations trained and the progress within the chunk.

    One line (`training.chunk_line`); empty without the trainer's status.
    """
    if st.done is None:
        return ""
    line = training.chunk_line(st.done, st.target, st.chunk)
    return f"<p class=tchunk>{html.escape(line)}</p>"


def _rates(r: Mapping[str, Any]) -> str:
    # Train is the GPU's share less evaluation; waiting shows only when
    # it takes some time.
    sh = r["share"]
    split = [f"cut {sh['cut']:.0%}", f"eval {sh['eval']:.0%}"]
    if sh["wait"] >= 0.005:
        split.append(f"wait {sh['wait']:.0%}")
    return (
        f"{r['steps_per_min']:.1f} steps/min, "
        f"{r['sims_per_hour']:.0f} simulations/h, "
        f"GPU busy {r['gpu_busy']:.0%} ({', '.join(split)})"
    )


def throughput_line(folder: Path | None, segment: str | None) -> str:
    """Return one line of throughput: the running segment and the run.

    From the trainer's chunk-time lines (`logs.throughput`); empty for a
    run with no finished chunk.
    """
    if folder is None:
        return ""
    rows = logs.RunLog(folder).chunk_times()
    run = logs.throughput(rows)
    if run is None:
        return ""
    parts = []
    seg = logs.throughput([r for r in rows if r["segment"] == segment])
    if seg:
        n = seg["chunks"]
        parts.append(
            f"this segment ({html.escape(str(segment))}, {n} chunk"
            f"{'s' if n != 1 else ''}): {_rates(seg)}"
        )
    parts.append(f"whole run ({run['chunks']} chunks): {_rates(run)}")
    return (
        f"<p class=tput><span class=k>Throughput{tip('t_tput')}</span> "
        f"{' · '.join(parts)}</p>"
    )


def training_now(
    folder: Path | None, status: Mapping[str, Any], rate: float | None
) -> str:
    """Return one line of what the trainer is doing now.

    The status file's stage and, while a chunk trains, its simulations,
    the steps done of it (the step less the finished chunks' steps) and
    the time left at `rate` steps a second. Empty with no status.
    """
    stage = status.get("stage")
    if not stage:
        return ""
    parts = [html.escape(str(stage))]
    seg, step = status.get("segment"), status.get("step")
    if folder is not None and seg and step is not None:
        run = logs.RunLog(folder)
        done = run.chunk_times()
        finished = {r["first"] for r in done}
        open_ = [
            (a + 1, b, n)
            for a, (b, n) in run.chunks().items()
            if a + 1 not in finished
        ]
        if open_:
            a, b, n = max(open_)
            # From the chunk's first step where the log says (a restart
            # loses the chunks before it), else the finished chunks'.
            first = run.starts().get(a)
            if first is None:
                first = sum(r["steps"] for r in done)
            into = step - first
            if 0 <= into <= n:
                parts.append(f"simulations {a}-{b} of {html.escape(seg)}")
                parts.append(f"{into:,} of {n:,} steps")
                if rate:
                    parts.append(f"{_dur((n - into) / rate)} left")
    return (
        f"<p class=tnow><span class=k>Now{tip('t_now')}</span> "
        f"{', '.join(parts)}</p>"
    )


def _when(t: float | None) -> str:
    return "" if t is None else f"{datetime.fromtimestamp(t):%d %b %H:%M}"


def _open_row(
    run: logs.RunLog,
    open_: Mapping[str, Any],
    into: int,
    done: Sequence[Mapping[str, Any]],
    now: float,
) -> dict[str, Any]:
    """Return the open chunk as a chunk row, `into` steps done of it.

    Its simulations so far are its share of its planned steps where the
    log plans it, else at the finished chunks' steps a simulation.
    """
    first, last = open_["first"], open_["last"]
    planned = run.chunks().get(first - 1)
    if planned and planned[0] == last and planned[1]:
        sims = (last - first + 1) * min(into / planned[1], 1.0)
    else:
        steps = sum(r["steps"] for r in done)
        sims = into * sum(r["sims"] for r in done) / steps if steps else 0.0
    return {
        **open_,
        "sims": sims,
        "steps": into,
        "before": min(int(open_.get("before") or 0), into),
        "ended": now,
    }


def checkpoint_timings(
    folder: Path | None,
    status: Mapping[str, Any],
    sizes: Sequence[int] = (),
    now: float | None = None,
) -> str:
    """Return a table of each checkpoint: its steps, time and rate.

    A checkpoint's chunks are those of its simulations, from the one
    before it (`logs.by_checkpoint`), whichever segment's timings or log
    hold them: one trainer may train many checkpoints or one each. Its
    simulations and steps are its checkpoint's less the one before
    (settings.json). The training row is the next unsaved checkpoint
    (of `sizes`, the saved ones and the segments): its steps are the
    status step's, and the chunk open in the trainer's stored timings
    (`logs.stored_open_chunk`) adds its time so far and those steps.

    A chunk's time is the trainer's stored timings, kept across
    restarts, else the chunk-time line of its log
    (`logs.RunLog.chunk_times`), which a restart of a trainer that kept
    none wrote again: when they time only some of the steps
    (`logs.timed`), the training time is scaled up from them and marked
    ≈. The share of steps timed is at most all of them. The wall time
    runs from the first chunk's start to the last one's end (to `now`
    while training), restarts and waits included, where the chunks
    cover the checkpoint from its first simulation; else from the
    previous checkpoint's save to this one's. The GPU idle time is the
    wall time less the chunks' train and eval time.
    """
    if folder is None:
        return ""
    now = time.time() if now is None else now
    run = logs.RunLog(folder)
    rows = run.chunk_times()
    open_ = logs.stored_open_chunk(folder)
    if open_ and any(r["first"] == open_["first"] for r in rows):
        open_ = None
    if not rows and open_ is None:
        return ""
    settings = {name: s for name, s, _ in logs.checkpoints(folder)}
    saved_at = run.saved()
    saved = {logs._size(n) for n in settings}
    known = (
        saved
        | {int(n) for n in sizes}
        | {n for n, _ in logs._checkpoint_dirs(folder)}
        | {logs._size(r["segment"]) for r in rows}
    )
    segment = status.get("segment")
    if segment:
        known.add(logs._size(str(segment)))
    known.discard(0)
    # The checkpoint training: the first unsaved one from the open
    # chunk, else past the last saved.
    training_n = None
    if segment:
        start = open_["first"] if open_ else max(saved, default=0) + 1
        training_n = next(
            (n for n in sorted(known) if n >= start and n not in saved), None
        )
    chunks = logs.by_checkpoint(rows, sorted(known))
    shown = sorted(saved | set(chunks) | ({training_n} - {None}))
    head = (
        "<tr><th>checkpoint</th><th>simulations</th><th>steps</th>"
        "<th>steps timed</th><th>training time</th>"
        "<th>simulations/h</th><th>wall time</th><th>saved</th>"
        "<th>released</th><th>GPU idle</th></tr>"
    )
    body = []
    prev_sims, prev_steps, prev_saved = 0, 0, None
    for n in shown:
        name = f"n{n}"
        s = settings.get(name)
        training = s is None and n == training_n
        steps = (
            s.get("steps")
            if s is not None
            else status.get("step")
            if training
            else None
        )
        seg = None if steps is None else steps - prev_steps
        rs = list(chunks.get(n, []))
        opened = False
        if training and open_ and seg is not None:
            into = seg - sum(r["steps"] for r in rs)
            if into > 0:
                rs.append(_open_row(run, open_, into, rows, now))
                opened = True
        total = sum(r[k] for r in rs for k in logs.SPLIT)
        t_steps = sum(logs.timed(r)[0] for r in rs)
        t_sims = sum(logs.timed(r)[1] for r in rs)
        share = min(t_steps / seg, 1.0) if seg else None
        if not total or not t_steps:
            train = rate = "n/a"
        else:
            rate = f"{t_sims / total * 3600:.0f}" if t_sims else "n/a"
            train = _dur(total)
            if share is not None and share < 0.995:
                train = f"≈ {_dur(total * seg / t_steps)}"
        at = saved_at.get(name)
        if s is None:
            when = "training" if training else "not saved"
        else:
            when = _when(at) or "not logged"
        # From the first chunk's start where the chunks cover the
        # checkpoint, else between the saves.
        wall_s = None
        whole = (
            rs
            and min(r["first"] for r in rs) == prev_sims + 1
            and all(r.get("started") is not None for r in rs)
            and (opened or (not training and max(r["last"] for r in rs) >= n))
        )
        if whole:
            end = now if opened else max(r["ended"] for r in rs)
            wall_s = end - min(r["started"] for r in rs)
        elif at is not None and prev_saved is not None:
            wall_s = at - prev_saved
        wall = "n/a" if wall_s is None else _dur(wall_s)
        # The GPU trains in the chunks' train and eval time; the rest of
        # the wall time it waits for simulations, cuts or restarts.
        busy = sum(r[k] for r in rs for k in ("train", "eval"))
        idle = (
            "n/a"
            if not wall_s or busy > wall_s
            else f"{_dur(wall_s - busy)} ({(wall_s - busy) / wall_s:.0%})"
        )
        rel = _when(logs.released(folder, name))
        if not rel and s is not None:
            rel = "not yet"
        body.append(
            f"<tr><td>{html.escape(name)}</td>"
            f"<td>{prev_sims + 1}-{n}</td>"
            f"<td>{'n/a' if seg is None else f'{seg:,}'}</td>"
            f"<td>{'n/a' if share is None else f'{share:.0%}'}</td>"
            f"<td>{train}</td><td>{rate}</td><td>{wall}</td>"
            f"<td>{when}</td><td>{rel}</td><td>{idle}</td></tr>"
        )
        prev_sims, prev_saved = n, at
        if steps is not None:
            prev_steps = steps
    return (
        "<details class=about open><summary class=mut>Checkpoint timings"
        f"{tip('t_timings')}</summary><div class=wrap><table class=tim>"
        f"{head}{''.join(body)}</table></div></details>"
    )


def status_tiles(
    st: Status, live: Run, public: bool = False
) -> tuple[str, str]:
    """Return the status tiles and the sticky bar's step and next checkpoint.

    The `public` copy's leave out the last log line's text, which can
    name a path.
    """
    now = datetime.now().timestamp()
    folder = live.folder
    trained = st.trained
    trainer, alive = logs.trainer_state(folder) if folder else ("n/a", None)
    # A stopped run's next segment may wait on batches it lacks (failed or
    # still being simulated): name them.
    missing: list[int] = []
    if folder and not alive and st.nxt and not st.pending:
        missing = logs.waiting_batches(folder, st.nxt)
        if missing:
            alive = False
    # The running segment's last line of any kind, not only a step.
    last = logs.RunLog(folder).last_line() if folder else None
    last_t, last_text = last or (st.last_t, "")
    age = now - last_t if last_t else None
    stale = age is not None and age > STALE
    # The next prefix, the simulations done of it and its ETA. A written
    # checkpoint still being scored is named as itself.
    next_v = f"n{st.nxt}" if st.nxt else "none"
    eta = f"ETA {st.eta(st.nxt)}" if st.nxt else ""
    next_s: dict[str, Any] = {}
    if st.nxt:
        next_s = {
            "simulations": f"{min(trained, st.nxt):.0f}/{st.nxt}"
            if trained is not None
            else None,
            "ETA": st.eta(st.nxt),
        }
    if st.pending:
        next_s["scoring"] = f"n{st.pending[0]}"
        next_s["since"] = datetime.fromtimestamp(
            (folder / f"train/n{st.pending[0]}/{ADAPTER}").stat().st_mtime
        ).strftime("%H:%M")
    p = st.params
    rates = "\n".join(f"{g} {v:.2e}" for g, v in p["current"].items()) or "n/a"
    if p["lr_outbreaks"]:
        decay = f"linear decay to 0 at {p['lr_outbreaks']} simulations"
    else:
        decay = "constant"
    decay += ", from history" if p["logged"] else ""
    tiles = [
        (
            "Step",
            "t_step",
            "n/a" if st.step is None else str(st.step),
            {
                "simulations_trained": f"{st.done:.0f}/{st.target}"
                if st.done is not None
                else None,
            },
            "",
        ),
        (
            "Steps / s",
            "t_rate",
            f"{st.rate:.3f}" if st.rate else "n/a",
            {
                "mean": st.mean_rate,
                "window_s": st.span,
            },
            "",
        ),
        ("Next checkpoint", "t_next", next_v, next_s, ""),
        (
            "Segments",
            "t_segments",
            next_v,
            {
                f"n{n}": st.eta(n)
                for n in st.params["prefixes"]
                if n not in st.saved and n not in st.pending
            },
            "",
        ),
        (
            f"ETA n{st.target}",
            "t_eta",
            st.eta(st.target),
            {},
            "",
        ),
        ("Learning rates", "t_lr", rates, {"schedule": decay}, ""),
        (
            "Trainer",
            "t_trainer",
            trainer,
            {"waiting_for_batches": missing},
            "" if alive is None else " ok" if alive else " bad",
        ),
        (
            "Last log line",
            "t_log",
            datetime.fromtimestamp(last_t).strftime("%H:%M:%S")
            if last_t
            else "n/a",
            {
                "stale": stale or None,
                "age_s": age,
                "line": None if public else last_text[:80],
            },
            " bad" if stale else "",
        ),
    ]
    out = "".join(
        f'<div class="tile{cls}"><div class=k>{k}{tip(key)}</div>'
        f'<div class="v{" vl" if chr(10) in v else ""}">'
        f"{html.escape(v).replace(chr(10), '<br>')}</div>"
        f"<div class=s>{kv.box(s)}</div></div>"
        for k, key, v, s, cls in tiles
    )
    done = f"n{trained:.0f} / " if trained is not None and st.nxt else ""
    bar = (
        f"<span class=bt><span class=k>step</span> <b>{st.step}</b> "
        f"<span class=k>next</span> <b>{html.escape(done + next_v)}</b>"
        f"{' ' + html.escape(eta) if eta else ''}</span>"
        if st.step is not None
        else ""
    )
    return out, bar


def lr_card(
    params: Mapping[str, Any],
    step: int | None,
    run: str,
    sims: Callable[[float], float] | None = None,
) -> str:
    """Return a chart of every group's learning rate.

    Against simulations trained for a run whose rate falls over its
    simulations (`sims`, `Context.sims`), else against step.
    """
    if not params["groups"]:
        return ""
    by_sims = bool(params["lr_outbreaks"] and sims)
    width, height = BIAS_PANEL
    left, right, top, bottom = 40, 8, 6, 30
    decays = params["lr_outbreaks"] if by_sims else 0

    def x_of(s: float) -> float:
        return sims(s) if by_sims and sims else s

    now = x_of(step) if step is not None else None
    xmax = decays or max([now or 0, 1])
    vals = [max(b, 1e-12) for b in params["groups"].values()]
    # A linear decay reaches zero, so the log axis stops at 1% of the base.
    lo = math.log10(min(vals) * (0.01 if decays else 1)) - 0.1
    hi = math.log10(max(vals)) + 0.15

    def sx(x: float) -> float:
        return left + x / xmax * (width - left - right)

    def sy(v: float) -> float:
        frac = (math.log10(max(v, 1e-12)) - lo) / (hi - lo)
        return top + (1 - frac) * (height - top - bottom)

    o = [
        f'<svg class=srv viewBox="0 0 {width} {height}" width="100%" '
        'role="img">'
    ]
    for e in range(math.ceil(lo), math.floor(hi) + 1):
        o.append(
            f'<line x1="{left}" x2="{width - right}" y1="{sy(10**e):.1f}" '
            f'y2="{sy(10**e):.1f}" class=grid /><text x="{left - 3}" '
            f'y="{sy(10**e) + 3:.1f}" text-anchor=end class=ax>1e{e}</text>'
        )
    for t in svg.nice(0, xmax, 4):
        if t <= xmax:
            o.append(
                f'<text x="{sx(t):.1f}" y="{height - bottom + 14}" '
                f"text-anchor=middle class=ax>{t:g}</text>"
            )
    o.append(
        f'<text x="{(left + width - right) / 2}" y="{height - 2}" '
        f"text-anchor=middle class=ax>"
        f"{'simulations trained' if by_sims else 'step'}</text>"
    )
    legend = []
    for i, (g, base) in enumerate(params["groups"].items()):
        col = svg.PALETTE[i % len(svg.PALETTE)]
        logged = [(x_of(s), v) for s, v in params["logged"].get(g, [])]
        pts = logged or (
            [(0, base), (0.99 * xmax, base * 0.01)]
            if decays
            else [(0, base), (xmax, base)]
        )
        o.append(
            '<polyline points="'
            + " ".join(f"{sx(x):.1f},{sy(max(y, 1e-12)):.1f}" for x, y in pts)
            + f'" fill=none stroke="{col}" stroke-width=1.6 />'
        )
        cur = params["current"].get(g)
        if cur is not None and now is not None:
            at = f"{now:.0f} simulations" if by_sims else f"step {step}"
            o.append(
                f'<circle cx="{sx(now):.1f}" cy="{sy(cur):.1f}" r=3 '
                f'fill="{col}"><title>{html.escape(g)} {cur:.3e} at '
                f"{at}</title></circle>"
            )
        legend.append(
            f'<span><i style="background:{col}"></i>{html.escape(g)}</span>'
        )
    o.append("</svg>")
    return (
        f'<div class="card lrc" id="lrcard-{html.escape(run, quote=True)}" '
        f'data-run="{html.escape(run, quote=True)}">'
        f"<h3>Learning rate vs "
        f"{'simulations trained' if by_sims else 'step'}{tip('lr')}</h3>"
        f"<div class=leg>{''.join(legend)}</div>{''.join(o)}</div>"
    )


LOSS_TYPES = {
    "total": "total",
    "nowcast": "nowcast",
    "forecast": "forecast",
    "layout": "by layout",
    "level": "by level",
}
"""The validation loss types the Loss panel offers."""


def loss_runs(ctx: Context) -> dict[str, dict[str, Any]]:
    """Return each run's loss plot data (`training.loss_run`), by key."""
    return {
        r.key: training.loss_run(
            r,
            ctx.log(r),
            _checkpoints(r),
            ctx.sims(r),
            None,
            r.colour,
            ctx.shards.get("loss"),
        )
        for r in ctx.runs
    }


def loss_section(
    ctx: Context,
    trains: Sequence[tuple[Run, Status]],
    losses: Mapping[str, dict[str, Any]] | None = None,
) -> str:
    """Return the loss controls and the client-side loss plots' data.

    Every training run (`trains`, with its status) is drawn as live, with
    its checkpoint marks (its saved checkpoints and those written and
    being scored, each mark naming its run) and its zoom (`xlim`: a
    little past where it is, at least to its next checkpoint); the page
    shows the marks and zoom of the runs selected (page/loss.js).
    `losses` is each run's plot data (`loss_runs`), made here if None.
    """
    losses = loss_runs(ctx) if losses is None else losses
    training_now = {r.key: st for r, st in trains}
    out = []
    marks: list[tuple[int, str, str]] = []
    for r in ctx.runs:
        st = training_now.get(r.key)
        one = dict(losses[r.key], live=st is not None, xlim=None)
        if st is not None:
            # x is simulations trained: checkpoints sit at their own sizes.
            marks += [
                (int(s.get("n_outbreaks") or _size(nm)), nm, r.key)
                for nm, s, _ in _checkpoints(r)
            ] + [(n, f"n{n}?", r.key) for n in st.pending]
            now = ctx.sims(r)(st.step) if st.step else 0
            next_ck = next(
                (n for n in st.params["prefixes"] if n not in st.saved), None
            )
            one["xlim"] = max([1.2 * now, 50] + ([next_ck] if next_ck else []))
        out.append(one)
    xlim = max((o["xlim"] for o in out if o["xlim"]), default=50)
    # Layout and level colours from the shared map; others by position.
    data = _json(
        {
            "runs": out,
            "marks": marks,
            "xlim": xlim,
            "layouts": labels.LAYOUT_COLOURS,
            "levels": labels.LEVEL_COLOURS,
            "categorical": list(labels.CATEGORICAL),
        }
    )
    modebar = (
        '<div class="sctl modebar"><span class=mut>Loss scale</span>'
        "<button class=tog data-mode=raw>raw</button>"
        "<button class=tog data-mode=start title=\"divided by the run's own "
        'step-0 loss">relative to start</button>'
        '<button class=tog data-mode=base title="divided by base Chronos-3 on '
        "the same blocks (a run's base)\">relative to base Chronos-3</button>"
        "<span class=sep></span><span class=mut>x range</span>"
        "<button class=tog data-rng=zoom>runs training</button>"
        "<button class=tog data-rng=full>full range</button>"
        + tip("lossscale")
        + "</div>"
        # Which validation loss the validation panel draws, for every run.
        + '<div class="sctl modebar"><span class=mut>Loss type</span>'
        + "".join(
            f"<button class=tog data-lt={k}>{v}</button>"
            for k, v in LOSS_TYPES.items()
        )
        + tip("losstype")
        + "</div>"
    )
    return (
        f"{modebar}<div id=lossrefs class=refnote></div>"
        "<div class=plots3 id=lossplots></div>"
        f'<script type="application/json" id=ldata>{data}</script>'
        f"<script>{_asset('axes.js')}\n{_asset('loss.js')}</script>"
        + validation_card(ctx)
    )


GREEN_SLOTS = (2, 4)
"""The categorical palette's aqua and green (`labels.CATEGORICAL`)."""


def validation_card(ctx: Context) -> str:
    """Return the validation forecasts' card: forecasts against truth.

    A run's checkpoints' and base Chronos-3's forecasts of a sample of
    its validation blocks (flowlib.dashboard.validation), fetched from the
    server a block at a time; a static page has none.
    """
    data = _json(
        {
            "runs": [
                {"key": r.key, "label": r.label}
                for r in ctx.runs
                if r.folder is not None
            ],
            "base": paperstyle.model_colour("foundation_zeroshot"),
            # The checkpoints' colours: the categorical order without its
            # greens, which zero-shot's green would be confused with.
            "palette": [
                c
                for i, c in enumerate(labels.CATEGORICAL)
                if i not in GREEN_SLOTS
            ],
        }
    )
    controls = (
        "<div class=sctl><label class=mut>Run <select id=vrun></select>"
        "</label><label class=mut>Block <select id=vblock></select></label>"
        "<label class=mut>Row <select id=vrow></select></label></div>"
        "<div class=sctl id=vmodels></div>"
    )
    script = "" if ctx.once else f"<script>{_asset('validation.js')}</script>"
    note = (
        "<p class=mut>Served pages only: the forecasts are fetched from the "
        "dashboard's server.</p>"
        if ctx.once
        else ""
    )
    return (
        f"<div class=card id=valcard><h3>Validation forecasts against the "
        f"truth{tip('validation')}</h3>{controls}<div id=valplot></div>"
        f"<div id=vleg class=leg></div>{note}</div>"
        f'<script type="application/json" id=vdata>{data}</script>{script}'
    )


def bias_section(ctx: Context, trains: Sequence[tuple[Run, Status]]) -> str:
    """Return the attention bias panels and the training runs' learning rates.

    One even grid of equal panels (`BIAS_PANEL`): each relation's bias
    over training then the learning rate, and each relation's latest
    matrix then the mean by layer; page/bias.js draws them around the
    learning rate's card of the run it details, with one legend above
    (`biashead`). Each training run (`trains`, with its status) has its
    current state and its card.
    """
    data = _json(
        bias.payload(
            ctx.runs,
            {r.key: st.step for r, st in trains},
            {r.key: ctx.log(r) for r in ctx.runs},
            {r.key: ctx.sims(r) for r in ctx.runs},
        )
    )
    cards = "".join(
        lr_card(st.params, st.step, r.key, ctx.sims(r)) for r, st in trains
    )
    return (
        "<div id=biasrefs class=refnote></div><div id=biashead "
        "class=biashead></div><div class=biasgrid id=biasgrid>"
        f"{cards}</div>"
        f'<script type="application/json" id=bdata>{data}</script>'
        f"<script>{_asset('bias.js')}</script>"
    )


def seven_day_check(
    s: Mapping[str, Any],
) -> tuple[float | None, float | None, float | None]:
    """Return a checkpoint's 7-day check (rule seven_day_check).

    The aggregation head's median 7-day total over the 7-day sums of
    the daily medians, the share of those sums inside the head's 90%
    interval, and the roughness of its median totals over the truth's
    (1 is as smooth as the truth; more carries a weekday cycle). None
    where not scored.
    """
    check = s.get("seven_day") or {}
    return check.get("ratio"), check.get("inside90"), check.get("rough_ratio")


def checkpoint_table(
    run: Run, info: Mapping[str, Any], mode: str, sources: Sequence[str] = ()
) -> str:
    """Return one run's checkpoint table at one loss scale.

    `sources` are the validation sources given a column each.
    """
    rows = info["ck"]
    if not rows:
        label = html.escape(run.label)
        return f"<p class=mut>no checkpoints yet for {label}</p>"
    head = {
        "raw": "validation",
        "start": "validation / start",
        "base": "validation / base",
    }[mode]
    den = {"raw": 1, "start": info["full0"], "base": info["bfull"]}[mode]
    partial_of = {p["name"]: p for p in info.get("ck_partial") or ()}
    by_head = "".join(f"<th>{html.escape(src)}" for src in sources)
    out = [
        f"<table><tr><th>run<th>ckpt<th>hash<th>{head}<th>nowcast part"
        f"<th>forecast part<th>7-day / daily sums<th>sums in 7-day 90%"
        f"<th>7-day roughness / truth"
        f"<th>validation start{by_head}<th>saved</tr>"
    ]
    whole = info.get("ck_whole") or {}
    for name, saved, mtime in rows:
        s = {**saved, **whole.get(name, {})}
        by = s.get("held_out_loss_by_source") or {}
        ho = s.get("held_out_loss")
        ratio, inside, rough = seven_day_check(s)
        losses = [
            _fmt(ho / den if ho and den else None) or "n/a",
            # The validation loss's two parts (labels.HORIZON_PARTS), at the
            # same scale as the loss.
            *(
                _fmt(part / den if part is not None and den else None) or "n/a"
                for part in (
                    s.get("held_out_loss_nowcast"),
                    s.get("held_out_loss_forecast"),
                )
            ),
        ]
        if not ho and name in partial_of:
            losses = partial_losses(partial_of[name], mode)
        cells = [
            html.escape(run.label),
            name,
            html.escape(str(s.get("hash", ""))),
            *losses,
            _fmt(ratio, 2) or "n/a",
            f"{inside:.0%}" if inside is not None else "n/a",
            _fmt(rough, 2) or "n/a",
            _fmt(s.get("held_out_loss_start")),
            *(_fmt(by.get(src)) or "n/a" for src in sources),
            datetime.fromtimestamp(mtime).strftime("%m-%d %H:%M")
            if mtime
            else "",
        ]
        out.append("<tr>" + "".join(f"<td>{c}" for c in cells) + "</tr>")
    return "".join(out) + "</table>"


def partial_losses(point: Mapping[str, Any], mode: str) -> list[str]:
    """Return a partial validation loss and its parts, as table cells.

    Over the blocks its finished shards scored, each with the share done:
    raw, or relative to step 0 on the same blocks (both relative scales,
    as the full set's step 0 is over other blocks); n/a where step 0 has
    not those blocks.
    """
    start = point.get("start") or {}
    out = []
    for key in ("loss", *training.PARTS):
        den = 1 if mode == "raw" else start.get(key)
        value = point.get(key)
        cell = _fmt(value / den if value is not None and den else None)
        out.append(f"{cell} ({html.escape(point['label'])})" if cell else "n/a")
    return out


def checkpoint_sizes(
    ctx: Context, info: Mapping, score_rows: Sequence[Mapping[str, str]]
) -> dict[str, int]:
    """Return each checkpoint hash's size: saved settings, then scores."""
    sizes: dict[str, int] = {}
    for row in score_rows:
        key = split_label(row.get("checkpoint", ""))[0]
        try:
            n = int(float(row.get("outbreaks") or 0))
        except ValueError:
            n = 0
        if n and key:
            sizes.setdefault(key, n)
    for r in ctx.runs:
        for _, s, _ in info[r.key]["ck"]:
            if s.get("n_outbreaks"):
                sizes[str(s.get("hash"))] = int(s["n_outbreaks"])
        # Interim checkpoints, exported mid-segment, by their own hash.
        for path in checkpoint_settings(r.folder) if r.folder else ():
            try:
                s = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if s.get("interim") and s.get("n_outbreaks"):
                key = split_label(str(s.get("hash")))[0]
                sizes[key] = int(s["n_outbreaks"])
    return sizes


INPUT_LABELS = {"daily": "daily counts", "weekly": "weekly totals"}
"""The nowcast panels' model inputs, as the control names them."""


def _loc_groups(
    locs: Sequence[str], groups: Iterable[Mapping[str, str]]
) -> list[dict[str, Any]]:
    """Return the location selector's levels, each with its locations.

    `groups` are a dataset's levels, (name, regex), in page order. The
    page picks every location of a level at once, or none. Locations no
    level matches are a last `other` level, so each can be picked.
    """
    out = [
        {
            "name": g["name"],
            "locs": [x for x in locs if re.match(g["match"], x)],
        }
        for g in groups
    ]
    seen = {x for g in out for x in g["locs"]}
    rest = [x for x in locs if x not in seen]
    if rest:
        out.append({"name": "other", "locs": rest})
    return out


def nowcasts_section(
    ctx: Context, sizes: Mapping[str, int], builts: Mapping[str, Any]
) -> str:
    """Return the nowcast panels of every dataset, behind a selector.

    Every configured dataset is listed (Germany's development half; BDBV
    is held out). One with no nowcasts yet is listed as empty, so the
    selector always offers it.
    """
    datasets, sources = [], set()
    for ds in ctx.datasets:
        built = builts.get(ds["key"])
        if not built or not built["origins"] or not built["locs"]:
            datasets.append(
                {
                    "key": ds["key"],
                    "label": ds.get("label", ds["key"]),
                    "metric": ds.get("metric", ""),
                    "empty": True,
                    "truth": "",
                    "meta": [],
                    "locs": [],
                    "origins": [],
                    "targets": [],
                    "preload": {},
                    "groups": [],
                }
            )
            continue
        meta = nowcasts.meta(
            built, ctx.runs, ctx.references, sizes, ctx.excluded
        )
        days, ranges, default = nowcasts.horizons(ds)
        first = nowcasts.location(built, built["locs"][0])["series"]
        for m in meta:
            m["count"] = max(
                (
                    len(t)
                    for src in first.get(m["id"], {}).values()
                    for t in src.values()
                ),
                default=0,
            )
        sources |= set(built["sources"])
        datasets.append(
            {
                "key": ds["key"],
                "label": ds.get("label", ds["key"]),
                "metric": ds.get("metric", ""),
                "truth": ds.get("truth", ""),
                "target": ds.get("target", ""),
                # The horizon control: every model is shown over `days`;
                # each choice is [name, first day, last day].
                "days": list(days) if days else None,
                "ranges": range_choices(ranges),
                "range": default,
                "meta": meta,
                "locs": built["locs"],
                "origins": built["origins"],
                "targets": built["targets"],
                # A file a model beside each location's (`data_files`).
                "files": ctx.once and ctx.data_files,
                "preload": {
                    loc: nowcasts.location(built, loc) for loc in built["locs"]
                }
                if ctx.once and not ctx.data_files
                else {},
                "groups": _loc_groups(built["locs"], ds.get("groups") or ()),
            }
        )
    if not any(not d.get("empty") for d in datasets):
        return "<p class=mut>No nowcasts yet.</p>"
    defaults = dict((ctx.view or {}).get("defaults") or {})
    data = _json(
        {
            "datasets": datasets,
            "runs": [
                {"key": r.key, "label": r.label, "color": r.colour}
                for r in ctx.runs
            ],
            "defaults": defaults,
            # WIS parts in the data's order, each with its fill (solid or
            # hatched, labels.WIS_PART_FILLS), and the order they stack in
            # (labels.WIS_PART_STACK, from the left).
            "parts": [
                [p, paperstyle.part_fill(p)] for p in paperstyle.WIS_PARTS
            ],
            "stack": list(paperstyle.WIS_STACK),
            # The horizon's parts: name, label and fill (labels).
            "horizon": [
                [k, labels.HORIZON_PARTS[k], labels.HORIZON_FILLS[k]]
                for k in labels.HORIZON_PARTS
            ],
        }
    )
    first = defaults.get("source")
    options = "".join(
        f'<option value="{html.escape(s, quote=True)}"'
        f"{' selected' if s == first else ''}>"
        f"{html.escape(INPUT_LABELS.get(s, s))}</option>"
        for s in sorted(sources)
    )
    controls = _asset("nowcasts.html").replace("{sources}", options)
    controls = controls.replace("{tip}", tip("nowcast"))
    return (
        controls + f'<script type="application/json" id=gdata>{data}</script>'
        f"<script>{_asset('bars.js')}\n{_asset('relative.js')}\n"
        f"{_asset('nowcasts.js')}</script>"
    )


def mail_section(ctx: Context) -> str:
    """Return the notes file's last matching lines; none without one."""
    if not ctx.mailbox:
        return ""
    if not ctx.mailbox.exists():
        return "<p class=mut>no notes yet</p>"
    rx = re.compile(ctx.mail_filter, re.I) if ctx.mail_filter else None
    # Lines about a hidden study (BDBV) are never shown.
    hide = re.compile(ctx.mail_hide, re.I) if ctx.mail_hide else None
    with ctx.mailbox.open(errors="replace") as f:
        tail = deque(f, maxlen=ctx.mail_lines)
    lines = [
        x.rstrip("\n")
        for x in tail
        if (not rx or rx.search(x)) and not (hide and hide.search(x))
    ]
    if not lines:
        return "<p class=mut>no matching lines</p>"

    def cut(s: str) -> str:
        return html.escape(s if len(s) <= 260 else s[:257] + "...")

    out = "<pre>" + "\n".join(cut(x) for x in lines[-5:]) + "</pre>"
    if len(lines) > 5:
        out += (
            f"<details><summary>show more ({len(lines) - 5})</summary><pre>"
            + html.escape("\n".join(lines[:-5]))
            + "</pre></details>"
        )
    return out


def range_choices(
    ranges: Mapping[str, tuple[int | None, int | None]],
) -> list[list[Any]]:
    """Return the horizon control's choices: name, first and last day, label.

    The nowcast and forecast parts are labelled as the paper names them
    (`labels.HORIZON_PARTS`); any other choice by its name.
    """
    return [
        [k, lo, hi, labels.HORIZON_PARTS.get(k, k)]
        for k, (lo, hi) in ranges.items()
    ]


VALIDATION_SCORES = "reports/validation-scores.csv"
"""A run's checkpoints' WIS on its validation simulations
(workflow rule validation_scores)."""

VALIDATION_PARTS = {"all": "All horizons", **labels.HORIZON_PARTS}
"""The validation table's horizon switch: every horizon, then its parts."""


def score_cache(ctx: Context) -> Path | None:
    """Return where finished units' scores are kept across builds.

    Beside the nowcasts' digests; None where those stay in memory.
    """
    if ctx.nowcast_cache is None:
        return None
    return ctx.nowcast_cache.with_name("scores")


def validation_rows(
    run_list: Sequence[Run],
    shards: Mapping[str, int] | None = None,
    on_disk: Path | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return each run's validation rows, by its key, for the overview.

    Its joined table's, then those of each checkpoint not in it, from its
    finished shards (`partial.validation`).
    """
    out: dict[str, list[dict[str, Any]]] = {}
    total = (shards or {}).get("validation", 0)
    for r in run_list:
        if r.folder is None:
            continue
        rows: list[dict[str, Any]] = [
            dict(row) for row in _skill_rows(r.folder / VALIDATION_SCORES)
        ]
        for _, _, got in _partial_rows(
            r, total, on_disk, overview.VALIDATION_NEEDS
        ):
            rows += got
        out[r.key] = rows
    return out


def _partial_rows(
    run: Run, total: int, on_disk: Path | None = None, column: str = ""
) -> list[tuple[str, partial.Progress, list[dict[str, Any]]]]:
    """Return `partial.validation` of a run; none if it cannot be scored."""
    if run.folder is None or not total:
        return []
    try:
        return partial.validation(
            Path(run.folder),
            run.key,
            total,
            functools.partial(partial.score_shard, on_disk=on_disk),
            key=run.zero_shot,
            column=column,
            nowcast_key=run.zero_shot_nowcast,
        )
    except Exception:
        # A shard the paper's scoring cannot read yet is not shown.
        LOG.exception("partial validation scores of %s", run.key)
        return []


def partial_validation(
    run: Run, total: int, on_disk: Path | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """Return a run's checkpoints' validation rows from finished shards.

    Those not in its joined table (`partial.validation`), over all
    levels, each with the share done; none if they cannot be scored.
    """
    return [
        (p.label() or "all shards", row)
        for _, p, rows in _partial_rows(run, total, on_disk)
        for row in rows
        if row["level"] == "all" and row["checkpoint"] != "zero-shot"
    ]


def _validation_checkpoint(
    row: Mapping[str, Any], run: Run | None = None
) -> str:
    """Return a validation row's checkpoint, naming a further zero-shot model.

    Zero-shot is `zero-shot`; another untuned reference, such as zero-shot
    on the random walk nowcast, adds its model's name. With its `run`,
    zero-shot names the run's size.
    """
    checkpoint = str(row["checkpoint"])
    model = str(row.get("model") or "")
    if checkpoint != "zero-shot":
        return checkpoint
    if model == flowruns.BASELINE_MODEL:
        return paperstyle.model_label(model)
    what = []
    if model not in ("", "foundation_zeroshot"):
        what.append(paperstyle.model_label(model))
    if run is not None:
        what.append(run.size or flowruns.SIZE)
    return f"{checkpoint} ({', '.join(what)})" if what else checkpoint


SCALE_BAR = (
    '<div class="sctl modebar"><span class=mut>Scores</span>'
    '<button class=tog data-scale="abs">absolute</button>'
    '<button class=tog data-scale="zs" title="each run\'s scores divided by '
    'zero-shot Chronos-3 of the same size on the same rows">relative to '
    "own zero-shot</button></div>"
)
"""The score panels' and validation table's scale (page/mode.js):
absolute, or relative to each run's own size's zero-shot."""


def validation_table(
    run_list: Sequence[Run],
    shards: Mapping[str, int] | None = None,
    on_disk: Path | None = None,
) -> str:
    """Return each run's checkpoints' WIS on its validation simulations.

    Over all levels, with coverage, one table per part of the horizons
    (`VALIDATION_PARTS`), which a switch shows; empty when no run has
    the table or a finished shard yet. Each WIS is absolute and relative
    to zero-shot Chronos-3 of the run's own size; relative to own
    zero-shot (`SCALE_BAR`) shows the relative WIS alone. Each names its
    zero-shot's size. A
    checkpoint not yet in the table is scored from its finished shards
    (`partial_validation`), relative to zero-shot on the same outbreaks,
    with the share done.
    """
    found: list[tuple[Run, Mapping[str, Any], str]] = []
    for r in run_list:
        path = r.folder / VALIDATION_SCORES if r.folder else None
        if path is not None and path.is_file():
            with path.open() as f:
                found += [
                    (r, row, "all")
                    for row in csv.DictReader(f)
                    if row["level"] == "all"
                ]
        found += [
            (r, row, done)
            for done, row in partial_validation(
                r, (shards or {}).get("validation", 0), on_disk
            )
        ]
    if not found:
        return ""

    def zero_shot(r: Run) -> str:
        return f" vs zero-shot ({r.size or flowruns.SIZE})"

    options = "".join(
        f'<option value="{k}">{html.escape(v)}</option>'
        for k, v in VALIDATION_PARTS.items()
    )
    out = [
        "<h3>Validation WIS</h3><p class=mut>Each checkpoint's WIS on the "
        "validation simulations, and relative to zero-shot Chronos-3 of "
        "its run's size, over all levels; for reporting, not to choose "
        "the checkpoint. A partial row is over its finished shards' "
        "outbreaks alone, relative to zero-shot on the same outbreaks.</p>"
        f"{SCALE_BAR}"
        '<label>Horizon <select onchange="document.querySelectorAll('
        "'.vhz').forEach(function(t){t.hidden=t.dataset.part!=="
        'this.value},this)">'
        f"{options}</select></label>"
    ]
    for part in VALIDATION_PARTS:
        rows = [(r, row, d) for r, row, d in found if row["horizons"] == part]
        body = "".join(
            "<tr>"
            + "".join(
                f"<td>{c}"
                for c in (
                    html.escape(r.label),
                    html.escape(_validation_checkpoint(row, r)),
                    html.escape(str(row["outbreaks"])),
                    html.escape(done),
                )
            )
            + f"<td class=vabs>{_fmt(float(row['wis']), 3)}"
            + f"<td class=vrel>{_fmt(float(row['rel_wis']), 2)}"
            + f"<span class=mut>{html.escape(zero_shot(r))}</span>"
            + "".join(
                f"<td>{_fmt(float(row[k]), 2)}"
                for k in ("coverage_50", "coverage_90")
            )
            + "</tr>"
            for r, row, done in rows
        )
        hidden = "" if part == "all" else " hidden"
        out.append(
            f'<table class=vhz data-part="{part}"{hidden}><tr><th>run'
            "<th>ckpt<th>simulations<th>scored on<th class=vabs>WIS"
            "<th class=vrel>WIS / own zero-shot"
            f"<th>50% coverage<th>90% coverage</tr>{body}</table>"
        )
    return "".join(out)


EBOLA_LEVELS = {"all": "All places", "national": "National",
                "provinces": "Provinces"}  # fmt: skip
"""The Ebola table's level switch."""


PENDING = {"level": "", "rel_crps": "", "rel_log_crps": "", "crps": ""}
"""A checkpoint still forecasting: no skill at any level yet."""


def _skill_rows(path: Path) -> list[dict[str, str]]:
    try:
        with path.open() as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []


def _num(v: str, n: int) -> str:
    """Return a skill value to `n` places, or a dash where it is blank.

    Blank is no forecast shared with the reference.
    """
    return _fmt(float(v), n) if v else "-"


def ebola_progress(
    run: Run, total: int, scored: Collection[str] = ()
) -> list[tuple[str, str]]:
    """Return a run's checkpoints still forecasting the Ebola releases.

    Each with forecasts (`scores/ebola-forecasts/n<N>`) and not in
    `scored`, those with skill, with the share of its shards done and
    the releases it has forecast. Its skill is scored with the
    reference models' on the forecasts they share, all at once, after
    the shards are joined.
    """
    if run.folder is None or not total:
        return []
    scores = Path(run.folder) / "scores"
    out = []
    forecasts = scores / partial.FORECASTS["ebola-hub"]
    for folder in partial.checkpoint_folders(forecasts):
        name = folder.name
        if name in scored:
            continue
        done = partial.unit_progress(scores, "ebola-hub", name, total)
        released = len(partial.release_folders(folder))
        what = done.label() or "all shards, skill being scored"
        out.append((name, f"{what}, {released} releases forecast"))
    return out


def ebola_table(
    run_list: Sequence[Run],
    cache: Path,
    shards: Mapping[str, int] | None = None,
    on_disk: Path | None = None,
) -> str:
    """Return each checkpoint's pairwise relative skill on Ebola.

    On the hub's development rounds, against the random walk nowcast, on
    the forecasts each shares with it and zero-shot Chronos-3: the
    reference models' rows from the scoring cache, then each run's
    checkpoints', one table per level (`EBOLA_LEVELS`), which a switch
    shows; empty when no table is written yet. A checkpoint still
    forecasting is listed with the share done (`ebola_progress`), its
    skill blank.
    """
    found = [
        ("", "", row)
        for row in _skill_rows(
            Path(cache) / partial.EBOLA_SKILL / "reference.csv"
        )
    ]
    for r in run_list:
        if r.folder is None:
            continue
        skill = partial.ebola_skill(Path(r.folder), cache, r.size, on_disk)
        for name, rows in skill.items():
            found += [
                (r.label, name, row)
                for row in rows
                if row["model"] == name and row["horizons"] == "all"
            ]
        found += [
            (r.label, name, {**PENDING, "model": name, "n": text})
            for name, text in ebola_progress(
                r, (shards or {}).get("ebola-hub", 0), skill
            )
        ]
    if not found:
        return ""
    options = "".join(
        f'<option value="{k}">{html.escape(v)}</option>'
        for k, v in EBOLA_LEVELS.items()
    )
    out = [
        "<h3>Ebola development</h3><p class=mut>Pairwise relative CRPS "
        "and log CRPS on the hub's development rounds, scaled to the "
        "random walk nowcast, on the forecasts each model shares with "
        "the others (weeks -4 to +3 from each release's round, each "
        "week against its first release 42 days after it ends).</p>"
        '<label>Level <select onchange="document.querySelectorAll('
        "'.ebl').forEach(function(t){t.hidden=t.dataset.level!=="
        'this.value},this)">'
        f"{options}</select></label>"
    ]
    for level in EBOLA_LEVELS:
        rows = [
            (run, ck, row)
            for run, ck, row in found
            if row["level"] in (level, PENDING["level"])
        ]
        body = "".join(
            "<tr>"
            + "".join(
                f"<td>{c}"
                for c in (
                    html.escape(run or "reference"),
                    html.escape(ck or paperstyle.model_label(row["model"])),
                    _num(row["rel_crps"], 2),
                    _num(row["rel_log_crps"], 2),
                    _num(row["crps"], 3),
                    html.escape(row["n"]),
                )
            )
            + "</tr>"
            for run, ck, row in rows
        )
        hidden = "" if level == "all" else " hidden"
        out.append(
            f'<table class=ebl data-level="{level}"{hidden}><tr><th>run'
            "<th>model<th>CRPS / walk<th>log CRPS / walk<th>CRPS"
            f"<th>forecasts</tr>{body}</table>"
        )
    return "".join(out)


def tables_section(ctx: Context, info: Mapping[str, Any]) -> str:
    """Return the checkpoint tables and any configured tables (CSV files)."""
    sources = sorted(
        {
            src
            for r in ctx.runs
            for _, s, _ in info[r.key]["ck"]
            for src in (s.get("held_out_loss_by_source") or {})
        }
    )
    out = ["<h3>Checkpoints</h3><div class=wrap>"]
    out += [
        f'<div class="mode m-{m}">'
        + "".join(
            checkpoint_table(r, info[r.key], m, sources) for r in ctx.runs
        )
        + "</div>"
        for m in MODES
    ]
    out.append("</div>")
    out.append(validation_table(ctx.runs, ctx.shards, score_cache(ctx)))
    out.append(
        ebola_table(ctx.runs, ctx.source.cache, ctx.shards, score_cache(ctx))
    )
    return "".join(out)


def run_presets(ctx: Context) -> list[dict[str, Any]]:
    """Return the selector's named sets of runs (`dashboard.run_presets`).

    Each the runs it names that are shown, in its order, left out with
    none of them.
    """
    shown = {r.key for r in ctx.runs}
    out = []
    for label, names in (ctx.view.get("presets") or {}).items():
        runs = [k for k in names if k in shown]
        if runs:
            out.append({"label": label, "runs": runs})
    return out


def selector_data(
    ctx: Context,
    builts: Mapping[str, Any],
    sizes: Mapping[str, int] | None = None,
) -> str:
    """Return the shared run and reference selector's data.

    Other reference models and each run's variants are listed after the
    configured references, off until picked. A run's variant is one
    entry (`nowcasts.variant_group`), drawn at the run's chosen
    checkpoints, with each checkpoint's own series in its `fold`. A
    reference at another Chronos-3 size (`nowcasts.sized`) is listed
    too, on where the reference it is a size of is. The
    presets are `run_presets`.
    """
    refs = [
        {
            "key": r.key,
            "label": nowcasts.zero_shot_label(r),
            "color": r.colour,
        }
        for r in ctx.references
    ]
    for ds in ctx.datasets:
        built = builts.get(ds["key"])
        extra = (
            nowcasts.meta(built, ctx.runs, ctx.references, sizes or {})
            if built
            else []
        )
        for m in extra:
            s = m["id"]
            one = {"key": s, "label": m["label"], "color": m["color"]}
            if nowcasts.variant_of(s):
                group = next((r for r in refs if r["key"] == m["group"]), None)
                if group is None:
                    group = {
                        "key": m["group"],
                        "label": m["group_label"],
                        "color": m["color"],
                        "fold": [],
                    }
                    refs.append(group)
                if not any(f["key"] == s for f in group["fold"]):
                    group["fold"].append(one)
                continue
            other = s.startswith("model:") or nowcasts.SIZED in s
            if other and not any(r["key"] == s for r in refs):
                refs.append(one)
    shown = [r.key for r in ctx.runs] + [
        r.key for r in ctx.references if r.role in ("start", "baseline")
    ]
    shown += [
        r["key"]
        for r in refs
        if nowcasts.SIZED in r["key"] and nowcasts.unsized(r["key"])[0] in shown
    ]
    return _json(
        {
            "runs": [
                {"key": r.key, "label": r.label, "color": r.colour}
                for r in ctx.runs
            ],
            "refs": refs,
            "defaults": shown,
            "presets": run_presets(ctx),
        }
    )


def training_runs(ctx: Context) -> list[Run]:
    """Return the runs training now, in the configured order.

    Each run whose trainer runs (`logs.trainer_state`), a GPU each
    (flowlib.training). With none, the configured live run alone, so a
    stopped run still shows where it stopped.
    """
    going = [
        r
        for r in ctx.runs
        if r.folder is not None and logs.trainer_state(r.folder)[1]
    ]
    if going:
        return going
    return [next((r for r in ctx.runs if r.live), ctx.runs[0])]


def run_status(ctx: Context, run: Run) -> tuple[Status, str, str]:
    """Return a training run's status, its status block and its bar.

    The block is the run's label, its tiles (ETAs included), what it is
    doing now, its throughput, its checkpoint table and its trainer's
    status, which the public copy leaves out.
    """
    st = live_status(run, ctx.log(run), run_sizes(ctx.prefixes, ctx.outbreaks))
    tiles, bar = status_tiles(st, run, ctx.public)
    folder = run.folder
    status = (
        logs.CACHE.get(folder / "train/stream-status.json") or {}
        if folder
        else {}
    )
    views = training.views_summary(folder) if folder else None
    tput = throughput_line(folder, status.get("segment"))
    now = training_now(folder, status, st.rate)
    timings = checkpoint_timings(folder, status, sizes=st.params["prefixes"])
    about = {
        "trainer_status": status,
        "block_views": views,
        "updates_every_s": None if ctx.once else 60,
    }
    # The trainer's status, views and sources: folded, as the tiles say
    # where the run is.
    details = (
        "<details class=about>"
        f"<summary class=mut>Trainer status</summary>{kv.box(about)}"
        "</details>"
    )
    block = (
        # Titled with its run, so runs training at once are told apart.
        f"<h3><b>{html.escape(run.label)}</b></h3>"
        f"<div class=tiles>{tiles}</div>{chunk_status(st)}{now}{tput}"
        f"{timings}{'' if ctx.public else details}"
    )
    return st, block, bar


def run_tabs(trains: Sequence[tuple[Run, str]]) -> str:
    """Return the bar's tabs: all the training runs, then each one.

    Each run's tab holds its bar (step, next checkpoint and ETA);
    page/tabs.js shows the picked run's status block and selects it.
    """
    tabs = ['<button class=tog data-tab="all">all runs</button>']
    for r, bar in trains:
        key = html.escape(r.key, quote=True)
        tabs.append(
            f'<button class=tog data-tab="{key}" style="border-left:4px '
            f'solid {html.escape(r.colour, quote=True)}">'
            f"<b>{html.escape(r.label)}</b> {bar}</button>"
        )
    return f"<span class=runtabs>{''.join(tabs)}</span>"


def _parts(ctx: Context) -> tuple[str, str, str, list]:
    """Return the page's name, top bar status, selector data and sections.

    Each section is (id, title, content, open). Every training run
    (`training_runs`) has its status block; with several, each is a
    tab's (`run_tabs`). The bias and LoRA panels show each one's current
    state and the loss panels draw each one as live.

    Raises
    ------
    ValueError
        If no run is configured.
    """
    if not ctx.runs:
        raise ValueError("no runs to show: configure at least one run")
    trains = training_runs(ctx)
    states = [(r, *run_status(ctx, r)) for r in trains]
    live = states[0][0]
    if len(states) == 1:
        name, bar, block = live.label, states[0][3], states[0][2]
    else:
        name = f"{len(states)} runs training"
        bar = run_tabs([(r, b) for r, _, _, b in states])
        block = "".join(
            f'<div class=runtab data-run="{html.escape(r.key, quote=True)}">'
            f"{b}</div><!--/runtab-->"
            for r, _, b, _ in states
        )
    losses = loss_runs(ctx)
    info = {r.key: losses[r.key] | {"ck": _checkpoints(r)} for r in ctx.runs}
    for r in ctx.runs:
        info[r.key]["bfull"] = info[r.key]["full0"]
    score_rows = [
        r
        for r in scores.read(ctx.source.scores)
        if r.get("study") not in ctx.hidden_studies
    ]
    sizes = checkpoint_sizes(ctx, info, score_rows)
    mail = mail_section(ctx)
    builts = {ds["key"]: ctx.nowcasts(ds["key"]) for ds in ctx.datasets}
    # Each training run's simulations trained: its current adapter's.
    now_sims = {
        r.key: s.trained if s.trained is not None else ctx.sims(r)(s.step)
        for r, s, _, _ in states
        if s.step is not None
    }
    flow = (
        [("workflow", "Workflow", progress.section(ctx.snakemake_logs), True)]
        if ctx.snakemake_logs is not None
        else []
    )
    overview_part = overview.section(
        ctx.runs,
        ctx.references,
        ctx.source.cache,
        score_rows,
        ctx.rule,
        tip=tip("overview"),
        script=_asset("overview.js"),
        validation_rows=validation_rows(ctx.runs, ctx.shards, score_cache(ctx)),
        on_disk=score_cache(ctx),
    )
    parts = [
        ("status", "Status", block, True),
        *flow,
        ("overview", "Overview", overview_part, True),
        (
            "loss",
            "Loss",
            loss_section(ctx, [(r, s) for r, s, _, _ in states], losses),
            True,
        ),
        (
            "bias",
            "Attention bias",
            bias_section(ctx, [(r, s) for r, s, _, _ in states]),
            True,
        ),
        (
            "lora",
            "LoRA update",
            level_loss_lora.section(ctx.runs, tip, live=now_sims),
            True,
        ),
        ("nowcasts", "Nowcasts", nowcasts_section(ctx, sizes, builts), True),
    ]
    if mail:
        parts.append(("mailbox", "Recent activity", mail, True))
    tables = tables_section(ctx, info)
    parts.append(("tables", "Tables", tables, False))
    if ctx.public:
        parts = [p for p in parts if p[0] not in LIVE_ONLY]
        stamp = f"Snapshot of {datetime.now():%Y-%m-%d %H:%M}"
    else:
        stamp = f"{datetime.now():%H:%M:%S}"
    bar = f"{bar} <span class=mut>{stamp}</span>"
    return name, bar, selector_data(ctx, builts, sizes), parts


LIVE_ONLY = ("workflow", "mailbox")
"""Sections only the live dashboard shows: the workflow's jobs and the
notes file's lines."""


NAV = {
    "status": "Status",
    "mailbox": "Activity",
    "lora": "LoRA",
}
"""Short names in the top bar, where they differ from the section titles."""


def sections(ctx: Context) -> dict[str, str]:
    """Return the parts the page updates in place, by id.

    `bar` is the top bar's status; the rest are each section's content
    (`<details id=...>` without its summary).
    """
    return render(ctx)[1]


def build(ctx: Context) -> str:
    """Return the dashboard page.

    Raises
    ------
    ValueError
        If no run is configured.
    """
    return render(ctx)[0]


def render(ctx: Context) -> tuple[str, dict[str, str]]:
    """Return the dashboard page and its in-place parts, from one build.

    The parts are `sections`'; the page is `build`'s.
    """
    name, bar, seldata, parts = _parts(ctx)
    updates = {"bar": bar} | {key: content for key, _, content, _ in parts}
    nav = "".join(
        f'<a href="#{key}">{NAV.get(key, title)}</a>'
        for key, title, _, _ in parts
    )
    rest = "\n".join(
        f"<details class=sec id={key}{' open' if opened else ''}><summary>"
        f"<h2>{title}</h2></summary>{content}</details>"
        for key, title, content, opened in parts
    )
    body = f"""<header class=topbar>
<div class=navrow><b>{html.escape(name)}</b><nav class=nav>{nav}</nav>
<span id=livebar>{bar}</span></div>
<div id=selbar class=selbar></div>
<script type="application/json" id=seldata>{seldata}</script>
<script>ftSel.init(JSON.parse(document.getElementById("seldata").textContent))</script>
</header>
{rest}"""
    explain = _json(EXPLAIN)
    info_js = (
        f"window.ftExplain={explain};window.ftInfo=function(k){{var "
        "t=window.ftExplain[k];return t?'<span class=info tabindex=0 "
        'data-tip="\'+t.replace(/"/g,"&quot;")+\'">\\u24d8</span>\':""};'
    )
    page = (
        "<!doctype html><html><head><meta charset=utf-8>"
        '<meta name=viewport content="width=device-width,initial-scale=1">'
        "<title>Fine-tuning dashboard</title>"
        f"<style>{ui_colours()}{_asset('style.css')}</style>"
        f"<script>{info_js}</script>"
        f"<script>{_asset('player.js')}\n{_asset('sel.js')}</script></head>"
        f"<body>{body}<script>{_asset('mode.js')}\n{_asset('nav.js')}\n"
        f"{_asset('tabs.js')}\n"
        f"{_asset('expand.js')}\n{_asset('keep.js')}\n"
        f"{'' if ctx.once else _asset('live.js')}"
        "</script></body></html>"
    )
    return page, updates
