"""A training run's schedule and losses, for the status and loss plots.

The schedule comes from the run's saved settings and the learning rates
its history logs; the losses from its history (`train/history.json`),
log rows and checkpoint settings.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..evaluations import merged_history
from . import logs, partial
from .logs import CACHE, _checkpoint_dirs, _size, prefixes
from .runs import Run


def run_params(
    folder: Path | str,
    hist: Any,
    step: int | None,
    default: Sequence[int],
    sims: float | None = None,
) -> dict[str, Any]:
    """Return a run's schedule.

    `default` are the run's checkpoint sizes, the last its simulations;
    `sims` is the simulations trained by `step`, for the current rate,
    which falls linearly to zero over the run's simulations (the
    trainer's `lr_decay`).

    Returns
    -------
    dict
        `lr_outbreaks` (the simulations the rate falls to zero over), the
        optimiser `groups` (name -> base rate), each
        group's `current` rate, the rates its history `logged` (name ->
        [(step, rate)]) and the checkpoint `prefixes`.
    """
    folder = Path(folder)
    saved = [
        (n, CACHE.get(d / "settings.json")) for n, d in _checkpoint_dirs(folder)
    ]
    settings = [s for _, s in saved if isinstance(s, dict)]
    last = settings[-1] if settings else {}
    lr_outbreaks = max(default, default=0)
    groups: dict[str, float] = {}
    base_name = "LoRA" if last.get("lora") else "adapter"
    if last.get("learning_rate"):
        groups[base_name] = float(last["learning_rate"])
    for k, v in last.items():
        if isinstance(v, dict) and v.get("learning_rate"):
            groups.setdefault(
                k.replace("series_", ""), float(v["learning_rate"])
            )
    logged: dict[str, list[tuple[int, float]]] = {}
    for h in hist if isinstance(hist, list) else []:
        v = h.get("lr") if isinstance(h, dict) else None
        if v is None or "step" not in h:
            continue
        if isinstance(v, list):
            v = {f"group {i}": x for i, x in enumerate(v)}
        elif not isinstance(v, dict):
            v = {"lr": v}
        for g, x in v.items():
            logged.setdefault(g, []).append((h["step"], float(x)))
    # One group per name, ignoring case; the history's spelling wins.
    spelling = {g.lower(): g for g in logged}
    for g in groups:
        spelling.setdefault(g.lower(), g)
    merged: dict[str, float] = {}
    for g, v in groups.items():
        merged.setdefault(spelling[g.lower()], v)
    groups = merged
    logged = {spelling[g.lower()]: v for g, v in logged.items()}
    for g in logged:
        groups.setdefault(g, logged[g][0][1])
    current = {}
    for g, base in groups.items():
        if g in logged:
            current[g] = logged[g][-1][1]
        elif lr_outbreaks and sims is not None:
            current[g] = base * max(0.0, 1 - sims / lr_outbreaks)
        elif step is not None:
            current[g] = base
    return {
        "lr_outbreaks": lr_outbreaks,
        "groups": groups,
        "current": current,
        "logged": logged,
        "prefixes": prefixes(folder, default),
    }


def steps_per_simulation(
    checkpoints: Sequence[tuple[str, Mapping, Any]],
) -> float:
    """Return the trainer's steps per simulated outbreak.

    The last checkpoint's own ratio, else 1.
    """
    for _, s, _ in reversed(checkpoints):
        if s.get("steps") and s.get("n_outbreaks"):
            return s["steps"] / s["n_outbreaks"]
    return 1.0


def anchors(
    checkpoints: Sequence[tuple[str, Mapping, Any]],
    chunks: Mapping[int, tuple[int, int]],
) -> list[tuple[int, int]]:
    """Return a run's known (step, simulations trained) pairs, by step.

    Step 0 is no simulations; each checkpoint records its steps and
    simulations (`settings.json`); and a planned chunk (`logs.Log.chunks`)
    that starts where a known pair ends adds its steps there. Only the
    run's own files count.
    """
    known = {0: 0}
    for _, s, _ in checkpoints:
        if s.get("steps") is not None and s.get("n_outbreaks"):
            known[int(s["n_outbreaks"])] = int(s["steps"])
    for before in sorted(chunks):
        last, steps = chunks[before]
        if before in known and last not in known:
            known[last] = known[before] + steps
    return sorted((st, n) for n, st in known.items())


RATE_WINDOW = 3600.0
"""Seconds of timestamped steps the speed is taken over."""


RESTART_GAP = 1800.0
"""Seconds between two logged points taken as a stop, not training."""


def recent_rate(
    points: Sequence[tuple[float, float]],
    window: float = RATE_WINDOW,
    since: float | None = None,
) -> tuple[float | None, float | None]:
    """Return the steps a second and the seconds they span, or Nones.

    `points` are (time, step), from every logged step and the trainer's
    status file. Only points from `since` on count (the trainer's last
    resume, `resumed_at`), so a restart's idle time is left out. The
    rate is over the last `window` seconds; with fewer than two points
    there (evaluations logged only every few hundred steps), over the
    last two points, however far apart.
    """
    pts = sorted(p for p in set(points) if since is None or p[0] >= since)
    if len(pts) < 2:
        return None, None
    last_t, last_s = pts[-1]
    inside = [p for p in pts if p[0] >= last_t - window]
    first_t, first_s = inside[0] if len(inside) >= 2 else pts[-2]
    span = last_t - first_t
    if span <= 0 or last_s <= first_s:
        return None, None
    return (last_s - first_s) / span, span


def mean_rate(
    points: Sequence[tuple[float, float]], gap: float = RESTART_GAP
) -> float | None:
    """Return the steps a second over the whole run, or None.

    Over each pair of consecutive points (time, step) at most `gap`
    seconds apart, so the time a run was stopped is left out.
    """
    pts = sorted(set(points))
    steps = seconds = 0.0
    for (t0, s0), (t1, s1) in pairwise(pts):
        if 0 < t1 - t0 <= gap and s1 > s0:
            steps += s1 - s0
            seconds += t1 - t0
    return steps / seconds if seconds else None


RESUMED = re.compile(
    rb"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[train\] resumed at step"
)
"""The trainer's log line on resuming a run from its saved state."""


def resumed_at(folder: Path | str, tail: int = 2_000_000) -> float | None:
    """Return when the trainer last resumed, from its newest log, or None.

    Read from the last `tail` bytes of the newest `train/n<N>.log`.
    """
    logs = [
        p
        for p in Path(folder).glob("train/n*.log")
        if re.fullmatch(r"n\d+\.log", p.name)
    ]
    if not logs:
        return None
    newest = max(logs, key=lambda p: p.stat().st_mtime)
    with newest.open("rb") as f:
        f.seek(max(0, f.seek(0, 2) - tail))
        found = [
            m.group(1) for m in map(RESUMED.match, f.read().splitlines()) if m
        ]
    if not found:
        return None
    return datetime.strptime(
        found[-1].decode(), "%Y-%m-%d %H:%M:%S"
    ).timestamp()


def status_point(folder: Path | str) -> tuple[float, float] | None:
    """Return the trainer's status time and step while it trains, or None.

    `train/stream-status.json` holds the step every few steps with the
    local time it was written.
    """
    s = CACHE.get(Path(folder) / "train" / "stream-status.json")
    if not isinstance(s, dict) or s.get("stage") != "training":
        return None
    try:
        t = datetime.strptime(str(s["time"]), "%Y-%m-%d %H:%M:%S").timestamp()
        return t, float(s["step"])
    except (KeyError, TypeError, ValueError):
        return None


def status_position(folder: Path | str) -> dict[str, Any] | None:
    """Return the trainer's position from its status, or None.

    The step, the simulations trained (`outbreaks`), the segment, its
    target and the stage, from `train/stream-status.json` whatever the
    stage: the one source of where the run is, also while it cuts after
    a restart, when its log has no step yet.
    """
    s = CACHE.get(Path(folder) / "train" / "stream-status.json")
    if not isinstance(s, dict):
        return None
    try:
        step, outbreaks = int(s["step"]), int(s["outbreaks"])
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "step": step,
        "outbreaks": outbreaks,
        "segment": s.get("segment"),
        "target": s.get("target"),
        "stage": s.get("stage"),
    }


def views_summary(folder: Path | str) -> dict[str, int] | None:
    """Return the run's block views, or None if it has none.

    From `train/views.csv`, which the trainer writes for each system over
    the block limit (`finetune.stream.record_views`): how many systems
    were cut, how many of them are validation, the blocks they became and
    the largest series counts before and after.
    """
    path = Path(folder) / "train" / "views.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    systems = {(r["part"], r["outbreak"], r["source"], r["cut"]) for r in rows}
    held = sum(1 for s in systems if s[0] == "held-out")
    before = max(int(r["series_before"]) for r in rows)
    after = max(int(r["series_after"]) for r in rows)
    return {
        "systems_over_limit": len(systems),
        "validation": held,
        "blocks": len(rows),
        "largest_series_before": before,
        "largest_series_after": after,
    }


CONSUMED = "consumed.txt"
"""The trainer's record of each step's blocks, one line a step:
`<step><TAB><outbreak>:<levels>,...` (`finetune.stream`)."""


def consumed_blocks(
    path: Path, first: int, last: int, read: int = 1 << 16
) -> tuple[int, int] | None:
    """Return the blocks of steps `first` to `last` and the last such step.

    From the end of `consumed.txt`, read back only as far as step
    `first`; None without the file or any such step.
    """
    try:
        f = path.open("rb")
    except OSError:
        return None
    with f:
        end = f.seek(0, 2)
        at, lines = end, []
        while at > 0:
            at = max(0, at - read)
            f.seek(at)
            # The first line read may be cut: kept only from the start.
            lines = f.read(end - at).splitlines()[1 if at else 0 :]
            head = lines[0].split(b"\t", 1)[0] if lines else b""
            if head.isdigit() and int(head) < first:
                break
    blocks, seen = 0, None
    for line in lines:
        step_text, _, entries = line.partition(b"\t")
        try:
            step = int(step_text)
        except ValueError:
            continue
        if first <= step <= last:
            blocks += entries.count(b",") + 1 if entries else 0
            seen = step
    return None if seen is None else (blocks, seen)


def _chunk_start(run: logs.RunLog, folder: Path, first: int) -> int | None:
    """Return the last step before chunk `first`, where the records say.

    The log's start of the chunk (`logs.RunLog.starts`), else the
    finished chunks' steps where they cover every simulation before it,
    else the saved checkpoint of those simulations' steps.
    """
    start = run.starts().get(first)
    if start is not None:
        return start
    done = sorted(
        (r for r in run.chunk_times() if r["last"] < first),
        key=lambda r: r["first"],
    )
    expect = 1
    for r in done:
        if r["first"] != expect:
            break
        expect = r["last"] + 1
    else:
        if expect == first:
            return sum(int(r["steps"]) for r in done)
    s = CACHE.get(folder / "train" / f"n{first - 1}" / "settings.json")
    if isinstance(s, dict) and s.get("steps") is not None:
        return int(s["steps"])
    return None


def chunk_progress(folder: Path | str | None) -> dict[str, Any] | None:
    """Return how far the trainer is into the chunk it trains, or None.

    The chunk is the one open in the trainer's stored timings
    (`logs.stored_open_chunk`), else the one the log plans after the
    status' simulations trained. Its progress is, by what the records
    hold: the blocks consumed.txt lists for its steps of the blocks the
    log plans (`kind` "blocks"); else its steps of those planned
    ("steps"); else, with no plan, its steps against the last finished
    chunk's, an `estimate`. `trained` is the simulations before the
    chunk and its share of the chunk's.
    """
    if folder is None:
        return None
    folder = Path(folder)
    status = CACHE.get(folder / "train" / "stream-status.json")
    if not isinstance(status, dict):
        return None
    run = logs.RunLog(folder)
    plans = run.chunks()
    open_ = logs.stored_open_chunk(folder)
    finished = run.chunk_times()
    if open_ and not any(r["first"] == open_["first"] for r in finished):
        first, last = open_["first"], open_["last"]
    else:
        try:
            before = int(status["outbreaks"])
        except (KeyError, TypeError, ValueError):
            return None
        if before not in plans:
            return None
        first, last = before + 1, plans[before][0]
    size = last - first + 1
    plan = plans.get(first - 1)
    plan = plan if plan and plan[0] == last else None
    start = _chunk_start(run, folder, first)
    out: dict[str, Any] = {"first": first, "last": last, "estimate": False}
    if start is None:
        return None
    step = status.get("step")
    got = consumed_blocks(
        folder / "train" / CONSUMED,
        start + 1,
        start + (plan[1] if plan else 1 << 40),
    )
    if got is not None:
        step = max(int(step or 0), got[1])
    into = max(0, int(step or start) - start)
    blocks = run.blocks().get(first - 1) if plan else None
    if plan and blocks and got is not None:
        out |= {"kind": "blocks", "done": got[0], "total": blocks}
    elif plan and plan[1]:
        out |= {"kind": "steps", "done": min(into, plan[1]), "total": plan[1]}
    else:
        last_done = max(
            (r for r in finished if r["last"] < first and r.get("steps")),
            key=lambda r: r["first"],
            default=None,
        )
        if last_done is None:
            return None
        out |= {
            "kind": "estimate",
            "done": into,
            "total": int(last_done["steps"]),
            "estimate": True,
        }
    out["fraction"] = min(out["done"] / out["total"], 1.0)
    out["trained"] = first - 1 + size * out["fraction"]
    return out


def chunk_line(
    trained: float | None, target: int, got: Mapping[str, Any] | None
) -> str:
    """Return the simulations trained and the progress within the chunk.

    `trained` is the trainer's status (whole chunks); `got` is
    `chunk_progress`'s, None for the simulations trained alone.
    """
    head = "Simulations trained " + (
        "n/a" if trained is None else f"{trained:.0f}/{target}"
    )
    if not got:
        return head
    what = f"outbreaks {got['first']}-{got['last']}: "
    share = got["fraction"]
    if got["kind"] == "estimate":
        what += (
            f"{got['done']:,} steps, ≈ {share:.0%} (an estimate, against "
            f"the last chunk's {got['total']:,} steps)"
        )
    else:
        what += (
            f"{got['done']:,} of {got['total']:,} {got['kind']} ({share:.0%})"
        )
    return f"{head} · {what}"


def sims_at(
    pairs: Sequence[tuple[int, int]], step: float, spo: float = 1.0
) -> float:
    """Return the simulations trained by `step`, from `anchors`.

    Linear between known pairs, as the trainer's own schedule is within
    a chunk (`sims_done`); past the last, at the run's mean rate so far,
    or `spo` steps a simulation if no pair is known past step 0.
    """
    pairs = list(pairs) or [(0, 0)]
    for (s0, n0), (s1, n1) in pairwise(pairs):
        if step <= s1:
            return n0 + (n1 - n0) * (step - s0) / ((s1 - s0) or 1)
    s1, n1 = pairs[-1]
    return n1 * step / s1 if s1 else step / spo


def history(run: Run) -> list:
    """Return a run's logged history (`train/history.json`), if any.

    An offloaded run's validation losses are merged in by step from
    `train/evals/step-<k>.json` (`flowlib.evaluations.merged_history`).
    """
    if run.folder is None:
        return []
    got = CACHE.get(run.folder / "train" / "history.json")
    return merged_history(
        got if isinstance(got, list) else [], run.folder / "train"
    )


PARTS = ("nowcast", "forecast")
"""The parts of validation loss: the steps to each block's cut-off and
those after it."""


def _parts(entry: Mapping[str, Any], name: str) -> dict[str, float]:
    """Return the nowcast and forecast parts of loss `name`, if both."""
    got = {p: entry.get(f"{name}_{p}") for p in PARTS}
    return got if all(v is not None for v in got.values()) else {}


MAX_TRAIN_POINTS = 5000
"""The most training losses a run's curve carries: a denser log is
thinned evenly (`thin`), its first and last step kept."""


def thin[T](points: Sequence[T], most: int = MAX_TRAIN_POINTS) -> list[T]:
    """Return at most `most` of `points`, evenly spaced, ends kept."""
    if len(points) <= most:
        return list(points)
    last = len(points) - 1
    picks = sorted({round(i * last / (most - 1)) for i in range(most)})
    return [points[i] for i in picks]


def _whole_loss(
    run: Run, name: str, settings: Mapping[str, Any], shards: int | None
) -> dict[str, Any]:
    """Return a checkpoint's losses once every shard is done, not joined.

    Its shards scored every block, so their loss is the joined one's; so
    is step 0's over the same blocks. Empty once joined, or before that.
    """
    if settings.get("held_out_loss") or run.folder is None:
        return {}
    got = partial.validation_loss(Path(run.folder) / "train", name, shards or 0)
    if got is None or len(got["progress"].done) < got["progress"].total:
        return {}
    out = {"held_out_loss": got["loss"]}
    out |= {f"held_out_loss_{p}": got[p] for p in PARTS}
    if start := got["start"]:
        out["held_out_loss_start"] = start["loss"]
        out["held_out_loss_start_parts"] = {p: start[p] for p in PARTS}
    return out


def loss_run(
    run: Run,
    rows: Sequence[Mapping[str, Any]],
    checkpoints: Sequence[tuple[str, Mapping, Any]],
    sims: Callable[[float], float],
    base: Mapping[str, Any] | None,
    colour: str,
    shards: int | None = None,
) -> dict[str, Any]:
    """Return one run's loss plot data, against simulations trained.

    Training losses from the history, else the log rows. Validation is
    the full validation set at step 0 (the history's, or a checkpoint's
    start loss) and at each checkpoint: its loss, nowcast and forecast
    parts and losses by layout and level. No subset or step snapshot is
    read. `sims` gives the simulations trained by a step (`sims_at`);
    checkpoints are at their own simulations. `base` is the step-0
    references (`full0`, `src0`) of the run that stands for base
    Chronos-3, or None for the run's own.

    A checkpoint with no joined validation loss yet has its finished
    shards' (`partial.validation_loss`, of `shards`) in `ck_partial`: its loss
    and parts over the blocks they scored, step 0's over the same
    blocks (`start`, or None) and the share done (`label`). With every
    shard done it is the whole loss, on the line as a joined one is.
    """
    whole = {nm: _whole_loss(run, nm, s, shards) for nm, s, _ in checkpoints}
    checkpoints = [(nm, {**s, **whole[nm]}, x) for nm, s, x in checkpoints]
    hist = history(run)
    h0 = next(
        (
            h
            for h in hist
            if isinstance(h, dict)
            and h.get("step") == 0
            and "held_out_loss" in h
        ),
        {},
    )
    full0 = h0.get("held_out_loss") or next(
        (
            s.get("held_out_loss_start")
            for _, s, _ in checkpoints
            if s.get("held_out_loss_start")
        ),
        None,
    )
    src0 = h0.get("by_source") or {}
    parts0 = _parts(h0, "held_out_loss") or next(
        (
            s["held_out_loss_start_parts"]
            for _, s, _ in checkpoints
            if s.get("held_out_loss_start_parts")
        ),
        {},
    )
    train = [
        (h["step"], h["loss"])
        for h in hist
        if isinstance(h, dict) and "loss" in h and "step" in h
    ] or [(r["step"], r["loss"]) for r in rows]

    def x(step: float) -> float:
        return round(sims(step), 2)

    def at(name: str, s: Mapping[str, Any]) -> int:
        return int(s.get("n_outbreaks") or _size(name))

    lvl0 = h0.get("by_level") or next(
        (
            s.get("held_out_loss_by_level_start")
            for _, s, _ in checkpoints
            if isinstance(s.get("held_out_loss_by_level_start"), dict)
        ),
        {},
    )

    def by_key(field: str) -> dict[str, list[list[float]]]:
        out: dict[str, list[list[float]]] = {}
        for nm, s, _ in checkpoints:
            for k, v in (s.get(field) or {}).items():
                out.setdefault(k, []).append([at(nm, s), round(float(v), 5)])
        return out

    def partial_point(nm: str, s: Mapping[str, Any]) -> dict | None:
        if s.get("held_out_loss") or run.folder is None:
            return None
        got = partial.validation_loss(
            Path(run.folder) / "train", nm, shards or 0
        )
        if got is None:
            return None
        return {
            "name": nm,
            "x": at(nm, s),
            **{k: got[k] for k in ("loss", *PARTS, "start")},
            "label": f"{got['progress'].label()}, {got['blocks']} blocks",
            "short": f"{len(got['progress'].done)}/{got['progress'].total}",
        }

    base = base or {
        "full0": full0,
        "src0": src0,
        "parts0": parts0,
        "lvl0": lvl0,
    }
    return {
        "key": run.key,
        "label": run.label,
        "color": colour,
        "live": run.live,
        "train": [[x(st), round(y, 4)] for st, y in thin(train)],
        "tr0": sum(v for _, v in train[:20]) / len(train[:20])
        if train
        else None,
        "ck": [
            [at(nm, s), s["held_out_loss"]]
            for nm, s, _ in checkpoints
            if s.get("held_out_loss")
        ],
        # Those of checkpoints whose shards are done but not joined.
        "ck_whole": {nm: got for nm, got in whole.items() if got},
        "ck_partial": [
            p for nm, s, _ in checkpoints if (p := partial_point(nm, s))
        ],
        "ck_parts": {
            p: [
                [at(nm, s), parts[p]]
                for nm, s, _ in checkpoints
                if (parts := _parts(s, "held_out_loss"))
            ]
            for p in PARTS
        },
        "full0": full0,
        "parts0": parts0,
        "bparts0": base.get("parts0") or {},
        "bfull": base["full0"],
        "src0": src0,
        "bsrc": base["src0"],
        # Checkpoints' full-set loss by layout and by level, and the level
        # losses at step 0; the trainer logs no level losses in between.
        "ck_src": by_key("held_out_loss_by_source"),
        "ck_lvl": by_key("held_out_loss_by_level"),
        "lvl0": lvl0,
        "blvl0": base.get("lvl0") or {},
    }
