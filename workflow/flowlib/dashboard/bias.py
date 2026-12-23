"""Attention bias by relation, for the dashboard's bias row.

A run with series attention bias holds one tensor per relation, one
value a head ([1, heads]), a layer and head ([layers, heads]) or a layer
([layers]): `delays` (a place's count and lag rows), `up` (a place to
its parent) and `down` (a parent to its places). Each run shows the
relations it holds. The values come from the run's history
(`train/history.json` entries with `bias`), its logged steps' means and
ranges, its checkpoints' adapters
(`train/n<N>/finetuned-ckpt/*.safetensors`, read with the standard
library, or `*.pt`, read with torch when installed) and, for the live
run, its current state (`train/state/`). Each relation's values over
training are its mean over layers and heads and each head's value, or
each layer's mean over heads (`trace`); logged steps give only the
former. A value a layer is read as a matrix of one column (`as_matrix`)
and a value a head as one of one row. A run whose checkpoints'
settings carry no `series_bias` entry trained without the bias and is
named, not read (`has_series_bias`).
"""

from __future__ import annotations

import json
import re
import struct
from array import array
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nowcasteval import labels

from . import stamped
from .logs import CACHE, _size, checkpoints
from .runs import Run

PAIRS = (
    ("delays", "delays (a place's count and lag rows)"),
    ("up", "up (child to parent)"),
    ("down", "down (parent to child)"),
)
"""The relations and their labels, in the trainer's order. A run shows
the relations it logged or saved, these first."""

COLOURS = labels.RELATION_COLOURS
"""Each relation's colour, from the shared map."""

OTHER = labels.NEUTRAL
"""The colour of a relation a run holds with no colour in the map."""

NAME = re.compile(r"series_bias(?:\.\w+)*?\.([a-z]+(?:_[a-z]+)?)_?$")
"""A relation's tensor of the bias module, by the end of its name."""


def relation(name: str) -> str | None:
    """Return the relation a tensor or logged key names, if any."""
    found = NAME.search(name) or re.fullmatch(r"([a-z]+(?:_[a-z]+)?)_?", name)
    return found.group(1) if found else None


_SEEN: dict[str, tuple[Any, dict[str, list[list[float]]]]] = {}
"""Each adapter file's bias by relation, by its path (`stamped`)."""


def _safetensors(path: Path) -> dict[str, list[list[float]]]:
    """Return a safetensors file's bias tensors, as [layers, heads] lists.

    A 1-D tensor (one value a layer) is one column (`as_matrix`).
    """
    out = {}
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
        for name, info in head.items():
            shape = info.get("shape", []) if isinstance(info, dict) else []
            if (
                name == "__metadata__"
                or len(shape) not in (1, 2)
                or not NAME.search(name)
            ):
                continue
            a, b = info["data_offsets"]
            f.seek(8 + n + a)
            raw = f.read(b - a)
            kind = info["dtype"]
            if kind == "F32":
                values: Sequence[float] = array("f", raw)
            elif kind == "F64":
                values = array("d", raw)
            elif kind == "F16":
                values = struct.unpack(f"<{len(raw) // 2}e", raw)
            elif kind == "BF16":
                values = [
                    struct.unpack("<f", b"\0\0" + raw[i : i + 2])[0]
                    for i in range(0, len(raw), 2)
                ]
            else:
                continue
            rows, cols = (*shape, 1) if len(shape) == 1 else shape
            out[name] = [
                [float(x) for x in values[i * cols : (i + 1) * cols]]
                for i in range(rows)
            ]
    return out


def as_matrix(values: Any) -> list[list[float]] | None:
    """Return logged or saved bias values as a [layers, heads] matrix.

    A list of numbers is one value a layer, shared by its heads: a
    matrix of one column. None if `values` is neither.
    """
    if not isinstance(values, list) or not values:
        return None
    if all(isinstance(r, list) and r for r in values):
        return values
    if all(isinstance(x, (int, float)) for x in values):
        return [[float(x)] for x in values]
    return None


def _torch():
    """Return torch, or None if it is not installed."""
    try:
        import torch
    except ImportError:
        return None
    return torch


def _pt(path: Path) -> dict[str, list[list[float]]]:
    """Return a torch file's bias tensors, as [layers, heads] lists."""
    torch = _torch()
    if torch is None:
        return {}
    state = torch.load(path, map_location="cpu", weights_only=True)
    out = {}

    def walk(obj: Any, prefix: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif (
            hasattr(obj, "shape")
            and len(obj.shape) in (1, 2)
            and NAME.search(prefix)
        ):
            out[prefix] = as_matrix(obj.float().tolist())

    walk(state, "")
    return out


def read_bias(path: Path | str) -> dict[str, list[list[float]]]:
    """Return an adapter file's bias by relation (cached by time).

    A relation may have several tensors; the saved module's is preferred
    over an original copy.
    """
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return {}

    def read() -> dict[str, list[list[float]]]:
        try:
            tensors = (
                _pt(path)
                if path.suffix in (".pt", ".bin")
                else (_safetensors(path))
            )
        except Exception:
            tensors = {}
        got = {}
        by: dict[str, list[str]] = {}
        for n in tensors:
            if NAME.search(n):
                by.setdefault(NAME.search(n).group(1), []).append(n)
        for rel, names in by.items():
            names.sort(
                key=lambda n: ("modules_to_save" not in n, "original" in n, n)
            )
            got[rel] = tensors[names[0]]
        return got

    return stamped.get(_SEEN, str(path), (st.st_mtime_ns, st.st_size), read)


def summary(rows: Sequence[Sequence[float]]) -> dict[str, float]:
    """Return the mean, min and max of a [layers, heads] matrix."""
    flat = [x for r in rows for x in r]
    return {"mean": sum(flat) / len(flat), "min": min(flat), "max": max(flat)}


def layer_means(rows: Sequence[Sequence[float]]) -> list[float]:
    """Return each layer's mean over heads of a [layers, heads] matrix."""
    return [sum(r) / len(r) for r in rows]


def trace(rows: Sequence[Sequence[float]]) -> tuple[str, list[float]]:
    """Return the values a matrix draws over training, and by what.

    A matrix of one row is a value a head, the same in every layer:
    `heads`. Any other gives each layer's mean over heads: `layers`.
    """
    if len(rows) == 1:
        return "heads", list(rows[0])
    return "layers", layer_means(rows)


def has_series_bias(run: Run) -> bool | None:
    """Return whether a run trained with the series attention bias.

    The trainer writes a `series_bias` entry into each checkpoint's
    settings only with the bias. None if the run has no checkpoint yet,
    so its own files decide.
    """
    if run.folder is None:
        return None
    saved = [s for _, s, _ in checkpoints(run.folder)]
    if not saved:
        return None
    return any("series_bias" in s for s in saved)


def run_bias(
    run: Run,
    step: int | None,
    rows: Sequence[Mapping[str, Any]] = (),
    sims: Callable[[float], float] | None = None,
) -> dict[str, Any] | None:
    """Return a run's bias statistics over simulations and its latest matrices.

    Only the run's own files count, in this order: its history's
    evaluations, its logged steps' means and ranges (`rows`, from
    `logs.RunLog`, for steps the history lacks), its checkpoints'
    adapters (at their own simulations) and, for a training run, its
    current state at `step` (None for other runs). `sims` gives the
    simulations trained by a step (`page.Context.sims`); without it, x
    is the step. `pts` holds each relation's mean, min and max over
    layers and heads; `layers` each layer's mean over heads, or `heads`
    each head's value (`trace`), where the full matrix is known. Returns
    None if the run has no bias anywhere.
    """
    if run.folder is None:
        return None
    sims = sims or float
    pts: dict[str, dict[float, dict[str, float]]] = {}
    lines: dict[str, dict[str, dict[float, list[float]]]] = {
        "layers": {},
        "heads": {},
    }
    latest: dict[str, Any] | None = None
    seen: set[int] = set()
    hist = CACHE.get(run.folder / "train" / "history.json")
    for h in hist if isinstance(hist, list) else []:
        if not isinstance(h, dict) or "step" not in h:
            continue
        if not isinstance(h.get("bias"), dict):
            continue
        at = round(sims(h["step"]), 2)
        for key, v in h["bias"].items():
            rel = relation(key)
            if rel is None:
                continue
            values = as_matrix(v.get("values") if isinstance(v, dict) else v)
            given = isinstance(v, dict) and {"mean", "min", "max"} <= set(v)
            full = values is not None
            if not (full or given):
                continue
            seen.add(h["step"])
            pts.setdefault(rel, {})[at] = (
                {x: v[x] for x in ("mean", "min", "max")}
                if given
                else summary(values)
            )
            if not full:
                continue
            by, drawn = trace(values)
            lines[by].setdefault(rel, {})[at] = drawn
            if not latest or at > latest["n"]:
                latest = {"n": at}
            if latest["n"] == at:
                latest[rel] = values
    for r in rows:
        if r.get("step") in seen or not r.get("bias"):
            continue
        at = round(sims(r["step"]), 2)
        for key, v in r["bias"].items():
            rel = relation(key)
            if rel is not None:
                pts.setdefault(rel, {}).setdefault(at, dict(v))
    files = []
    for name, s, _ in checkpoints(run.folder):
        n = s.get("n_outbreaks") or _size(name)
        ckpt = run.folder / "train" / name / "finetuned-ckpt"
        for f in sorted(ckpt.glob("*.safetensors")) + sorted(ckpt.glob("*.pt")):
            files.append((float(n), f))
    state = run.folder / "train" / "state"
    if step is not None:
        current = (
            [state / "adapter.pt"]
            if (state / "adapter.pt").is_file()
            else sorted(state.glob("adapter*.safetensors"))
        )
        files += [(round(sims(step), 2), f) for f in current]
    for at, f in sorted(files, key=lambda x: x[0]):
        got = read_bias(f)
        if not got:
            continue
        for rel, values in got.items():
            pts.setdefault(rel, {}).setdefault(at, summary(values))
            by, drawn = trace(values)
            lines[by].setdefault(rel, {}).setdefault(at, drawn)
        if not latest or at >= latest.get("n", -1):
            latest = {"n": at, **got}
    if not any(pts.values()) and not latest:
        return None
    return {
        "pts": {k: sorted(v.items()) for k, v in pts.items()},
        **{
            by: {k: sorted(v.items()) for k, v in found.items()}
            for by, found in lines.items()
        },
        "latest": latest,
    }


def payload(
    run_list: Sequence[Run],
    live_step: int | Mapping[str, int | None] | None,
    rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    sims: Mapping[str, Callable[[float], float]] | None = None,
) -> dict[str, Any]:
    """Return the bias row's data for the runs that have bias.

    `live_step` is each training run's step, by run key, whose current
    state is shown (`run_bias`); one step is the `live` run's. `rows`
    and `sims` are each run's logged steps and step-to-simulations map,
    by run key. Runs trained without the bias are `nobias`
    (`has_series_bias`); runs with no bias logged or saved yet are
    `missing`.
    """
    steps = (
        live_step
        if isinstance(live_step, Mapping)
        else {r.key: live_step for r in run_list if r.live}
    )
    out, missing, nobias = [], [], []
    for r in run_list:
        if has_series_bias(r) is False:
            nobias.append({"key": r.key, "label": r.label})
            continue
        data = run_bias(
            r,
            steps.get(r.key),
            (rows or {}).get(r.key, ()),
            (sims or {}).get(r.key),
        )
        if not data:
            missing.append({"key": r.key, "label": r.label})
            continue
        last = data["latest"] or {}
        out.append(
            {
                "key": r.key,
                "label": r.label,
                "color": r.colour,
                "pts": {
                    k: [[s, v["mean"], v["min"], v["max"]] for s, v in pts]
                    for k, pts in data["pts"].items()
                },
                **{
                    by: {k: [[s, m] for s, m in v] for k, v in data[by].items()}
                    for by in ("layers", "heads")
                },
                "latest": {
                    "n": last.get("n"),
                    **{k: v for k, v in last.items() if k != "n"},
                },
            }
        )
    # The trainer's relations first, then any other a run holds.
    held = {k for r in out for k, v in r["pts"].items() if v}
    labels = dict(PAIRS)
    keys = [k for k, _ in PAIRS if k in held] + sorted(held - set(labels))
    return {
        "runs": out,
        "missing": missing,
        "nobias": nobias,
        "col": {k: COLOURS.get(k, OTHER) for k in keys},
        "pairs": [{"key": k, "label": labels.get(k, k)} for k in keys],
    }
