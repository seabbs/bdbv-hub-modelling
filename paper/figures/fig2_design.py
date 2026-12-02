# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Draw Figure 2, the study design.

Writes `fig2-design.svg` next to this script, and `fig2-design.pdf`
and, with `--png`, a 200 dpi `fig2-design.png` with `rsvg-convert`
(librsvg). Run from the repo root:

    uv run python paper/figures/fig2_design.py [--png]

The panels are:

- A, what we fine-tune Chronos-2 on: a tree from pretrained Chronos-2
  to zero-shot use and to LoRA fine-tunes on simulated or real data.
  The fine-tune on simulated data leads to its settings, all attention
  biases (the fine-tuned model) and, framed as ablations, no attention
  biases, the same-place bias only, the parent and child biases only
  and no delay information. Each fine-tuned model carries a small input
  block glyph;
- B, our baselines: the random walk nowcast and the three renewal
  models, framed together;
- C, how the models are used: each model of panels A and B is drawn
  once, so its links in its colour run down the gutter between them,
  through what it is given (complete counts, the baseline nowcast's
  median as complete counts or the reporting triangle), to the studies
  it is run in (held-out simulations, the German nowcast hub and the
  Ebola forecasting hub). Bars split the held-out simulations into
  validation and test sets, with their sizes, the German data into
  development and test periods, and the Ebola rounds into the
  retrospective rounds and the prospective rounds from the fine-tuned
  model's first submission, neither held out. Stars mark the models
  submitted to the Ebola hub, and a dotted mark over the prospective
  rounds the fine-tuned model as submitted, named as in the results
  figures.

It reuses the drawing helpers and palette of Figure 1
(`fig1_pipeline.py`). Units are points at the final size, 6.5 inches
wide, so font sizes are the printed sizes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import shutil
import subprocess
import tomllib
from pathlib import Path

import yaml
from fig1_pipeline import (
    ACCENT,
    ACCENT_SOFT,
    BODY,
    CELL,
    COV,
    COV_SOFT,
    FG,
    HEAD,
    LINE,
    MUTED,
    PANEL,
    PARENT_SLOT,
    SLOTS,
    SMALL,
    WIDTH,
    Svg,
    lag_rows,
)
from nowcasteval.labels import MODEL_LABELS, MODEL_STYLES, RUN_SHADES
from nowcastgermany.finetune_blocks import cut_dates, realdata_window

OUT = Path(__file__).resolve().parent / "fig2-design"
ROOT = Path(__file__).resolve().parents[2]
GERMANY = ROOT / "packages" / "nowcastgermany" / "config" / "germany.toml"

# The simulated data's sizes: the fine-tune trains on
# `finetune.outbreaks` simulations of workflow/config.yaml (6,400, eight
# rounds of 800); the trainer monitors its loss, and chooses the reported
# checkpoint, on the first `finetune.holdout` simulations of the
# validation set, which `score.validation.outbreaks` also scores; the
# test set is the paper config's `heldout.synthetic_seeds`, 40 seeds of
# `synthetic.simulations_per_seed` 20 (800), scored only for the final
# model.
TRAIN_SIMS = 6400
VALIDATION_SIMS = int(
    yaml.safe_load((ROOT / "workflow" / "config.yaml").read_text())["finetune"][
        "holdout"
    ]
)
TEST_SIMS = 800

# The Ebola study's split: the hub's rounds from its first, in October
# 2026, are retrospective until the fine-tuned model's first submission,
# `ebola.prospective_from` of paper/workflow/config.yaml, from which they
# are prospective.
EBOLA_FIRST = "Oct 2026"
EBOLA_FROM = yaml.safe_load(
    (ROOT / "paper" / "workflow" / "config.yaml").read_text()
)["ebola"]["prospective_from"]


def day(iso: str) -> str:
    """Return an ISO date as `22 Nov 2021`."""
    d = dt.date.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def german_periods() -> tuple[str, str, str]:
    """Return the German nowcast dates' first day, split day and last day.

    Read from `[nowcast]` of the German config: the development period
    runs from `first_date` to the day before `split_date`, the held-out
    test period from `split_date` to `last_date`.
    """
    raw = tomllib.loads(GERMANY.read_text())["nowcast"]
    return raw["first_date"], raw["split_date"], raw["last_date"]


def realdata_train_end() -> str:
    """Return the last German nowcast date the real-data model trains on.

    Its window's nowcast dates run to the last whose truth is in by its
    `as_of` (`realdata_window`, `cut_dates`); the last `validation_dates`
    validate. Every earlier date trains, the overlap masked
    (`realtasks.split_cuts`).
    """
    window = realdata_window()
    n = window.validation_dates
    last = dt.date.fromisoformat(
        cut_dates("2021-01-01", window.truth_until)[-1]
    )
    first_validation = last - dt.timedelta(days=n - 1)
    return (first_validation - dt.timedelta(days=1)).isoformat()


ALL_BIASES = ("same", "parent")


def star(g: Svg, cx: float, cy: float, r: float = 3.8) -> None:
    """Draw a five-pointed star, the mark of an Ebola hub submission."""
    pts = []
    for k in range(10):
        rad = r if k % 2 == 0 else r * 0.45
        a = math.pi * (k / 5 - 0.5)
        pts.append(f"{cx + rad * math.cos(a):.2f},{cy + rad * math.sin(a):.2f}")
    g.add(
        f'<polygon points="{" ".join(pts)}" fill="{COV}" '
        'stroke="white" stroke-width="0.5"/>'
    )


# Cell styles of the small blocks, as Figure 1's: a complete count, a
# day to forecast, a count reported so far, no release at that lag, not
# yet reported, and a nowcast day, the median of the baseline nowcast
# that starts the random walk nowcast.
_RW_SOFT = "#fbdccd"
CELL_STYLES = {
    "final": (CELL, "white", None),
    "future": (ACCENT_SOFT, ACCENT, None),
    "lag": (COV_SOFT, COV, None),
    "none": (PANEL, "white", None),
    "unseen": ("white", LINE, "0.8 0.5"),
    "nowcast": (_RW_SOFT, MODEL_STYLES["randomwalknowcast"][0], "0.8 0.5"),
}


def cells(
    g: Svg,
    x: float,
    y: float,
    rows: list[list[str]],
    cw: float = 4.2,
    rh: float = 3.0,
) -> float:
    """Draw rows of small cells, a gap after the first; return the bottom."""
    yy = y
    for k, row in enumerate(rows):
        if k == 1:
            yy += 1
        for c, kind in enumerate(row):
            fill, edge, dash = CELL_STYLES[kind]
            g.rect(
                x + c * cw,
                yy,
                cw,
                rh,
                fill=fill,
                stroke=edge,
                sw=0.35,
                rx=0.5,
                dash=dash,
            )
        yy += rh + 0.5
    return yy - 0.5


def mini(
    g: Svg,
    x: float,
    y: float,
    lags: bool,
    biases: tuple[str, ...],
    cw: float = 4.2,
    rh: float = 3.0,
) -> None:
    """Draw a small input block: a target row and, optionally, lag rows.

    Cells are shaded as in Figure 1. The bars to the left mark the
    attention biases in Figure 1's colours, the same-place bias (`same`)
    and the parent and child biases (`parent`). The block starts at `x`
    plus room for the bars.
    """
    cols = 7
    rows = [["final" if c < 4 else "future" for c in range(cols)]]
    if lags:
        rows += [
            ["lag" if c < 5 - d else "none" for c in range(cols)]
            for d in range(3)
        ]
    bottom = cells(g, x + 7, y, rows, cw, rh)
    # Bars at least 7 points tall, centred on the block.
    h = bottom - y
    bh = max(h, 7.0)
    bars = (("same", SLOTS[0]), ("parent", PARENT_SLOT))
    for k, (kind, colour) in enumerate(bars):
        if kind in biases:
            g.rect(x + 3 * k, y + (h - bh) / 2, 2.0, bh, fill=colour, rx=1.0)


def block_height(lags: bool, rh: float = 3.0) -> float:
    """Return the height of a `mini` block."""
    return rh + (3 * (rh + 0.5) + 1 if lags else 0)


def link(
    g: Svg,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = LINE,
    sw: float = 0.8,
) -> None:
    """Draw a smooth horizontal S-curve from one node to another."""
    mx = (x1 + x2) / 2
    g.path(
        f"M{x1:.2f},{y1:.2f} C{mx:.2f},{y1:.2f} {mx:.2f},{y2:.2f} "
        f"{x2:.2f},{y2:.2f}",
        stroke=stroke,
        sw=sw,
    )


def elbow(
    g: Svg,
    x1: float,
    y1: float,
    vx: float,
    x2: float,
    y2: float,
    r: float = 6.0,
) -> None:
    """Draw a link from (x1, y1) down or up at `vx`, then right to x2.

    Corners are rounded with radius `r`; a link that starts at `vx`
    starts vertical.
    """
    s = 1 if y2 > y1 else -1
    d = f"M{x1:.2f},{y1:.2f} "
    if vx > x1:
        d += f"Q{vx:.2f},{y1:.2f} {vx:.2f},{y1 + s * r:.2f} "
    d += f"V{y2 - s * r:.2f} Q{vx:.2f},{y2:.2f} {vx + r:.2f},{y2:.2f} H{x2:.2f}"
    g.path(d, stroke=MUTED, sw=0.8)


def node(
    g: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    name: str,
    sub: list[str] | None = None,
    glyph: tuple[bool, tuple[str, ...]] | None = None,
    main: bool = False,
) -> None:
    """Draw a node: a box with an optional glyph, a name and a note."""
    g.rect(
        x,
        y,
        w,
        h,
        fill="white",
        stroke=ACCENT if main else LINE,
        sw=1.1 if main else 0.6,
        rx=3,
    )
    tx = x + 6
    if glyph is not None:
        lags, biases = glyph
        bh = block_height(lags)
        mini(g, x + 5, y + (h - bh) / 2, lags, biases)
        tx = x + 47
    sub = sub or []
    n = 1 + len(sub)
    ty = y + h / 2 - 4.4 * (n - 1) + 2.6
    g.text(
        tx,
        ty,
        name,
        size=BODY,
        weight="bold",
        fill=ACCENT if main else FG,
    )
    if sub:
        g.text(tx, ty + 8.8, sub, size=SMALL, fill=MUTED, lead=1.25)


# The models, each drawn once, in panel A or B: a name, a note, a glyph
# or None, a height, its colour and whether it was submitted to the
# Ebola hub. Colours are the paper's (nowcasteval.labels): the
# ablations of attention biases take the fine-tuned model's blue ramp,
# as the SI's earlier runs do, and the renewal models epinowcast's brown,
# as the port of its model.
_BLUE = MODEL_STYLES["foundation"][0]
_BROWN = MODEL_STYLES["epinowcast"][0]
ZS, FT, NB, SP, PC, ND, RD, RW, RN = range(9)
COLOURS = {
    ZS: MODEL_STYLES["foundation_zeroshot"][0],
    FT: _BLUE,
    NB: RUN_SHADES[0],
    SP: RUN_SHADES[3],
    PC: RUN_SHADES[1],
    ND: MODEL_STYLES["foundation_complete"][0],
    RD: RUN_SHADES[2],
    RW: MODEL_STYLES["randomwalknowcast"][0],
    RN: _BROWN,
}
SUBMITTED = (FT, RW, RN)
# What the fine-tuned model submitted to the Ebola hub, in its colour
# and dotted as in the results figures: the model, the part of the
# Ebola split it was submitted in and its name.
FT_SUBMITTED = (FT, "prospective", MODEL_LABELS["foundation_submitted"])
DOTTED = "1.2 1"

# Panel A: the fine-tuned model's settings, the first its main model:
# id, name and glyph. The ablations are the rest.
SETTINGS = (
    (FT, "All attention biases", (True, ALL_BIASES)),
    (NB, "No attention biases", (True, ())),
    (SP, "Same place only", (True, ("same",))),
    (PC, "Parent and child only", (True, ("parent",))),
    (ND, "No delay information", (False, ALL_BIASES)),
)

# Panel B: the three renewal models (Supporting Information, Renewal
# model): renewal, renewalbvd and renewalsp.
RENEWALS = ("Pooled zones", "With BVDOutbreakSize", "Each zone alone")

# Panel C: what each model is given, a name, a note and a small block of
# seven days with the latest data on day 6, as in Figure 1B: the latest
# counts taken as complete; the complete days then the median of the
# baseline nowcast, from the last complete day (day 3) to the latest
# data, given as complete counts; and the target with its lag series,
# reported so far up to the ragged edge.
_COLS, _LATEST, _LAST = 7, 6, 3
CC, NC, RT = range(3)
INPUTS = (
    (
        "Complete counts",
        ["latest counts", "as complete"],
        [["final" if c <= _LATEST else "future" for c in range(1, _COLS + 1)]],
    ),
    (
        "Baseline nowcast",
        ["median as", "complete counts"],
        [
            [
                "final"
                if c <= _LAST
                else "nowcast"
                if c <= _LATEST
                else "future"
                for c in range(1, _COLS + 1)
            ]
        ],
    ),
    (
        "Reporting triangle",
        ["counts and", "lag series"],
        lag_rows(_COLS, _LATEST, _LAST, 3),
    ),
)

# Panel C: the studies, a name and how the maximum delay is set: on the
# held-out simulations by the lag count rule (Supporting Information,
# *Lag count*), in the case studies by hand.
S, G, E = range(3)
STUDIES = (
    (
        "Held-out simulations",
        ["max delay 98% settling delay", "or all releases"],
    ),
    ("German nowcast hub", ["max delay 40 d"]),
    ("Ebola forecasting hub", ["max delay 42 d"]),
)

# Panel C: how the studies are split, each part a name and a label under
# it, the first used in development and the last held out, but for the
# Ebola rounds (`SEEN`): the simulated validation and test sets with their
# sizes, the German development and test periods, and the Ebola rounds
# before and from the fine-tuned model's first submission.
_FIRST, _SPLIT, _LAST = german_periods()
SPLITS = {
    S: (
        ("validation", f"{VALIDATION_SIMS} simulations"),
        ("test", f"{TEST_SIMS} simulations"),
    ),
    G: (("development", day(_FIRST)), ("test", day(_SPLIT))),
    E: (("retrospective", EBOLA_FIRST), ("prospective", day(EBOLA_FROM))),
}
SEEN = (E,)
"""Studies none of whose parts is held out, every part drawn solid."""
SPLIT_END = {G: day(_LAST), E: "ongoing"}

# Panel C: what each model is given and the studies it is run in, each
# (study, note), the note naming the data scored where it differs: a part
# of the study's split, marked over it, or a note.
ALL = ((S, ""), (G, ""), (E, ""))
ABLATED = ((S, "validation"), (G, "development"))
USES = {
    ZS: ((CC, ALL), (NC, ALL), (RT, ALL)),
    FT: ((NC, ALL), (RT, ALL)),
    NB: ((RT, ABLATED),),
    SP: ((RT, ABLATED),),
    PC: ((RT, ABLATED),),
    ND: ((CC, ((G, "development"),)),),
    RD: ((RT, ((G, "test"), (E, "after 8 Nov 2026"))),),
    RW: ((RT, ALL),),
    RN: ((RT, ((E, ""),)),),
}


def width_of(model: int) -> float:
    """Return a model's link width: thin for the ablations."""
    return 0.9 if model in (NB, SP, PC, ND) else 1.4


def vlink(
    g: Svg, x1: float, y1: float, x2: float, y2: float, colour: str, w: float
) -> None:
    """Draw a smooth vertical S-curve from one point down to another."""
    my = (y1 + y2) / 2
    g.path(
        f"M{x1:.2f},{y1:.2f} C{x1:.2f},{my:.2f} {x2:.2f},{my:.2f} "
        f"{x2:.2f},{y2:.2f}",
        stroke=colour,
        sw=w,
    )


def stack(
    links: list[tuple[object, float, object]], start: float, length: float
) -> dict[object, float]:
    """Centre a stack of links on an edge, in order of their sort key.

    Each link is (sort key, width, id); returns each id's centre.
    """
    gap = 1.2
    total = sum(w for _, w, _ in links) + gap * (len(links) - 1)
    pos = start + (length - total) / 2
    out = {}
    for _, w, key in sorted(links, key=lambda t: t[0]):
        out[key] = pos + w / 2
        pos += w + gap
    return out


# Columns of the top row: panel A's root, its fine-tuned node and its
# models; the gutter the models' links run down; panel B.
ROOT_W = 52.0
SPLIT_X = 80.0
MID_X, MID_W = 102.0, 72.0
LEAF_X, LEAF_W = 186.0, 130.0
FRAME_PAD = 4.0
GUTTER = (LEAF_X + LEAF_W + FRAME_PAD + 2, 354.0)
B_X = 360.0


def panel_a(g: Svg, oy: float) -> tuple[float, dict[int, tuple[float, float]]]:
    """Draw panel A, the tree of what we fine-tune Chronos-2 on.

    Returns its bottom and each model's right edge as (top, height).
    """
    g.label(0, oy + 9, "A", "What we fine-tune Chronos-2 on")
    top = oy + 22
    edges: dict[int, tuple[float, float]] = {}
    lh, lgap = 18.0, 3.0
    # Zero-shot, the fine-tuned model, its ablations and real data.
    zy, zh = top, 16.0
    fy = zy + zh + 7
    frame_y = fy + lh + 5
    ay = frame_y + 12
    frame_h = 12 + 4 * lh + 3 * lgap + FRAME_PAD
    ry, rh = frame_y + frame_h + 7, 26.0
    bottom = ry + rh
    ys = [fy] + [ay + k * (lh + lgap) for k in range(4)]
    mid_h = 32.0
    mid_y = (fy + ys[-1] + lh) / 2 - mid_h / 2
    # Root, level with the fine-tuned node.
    ch = 34.0
    cy = mid_y + mid_h / 2
    g.rect(0, cy - ch / 2, ROOT_W, ch, fill=PANEL, stroke=LINE, sw=0.7, rx=3)
    g.text(
        ROOT_W / 2,
        cy - 1,
        "Chronos-2",
        size=HEAD,
        weight="bold",
        anchor="middle",
    )
    g.text(
        ROOT_W / 2,
        cy + 9,
        "pretrained",
        size=SMALL,
        fill=MUTED,
        anchor="middle",
    )
    # Zero-shot, no fine-tuning, over the fine-tuned node.
    zx = ROOT_W / 2
    elbow(g, zx, cy - ch / 2, zx, LEAF_X, zy + zh / 2)
    node(g, LEAF_X, zy, LEAF_W, zh, "Zero-shot")
    edges[ZS] = (zy, zh)
    # LoRA trunk, real data branching off before the fine-tuned node.
    g.line(ROOT_W, cy, MID_X, cy, stroke=MUTED, sw=0.8)
    g.text(
        (ROOT_W + SPLIT_X) / 2,
        cy + 9,
        "LoRA",
        size=SMALL,
        fill=MUTED,
        anchor="middle",
    )
    g.add(f'<circle cx="{SPLIT_X:.2f}" cy="{cy:.2f}" r="1.6" fill="{MUTED}"/>')
    elbow(g, SPLIT_X, cy, SPLIT_X + 6, LEAF_X, ry + rh / 2)
    # The ablations' frame.
    g.rect(
        LEAF_X - FRAME_PAD,
        frame_y,
        LEAF_W + 2 * FRAME_PAD,
        frame_h,
        fill=PANEL,
        stroke=LINE,
        sw=0.6,
        rx=3,
    )
    g.text(
        LEAF_X, frame_y + 9, "Ablations", size=SMALL, fill=MUTED, italic=True
    )
    # The fine-tuned model's settings.
    for (model, name, glyph), y in zip(SETTINGS, ys, strict=True):
        link(g, MID_X + MID_W, mid_y + mid_h / 2, LEAF_X, y + lh / 2, MUTED)
        node(g, LEAF_X, y, LEAF_W, lh, name, glyph=glyph, main=model == FT)
        edges[model] = (y, lh)
        if model in SUBMITTED:
            star(g, LEAF_X + LEAF_W - 8, y)
    node(
        g,
        MID_X,
        mid_y,
        MID_W,
        mid_h,
        "Fine-tuned",
        ["simulated data", f"{TRAIN_SIMS:,} simulations"],
    )
    node(
        g,
        LEAF_X,
        ry,
        LEAF_W,
        rh,
        "Real data",
        [
            f"Germany to {day(realdata_train_end())}",
            "Ebola hub to 8 Nov 2026",
        ],
        glyph=(True, ALL_BIASES),
    )
    edges[RD] = (ry, rh)
    return bottom, edges


def panel_b(g: Svg, oy: float) -> tuple[float, dict[int, tuple[float, float]]]:
    """Draw panel B, our baselines, with the renewal models' three fits.

    Returns its bottom and each model's left edge as (top, height).
    """
    g.label(B_X, oy + 9, "B", "Our baselines")
    top = oy + 22
    w = WIDTH - B_X
    rw_h = 16.0
    node(g, B_X, top, w, rw_h, "Random walk nowcast")
    # The renewal models: a frame of three fits, joined by a bracket.
    fy = top + rw_h + 10
    sh, sgap = 15.0, 3.0
    fh = 14 + 3 * sh + 2 * sgap + 4
    g.rect(B_X, fy, w, fh, fill=PANEL, stroke=LINE, sw=0.6, rx=3)
    g.text(B_X + 6, fy + 10, "Renewal models", size=BODY, weight="bold")
    sx = B_X + 9
    bx = B_X + 4.5
    cys = []
    for k, name in enumerate(RENEWALS):
        y = fy + 14 + k * (sh + sgap)
        g.rect(sx, y, WIDTH - 4 - sx, sh, fill="white", stroke=LINE, sw=0.6)
        g.text(sx + 5, y + sh / 2 + 2.6, name, size=SMALL)
        cys.append(y + sh / 2)
        g.line(bx, y + sh / 2, sx, y + sh / 2, stroke=_BROWN, sw=1.0)
    g.line(bx, cys[0], bx, cys[-1], stroke=_BROWN, sw=1.0)
    star(g, WIDTH - 8, top)
    star(g, WIDTH - 8, fy)
    edges = {RW: (top, rw_h), RN: (cys[1] - 1, 2.0)}
    return fy + fh, edges


def block_rows_height(n: int, rh: float = 3.0) -> float:
    """Return the height of `n` rows of small cells drawn by `cells`."""
    return n * (rh + 0.5) - 0.5 + (1 if n > 1 else 0)


def input_box(
    g: Svg,
    x: float,
    y: float,
    w: float,
    h: float,
    name: str,
    sub: list[str],
    rows: list[list[str]],
    glyph_h: float,
) -> None:
    """Draw a model input: its name over a small block and a note.

    The block is centred in a band `glyph_h` tall under the name, the
    note beside it.
    """
    g.rect(x, y, w, h, fill="white", stroke=LINE, sw=0.6, rx=3)
    g.text(x + 6, y + 11, name, size=BODY, weight="bold")
    band = y + 16
    bh = block_rows_height(len(rows))
    cells(g, x + 6, band + (glyph_h - bh) / 2, rows)
    ty = band + glyph_h / 2 - 4.4 * (len(sub) - 1) + 2.4
    g.text(x + 42, ty, sub, size=SMALL, fill=MUTED, lead=1.25)


def panel_c(
    g: Svg,
    oy: float,
    lanes: dict[tuple[int, int], float],
    lane_top: float,
) -> float:
    """Draw panel C, each model's links through its input to its studies.

    The links come down the gutter between panels A and B, one lane per
    model and input, from `lane_top`.
    """
    g.label(0, oy + 9, "C", "How the models are used")
    iw, igap = 112.0, 12.0
    ix = [WIDTH - (3 - i) * iw - (2 - i) * igap for i in range(3)]
    iy = oy + 44
    glyph_h = max(block_rows_height(len(rows)) for _, _, rows in INPUTS)
    ih = 16.0 + glyph_h + 5.0
    # Study notes, one line per note with the models it applies to, and
    # the models marked over each part of a study's split.
    notes: dict[int, dict[str, list[int]]] = {s: {} for s in range(3)}
    marks: dict[int, dict[str, list[int]]] = {s: {} for s in range(3)}
    for model, uses in USES.items():
        for _, studies in uses:
            for s, note in studies:
                parts = [name for name, _ in SPLITS.get(s, ())]
                into = marks if note in parts else notes
                if note:
                    models = into[s].setdefault(note, [])
                    if model not in models:
                        models.append(model)
    sw_, sgap = 142.0, (WIDTH - 3 * 142.0) / 2
    sx = [s * (sw_ + sgap) for s in range(3)]
    sy = iy + ih + 56
    # The splits line up below the longest maximum delay note.
    split_h = 30.0
    tags = max(len(tag) for _, tag in STUDIES)
    sh = 18.0 + max(
        9.5 * (tags * (s in SPLITS) + len(tag) * (s not in SPLITS))
        + 9.5 * (len(notes[s]) + (s == E))
        + (split_h if s in SPLITS else 0)
        for s, (_, tag) in enumerate(STUDIES)
    )
    # Ports on the inputs' top and bottom edges and the studies' tops.
    i_in: dict[int, list] = {i: [] for i in range(3)}
    i_out: dict[int, list] = {i: [] for i in range(3)}
    s_in: dict[int, list] = {s: [] for s in range(3)}
    for model, uses in USES.items():
        w = width_of(model)
        for inp, studies in uses:
            i_in[inp].append((lanes[(model, inp)], w, (model, inp)))
            for s, _ in studies:
                i_out[inp].append(((s, model), w, (model, inp, s)))
                s_in[s].append(((inp, model), w, (model, inp, s)))
    pin: dict = {}
    pout: dict = {}
    for i in range(3):
        pin.update(stack(i_in[i], ix[i], iw))
        pout.update(stack(i_out[i], ix[i], iw))
    ps: dict = {}
    for s in range(3):
        ps.update(stack(s_in[s], sx[s], sw_))
    # Links in each model's colour, the fine-tuned model's on top.
    for model in sorted(USES, key=lambda m: m == FT):
        colour, w = COLOURS[model], width_of(model)
        for inp, studies in USES[model]:
            vlink(
                g,
                lanes[(model, inp)],
                lane_top,
                pin[(model, inp)],
                iy,
                colour,
                w,
            )
            for s, _ in studies:
                vlink(
                    g,
                    pout[(model, inp, s)],
                    iy + ih,
                    ps[(model, inp, s)],
                    sy,
                    colour,
                    w,
                )
    for i, (name, sub, rows) in enumerate(INPUTS):
        input_box(g, ix[i], iy, iw, ih, name, sub, rows, glyph_h)
    for s, (name, tag) in enumerate(STUDIES):
        g.rect(sx[s], sy, sw_, sh, fill=PANEL, stroke=LINE, sw=0.6, rx=3)
        y = sy + 13
        g.text(sx[s] + 7, y, name, size=HEAD, weight="bold")
        for line in tag:
            y += 9.5
            g.text(sx[s] + 7, y, line, size=SMALL, fill=MUTED)
        if s in SPLITS:
            y = sy + 13 + 9.5 * tags
            split(g, sx[s] + 7, y + 4, sw_ - 14, s, marks[s])
            y += split_h
        for note, models in notes[s].items():
            y += 9.5
            x = sx[s] + 7
            for model in models:
                g.line(x, y - 2.4, x + 5, y - 2.4, COLOURS[model], 1.5)
                x += 6.5
            g.text(x + 2, y, note, size=SMALL, fill=MUTED, italic=True)
        if s == E:
            model, _, name = FT_SUBMITTED
            y += 9.5
            x = sx[s] + 7
            g.line(x, y - 2.4, x + 5, y - 2.4, COLOURS[model], 1.5, DOTTED)
            g.text(x + 8.5, y, name, size=SMALL, fill=MUTED, italic=True)
    return sy + sh


def split(
    g: Svg, x: float, y: float, w: float, s: int, marks: dict[str, list[int]]
) -> None:
    """Draw a study's split, used in development and then held out.

    The part used in development is solid, the held-out part dashed as
    the unseen cells of Figure 1; a study held out whole is one dashed
    part, and every part of a study in `SEEN` is solid. Over each part
    go the marks of the models scored on it alone, under it its label (a
    set's size, or the period's first day and, at the right end, its
    last).
    """
    bh, my = 9.0, y + 3.5
    by = my + 4.0
    parts = SPLITS[s]
    half = w / len(parts)
    for k, (name, label) in enumerate(parts):
        px = x + k * half
        if (k == 0 and len(parts) > 1) or s in SEEN:
            g.rect(px, by, half, bh, fill=CELL, stroke=LINE, sw=0.5, rx=1.5)
        else:
            g.rect(
                px + 1,
                by,
                half - 1,
                bh,
                fill="white",
                stroke=MUTED,
                sw=0.6,
                rx=1.5,
                dash="1.5 1.5",
            )
        g.text(px + half / 2, by + 6.5, name, size=SMALL, anchor="middle")
        mx = px + 2
        for model in marks.get(name, []):
            g.line(mx, my, mx + 5, my, COLOURS[model], 1.5)
            mx += 6.5
        if s == E and name == FT_SUBMITTED[1]:
            g.line(mx, my, mx + 5, my, COLOURS[FT_SUBMITTED[0]], 1.5, DOTTED)
        ly = by + bh + 7.5
        if s in SPLIT_END:
            anchor = "start" if k == 0 else "middle"
            g.text(
                px + (k and 1) + (len(parts) == 1),
                ly,
                label,
                size=SMALL,
                fill=MUTED,
                anchor=anchor,
            )
        else:
            g.text(
                px + half / 2,
                ly,
                label,
                size=SMALL,
                fill=MUTED,
                anchor="middle",
            )
    if s in SPLIT_END:
        g.text(
            x + w,
            by + bh + 7.5,
            SPLIT_END[s],
            size=SMALL,
            fill=MUTED,
            anchor="end",
        )


def build() -> str:
    """Return Figure 2 as SVG."""
    g = Svg()
    links = Svg()
    a_bottom, a_edges = panel_a(g, 0.0)
    b_bottom, b_edges = panel_b(g, 0.0)
    lane_top = max(a_bottom, b_bottom) + 4
    # One lane in the gutter per model and input. Higher models of panel
    # A take lanes further right and of panel B further left, so no link
    # crosses another's lane on its way in.
    a_order = [ZS, FT, NB, SP, PC, ND, RD]
    keys_a = [(m, inp) for m in a_order for inp, _ in USES[m]]
    keys_b = [(m, inp) for m in (RW, RN) for inp, _ in USES[m]]
    n = len(keys_a) + len(keys_b)
    x0, x1 = GUTTER
    step = (x1 - x0) / (n + 1)
    lanes: dict[tuple[int, int], float] = {}
    for k, key in enumerate(reversed(keys_a)):
        lanes[key] = x0 + (k + 1) * step
    for k, key in enumerate(keys_b):
        lanes[key] = x0 + (len(keys_a) + k + 1) * step
    # Each model's links leave its box's edge and turn down their lane.
    r = 3.0
    sides = ((a_edges, keys_a, True), (b_edges, keys_b, False))
    for edges, keys, right in sides:
        for model, (y, h) in edges.items():
            mine = [key for key in keys if key[0] == model]
            w = width_of(model)
            order = [(lanes[k] * (-1 if right else 1), w, k) for k in mine]
            ports = stack(order, y, h)
            ex = LEAF_X + LEAF_W if right else B_X
            if model == RN:
                ex = B_X + 4.5
            # A stripe in the model's colour where its links leave.
            if model != RN:
                g.rect(
                    ex - 3 if right else ex,
                    y + 2,
                    3,
                    h - 4,
                    fill=COLOURS[model],
                    rx=1,
                )
            for key in mine:
                py, lx = ports[key], lanes[key]
                turn = r if right else -r
                links.path(
                    f"M{ex:.2f},{py:.2f} H{lx - turn:.2f} "
                    f"Q{lx:.2f},{py:.2f} {lx:.2f},{py + r:.2f} "
                    f"V{lane_top:.2f}",
                    stroke=COLOURS[model],
                    sw=w,
                )
    y = panel_c(links, lane_top + 4, lanes, lane_top)
    # Links under the boxes of panels A and B.
    links.parts.extend(g.parts)
    return links.render(round(y + 3))


def main() -> None:
    """Write the SVG, PDF and optionally PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", action="store_true", help="Also write PNG.")
    args = parser.parse_args()
    svg = OUT.with_suffix(".svg")
    svg.write_text(build())
    rsvg = shutil.which("rsvg-convert")
    if rsvg is None:
        msg = "rsvg-convert (librsvg) is needed to write the PDF and PNG."
        raise FileNotFoundError(msg)
    subprocess.run(
        [rsvg, "-f", "pdf", "-o", str(OUT.with_suffix(".pdf")), str(svg)],
        check=True,
    )
    if args.png:
        subprocess.run(
            [
                rsvg,
                "-d",
                "200",
                "-p",
                "200",
                "-o",
                str(OUT.with_suffix(".png")),
                str(svg),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
