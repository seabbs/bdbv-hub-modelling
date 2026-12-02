# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Draw Figure 1, a schematic of the fine-tuning pipeline.

Writes `fig1-pipeline.svg` next to this script, and `fig1-pipeline.pdf`
and, with `--png`, a 200 dpi `fig1-pipeline.png` with `rsvg-convert`
(librsvg). Run from the repo root:

    uv run python paper/figures/fig1_pipeline.py [--png]

The panels are:

- A, the five layers of the simulations (`nowcastfoundation.simulator`),
  one icon each;
- B, the model inputs (`nowcastfoundation.forecaster.layout_block`):
  each place's target, lag series and 7-day rolling-sum row in one
  block, the lag series reported so far entering as known-future inputs,
  a key to the aggregate row's two kinds, and a map of the places, each
  in its own colour as in C;
- C, the attention biases (`nowcastfoundation.series_bias`) on a map of
  the places and in the group-attention grid (each place's target, lags
  and 7-day sum; the target and lags read each other with the delays
  bias, and the 7-day row reads them with the aggregate-of bias), each
  place's rows marked by the relations they are in, and each relation's
  bias added to the query by key scores before the softmax;
- D, a training block cut from a simulated release history
  (`nowcastfoundation.finetune.training_block`), Chronos-2's layers
  with the LoRA adapters (`finetune.stream.lora_config`), and one
  adapted weight, h = W x + (alpha / r) B A x;
- E, forecasting with the fine-tuned model
  (`nowcastfoundation.forecaster.chronos_sampler`): Chronos-2's
  quantiles for each place and step, the coupling that joins the cells
  (`nowcastutils.trajectories.couple`, picked by `choose_coupling`), and
  sampled trajectories through the nowcast and forecast.

Units are points at the final size, 6.5 inches wide, so font sizes are
the printed sizes. Panels are laid out in `WIDTH`, and `Svg.render`
adds a white margin of `MARGIN` on every side.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent / "fig1-pipeline"
PAGE = 468.0
MARGIN = 7.0
WIDTH = PAGE - 2 * MARGIN

FONT = "Helvetica, Arial, sans-serif"
FG = "#1a1e27"
MUTED = "#4f5666"
LINE = "#b9c0cd"
PANEL = "#eceff4"
CELL = "#d9dee8"
ACCENT = "#2a56c6"
ACCENT_SOFT = "#dde6fa"
COV = "#9a5b07"
COV_SOFT = "#f5e5c8"
HATCH = "#a3aabb"
TRUTH = "#1b7f5f"
TRUTH_SOFT = "#d4eee3"
# The attention-bias colours: a place's daily series (delays), its
# aggregate row reading them (aggregate-of), and a place and its parent
# (up) or its children (down).
SLOTS = ("#6f42c1", "#c0397a")
PARENT_SLOT = "#2f7d4f"
CHILD_SLOT = COV
# One colour per place, the same in panels B, C and E, apart from the
# relation colours.
PLACE = {"C": "#d1495b", "A": "#1596a8", "B": "#e3a21a"}

# Body text, small notes and headings, in points.
BODY = 7.5
SMALL = 7.0
HEAD = 8.0
TITLE = 9.0


class Svg:
    """An SVG document built from primitives in points."""

    def __init__(self) -> None:
        self.parts: list[str] = []

    def add(self, s: str) -> None:
        """Append raw SVG."""
        self.parts.append(s)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str = "none",
        sw: float = 0.6,
        rx: float = 1.5,
        dash: str | None = None,
    ) -> None:
        """Draw a rectangle."""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
            f'height="{h:.2f}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}"{d}/>'
        )

    def text(
        self,
        x: float,
        y: float,
        s: str | list[str],
        size: float = BODY,
        fill: str = FG,
        anchor: str = "start",
        weight: str = "normal",
        lead: float = 1.25,
        italic: bool = False,
    ) -> None:
        """Write text, one line per item of a list."""
        lines = [s] if isinstance(s, str) else s
        style = ' font-style="italic"' if italic else ""
        spans = "".join(
            f'<tspan x="{x:.2f}" dy="{0 if i == 0 else size * lead:.2f}">'
            f"{_escape(line)}</tspan>"
            for i, line in enumerate(lines)
        )
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" xml:space="preserve"{style}>'
            f"{spans}</text>"
        )

    def math(
        self,
        x: float,
        y: float,
        parts: list[tuple[str, str]],
        size: float = BODY,
        fill: str = FG,
        anchor: str = "start",
    ) -> None:
        """Write a formula from parts, each text and its kind.

        The kind is `i` (italic), `r` (upright), `sub` or `sup`; only the
        first part is placed, and each later one shifts the baseline from
        the last.
        """
        spans, shift = [], 0.0
        for s, kind in parts:
            small = kind in ("sub", "sup")
            to = {"sub": 0.3, "sup": -0.4}.get(kind, 0.0) * size
            style = ' font-style="italic"' if kind == "i" else ""
            spans.append(
                f'<tspan dy="{to - shift:.2f}" '
                f'font-size="{size * 0.7 if small else size}"{style}>'
                f"{_escape(s)}</tspan>"
            )
            shift = to
        self.add(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
            f'fill="{fill}" text-anchor="{anchor}" xml:space="preserve">'
            + "".join(spans)
            + "</text>"
        )

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = MUTED,
        sw: float = 0.8,
        dash: str | None = None,
        arrow: str | None = None,
    ) -> None:
        """Draw a line, with an arrowhead marker id at its end."""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        m = f' marker-end="url(#{arrow})"' if arrow else ""
        self.add(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
            f'y2="{y2:.2f}" stroke="{stroke}" stroke-width="{sw}"{d}{m}/>'
        )

    def path(
        self,
        d: str,
        stroke: str = MUTED,
        sw: float = 0.8,
        fill: str = "none",
        dash: str | None = None,
        opacity: float = 1.0,
    ) -> None:
        """Draw a path."""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" '
            f'fill="{fill}" opacity="{opacity}"{da}/>'
        )

    def poly(self, pts: list[tuple[float, float]], **kw: object) -> None:
        """Draw a polyline through points."""
        d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        self.path(d, **kw)  # type: ignore[arg-type]

    def label(self, x: float, y: float, letter: str, title: str) -> None:
        """Write a panel's letter and title."""
        self.text(x, y, letter, size=11, weight="bold")
        self.text(x + 12, y, title, size=TITLE, weight="bold")

    def render(self, height: float) -> str:
        """Return the document, with a white margin on every side."""
        markers = "".join(
            f'<marker id="{name}" viewBox="0 0 6 6" refX="5.5" refY="3" '
            'markerWidth="5" markerHeight="5" orient="auto">'
            f'<path d="M0,0 L6,3 L0,6 z" fill="{colour}"/></marker>'
            for name, colour in (
                ("ah", MUTED),
                ("aha", ACCENT),
                ("ahup", PARENT_SLOT),
                ("ahdown", CHILD_SLOT),
                ("ahagg", SLOTS[1]),
            )
        )
        defs = (
            "<defs>"
            '<pattern id="hatch" width="3.5" height="3.5" '
            'patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            f'<rect width="3.5" height="3.5" fill="{PANEL}"/>'
            f'<line x1="0" y1="0" x2="0" y2="3.5" stroke="{HATCH}" '
            'stroke-width="0.9"/></pattern>'
            f"{markers}</defs>"
        )
        total = height + 2 * MARGIN
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{PAGE}pt" height="{total}pt" '
            f'viewBox="0 0 {PAGE} {total}" font-family="{FONT}">'
            f"{defs}"
            f'<rect width="{PAGE}" height="{total}" fill="white"/>'
            f'<g transform="translate({MARGIN} {MARGIN})">'
            + "".join(self.parts)
            + "</g></svg>\n"
        )


def _escape(s: str) -> str:
    """Escape text for XML."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cell(g: Svg, x: float, y: float, w: float, h: float, kind: str) -> None:
    """Draw one cell of a triangle or block, styled by what it holds.

    `kind` is `final` (a complete count), `lag` (a count reported so
    far), `future` (to forecast), `truth` (the rolling truth the
    training loss scores), `none` (no release at that lag) or `unseen` (not yet
    reported).
    """
    if kind == "final":
        g.rect(x, y, w, h, fill=CELL, stroke="white", sw=0.5)
    elif kind == "lag":
        g.rect(x, y, w, h, fill=COV_SOFT, stroke=COV, sw=0.6)
    elif kind == "future":
        g.rect(
            x, y, w, h, fill=ACCENT_SOFT, stroke=ACCENT, sw=0.6, dash="2 1.2"
        )
    elif kind == "truth":
        g.rect(x, y, w, h, fill=TRUTH_SOFT, stroke=TRUTH, sw=0.8)
    elif kind == "none":
        g.rect(x, y, w, h, fill="url(#hatch)", stroke="white", sw=0.5)
    elif kind == "unseen":
        g.rect(x, y, w, h, fill="none", stroke=LINE, sw=0.5, dash="1.5 1.5")


def lag_rows(cols: int, latest: int, last_complete: int, lags: int):
    """Return the cell kinds of a target and its lag series by row.

    Steps are 1 to `cols`. The target is complete up to the last
    complete step and to forecast after it. Lag `d` is reported up to
    `latest - d`, so every lag series is solid from the left and the
    longer lags end earlier.
    """
    rows = [
        [
            "final" if c <= last_complete else "future"
            for c in range(1, cols + 1)
        ]
    ]
    for d in range(lags):
        rows.append(
            ["lag" if c <= latest - d else "unseen" for c in range(1, cols + 1)]
        )
    return rows


def panel_a(g: Svg, oy: float) -> float:
    """Draw panel A, the five layers of the simulations."""
    g.label(0, oy + 9, "A", "Simulated outbreaks")
    names = [
        "Infections",
        "Observation",
        "Reporting delays",
        "Reporting system",
        "Places and strata",
    ]
    gap = 14.0
    w = (WIDTH - gap * (len(names) - 1)) / len(names)
    top = oy + 17
    height = 46.0
    for i, name in enumerate(names):
        x = i * (w + gap)
        g.rect(x, top, w, height, fill="white", stroke=LINE, sw=0.7, rx=3)
        g.rect(x, top, w, 30, fill=PANEL, stroke="none", rx=3)
        g.rect(x, top + 26, w, 4, fill=PANEL, stroke="none", rx=0)
        _glyph(g, i, x + w / 2, top + 14)
        g.text(
            x + w / 2,
            top + 40,
            name,
            size=BODY,
            weight="bold",
            anchor="middle",
        )
        if i < len(names) - 1:
            g.line(
                x + w + 1.5,
                top + 15,
                x + w + gap - 1.5,
                top + 15,
                arrow="ah",
            )
    return top + height


def _curve(
    cx: float, base: float, width: float, peak: float, skew: float = 0.0
) -> list[tuple[float, float]]:
    """Return points of a smooth epidemic curve over `width` points."""
    pts = []
    for k in range(31):
        u = k / 30
        centre = 0.5 + skew
        v = 2.718 ** (-(((u - centre) / 0.2) ** 2))
        pts.append((cx - width / 2 + u * width, base - peak * v))
    return pts


def _area(
    g: Svg, pts: list[tuple[float, float]], base: float, **kw: object
) -> None:
    """Fill the area under a curve down to `base`."""
    d = f"M{pts[0][0]:.2f},{base:.2f} " + " ".join(
        f"L{x:.2f},{y:.2f}" for x, y in pts
    )
    d += f" L{pts[-1][0]:.2f},{base:.2f} Z"
    g.path(d, **kw)  # type: ignore[arg-type]


def _node(
    g: Svg,
    x: float,
    y: float,
    r: float,
    text: str = "",
    fill: str = "white",
    ink: str = FG,
    stroke: str = FG,
) -> None:
    """Draw a place as a circle, with its letter."""
    g.add(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="0.8"/>'
    )
    if text:
        g.text(
            x,
            y + 2.8,
            text,
            size=HEAD,
            anchor="middle",
            weight="bold",
            fill=ink,
        )


def _places(
    g: Svg, cx: float, top: float, dx: float, dy: float, r: float
) -> dict[str, tuple[float, float]]:
    """Draw country C over places A and B in their colours; return them."""
    at = {"C": (cx, top + r), "A": (cx - dx, top + r + dy)}
    at["B"] = (cx + dx, top + r + dy)
    for k in ("A", "B"):
        a, b = _toward(at[k], at["C"], r), _toward(at["C"], at[k], r)
        g.line(*a, *b, stroke=LINE, sw=0.8)
    for name, (x, y) in at.items():
        _node(g, x, y, r, name, fill=PLACE[name], ink="white", stroke="white")
    return at


def _glyph(g: Svg, i: int, cx: float, cy: float) -> None:
    """Draw the icon of layer `i` of panel A."""
    base = cy + 9
    if i == 0:
        # Infections: an epidemic curve.
        pts = _curve(cx, base, 46, 16, -0.05)
        _area(g, pts, base, stroke="none", fill=ACCENT, opacity=0.85)
        g.line(cx - 24, base, cx + 24, base, stroke=MUTED, sw=0.6)
    elif i == 1:
        # Observation: noisy counts about their expectation.
        pts = _curve(cx, base, 44, 15, 0.0)
        g.poly(pts, stroke=MUTED, sw=0.8)
        noise = [1.5, -2.5, 2, -1, 3, -3, 0.5, 2.5, -2, 1, -1.5]
        for k, e in enumerate(noise):
            x, y = pts[k * 3]
            g.add(
                f'<circle cx="{x:.2f}" cy="{min(y + e, base):.2f}" r="1.2" '
                f'fill="{ACCENT}"/>'
            )
        g.line(cx - 23, base, cx + 23, base, stroke=MUTED, sw=0.6)
    elif i == 2:
        # Reporting delays: a delay distribution.
        probs = [0.15, 0.55, 0.85, 0.7, 0.48, 0.3, 0.18, 0.1, 0.05]
        for k, p in enumerate(probs):
            g.rect(
                cx - 20 + k * 4.6, base - 17 * p, 3.4, 17 * p, fill=ACCENT, rx=0
            )
        g.line(cx - 22, base, cx + 22, base, stroke=MUTED, sw=0.6)
    elif i == 3:
        # The reporting system: reports by weekday, two days with none.
        for k, h in enumerate([12, 8, 0, 9, 15, 0, 5]):
            if h:
                g.rect(cx - 16 + k * 4.8, base - h, 3.4, h, fill=ACCENT, rx=0)
        g.line(cx - 18, base, cx + 18, base, stroke=MUTED, sw=0.6)
    else:
        # Places and strata: a country over two places.
        top, low = (cx, cy - 6), [(cx - 12, cy + 6), (cx + 12, cy + 6)]
        for x, y in low:
            g.line(top[0], top[1], x, y, stroke=MUTED, sw=0.7)
        for x, y in [top, *low]:
            g.add(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6" fill="{ACCENT}"/>'
            )


def _block(
    g: Svg,
    bx: float,
    by: float,
    cols: int,
    bw: float,
    rh: float,
    kinds: list[list[str]],
) -> float:
    """Draw a block of series from cell kinds by row; return its bottom."""
    y = by
    for k, row in enumerate(kinds):
        if k == 1:
            y += 2
        for c in range(cols):
            cell(g, bx + c * bw, y, bw, rh, row[c])
        y += rh + 1
    return y - 1


def panel_b(g: Svg, oy: float) -> float:
    """Draw panel B, every place's series in one block."""
    g.label(0, oy + 9, "B", "Model inputs")
    # Days 1 to 10, the latest release on day 8 and a maximum delay of
    # three days, so the last complete day is day 5.
    cols, latest, lags = 10, 8, 3
    last = latest - lags
    bw, rh = 21.0, 7.0
    bx, by = 66.0, oy + 30
    names = ["target", *(f"lag {d}" for d in range(lags)), "7-day sum"]
    colours = [ACCENT, *([COV] * lags), MUTED]
    tops: list[float] = []
    y = by
    for p, place in enumerate(("C", "A", "B")):
        tops.append(y)
        bottom = _block(
            g, bx, y, cols, bw, rh, lag_rows(cols, latest, last, lags)
        )
        # The aggregate row, 7-day rolling sums with a value every day
        # (`forecaster.PERIODS`): complete to the last complete day and
        # to forecast after it, as the target.
        wy = bottom + 3
        for c in range(cols):
            cell(g, bx + c * bw, wy, bw, rh, "final" if c < last else "future")
        place_bottom = wy + rh
        g.rect(16, y, 2.5, place_bottom - y, fill=PLACE[place], rx=1)
        g.text(
            6,
            (y + place_bottom) / 2 + 3,
            place,
            size=11,
            weight="bold",
            anchor="middle",
            fill=PLACE[place],
        )
        if p == 0:
            ys = [y + k * (rh + 1) + (2 if k else 0) for k in range(lags + 1)]
            ys.append(wy)
            for yy, name, colour in zip(ys, names, colours, strict=True):
                g.text(
                    bx - 4,
                    yy + rh - 1,
                    name,
                    size=SMALL - 0.5,
                    anchor="end",
                    fill=colour,
                )
            # The lags reported after the last complete day enter as
            # known-future inputs.
            x0 = bx + last * bw
            ly = [y + (d + 1) * (rh + 1) + 2 for d in range(lags)]
            pts = [(x0, ly[0]), (bx + latest * bw, ly[0])]
            for d in range(lags):
                xr = bx + (latest - d) * bw
                pts += [(xr, ly[d] + rh)]
                if d + 1 < lags:
                    pts += [(bx + (latest - d - 1) * bw, ly[d] + rh)]
            pts += [(x0, ly[-1] + rh), (x0, ly[0])]
            g.poly(pts, stroke=COV, sw=1.4)
            kx = bx + cols * bw + 8
            ky = ly[0] + rh / 2
            g.line(kx - 2, ky, bx + latest * bw + 2, ky, stroke=COV, sw=0.7)
            g.text(kx, ky + 2.5, "known future", size=SMALL, fill=COV)
        y = place_bottom + 7
    bottom = y - 7
    # Column headings.
    for lo, hi, name in [
        (1, last, "context"),
        (last + 1, latest, "nowcast"),
        (latest + 1, cols, "forecast"),
    ]:
        g.text(
            bx + (lo - 1 + hi) / 2 * bw,
            by - 5,
            name,
            size=SMALL,
            anchor="middle",
            fill=MUTED,
        )
    # The last complete day and the latest release.
    exx = bx + last * bw
    g.line(exx, by - 2, exx, bottom + 3, stroke=ACCENT, sw=1.1)
    g.text(
        exx,
        bottom + 12,
        "last complete",
        size=SMALL,
        weight="bold",
        fill=ACCENT,
        anchor="middle",
    )
    rx_ = bx + latest * bw
    g.line(rx_, by - 2, rx_, bottom + 3, stroke=FG, sw=0.8, dash="2.5 2")
    g.text(rx_, bottom + 12, "latest data", size=SMALL, anchor="middle")
    # The legend, beside the block.
    lx = bx + cols * bw + 8
    items = [
        ("final", "complete"),
        ("lag", "reported so far"),
        ("unseen", "not yet reported"),
        ("future", "to forecast"),
    ]
    for k, (kind, name) in enumerate(items):
        ly_ = tops[2] + 10 + 13 * k
        cell(g, lx, ly_ - 6.5, 9, 7.5, kind)
        g.text(lx + 13, ly_, name, size=SMALL)
    # The aggregate row's two kinds, one for every place of a block:
    # rolling sums with a value every day (`finetune.ROLLING`), or period
    # totals on each period's last day only, with gaps between
    # (`finetune.MIXED`).
    ax = lx + 92
    g.text(ax, tops[2] + 10, "aggregate row", size=SMALL, fill=MUTED)
    aw = 4.5
    for k, (name, days) in enumerate(
        [("7-day sum", range(7)), ("weekly total", (6,))]
    ):
        ay = tops[2] + 23 + 13 * k
        for d in days:
            cell(g, ax + d * aw, ay - 6.5, aw, 7.5, "final")
        g.line(ax, ay + 1.5, ax + 7 * aw, ay + 1.5, stroke=LINE, sw=0.5)
        g.text(ax + 7 * aw + 4, ay, name, size=SMALL)
    # The places, on the right.
    _places(g, WIDTH - 76, tops[1] - 4, 22.0, 30.0, 8.0)
    return bottom + 14


# The attention-bias relations (panel C), each with its colour.
RELATIONS = (
    ("delays", "delays", SLOTS[0]),
    ("agg_of", "aggregate-of", SLOTS[1]),
    ("up", "up (child \u2192 parent)", PARENT_SLOT),
    ("down", "down (parent \u2192 child)", CHILD_SLOT),
    ("none", "no bias", CELL),
)


SERIES = ("target", "lag 0", "lag 1", "7-day")
"""Each place's rows in panel C's grid, in panel B's order: its target,
two lag series and its 7-day sum (the aggregate row)."""

AGGREGATE = SERIES.index("7-day")


def _relation(row: tuple[str, int], col: tuple[str, int]) -> str:
    """Return the relation of a query row to a key column of the toy block.

    Places A and B are children of the country C. A series has no bias
    to itself, as `series_bias.pair_masks` has it. A place's target and
    lags read each other (delays); its aggregate row reads them
    (aggregate-of), and they do not read it.
    """
    (p, i), (q, j) = row, col
    if p == q:
        if i == j or j == AGGREGATE:
            return "none"
        return "agg_of" if i == AGGREGATE else "delays"
    if q == "C":
        return "up"
    if p == "C":
        return "down"
    return "none"


def _arc(
    g: Svg,
    a: tuple[float, float],
    b: tuple[float, float],
    bend: float,
    colour: str,
    arrow: str,
) -> None:
    """Draw a curved arrow from `a` to `b`, bent to its left by `bend`."""
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = (dx * dx + dy * dy) ** 0.5
    qx, qy = mx + bend * dy / n, my - bend * dx / n
    g.add(
        f'<path d="M{a[0]:.2f},{a[1]:.2f} Q{qx:.2f},{qy:.2f} '
        f'{b[0]:.2f},{b[1]:.2f}" stroke="{colour}" stroke-width="1.2" '
        f'fill="none" marker-end="url(#{arrow})"/>'
    )


def _toward(
    a: tuple[float, float], b: tuple[float, float], r: float
) -> tuple[float, float]:
    """Return the point `r` from `a` toward `b`."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = (dx * dx + dy * dy) ** 0.5
    return (a[0] + r * dx / n, a[1] + r * dy / n)


def _roles(g: Svg, x: float, y: float, cs: float) -> None:
    """Mark one place's rows of the grid by the relations they are in.

    The lag rows are in the delays colour. The target is in the delays
    colour and the aggregate-of colour, split diagonally, as the series
    its aggregate row sums. The aggregate row is unmarked, with an arrow
    in the aggregate-of colour to the rows it reads.
    """
    s = cs - 2.0
    for i in range(len(SERIES)):
        y0 = y + i * cs + 1.0
        if i == AGGREGATE:
            g.rect(x, y0, s, s, fill=CELL, rx=0.6)
            continue
        g.rect(x, y0, s, s, fill=SLOTS[0], rx=0.6)
        if i == 0:
            g.add(
                f'<path d="M{x:.2f},{y0 + s:.2f} L{x + s:.2f},{y0 + s:.2f} '
                f'L{x + s:.2f},{y0:.2f} z" fill="{SLOTS[1]}"/>'
            )
    # The aggregate row reads its target and lags: a bracket over them
    # and an arrow to it from the aggregate row.
    bx = x - 2.0
    top, bottom = y + 1.0, y + AGGREGATE * cs - 1.0
    g.line(bx, top, bx, bottom, stroke=SLOTS[1], sw=0.8)
    mid = (top + bottom) / 2
    a = (x - 0.5, y + (AGGREGATE + 0.5) * cs)
    g.add(
        f'<path d="M{a[0]:.2f},{a[1]:.2f} C{bx - 7:.2f},{a[1]:.2f} '
        f'{bx - 7:.2f},{mid:.2f} {bx - 0.6:.2f},{mid:.2f}" '
        f'stroke="{SLOTS[1]}" stroke-width="0.8" fill="none" '
        'marker-end="url(#ahagg)"/>'
    )


def _scores(g: Svg, x: float, y: float, rows: list, cs: float) -> None:
    """Draw a small query by key score matrix, grey cells of mixed shade."""
    shades = (CELL, "#c3cad8", PANEL, "#ccd2de", "#e3e7ee")
    for a in range(len(rows)):
        for b in range(len(rows)):
            g.rect(
                x + b * cs,
                y + a * cs,
                cs,
                cs,
                fill=shades[(a * 7 + b * 3 + a * b) % len(shades)],
                stroke="white",
                sw=0.3,
                rx=0,
            )


def _biases(g: Svg, x: float, y: float, rows: list, cs: float) -> None:
    """Draw a small bias matrix coloured by relation, as the grid."""
    colour = {key: c_ for key, _, c_ in RELATIONS}
    for a, row in enumerate(rows):
        for b, col in enumerate(rows):
            g.rect(
                x + b * cs,
                y + a * cs,
                cs,
                cs,
                fill=colour[_relation(row, col)],
                stroke="white",
                sw=0.3,
                rx=0,
            )


def panel_c(g: Svg, oy: float) -> float:
    """Draw panel C, the attention biases in group attention.

    A map of the places, the grid of relations between series at one
    step, and what the biases change: each relation's learned bias is
    added to the query by key scores before the softmax
    (`nowcastfoundation.series_bias`). Chronos-2's attention scores are
    not scaled by the head size, so there is no square root in the
    formula.
    """
    g.label(0, oy + 9, "C", "Attention biases in group attention")
    top = oy + 20
    # The map: country C over places A and B, with the up and down
    # relations between them as arrows in the grid's colours.
    r = 9.0
    c = (48.0, top + 22)
    kids = {"A": (20.0, top + 72), "B": (76.0, top + 72)}
    for k in kids.values():
        lo = _toward(k, c, r + 1.5)
        hi = _toward(c, k, r + 1.5)
        _arc(g, lo, hi, 5.0, PARENT_SLOT, "ahup")
        _arc(g, hi, lo, 5.0, CHILD_SLOT, "ahdown")
    g.text(17, top + 42, "up", size=SMALL, fill=PARENT_SLOT, anchor="end")
    g.text(79, top + 42, "down", size=SMALL, fill=CHILD_SLOT)
    for name, (x, y) in [("C", c), *kids.items()]:
        _node(g, x, y, r, name, fill=PLACE[name], ink="white", stroke="white")
    # The grid: group attention at one step, rows attending to columns,
    # with each place's target, two lag series and 7-day sum.
    places = ("C", "A", "B")
    series = SERIES
    n = len(series)
    rows = [(p, k) for p in places for k in range(n)]
    cs = 7.5
    gx, gy = 160.0, top + 30
    span = len(rows) * cs
    colour = {key: c_ for key, _, c_ in RELATIONS}
    for a, row in enumerate(rows):
        for b, col in enumerate(rows):
            g.rect(
                gx + b * cs + 0.4,
                gy + a * cs + 0.4,
                cs - 0.8,
                cs - 0.8,
                fill=colour[_relation(row, col)],
                rx=1,
            )
    lab = SMALL - 1
    for k, p in enumerate(places):
        lo = k * n * cs
        # Each place's columns and rows, under its colour.
        g.rect(gx + lo + 0.4, gy - 28, n * cs - 0.8, 2.5, fill=PLACE[p], rx=1)
        g.text(
            gx + lo + n * cs / 2,
            gy - 31,
            p,
            size=SMALL,
            anchor="middle",
            weight="bold",
            fill=PLACE[p],
        )
        g.rect(gx - 45, gy + lo + 0.4, 2.5, n * cs - 0.8, fill=PLACE[p], rx=1)
        _roles(g, gx - 31, gy + lo, cs)
        g.text(
            gx - 48,
            gy + lo + n * cs / 2 + 2.5,
            p,
            size=SMALL,
            anchor="end",
            weight="bold",
            fill=PLACE[p],
        )
        for i, name in enumerate(series):
            mid = lo + (i + 0.5) * cs
            g.text(
                gx - 3, gy + mid + 2, name, size=lab, anchor="end", fill=MUTED
            )
            x, y = gx + mid + 2, gy - 3
            g.add(
                f'<text x="{x:.2f}" y="{y:.2f}" font-size="{lab}" '
                f'fill="{MUTED}" transform="rotate(-90 {x:.2f} {y:.2f})">'
                f"{name}</text>"
            )
    # The relations, one a line, beside the grid.
    lx = gx + span + 14
    for k, (_, name, c_) in enumerate(RELATIONS):
        y = gy + 8 + k * 13
        g.rect(lx, y - 7, 9, 7.5, fill=c_, rx=1)
        g.text(lx + 13, y, name, size=SMALL)
    # What the biases change: the query by key scores plus the bias of
    # each pair's relation, then the softmax over the keys.
    ms = 3.2
    mw = len(rows) * ms
    xc = WIDTH - 52
    sx, bx_ = xc - mw - 7, xc + 7
    my = gy - 12
    _scores(g, sx, my, rows, ms)
    _biases(g, bx_, my, rows, ms)
    g.text(xc, my + mw / 2 + 3, "+", size=HEAD, anchor="middle")
    g.math(
        sx + mw / 2,
        my - 4,
        [("Q", "i"), ("K", "i"), ("T", "sup")],
        size=SMALL,
        anchor="middle",
    )
    g.math(
        bx_ + mw / 2,
        my - 4,
        [("b", "i"), ("rel", "sub")],
        size=SMALL,
        anchor="middle",
    )
    ay = my + mw + 3
    g.line(xc, ay, xc, ay + 10, arrow="ah")
    fy = ay + 13
    g.rect(xc - 46, fy, 92, 14, fill=PANEL, stroke=LINE, sw=0.6, rx=2)
    g.math(
        xc,
        fy + 9.6,
        [
            ("softmax(", "r"),
            ("Q", "i"),
            ("K", "i"),
            ("T", "sup"),
            (" + ", "r"),
            ("b", "i"),
            ("rel", "sub"),
            (") ", "r"),
            ("V", "i"),
        ],
        size=SMALL,
        anchor="middle",
    )
    g.text(
        xc,
        fy + 24,
        ["one bias per relation,", "layer and head"],
        size=SMALL - 1,
        anchor="middle",
        fill=MUTED,
    )
    return max(gy + span, top + 72 + r)


def _stack(g: Svg, x: float, y: float, w: float) -> float:
    """Draw Chronos-2's layers, marking those with adapters; return bottom.

    Each of the 12 encoder layers has time attention, group attention
    and a feed-forward block (`Chronos2EncoderBlock`). LoRA adapts the
    query, key, value and output weights of both attentions and the
    output layer (`finetune.stream.LORA_TARGETS`); the attention biases
    (C) sit in group attention and train beside the adapters.
    """
    h, gap, tab = 10.5, 2.5, 7.0
    names = (
        ("time attention", True, False),
        ("group attention", True, True),
        ("feed-forward", False, False),
    )
    g.rect(
        x - 3,
        y - 3,
        w + 6,
        3 * h + 2 * gap + 6,
        fill="none",
        stroke=LINE,
        sw=0.7,
        dash="3 2",
        rx=3,
    )
    yy = y
    rows = [*names, None, ("output layer", True, False)]
    for item in rows:
        if item is None:
            g.text(
                x + w + 6,
                y + 1.5 * h + gap - 2.0,
                ["\u00d7 12", "layers"],
                size=SMALL,
                fill=MUTED,
            )
            yy += 6
            continue
        name, adapted, biased = item
        body = w - tab - (5.0 if biased else 0.0) if adapted else w
        g.rect(x, yy, w, h, fill=CELL, rx=1.5)
        if adapted:
            g.rect(
                x + body,
                yy,
                tab,
                h,
                fill=ACCENT_SOFT,
                stroke=ACCENT,
                sw=0.8,
                rx=1.5,
            )
        if biased:
            keys = ("delays", "agg_of", "up", "down")
            for k, key in enumerate(keys):
                c_ = {r_[0]: r_[2] for r_ in RELATIONS}[key]
                g.rect(
                    x + body + tab + 0.6,
                    yy + 0.4 + k * h / len(keys),
                    4.2,
                    h / len(keys) - 0.8,
                    fill=c_,
                    rx=0.5,
                )
        g.text(x + body / 2, yy + h - 3, name, size=SMALL - 1, anchor="middle")
        yy += h + gap
    return yy - gap


def _lora(g: Svg, x: float, y: float, d: float) -> float:
    """Draw h = W x + (alpha / r) B A x with matrices of their shapes.

    W, `d` by `k` (square here, as the attention weights), is frozen; B,
    `d` by `r`, and A, `r` by `k`, are trained, with rank `r` drawn far
    thinner than `d`. Returns the right edge.
    """
    vw, rw = 4.5, 6.0
    mid = y + d / 2
    sym = y + d + 9

    def vec(x0: float, name: str) -> float:
        g.rect(x0, y, vw, d, fill="white", stroke=MUTED, sw=0.6, rx=1)
        g.math(x0 + vw / 2, sym, [(name, "i")], size=BODY, anchor="middle")
        return x0 + vw

    def op(x0: float, s: str) -> float:
        g.text(x0 + 4, mid + 2.5, s, size=BODY, anchor="middle")
        return x0 + 8

    def dims(cx: float, a: str, b: str) -> None:
        g.math(
            cx,
            sym + 8,
            [(a, "i"), (" \u00d7 ", "r"), (b, "i")],
            size=SMALL - 1,
            anchor="middle",
            fill=MUTED,
        )

    xx = vec(x, "h") + 2
    xx = op(xx, "=") + 2
    g.rect(xx, y, d, d, fill=CELL, rx=1.5)
    g.math(xx + d / 2, sym, [("W", "i")], size=BODY, anchor="middle")
    dims(xx + d / 2, "d", "k")
    xx = vec(xx + d + 1.5, "x") + 2
    xx = op(xx, "+") + 1
    g.math(
        xx + 9,
        mid + 2.5,
        [("(", "r"), ("\u03b1", "i"), ("/", "r"), ("r", "i"), (")", "r")],
        size=BODY,
        anchor="middle",
    )
    xx += 20
    g.rect(xx, y, rw, d, fill=ACCENT_SOFT, stroke=ACCENT, sw=0.8, rx=1)
    g.math(xx + rw / 2, sym, [("B", "i")], size=BODY, anchor="middle")
    dims(xx + rw / 2 - 2, "d", "r")
    xx += rw + 1.5
    g.rect(
        xx, mid - rw / 2, d, rw, fill=ACCENT_SOFT, stroke=ACCENT, sw=0.8, rx=1
    )
    g.math(xx + d / 2, sym, [("A", "i")], size=BODY, anchor="middle")
    dims(xx + d / 2, "r", "k")
    return vec(xx + d + 1.5, "x")


def panel_d(g: Svg, oy: float) -> float:
    """Draw panel D, training blocks and the LoRA adapters."""
    g.label(0, oy + 9, "D", "Training blocks and LoRA fine-tuning")
    top = oy + 22
    # The training block, cut at a random cut-off, laid out as in B.
    cw, rh = 12.0, 8.0
    n_ctx, lags, n_fc = 8, 3, 3
    cut = n_ctx + lags
    cols = cut + n_fc
    bx = 34.0
    by = top + 18
    rows = lag_rows(cols, cut, n_ctx, lags)
    rows[0] = ["final" if c < n_ctx else "truth" for c in range(cols)]
    bottom = by + (lags + 1) * (rh + 1) + 1
    # A stack of blocks behind, for many outbreaks and cut-offs.
    for k in (2, 1):
        g.rect(
            bx - 2 + 3 * k,
            by - 2 - 3 * k,
            cols * cw + 4,
            bottom - by + 4,
            fill="white",
            stroke=LINE,
            sw=0.6,
            rx=2,
        )
    _block(g, bx, by, cols, cw, rh, rows)
    g.text(
        bx - 4, by + rh - 1.5, "target", size=SMALL, anchor="end", fill=ACCENT
    )
    g.text(
        bx - 4,
        (by + rh + 2 + bottom) / 2 + 2.5,
        "lags",
        size=SMALL,
        anchor="end",
        fill=COV,
    )
    g.text(
        bx + n_ctx * cw / 2,
        by - 10,
        "context",
        size=SMALL,
        anchor="middle",
        fill=MUTED,
    )
    g.text(
        bx + (n_ctx + cols) / 2 * cw,
        by - 10,
        "rolling truth",
        size=SMALL,
        anchor="middle",
        fill=TRUTH,
        weight="bold",
    )
    exx = bx + n_ctx * cw
    g.line(exx, by - 2, exx, bottom + 3, stroke=ACCENT, sw=1.1)
    g.text(
        exx,
        bottom + 12,
        "last complete",
        size=SMALL,
        weight="bold",
        fill=ACCENT,
        anchor="middle",
    )
    cutx = bx + cut * cw
    g.line(cutx, by - 2, cutx, bottom + 3, stroke=FG, sw=0.8, dash="2.5 2")
    g.text(cutx + 2, bottom + 12, "cut-off", size=SMALL, anchor="start")
    left_bottom = bottom + 14

    # LoRA: Chronos-2's layers, frozen in grey with the trained adapters
    # in blue, and one adapted weight as matrices.
    sx, sw_ = 226.0, 68.0
    sy = top + 2
    stack_bottom = _stack(g, sx, sy, sw_)
    g.line(bx + cols * cw + 10, by + 18, sx - 7, by + 18, arrow="ah")
    d = 28.0
    lx = WIDTH - 70 - 2 * d
    right = _lora(g, lx, sy, d)
    g.math(
        (lx + right) / 2,
        sy + d + 30,
        [("r", "i"), (" = 8,  ", "r"), ("\u03b1", "i"), (" = 16", "r")],
        size=SMALL,
        anchor="middle",
        fill=MUTED,
    )
    return max(left_bottom, stack_bottom, sy + d + 32) + 2


# Panel E's sketch: three places (rows) and seven steps drawn, three
# trajectories, and the normal scores of their levels. Each trajectory
# has a level per place and step; the rows move together and each row
# changes slowly across steps, as a coupling joins them.
D_STEPS = 7
D_ROWS = ("C", "A", "B")
D_DRAWS = ("#13306f", ACCENT, "#7f9be3")
D_Z = (
    (
        (1.1, 1.3, 1.5, 1.4, 1.6, 1.8, 1.7),
        (0.8, 1.0, 1.3, 1.2, 1.3, 1.5, 1.6),
        (1.2, 1.1, 1.4, 1.6, 1.5, 1.7, 1.9),
    ),
    (
        (0.1, -0.1, 0.0, 0.2, 0.1, -0.1, 0.1),
        (0.3, 0.1, 0.2, 0.0, 0.2, 0.3, 0.1),
        (-0.1, 0.0, -0.2, 0.1, 0.0, -0.2, 0.0),
    ),
    (
        (-0.9, -1.1, -1.3, -1.5, -1.4, -1.6, -1.8),
        (-0.7, -1.0, -1.1, -1.3, -1.5, -1.4, -1.6),
        (-1.1, -1.2, -1.0, -1.4, -1.6, -1.7, -1.5),
    ),
)


def _phi(z: float) -> float:
    """Return the standard normal distribution function at `z`."""
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _grid(
    g: Svg, x: float, y: float, cw: float, rh: float
) -> list[tuple[float, float, float]]:
    """Draw panel E's place by step cells; return each row's x, top, height.

    Each row is marked in its place's colour, as in B and C.
    """
    rows = []
    for r, name in enumerate(D_ROWS):
        top = y + r * (rh + 2)
        g.rect(x - 5, top, 2.2, rh, fill=PLACE[name], rx=0.6)
        for c in range(D_STEPS):
            g.rect(x + c * cw, top, cw, rh, fill=PANEL, stroke="white", sw=0.6)
        rows.append((x, top, rh))
    return rows


def panel_e(g: Svg, oy: float) -> float:
    """Draw panel E, forecasting with the fine-tuned model.

    Chronos-2 gives each place and step its quantiles; a coupling
    (`nowcastutils.trajectories.couple`) draws levels that join the
    cells, the Gaussian copula, the Schaake shuffle or comonotone draws,
    picked by the energy score (`choose_coupling`); each trajectory reads
    every cell's quantiles at its level.
    """
    g.label(0, oy + 9, "E", "Forecasting with the fine-tuned model")
    top = oy + 18
    h = 84.0
    gap = 14.0
    widths = [78.0, 100.0, 118.0]
    widths.append(WIDTH - sum(widths) - 3 * gap)
    xs = [0.0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    labels = ["Chronos-2", "quantiles", "copula", "trajectories"]
    for k, (x, w, lab) in enumerate(zip(xs, widths, labels, strict=True)):
        g.rect(
            x,
            top,
            w,
            h,
            fill=PANEL if k == 0 else "white",
            stroke=LINE,
            sw=0.7,
            rx=3,
        )
        g.text(
            x + w / 2, top + 11, lab, size=SMALL, anchor="middle", weight="bold"
        )
        if k:
            g.line(x - gap + 2, top + h / 2, x - 2, top + h / 2, arrow="ah")
    # Stage 1: the latest data, laid out as in B, into the fine-tuned model.
    x1, w1 = xs[0], widths[0]
    cw, rh = 6.0, 5.0
    bx = x1 + (w1 - 10 * cw) / 2
    bottom = _block(g, bx, top + 19, 10, cw, rh, lag_rows(10, 8, 5, 3))
    g.line(x1 + w1 / 2, bottom + 3, x1 + w1 / 2, bottom + 12, arrow="ah")
    g.rect(
        x1 + 6,
        bottom + 14,
        w1 - 12,
        14,
        fill=ACCENT_SOFT,
        stroke=ACCENT,
        sw=0.9,
        rx=2,
    )
    g.text(
        x1 + w1 / 2,
        bottom + 23.5,
        "+ adapter · biases",
        size=SMALL - 0.5,
        anchor="middle",
        fill=ACCENT,
        weight="bold",
    )
    # Stage 2: each place and step's quantiles, 1% to 99% with the
    # middle half and median marked, wider at later steps.
    gy, grh = top + 19, 13.0
    x2, w2 = xs[1], widths[1]
    qcw = (w2 - 18) / D_STEPS
    for gx, ty, hh in _grid(g, x2 + 11, gy, qcw, grh):
        for c in range(D_STEPS):
            cx, cy = gx + (c + 0.5) * qcw, ty + hh / 2
            k = (0.3 + 0.65 * c / (D_STEPS - 1)) * hh / 2 / 2.33
            g.line(cx, cy - k * 2.33, cx, cy + k * 2.33, stroke=ACCENT, sw=0.5)
            g.rect(
                cx - 1.6, cy - k * 0.67, 3.2, 2 * k * 0.67, fill=ACCENT, rx=0.4
            )
            g.line(cx - 1.6, cy, cx + 1.6, cy, stroke="white", sw=0.5)
    # Stage 3: each trajectory's level in every cell, joined across
    # places and steps by the coupling.
    x3, w3 = xs[2], widths[2]
    ucw = (w3 - 18) / D_STEPS
    for r, (gx, ty, hh) in enumerate(_grid(g, x3 + 11, gy, ucw, grh)):
        for t, colour in enumerate(D_DRAWS):
            pts = [
                (
                    gx + (c + 0.5) * ucw,
                    ty + hh - (0.08 + 0.84 * _phi(D_Z[t][r][c])) * hh,
                )
                for c in range(D_STEPS)
            ]
            g.poly(pts, stroke=colour, sw=0.8)
            for px, py in pts:
                g.add(
                    f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1" '
                    f'fill="{colour}"/>'
                )
    # Stage 4: country C's trajectories, each its quantiles read at its
    # levels, through the nowcast up to the latest data and the forecast
    # after.
    x4, w4 = xs[3], widths[3]
    fx, fy, fw, fh = x4 + 8, top + 27, w4 - 16, 48.0
    n, last, latest = 14, 6, 9
    step = fw / (n - 1)
    base = [12, 13, 15, 18, 20, 24, 27, 30, 32, 34, 35, 35, 34, 33]
    reported = [12, 13, 15, 18, 20, 23, 24, 20, 14, 8]

    def yv(v: float) -> float:
        return fy + fh - v / 52 * fh

    def spread(k: int) -> float:
        return 1.2 + 1.1 * (k - last)

    ex, lx = fx + last * step, fx + latest * step
    g.rect(ex, fy - 3, lx - ex, fh + 3, fill=PANEL, rx=0)
    g.text(
        (ex + lx) / 2,
        fy - 5,
        "nowcast",
        size=SMALL - 1,
        fill=MUTED,
        anchor="middle",
    )
    g.text(
        (lx + fx + fw) / 2,
        fy - 5,
        "forecast",
        size=SMALL - 1,
        fill=MUTED,
        anchor="middle",
    )
    g.poly(
        [(fx + k * step, yv(base[k])) for k in range(last + 1)],
        stroke=FG,
        sw=0.9,
    )
    for t, colour in enumerate(D_DRAWS):
        pts = [(fx + last * step, yv(base[last]))]
        for c in range(D_STEPS):
            k = last + 1 + c
            v = base[k] + spread(k) * max(-2.33, min(2.33, D_Z[t][0][c]))
            pts.append((fx + k * step, yv(v)))
        g.poly(pts, stroke=colour, sw=0.9)
    for k in range(latest + 1):
        g.add(
            f'<circle cx="{fx + k * step:.2f}" cy="{yv(reported[k]):.2f}" '
            f'r="1.3" fill="{COV}"/>'
        )
    g.line(lx, fy - 3, lx, fy + fh, stroke=FG, sw=0.7, dash="2 1.5")
    g.line(fx, fy + fh, fx + fw, fy + fh, stroke=MUTED, sw=0.6)
    return top + h


def build() -> str:
    """Return Figure 1 as SVG."""
    g = Svg()
    y = panel_a(g, 0.0)
    y = panel_b(g, y + 12)
    y = panel_c(g, y + 8)
    y = panel_d(g, y + 8)
    y = panel_e(g, y + 10)
    return g.render(round(y))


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
