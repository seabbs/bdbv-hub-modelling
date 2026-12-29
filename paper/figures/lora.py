# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
"""Draw the schematic of what fine-tuning trains, for the SI.

Writes `lora.svg` next to this script, and `lora.pdf` and, with `--png`,
a 200 dpi `lora.png`, as `fig1_pipeline.py` does. Run from the repo root:

    uv run python paper/figures/lora.py [--png]

A tree of Chronos-3's parts down to their weight matrices. Each matrix is
frozen (grey). Those LoRA adapts (`finetune.adapter.LORA_TARGETS` and
`FEED_FORWARD`) have the two thin matrices B and A beside them (blue),
and group attention has the attention biases, a value per layer and head
(`nowcastfoundation.series_bias`), in the colours of Figure 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fig1_pipeline as fig

OUT = Path(__file__).resolve().parent / "lora"

# Each part: its name, its matrices, whether LoRA adapts them and
# whether it holds the attention biases.
ENCODER = (
    ("time attention", ("q", "k", "v", "o"), True, False),
    ("group attention", ("q", "k", "v", "o"), True, True),
    ("feed-forward", ("in", "out"), True, False),
)
ROOT_X, PART_X, LAYER_X, LEAF_X = 0.0, 86.0, 180.0, 274.0
BOX_W, BOX_H, ROW = 74.0, 15.0, 29.0
SIDE = 12.0


def _box(g: fig.Svg, x: float, y: float, name: str, trained: bool) -> None:
    """Draw a part centred on `y`, outlined in blue where any of it trains."""
    g.rect(
        x,
        y - BOX_H / 2,
        BOX_W,
        BOX_H,
        fill="white" if trained else fig.PANEL,
        stroke=fig.ACCENT if trained else fig.LINE,
        sw=0.8,
        rx=3,
    )
    g.text(
        x + BOX_W / 2,
        y + 2.5,
        name,
        size=fig.SMALL,
        anchor="middle",
        fill=fig.FG if trained else fig.MUTED,
    )


def _link(g: fig.Svg, x1: float, y1: float, x2: float, y2: float) -> None:
    """Join a parent's right edge to a child's left edge with an elbow."""
    mid = (x1 + x2) / 2
    g.path(f"M{x1},{y1} H{mid} V{y2} H{x2}", stroke=fig.MUTED, sw=0.7)


def _matrix(g: fig.Svg, x: float, y: float, name: str) -> float:
    """Draw a frozen matrix with B and A beside it; return its right edge."""
    top = y - SIDE / 2
    g.rect(x, top, SIDE, SIDE, fill=fig.CELL, rx=1)
    g.text(x + SIDE / 2, y + 2.3, name, size=fig.SMALL - 1, anchor="middle")
    bx = x + SIDE + 1.5
    blue = {"fill": fig.ACCENT_SOFT, "stroke": fig.ACCENT, "sw": 0.7}
    g.rect(bx, top, 2.6, SIDE, rx=0.5, **blue)
    g.rect(bx + 3.8, y - 1.3, SIDE - 3, 2.6, rx=0.5, **blue)
    return bx + 3.8 + SIDE - 3


def build() -> str:
    """Return the schematic as SVG."""
    g = fig.Svg()
    rows = [12 + ROW * i for i in range(7)]
    parts = (
        ("text input", rows[0], False),
        ("patch embedding", rows[1], False),
        ("encoder layer", rows[3], True),
        ("output layer", rows[5], True),
        ("aggregation head", rows[6], False),
    )
    middle = rows[3]
    for _, y, _ in parts:
        _link(g, ROOT_X + BOX_W, middle, PART_X, y)
    for (_, names, _, biased), y in zip(ENCODER, rows[2:5], strict=True):
        _link(g, PART_X + BOX_W, middle, LAYER_X, y)
        g.line(LAYER_X + BOX_W, y, LEAF_X - 4, y, sw=0.7)
        x = LEAF_X
        for name in names:
            x = _matrix(g, x, y, name) + 8
        if biased:
            for k, (key, _, colour) in enumerate(
                r[:3] for r in fig.RELATIONS if r[0] != "none"
            ):
                yy = y - 8 + 8 * k
                g.rect(x, yy - 2.2, 4.4, 4.4, fill=colour, rx=0.6)
                g.text(x + 7, yy + 2.3, key, size=fig.SMALL - 1, fill=colour)
    g.line(PART_X + BOX_W, rows[5], LEAF_X - 4, rows[5], sw=0.7)
    _matrix(g, LEAF_X, rows[5], "W")
    _box(g, ROOT_X, middle, "Chronos-3", True)
    for name, y, trained in parts:
        _box(g, PART_X, y, name, trained)
    for (name, _, _, _), y in zip(ENCODER, rows[2:5], strict=True):
        _box(g, LAYER_X, y, name, True)
    g.text(
        PART_X + BOX_W / 2,
        middle + BOX_H / 2 + 8.5,
        "\u00d7 24",
        size=fig.SMALL,
        anchor="middle",
        fill=fig.MUTED,
    )
    # The key, beside the parts with nothing trained.
    ky = rows[0]
    g.rect(LEAF_X, ky - SIDE / 2, SIDE, SIDE, fill=fig.CELL, rx=1)
    g.text(LEAF_X + SIDE + 4, ky + 2.5, "frozen", size=fig.SMALL)
    kx = LEAF_X + 52
    blue = {"fill": fig.ACCENT_SOFT, "stroke": fig.ACCENT, "sw": 0.7}
    g.rect(kx, ky - SIDE / 2, 2.6, SIDE, rx=0.5, **blue)
    g.rect(kx + 3.8, ky - 1.3, SIDE - 3, 2.6, rx=0.5, **blue)
    g.text(kx + 17, ky + 2.5, "trained, rank 8", size=fig.SMALL)
    return g.render(rows[6] + BOX_H / 2 + 2)


if __name__ == "__main__":
    fig.main(build, OUT)
