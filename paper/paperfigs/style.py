"""Colours, dashes and the matplotlib theme for the paper figures.

The ink colours are those of bdbv-hub-modelling's `nowcasteval/plots.py`.
Each model's colour, dash and display name are the shared ones of
`nowcasteval.labels`, which the dashboard and site use too.
The Chronos variants of one family share a colour: fine-tuned on ragged
data is solid, zero-shot on ragged data dashed (hollow circles), and
zero-shot on complete data dotted (hollow squares). Bars are filled with
the model's colour, and the model is named on the axis in that colour.
They are listed complete, ragged, fine-tuned so each step reads left to
right.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Final

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from nowcasteval.labels import MODEL_STYLES

__all__ = [
    "DASHES",
    "DPI",
    "FONTS",
    "INK",
    "MODEL_ORDER",
    "TRUTH",
    "TYPE",
    "WIDTH_IN",
    "bar_style",
    "line_style",
    "model_order",
    "model_style",
    "point_style",
    "save_figure",
    "theme",
]

INK: Final[dict[str, str]] = {
    "ink": "#0b0b0b",
    "text": "#52514e",
    "muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "data": "#0b0b0b",
    "asof": "#b4b2a9",
}
"""Ink colours of the light theme; `asof` is data as of the origin."""

TRUTH: Final = "#111111"
"""Colour of the truth in every figure of forecasts."""

_PALETTE: Final = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)

_FACES: Final = (
    "Arial",
    "Helvetica",
    "Liberation Sans",
    "Nimbus Sans",
    "DejaVu Sans",
)

FONTS: Final = tuple(
    f for f in _FACES if f in set(font_manager.get_font_names())
) or ("DejaVu Sans",)
"""Installed sans-serif faces in order of preference: PLOS asks for Arial
in figures, and Liberation Sans has Arial's metrics where it is missing."""

WIDTH_IN: Final = 7.5
"""Width of a full-width figure in inches, the widest PLOS takes."""

TYPE: Final = {"text": 8.0, "letter": 10.0}
"""Type sizes in points at final size: all text, and the bold panel
letters. PLOS asks for 8 to 12 point."""

DPI: Final = 300
"""Resolution figures are saved at; PLOS asks for 300 to 600 dpi."""

_GREYS: Final = ("#3d3c39", "#a3a198", "#c3c2b7")

DASHES: Final = {
    "solid": "-",
    "dashed": (0, (5, 2.5)),
    "dotted": (0, (1.2, 1.8)),
}
"""Matplotlib line style of each dash name."""

_MARKERS: Final = {"solid": "o", "dashed": "o", "dotted": "s"}

_STYLE: Final[dict[str, tuple[str, str]]] = {
    **MODEL_STYLES,
    # Stand-ins for hub teams in the dummy studies.
    "hub_team_a": (_PALETTE[4], "solid"),
    "hub_team_b": (_PALETTE[5], "solid"),
    "hub_team_c": ("#898781", "solid"),
}

MODEL_ORDER: Final = tuple(_STYLE)
"""Order models are listed in: baselines, foundation models, others."""


def model_order(models: Sequence[str]) -> list[str]:
    """Sort models into `MODEL_ORDER`, unknown models last by name.

    Parameters
    ----------
    models : sequence of str
        Models to sort.

    Returns
    -------
    list of str
        The unique models in display order.
    """
    known = [m for m in MODEL_ORDER if m in set(models)]
    return known + sorted(set(models) - set(MODEL_ORDER))


def model_style(name: str, models: Sequence[str]) -> tuple[str, str]:
    """Return a model's colour and dash name (`solid`, `dashed` or `dotted`).

    Known models have a fixed style. Others take greys in their order in
    `models`, solid and then dashed.

    Parameters
    ----------
    name : str
        The model.
    models : sequence of str
        All models shown.

    Returns
    -------
    tuple of str
        Hex colour and dash name.
    """
    if name in _STYLE:
        return _STYLE[name]
    others = [m for m in model_order(models) if m not in _STYLE]
    i = others.index(name) if name in others else 0
    dash = "solid" if (i // len(_GREYS)) % 2 == 0 else "dashed"
    return _GREYS[i % len(_GREYS)], dash


def line_style(name: str, models: Sequence[str]) -> dict[str, Any]:
    """Return line keywords for a model."""
    colour, dash = model_style(name, models)
    return {"color": colour, "linestyle": DASHES[dash]}


def bar_style(name: str, models: Sequence[str]) -> dict[str, Any]:
    """Return bar keywords: every model's bar filled with its colour."""
    colour, _ = model_style(name, models)
    return {"color": colour}


def point_style(name: str, models: Sequence[str]) -> dict[str, Any]:
    """Return marker keywords.

    Solid models are filled circles, dashed hollow circles and dotted
    hollow squares.
    """
    colour, dash = model_style(name, models)
    face = colour if dash == "solid" else "white"
    return {"color": colour, "markerfacecolor": face, "marker": _MARKERS[dash]}


@contextmanager
def theme() -> Iterator[dict[str, str]]:
    """Apply the paper theme to figures made inside the block.

    Yields
    ------
    dict
        The ink colours.
    """
    params: dict[str, Any] = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": INK["axis"],
        "axes.labelcolor": INK["text"],
        "axes.titlecolor": INK["ink"],
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": INK["grid"],
        "grid.linewidth": 0.6,
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "xtick.labelcolor": INK["text"],
        "ytick.labelcolor": INK["text"],
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": INK["text"],
        "text.color": INK["text"],
        "font.family": "sans-serif",
        "font.sans-serif": list(FONTS),
        "font.size": 9,
        "lines.linewidth": 1.6,
        "hatch.linewidth": 0.8,
    }
    with mpl.rc_context(params):
        yield INK


def save_figure(fig: Figure, path: Path | str, dpi: int = DPI) -> Path:
    """Save a figure at its final size, by the format of `path`.

    A `.tif` or `.tiff` is written as PLOS takes it: RGB without an alpha
    channel, flattened, with LZW compression. Any other format is saved
    as matplotlib does.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure.
    path : pathlib.Path or str
        Where to write it.
    dpi : int
        Resolution of a raster format.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        fig.savefig(path, dpi=dpi)
        return path
    from PIL import Image

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    with Image.open(buffer) as image:
        flat = Image.new("RGB", image.size, "white")
        flat.paste(image.convert("RGBA"), mask=image.convert("RGBA"))
        flat.save(path, compression="tiff_lzw", dpi=(dpi, dpi))
    return path
