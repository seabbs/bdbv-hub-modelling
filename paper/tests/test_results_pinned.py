"""Results and nowcast figures pinned on fixed small inputs.

Each figure is reduced to what its drawing calls were given: every
axes' place, limits, scales and ticks, and every line, patch, band,
text and legend entry with its style. A change to any of them changes
the figure's digest. Text is set in DejaVu Sans, which matplotlib ships,
so that the digest does not hang on the fonts installed. Numbers are
rounded to six significant figures so that last-digit differences
between platforms do not change it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import Collection
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text

from paperfigs.dummy import dummy_study
from paperfigs.overlay import nowcast_overlay
from paperfigs.results import (
    hub_results,
    ours_results,
    pick_shown,
    shared_origins,
)
from paperfigs.rows import CHUNKS, OURS
from paperfigs.scores import score_forecasts
from paperfigs.style import theme
from paperfigs.truth import rolling_truth

SPLITS = {
    "synthetic": None,
    "germany": pd.Timestamp("2022-02-10"),
    "ebola": pd.Timestamp("2025-12-06"),
}
DELAY = {"synthetic": 28, "germany": 40, "ebola": 42}
NATIONAL = {"germany": "DE", "ebola": "CD"}
EBOLA_ROWS = [
    "foundation",
    "randomwalknowcast",
    "foundation_submitted",
    "randomwalknowcast_submitted",
    "foundation_zeroshot",
]


def _num(x):
    """Round a number, or each in a nest of them, to 6 significant figures."""
    if isinstance(x, dict):
        return {str(k): _num(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_num(v) for v in x]
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, str):
        return x if not isinstance(x, np.bool_) else bool(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
        if not np.isfinite(v):
            return str(v)
        return float(f"{v:.6g}")
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return str(x)
    return str(x)


def _colour(c) -> str | None:
    if c is None or (isinstance(c, str) and c == "none"):
        return "none"
    try:
        return mpl.colors.to_hex(c, keep_alpha=True)
    except (ValueError, TypeError):
        return str(c)


def _text(t: Text) -> dict:
    out = {
        "text": t.get_text(),
        "xy": _num(t.get_position()),
        "size": _num(t.get_fontsize()),
        "weight": str(t.get_fontweight()),
        "colour": _colour(t.get_color()),
        "ha": t.get_ha(),
        "va": t.get_va(),
        "rotation": _num(t.get_rotation()),
        "gid": t.get_gid(),
        "visible": t.get_visible(),
    }
    if hasattr(t, "xyann"):
        out["xyann"] = _num(t.xyann)
        out["xy"] = _num(t.xy)
    return out


def _line(ln: Line2D) -> dict:
    x, y = ln.get_data(orig=True)
    return {
        "gid": ln.get_gid(),
        "x": _num(mpl.dates.date2num(x) if _dated(x) else x),
        "y": _num(y),
        "colour": _colour(ln.get_color()),
        "lw": _num(ln.get_linewidth()),
        "ls": _num(ln._unscaled_dash_pattern),
        "marker": str(ln.get_marker()),
        "ms": _num(ln.get_markersize()),
        "mfc": _colour(ln.get_markerfacecolor()),
        "mec": _colour(ln.get_markeredgecolor()),
        "mew": _num(ln.get_markeredgewidth()),
        "z": _num(ln.get_zorder()),
        "alpha": _num(ln.get_alpha()),
        "clip": ln.get_clip_on(),
        "visible": ln.get_visible(),
    }


def _dated(values) -> bool:
    arr = np.asarray(values)
    return arr.dtype.kind == "M" or (
        arr.dtype == object and len(arr) and isinstance(arr[0], pd.Timestamp)
    )


def _patch(p: Patch) -> dict:
    out = {
        "kind": type(p).__name__,
        "gid": p.get_gid(),
        "face": _colour(p.get_facecolor()),
        "edge": _colour(p.get_edgecolor()),
        "lw": _num(p.get_linewidth()),
        "z": _num(p.get_zorder()),
        "visible": p.get_visible(),
    }
    if isinstance(p, Rectangle):
        out["box"] = _num([p.get_x(), p.get_y(), p.get_width(), p.get_height()])
    else:
        out["path"] = _num(p.get_path().vertices)
    return out


def _collection(c: Collection) -> dict:
    return {
        "kind": type(c).__name__,
        "gid": c.get_gid(),
        "paths": [_num(p.vertices) for p in c.get_paths()],
        "face": [_colour(f) for f in c.get_facecolor()],
        "alpha": _num(c.get_alpha()),
        "lw": _num(list(c.get_linewidth())),
        "z": _num(c.get_zorder()),
    }


def _ticks(axis) -> dict:
    labels = axis.get_majorticklabels()
    return {
        "major": _num(axis.get_majorticklocs()),
        "minor": _num(axis.get_minorticklocs()),
        "labels": [
            [t.get_text(), _colour(t.get_color()), str(t.get_fontweight())]
            for t in labels
        ],
        "label": _text(axis.label),
        "scale": axis.get_scale(),
        "visible": [t.label1.get_visible() for t in axis.get_major_ticks()],
    }


def _axes(ax) -> dict:
    return {
        "gid": ax.get_gid(),
        "box": _num(list(ax.get_position().bounds)),
        "xlim": _num(ax.get_xlim()),
        "ylim": _num(ax.get_ylim()),
        "face": _colour(ax.get_facecolor()),
        "patch": ax.patch.get_gid(),
        "x": _ticks(ax.xaxis),
        "y": _ticks(ax.yaxis),
        "spines": {
            k: [s.get_visible(), _num(s.get_linewidth())]
            for k, s in ax.spines.items()
        },
        "grid": [
            [t.gridline.get_visible() for t in ax.xaxis.get_major_ticks()],
            [t.gridline.get_visible() for t in ax.yaxis.get_major_ticks()],
        ],
        "lines": [_line(ln) for ln in ax.lines],
        "patches": [_patch(p) for p in ax.patches],
        "collections": [_collection(c) for c in ax.collections],
        "texts": [_text(t) for t in ax.texts],
    }


def _legend(lg: Legend) -> dict:
    handles = []
    for h in lg.legend_handles:
        if isinstance(h, Line2D):
            handles.append(_line(h) | {"x": None, "y": None})
        elif isinstance(h, Patch):
            handles.append(_patch(h) | {"box": None, "path": None})
        else:
            handles.append(type(h).__name__)
    return {
        "gid": lg.get_gid(),
        "texts": [_text(t) | {"xy": None} for t in lg.get_texts()],
        "handles": handles,
        "ncols": lg._ncols,
        "loc": _num(lg._loc),
        "anchor": _num(lg.get_bbox_to_anchor().bounds),
    }


def signature(fig: Figure) -> dict:
    """Return what was drawn on `fig`, as plain numbers and strings."""
    return {
        "size": _num(list(fig.get_size_inches())),
        "texts": [_text(t) for t in fig.texts],
        "legends": [_legend(lg) for lg in fig.legends],
        "axes": [_axes(ax) for ax in fig.axes],
    }


def digest(fig: Figure) -> str:
    """Return a short hash of `signature(fig)`."""
    blob = json.dumps(signature(fig), sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _study(study: str) -> dict:
    fc, obs = dummy_study(study, seed=2, n_samples=20)
    return {
        "forecasts": fc,
        "observations": obs,
        "truth": rolling_truth(obs, delay_days=DELAY[study]),
        "scores": score_forecasts(fc),
    }


def _submitted() -> dict:
    """Dummy Ebola rounds with the walk and the fine-tuned model submitted."""
    fc, obs = dummy_study("ebola", seed=2, n_samples=20)
    split = SPLITS["ebola"]
    walk = fc.loc[fc["model"] == "randomwalknowcast"]
    ft = fc.loc[(fc["model"] == "foundation") & (fc["origin_date"] >= split)]
    fc = pd.concat(
        [
            fc,
            walk.assign(model="randomwalknowcast_submitted"),
            ft.assign(model="foundation_submitted"),
        ],
        ignore_index=True,
    )
    return {
        "forecasts": fc,
        "observations": obs,
        "truth": rolling_truth(obs, delay_days=DELAY["ebola"]),
        "scores": score_forecasts(fc),
    }


def _shown(forecasts: pd.DataFrame, study: str) -> dict:
    return pick_shown(
        forecasts,
        study=study,
        split=SPLITS[study],
        national=NATIONAL.get(study),
        seed=1,
    )


def _ours(study: str, data: dict, shown: dict, **kwargs) -> Figure:
    return ours_results(
        data["scores"],
        data["forecasts"],
        data["observations"],
        data["truth"],
        shown,
        study=study,
        split=SPLITS[study],
        **kwargs,
    )


def _ours_case(study: str, **kwargs) -> Callable[[], Figure]:
    def make() -> Figure:
        data = _study(study)
        return _ours(study, data, _shown(data["forecasts"], study), **kwargs)

    return make


def _ours_development() -> Figure:
    """German figure of a development build: nothing for the test chunk."""
    data = _study("germany")
    first, second = CHUNKS["germany"]
    shown = _shown(data["forecasts"], "germany")
    scores = data["scores"]
    data["scores"] = scores.loc[scores["origin_date"] < SPLITS["germany"]]
    return _ours("germany", data, {first: shown[first], second: []})


def _ours_ebola() -> Figure:
    data = _submitted()
    shown = _shown(data["forecasts"], "ebola")
    return _ours("ebola", data, shown, models=EBOLA_ROWS)


def _hub_scores_only(study: str, **kwargs) -> Callable[[], Figure]:
    def make() -> Figure:
        data = _study(study)
        return hub_results(
            data["scores"], study=study, split=SPLITS[study], **kwargs
        )

    return make


def _hub_germany() -> Figure:
    data = _study("germany")
    drawn = ("hub_ensemble", "randomwalknowcast", "foundation")
    pool = data["forecasts"].loc[data["forecasts"]["model"].isin(drawn)]
    return hub_results(
        data["scores"],
        data["forecasts"],
        data["truth"],
        study="germany",
        split=SPLITS["germany"],
        shown=_shown(pool, "germany"),
        drawn=drawn,
        observations=data["observations"],
        count_scale="log",
    )


def _hub_ebola(untruthed: bool) -> Callable[[], Figure]:
    def make() -> Figure:
        data = _submitted()
        split = SPLITS["ebola"]
        if untruthed:
            fc = data["forecasts"]
            first = fc.loc[fc["origin_date"] >= split, "origin_date"].min()
            sent = fc["model"] == "foundation_submitted"
            fc = fc.loc[~sent | (fc["origin_date"] == first)]
            fc = fc.loc[fc["origin_date"] <= first].reset_index(drop=True)
            sc = data["scores"]
            data |= {
                "forecasts": fc,
                "scores": sc.loc[sc["origin_date"] < split],
            }
        drawn = [
            "hub_ensemble",
            "randomwalknowcast_submitted",
            "foundation_submitted",
            "foundation",
        ]
        pool = data["forecasts"].loc[data["forecasts"]["model"].isin(drawn)]
        shown = _shown(
            shared_origins(pool, study="ebola", split=split), "ebola"
        )
        return hub_results(
            data["scores"],
            data["forecasts"],
            data["truth"],
            study="ebola",
            split=split,
            shown=shown,
            drawn=drawn,
            observations=data["observations"],
            expected=EBOLA_ROWS,
        )

    return make


def _nowcast_overlay() -> Figure:
    """German nowcasts at three origins, the panels sharing a y axis."""
    data = _study("germany")
    fc = data["forecasts"]
    origins = [pd.Timestamp(o) for o in sorted(fc["origin_date"].unique())]
    rows = [(o, "DE", "all", f"{o:%-d %b %Y}") for o in origins[:3]]
    return nowcast_overlay(
        fc, data["observations"], data["truth"], OURS, rows, sharey=True
    )


CASES: dict[str, tuple[Callable[[], Figure], str]] = {
    "nowcast-overlay": (_nowcast_overlay, "9dfbd8952ae591d4"),
    "ours-synthetic": (_ours_case("synthetic"), "d1969fe66be856e8"),
    "ours-germany-log": (
        _ours_case("germany", count_scale="log"),
        "2685d306c18d2b02",
    ),
    "ours-germany-development": (_ours_development, "07f785d9b3726381"),
    "ours-ebola-submitted": (_ours_ebola, "a7c12c98957979e4"),
    "hub-germany-scores": (_hub_scores_only("germany"), "fa8817d8906dc559"),
    "hub-ebola-pairwise": (_hub_scores_only("ebola"), "89b8eac28f031cf1"),
    "hub-germany-drawn": (_hub_germany, "d8f60ba9dcd3bb2a"),
    "hub-ebola-drawn": (_hub_ebola(False), "f1db0a1a04f910ea"),
    "hub-ebola-untruthed": (_hub_ebola(True), "96cbaf784d9c2a5b"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_results_figures_are_pinned(case, tmp_path) -> None:
    make, expected = CASES[case]
    with theme(), mpl.rc_context({"font.sans-serif": ["DejaVu Sans"]}):
        fig = make()
    got = digest(fig)
    if got != expected:
        path = tmp_path / f"{case}.json"
        path.write_text(json.dumps(signature(fig), indent=1, default=str))
        plt.close(fig)
        pytest.fail(f"{case} drew {got}, pinned {expected}; see {path}")
    plt.close(fig)
