"""Draw the small panel of results by the plot, as HTML."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import chart
import score

SHORT = {
    "simple": "Random walk",
    "complete": "Complete data",
    "base": "With delays",
    "ours": "Fine-tuned",
}
"""Each model's name in the panel, in the order of its rows."""

PARTS = {"low": "too low", "width": "width", "high": "too high"}
"""The parts of the score, in the order they are stacked."""

TARGETS = (50, 90)
WAIT = "&hellip;"

LEGEND = (
    '<p class="legend"><span><b>In interval</b>'
    '<i class="dot open"></i>50% <i class="dot"></i>90% '
    '<i class="aim"></i>target</span>'
    "<span><b>Score</b>(lower is better) "
    + " ".join(
        f'<i class="bar {part}"></i>{name}' for part, name in PARTS.items()
    )
    + "</span><span><b>Relative score</b>(below 1 is better)</span></p>"
)


def colour(model: str, kind: str) -> str:
    """Return the colour a model has in the plot."""
    if model == "simple":
        return chart.SO_FAR
    if model in chart.UNTUNED:
        return chart.UNTUNED[model][1]
    return chart.KINDS[kind]


def ticks(top: float) -> list[float]:
    """Return round steps from 0 to at least `top`, three to six of them."""
    if not top > 0:
        return [0.0, 1.0]
    size = 10 ** math.floor(math.log10(top))
    step = next(
        size * k for k in (0.1, 0.2, 0.25, 0.5, 1, 2) if top <= 5 * size * k
    )
    return [step * k for k in range(math.ceil(top / step - 1e-9) + 1)]


def _marks(at: Sequence[tuple[float, str]]) -> str:
    """Return an axis's ticks, each a place in percent and its label."""
    return '<div class="axis" aria-hidden="true">' + "".join(
        f'<span style="left:{x:.4g}%">{label}</span>' for x, label in at
    ) + "</div>"  # fmt: skip


def _coverage(found: score.Result) -> str:
    """Return the shares of final counts in the two intervals, as dots."""
    held = dict(zip(TARGETS, (found.in50, found.in90), strict=True))
    label = ", ".join(
        f"{level}% interval: {score.share(held[level], found.n)}"
        for level in reversed(TARGETS)
    )
    aims = "".join(f'<i class="aim" style="left:{x}%"></i>' for x in TARGETS)
    dots = "".join(
        f'<i class="dot{" open" if level == 50 else ""}" '
        f'style="left:{100 * held[level] / found.n:.4g}%"></i>'
        for level in reversed(TARGETS)
    )
    return (
        f'<div class="track" role="img" aria-label="{label}" '
        f'title="{label}">{aims}{dots}</div>'
    )


def _bar(parts: Mapping[str, float], top: float) -> str:
    """Return a score's parts, stacked."""
    label = f"Score {sum(parts.values()):.2f}: " + ", ".join(
        f"{name} {parts[part]:.2f}" for part, name in PARTS.items()
    )
    bars = "".join(
        f'<i class="bar {part}" style="width:{100 * parts[part] / top:.4g}%">'
        "</i>"
        for part in PARTS
    )
    return (
        f'<div class="track bars" role="img" aria-label="{label}" '
        f'title="{label}">{bars}</div>'
    )


def _ratio(ours: score.Pairs, other: score.Pairs | None, kind: str) -> str:
    """Return the score relative to another model's, blank without one."""
    if other is None:
        return ""
    value = score.relative(ours, other)[kind].value
    return "" if value is None else f"{value:.2f}"


def draw(
    ours: score.Pairs,
    simple: score.Pairs | None = None,
    base: score.Pairs | None = None,
    complete: score.Pairs | None = None,
    waiting: bool = False,
    main: str = "ours",
) -> str:
    """Return the panel: every model's nowcasts, then their forecasts.

    `waiting` leaves room for the random walk nowcast, still running, and
    `main` says whose results `ours` is, a key of `score.NAMES`. Scores are
    split over the counts every model shown has forecast.
    """
    given = {"simple": simple, "complete": complete, "base": base, main: ours}
    shown = {k: given[k] for k in SHORT if given.get(k) is not None}
    ran = {
        k: v
        for k, v in shown.items()
        if v is not None and any(p is not None for p in v)
    }
    raw = ran.get("complete") if len(ran.keys() - {"simple"}) > 1 else None
    walk = simple is not None or waiting
    split = score.breakdown(ran)
    head = ["In interval", "Score"]
    head += ["vs random walk"] if walk else []
    head += ["vs complete data"] if raw is not None else []
    out = []
    for kind in score.KINDS:
        counts = score.results(ours)[kind].n
        parts = split[kind]
        steps = ticks(max((sum(p.values()) for p in parts.values()), default=0))
        rows = []
        for model in SHORT:
            if model not in shown and not (model == "simple" and waiting):
                continue
            cells = [""] * len(head)
            pairs = shown.get(model)
            if pairs is None:
                cells[0] = WAIT
            elif model not in ran:
                cells[0] = "could not run"
            elif found := score.results(pairs)[kind]:
                if not found.n:
                    cells[0] = "not in the data"
                else:
                    cells[0] = _coverage(found)
                    if model in parts:
                        cells[1] = _bar(parts[model], steps[-1])
                    if walk and model != "simple":
                        cells[2] = _ratio(pairs, simple, kind)
                    if raw is not None and model != "complete":
                        cells[-1] = _ratio(pairs, raw, kind)
            rows.append(
                f'<tr class="{model}" style="--c:{colour(model, kind)}">'
                f'<th scope="row">{SHORT[model]}</th>'
                + "".join(f"<td>{cell}</td>" for cell in cells)
                + "</tr>"
            )
        top = "".join(f'<th scope="col">{c}</th>' for c in head)
        foot = _marks([(0, "0"), (50, "50"), (90, "90%")])
        scale = _marks([(100 * s / steps[-1], f"{s:.3g}") for s in steps])
        of = f" <span>{counts} final counts</span>" if counts else ""
        out.append(
            f'<table class="{kind} n{len(head)}"><thead><tr><th scope="col">'
            f"<b>{kind.capitalize()}</b>{of}</th>{top}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody>"
            f"<tfoot><tr><td></td><td>{foot}</td><td>{scale}</td>"
            + "<td></td>" * (len(head) - 2)
            + "</tr></tfoot></table>"
        )
    return f'{LEGEND}<div class="kinds">{"".join(out)}</div>'
